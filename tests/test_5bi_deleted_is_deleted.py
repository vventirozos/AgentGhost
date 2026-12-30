"""§5BI — a deletion is a deletion, and it takes only what was written for the entry. "Forget everything about the boat, its
name and its berth" was answered with "forgotten", and a new conversation said "a past value: Vesper, berth 41". A first
repair went by words and took unrelated texts along; this one goes by origin. Everything here is invented."""
import asyncio
import json
import re
import sqlite3
import time
from types import SimpleNamespace

import pytest

from ghost_agent.core.sessions import Session, SessionStore
from ghost_agent.core.turns import TurnRegistry
from ghost_agent.memory import origins as O
from ghost_agent.memory.episodes import EpisodicMemory
from ghost_agent.memory.fact_ledger import FactLedger
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.journal import MemoryJournal
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.request_text import current_request
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.tools import forget_entry as FE
from ghost_agent.tools import memory as M
from ghost_agent.tools.introspect import tool_introspect
from ghost_agent.utils.logging import request_id_context

SAID = "Remember: my sister's boat is called Vesper and lies in berth 41."
ASKED = "Which berth is the boat in?"
FORGET = "Forget everything about the boat, its name and its berth."
NAME, BERTH = ("relationships", "sister_boat_name"), ("relationships", "sister_boat_berth")


def world(root):
    pm, gm, led = ProfileMemory(root), GraphMemory(root), FactLedger(root)
    pm.ledger = gm.ledger = led
    x = SimpleNamespace(root=root, pm=pm, gm=gm, led=led, vm=VectorMemory(root / "v", "http://x"), sm=SelfModel(root=root / "self"),
                        journal=MemoryJournal(root), ep=EpisodicMemory(root), ss=SessionStore(root / "sessions"))
    x.agent = SimpleNamespace(turn_registry=TurnRegistry())
    x.ctx = SimpleNamespace(profile_memory=pm, self_model=x.sm, journal=x.journal, session_store=x.ss, episodic_memory=x.ep,
                            memory_system=x.vm, graph_memory=gm, experience_memory=None, agent=x.agent, memory_dir=root)
    return x


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_FACT_HISTORY", "1")
    return world(tmp_path)


def _in(rid, make, message=""):
    a, b = request_id_context.set(rid), current_request.set(message)
    try:
        return asyncio.run(make())
    finally:
        request_id_context.reset(a)
        current_request.reset(b)


def _put(w, entry, value, forget=None, replace=None):
    kw = {k: v for k, v in (("forget", forget), ("replace", replace)) if v is not None}
    return M.tool_update_profile(*entry, value, profile_memory=w.pm, memory_system=w.vm, graph_memory=w.gm, owner_context=w.ctx, **kw)


def request(w, rid, message, *calls, meanwhile=None):
    """One request of the owner to its end: ``calls`` are `update_profile` arguments. The results' text."""
    async def go():
        turn = w.agent.turn_registry.register(rid)
        out = [str(await _put(w, *c)) for c in calls]
        if meanwhile:
            await meanwhile()
        w.agent.turn_registry.unregister(rid, turn)
        for _ in range(400):
            if rid not in FE._WAITING and all(d["done"] == 1 or d["rid"] != rid for d in O.deletions(w.pm)):
                return "\n".join(out)
            await asyncio.sleep(0.02)
        raise AssertionError("not finished")
    return _in(rid, go, message)


def turn_rows(w, rid, message, reply, session=None):
    """What a finished turn leaves behind it."""
    w.sm.capture_turn(trajectory_id=rid, user_request=message, tool_names=[], outcome="unknown", final_response=reply)
    w.ep.record_episode(trigger=message, context="", outcome=reply, success=True, vector_memory=w.vm, req_id=rid)
    if session:
        old = w.ss.get(session)
        w.ss._write(Session(id=session, title=(old.title if old else message[:80]), messages=(old.messages if old else []) + [
            {"role": "user", "content": message}, {"role": "assistant", "content": reply}]))


def _tell(w):
    """Steps 1 and 2 of the boat."""
    request(w, "req-1", SAID, (NAME, "Vesper"), (BERTH, "41"))
    w.vm.add("The user's sister has a boat called Vesper, in berth 41.",
             {"type": "auto", "timestamp": "2026-12-29T10:00:00Z", "req_id": "req-1"})
    turn_rows(w, "req-1", SAID, "Noted: Vesper, berth 41.", "conv1")
    turn_rows(w, "req-2", ASKED, "Berth 41.", "conv1")
    w.journal.append("smart_memory", {"text": f"USER: {SAID}\nAI: Noted", "model": "m", "user": SAID, "req_id": "req-1"})


def _forget(w, target=None, message=FORGET, rid="req-3", **kw):
    return str(_in(rid, lambda: M.tool_knowledge_base(
        action="forget", target=target, sandbox_dir=w.root / "box", memory_system=w.vm, profile_memory=w.pm, graph_memory=w.gm,
        self_model=w.sm, journal=w.journal, session_store=w.ss, episodic_memory=w.ep, **kw), message))


def _take_the_offer(w, out, rid="req-3"):
    """The model removes what the result named as still stored."""
    for token in re.findall(r"STILL STORED.*confirm='(\w+)'", out):
        _take_the_offer(w, _forget(w, confirm=token, items="all", rid=rid), rid)


def _recall(w, query):
    out = str(_in("req-9", lambda: M.tool_recall(query, memory_system=w.vm, graph_memory=w.gm, session_store=w.ss,
                                                 fact_ledger=w.led, profile_memory=w.pm, episodic_memory=w.ep)))
    return out.replace(query, "")


def _diary(w, action="recall", **kw):
    ctx = SimpleNamespace(memory_dir=None, args=None, activity_log=None, profile_memory=w.pm, self_model=w.sm)
    return str(_in("req-9", lambda: tool_introspect(self_model=w.sm, context=ctx, action=action, **kw)))


def _rows(path, sql):
    with sqlite3.connect(path) as c:
        return [" ".join(map(str, r)) for r in c.execute(sql)]


def stores(w):
    """Every text that is read later, by store."""
    view = O.session_view(w.pm) or (lambda _s, m: m)
    return {"notes": [t for t, m in _notes(w) if m.get("type") != "episode"],
            "twins": [t for t, m in _notes(w) if m.get("type") == "episode"],
            "graph": _rows(w.gm.db_path, "SELECT subject, predicate, object FROM triplets"),
            "history": _rows(w.led.path, "SELECT key, value, prev_value, said FROM ledger"),
            "episodes": _rows(w.ep.db_path, "SELECT trigger, context, outcome, lesson, topic FROM episodes"),
            "diary": [f"{e.user_first_words} {e.summary} {e.answer_gist}" for e in w.sm.autobio.iter_experiences()],
            "queue": [json.dumps(i["data"]) for i in w.journal.load()], "profile": [json.dumps(w.pm.load())],
            "talks": [str(m["content"]) for s in w.ss.list(limit=99) for m in view(s["id"], w.ss.get(s["id"]).messages)]}


def _notes(w):
    got = w.vm.collection.get(include=["documents", "metadatas"])
    return list(zip(got["documents"], got["metadatas"]))


def _with(w, *values):
    """``{store: texts}`` that hold one of the values."""
    out = {s: [t for t in texts if any(re.search(rf"(?<!\w){re.escape(v)}(?!\w)", t, re.I) for v in values)] for s, texts in stores(w).items()}
    return {s: t for s, t in out.items() if t}


# ── the boat ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("way", ["update_profile", "forget"])
def test_the_five_steps_of_the_boat(w, way):
    """Fails where the deletion took the profile entry only: history, note, past request, diary and the earlier conversation
    still held it, and a new conversation answered with "a past value"."""
    _tell(w)
    assert {"notes", "twins", "graph", "history", "episodes", "diary", "queue", "profile", "talks"} == set(_with(w, "Vesper", "41"))
    if way == "update_profile":
        out = request(w, "req-3", FORGET, (NAME, "", True), (BERTH, "", True))
    else:
        first = _forget(w, "boat")
        assert "done:" not in first and "tored" in first.splitlines()[0], first
        out = _forget(w, confirm=re.search(r"confirm='(\w+)'", first).group(1), items=",".join(re.findall(r"(?m)^(\d+)\. profile", first)))
    assert "STILL STORED" in out and "Berth 41." in out, out          # step 2 came from another message: named, not taken
    _take_the_offer(w, out)
    turn_rows(w, "req-3", FORGET, "Forgotten.", "conv1")
    assert _with(w, "Vesper", "41") == {}
    for q in ("what is my sister's boat called and where does it lie", "what do I know about my sister's boat", "Vesper"):
        assert not re.search(r"Vesper|berth 41", _recall(w, q), re.I), q
    for text in (_diary(w, query="sister boat"), _diary(w, action="recent"),
                 str(_in("req-9", lambda: M.tool_expand_evidence("session:conv1", w.ep, w.ss, w.pm)))):
        assert not re.search(r"Vesper|berth 41", text, re.I), text


def _named_in(text):
    return re.findall(r"(?i)vesper|berth 41", text)


def test_the_boat_twice_on_one_store(w):
    """Fails where the second round, told under another key, was answered from the first: the note beside an old line said
    "since removed (relationships.sister_boat_name "Vesper")", and a value of two parts was looked for as one."""
    boat = ("family", "sister_boat")
    for n, calls in enumerate(([(NAME, "Vesper"), (BERTH, "41")], [(boat, "Vesper, berth 41")], [(NAME, "Vesper"), (boat, "Vesper, berth 41")])):
        r = lambda x: f"r{n}-{x}"                 # noqa: E731
        request(w, r(1), SAID, *calls)
        turn_rows(w, r(1), SAID, "Got it — Vesper, berth 41. Filed away.", r("c"))
        if n != 1:                                # entries from before origins were noted, and newer ones
            _older(w)
        turn_rows(w, r(2), ASKED, "Berth 41 — Vesper's spot.", r("c"))
        assert _named_in(_recall(w, "my sister's boat"))
        out = request(w, r(3), FORGET, *[(e, "", True) for e, _v in calls])
        assert not _named_in(out.split("STILL STORED")[0]), out
        _take_the_offer(w, out, r(3))
        turn_rows(w, r(3), FORGET, "Forgotten — no boat, no name, no berth.", r("c"))
        assert _with(w, "Vesper", "41") == {}, n
        for step, q in ((4, "what is my sister's boat called, and where does it lie"), (5, "what do I know about my sister's boat"),
                        (5, "Vesper berth 41")):
            for text in (_recall(w, q), _diary(w, query="sister boat"), _diary(w, action="recent")):
                assert not _named_in(text), (n, step, text)
        turn_rows(w, r(4), f"Search your memory: my sister's boat? ({n})", "Nothing, it was forgotten.", r("d"))


def test_no_note_names_a_forgotten_value(w):
    """Fails where the PAST note beside a line that stays prints what the owner had forgotten."""
    request(w, "req-1", "I work at Orbitdata.", (("work", "employer"), "Orbitdata"))
    turn_rows(w, "req-2", "Orbitdata has a new canteen.", "Good.", "c1")
    request(w, "req-3", "Forget where I work.", (("work", "employer"), "", True))
    out = _recall(w, "the new canteen")
    assert "new canteen" in out and "deleted: PAST" in out and "work.employer" not in out, out
    request(w, "req-4", "I work at Orbitdata again.", (("work", "company"), "Orbitdata"))
    assert "deleted: PAST" not in _recall(w, "the new canteen")          # it is true again, under another key


def test_a_value_in_two_parts(w):
    """Fails where "Vesper, berth 41" is looked for as one string: the message that says it in two sentences stayed."""
    said = "My sister's boat is Vesper. Danae likes jazz. It lies in berth 41."
    request(w, "req-1", said, (("family", "sister_boat"), "Vesper, berth 41"))
    turn_rows(w, "req-1", said, "Vesper it is. Nice.", "c1")
    request(w, "req-3", FORGET, (("family", "sister_boat"), "", True))
    assert stores(w)["talks"] == ["Danae likes jazz.", "Nice."] and _with(w, "Vesper", "41") == {}


def test_a_waiting_message_of_another_request_is_named(w):
    """Fails where a message still to be learned was neither named nor removed, and taught the boat's name again."""
    request(w, "req-1", SAID, (NAME, "Vesper"))
    later = "My sister's boat Vesper needs paint. Danae likes jazz."
    w.journal.append("smart_memory", {"text": f"USER: {later}", "user": later, "model": "m", "req_id": "q"})
    out = request(w, "req-3", FORGET, (NAME, "", True))
    assert "needs paint" in out and "queue" in _with(w, "Vesper"), out
    _take_the_offer(w, out)
    assert _with(w, "Vesper") == {} and "Danae likes jazz." in stores(w)["queue"][0]


def test_a_broken_origin_file_is_set_aside(w):
    """Fails where a damaged file stayed in place: nothing was noted any more and every backup failed its check."""
    request(w, "req-1", "I live in Paris.", (("root", "city"), "Paris"))
    turn_rows(w, "req-1", "I live in Paris.", "Noted.", "c1")
    (w.root / O.FILENAME).write_bytes(b"garbage" * 500)
    request(w, "req-2", "I work at Acme.", (("work", "employer"), "Acme"))
    assert list(w.root.glob(O.FILENAME + ".broken-*")) and O.requests_of(w.pm, [("work", "employer")]) == {"req-2"}
    request(w, "req-3", "Forget the city.", (("root", "city"), "", True))
    assert _with(w, "Paris") == {}


def test_a_reworded_value_does_not_claim_the_sentence(w):
    """Fails where the result said the sentence goes, and two lines on that it was kept."""
    said = "One metre eighty-two from head to toe."
    request(w, "req-1", said, (("health", "height"), "1.82 m"))
    turn_rows(w, "req-1", said, "Noted.", "c1")
    out = request(w, "req-3", "Forget how tall I am.", (("health", "height"), "", True))
    assert "was not found" in out and "and the sentence it was told in" not in out, out


@pytest.mark.parametrize("by", ["tool", "store"])
def test_a_restatement_is_an_origin(w, by):
    """Fails where only the first message with a value is known: said again it is "already there" or "restated"."""
    request(w, "req-1", "I live in Paris.", (("root", "city"), "Paris"))
    again = "Home for me is Paris."
    if by == "tool":
        request(w, "req-2", again, (("root", "city"), "Paris"))
    else:
        async def go():
            w.pm.update("root", "city", "Paris")
        _in("req-2", go, again)
    assert O.requests_of(w.pm, [("root", "city")]) == {"req-1", "req-2"}


def test_forget_with_nothing_picked_does_not_say_done(w):
    """Fails where "forget 'boat' — done:" stood over a profile that still held the boat."""
    request(w, "req-1", SAID, (NAME, "Vesper"), (BERTH, "41"))
    head = _forget(w, "boat").splitlines()[0]
    assert "done:" not in head and "nothing was deleted yet" in head and "Vesper" in head and "41" in head, head


# ── only what was written for it ─────────────────────────────────────────────
def test_other_texts_with_the_same_words_stay_and_are_named(w):
    """Fails where likeness decides: "Paris is the largest city in France" went with ``city = Paris``."""
    request(w, "req-1", "I live in Paris.", (("root", "city"), "Paris"))
    turn_rows(w, "req-1", "I live in Paris.", "Noted.", "c1")
    other = "Paris is the largest city in France."
    w.vm.add(other, {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "req_id": "req-0"})
    turn_rows(w, "req-0", other, "Yes.", "c2")
    out = request(w, "req-3", "Forget the city I live in.", (("root", "city"), "", True))
    assert _with(w, "Paris") == {"notes": [other], "talks": [other],
                                 "episodes": [t for t in stores(w)["episodes"] if other in t],
                                 "diary": [t for t in stores(w)["diary"] if other in t]}
    assert other in out and "Tell the owner" in out, out


TOLD = {("root", "city"): ("I live in Paris.", "Paris"), ("relationships", "daughter_name"): ("My daughter is Paris.", "Paris"),
        ("pet", "cat_name"): ("Our cat is called Vesper.", "Vesper"), NAME: ("My sister's boat is the Vesper.", "Vesper"),
        BERTH: ("Her boat lies in berth 41.", "41"), ("root", "shoe_size"): ("I wear shoes in size 41.", "41"),
        ("assets", "car_color"): ("My car is blue.", "blue"), ("preferences", "favorite_color"): ("I like blue best.", "blue"),
        ("root", "married"): ("Married? yes.", "yes"), ("health", "blood_type"): ("My blood type is A.", "A"),
        ("work", "employer"): ("I work at Acme.", "Acme"), ("health", "dentist"): ("My dentist is Dr Rose.", "Dr Rose")}
NEAR = ["Paris is the largest city in France.", "We are moving the meeting to Paris.", "Danae's daughter Paris is five.",
        "The cat next door is a Vesper too.", "The film Vesper runs for two hours.", "Bus 41 stops at the museum.",
        "Berth 41 in Ostend belongs to the ferry company.", "Shoes in size 41 are on sale for Markos.",
        "The blue car in front of the house blocks the exit.", "Danae's favorite color is blue as well.",
        "yes, send the letter", "Is Kosmas married? Say yes to him.", "A blood test costs 20 euros.", "Vitamin A is a type of vitamin.",
        "Acme makes anvils.", "Does Acme pay the employer tax?", "Dr Rose wrote a novel.", "A dentist called Dr Rose lives in Kos."]


def test_forty_words_in_common_and_nothing_else_is_lost(w):
    """Fails where a deletion takes a text that only shares its words: one after the other, every entry is deleted, and the
    texts about something else are all still in every store."""
    for n, (entry, (said, value)) in enumerate(TOLD.items()):
        request(w, f"own-{n}", said, (entry, value))
        turn_rows(w, f"own-{n}", said, "Noted.", "own")
    for n, text in enumerate(NEAR):
        w.vm.add(f"Heard: {text}", {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "req_id": f"near-{n}"})
        turn_rows(w, f"near-{n}", text, "Noted.", "near")
    before = stores(w)
    for n, (entry, (said, _v)) in enumerate(TOLD.items()):
        request(w, f"del-{n}", "Forget it.", (entry, "", True))
        got, live = stores(w), w.pm.load()
        assert not [s for s in ("talks", "episodes", "diary", "twins") if [t for t in got[s] if said in t]], entry
        assert {e for e in TOLD if e[1] in live.get(w.pm.canonicalize(*e)[0], {})} >= set(list(TOLD)[n + 1:]), entry
        for store in ("notes", "twins", "episodes", "diary", "talks"):
            near = [t for t in before[store] if any(x in t for x in NEAR)]
            assert len(near) == len(NEAR) and set(near) <= set(got[store]), (entry, store)


def test_nothing_unseen_goes_with_all(w):
    """Fails where the result shows three texts and "all" removes the other two unread."""
    request(w, "req-1", SAID, (BERTH, "41"))
    for n in range(5):
        w.vm.add(f"Note {n}: a boat was seen at berth 41.", {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "req_id": f"n{n}"})
    out = request(w, "req-3", FORGET, (BERTH, "", True))
    assert out.count("Note ") == 3 and "2 more" in out, out
    out = _forget(w, confirm=re.search(r"STILL STORED.*confirm='(\w+)'", out).group(1), items="all")
    assert len(_with(w, "41")["notes"]) == 2 and out.count("a boat was seen") >= 2 and "STILL STORED" in out, out
    _take_the_offer(w, out)
    assert _with(w, "41") == {}


def test_a_relation_between_others_stays_and_is_named(w):
    """Fails where "Vesper lies in Ostend" went from the graph with the boat's name, or stayed without a word."""
    request(w, "req-1", SAID, (NAME, "Vesper"))
    w.gm.add_triplets([{"subject": "Vesper", "predicate": "IS_BOAT_OF", "object": "Danae"}])
    out = request(w, "req-3", FORGET, (NAME, "", True))
    assert len(stores(w)["graph"]) == 1 and "IS_BOAT_OF" in out, out
    _take_the_offer(w, out)
    assert stores(w)["graph"] == []


def test_a_long_message_loses_only_its_sentence(w):
    """Fails where the whole message went: "Danae's birthday is 5 May" was lost with the employer."""
    long = "Danae's birthday is 5 May. I work at Acme. My new boss is Kosmas."
    request(w, "req-1", long, (("work", "employer"), "Acme"))
    turn_rows(w, "req-1", long, "All noted: Acme it is.", "c1")
    w.journal.append("smart_memory", {"text": f"AI: hello\nUSER: {long}", "model": "m", "user": long, "req_id": "req-1"})
    request(w, "req-3", "Forget where I work.", (("work", "employer"), "", True))
    assert _with(w, "Acme") == {}
    left = "Danae's birthday is 5 May. My new boss is Kosmas."
    got = stores(w)
    assert got["talks"][0] == left and got["twins"][0].startswith(left) and got["episodes"][0].startswith(left)
    assert "Danae's birthday is 5 May." in got["diary"][0]
    item = json.loads(got["queue"][0])
    assert item["user"] == left and item["text"] == f"AI: hello\nUSER: {left}"


def test_two_people_of_one_name(w):
    """Fails where "Markos" the boss took Markos the son with him."""
    request(w, "req-1", "My son is Markos.", (("relationships", "son_name"), "Markos"))
    request(w, "req-2", "My boss is Markos.", (("work", "boss_name"), "Markos"))
    for rid, said in (("req-1", "My son is Markos."), ("req-2", "My boss is Markos.")):
        turn_rows(w, rid, said, "Noted.", f"c-{rid}")
        w.vm.add(f"The user said: {said}", {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "req_id": rid})
    request(w, "req-3", "Forget my boss.", (("work", "boss_name"), "", True))
    got = _with(w, "Markos")
    assert w.pm.load()["relationships"]["son_name"] == "Markos"
    assert not [t for texts in got.values() for t in texts if "boss" in t.lower()], got
    assert {"notes", "twins", "graph", "history", "episodes", "diary", "talks", "profile"} == set(got)


def test_a_sentence_that_backs_another_entry_stays(w):
    """Fails where one sentence gave two entries and deleting one took the other's words."""
    said = "My daughter is called Paris and we live in Paris."
    request(w, "req-1", said, (("relationships", "daughter_name"), "Paris"), (("root", "city"), "Paris"))
    turn_rows(w, "req-1", said, "Noted.", "c1")
    request(w, "req-3", "Forget the city.", (("root", "city"), "", True))
    assert stores(w)["talks"] == [said, "Noted."] and said in stores(w)["episodes"][0]
    assert w.pm.load()["relationships"]["daughter_name"] == "Paris"


def test_a_value_that_is_a_common_word(w):
    """Fails where ``has_garage = yes`` took every "yes" from the diary."""
    request(w, "req-1", "Do I have a garage? yes", (("assets", "has_garage"), "yes"))
    turn_rows(w, "req-1", "Do I have a garage? yes", "Noted.")
    turn_rows(w, "req-2", "yes, send the letter", "Sent.")
    out = request(w, "req-3", "Forget the garage.", (("assets", "has_garage"), "", True))
    assert [t for t in stores(w)["episodes"] if "yes" in t] == [t for t in stores(w)["episodes"] if "letter" in t] != []
    assert "send the letter" not in out and "1 other text" in out, out


def test_a_value_the_message_puts_in_other_words(w):
    """Fails where the message took the whole message along, or stayed without a word to the owner."""
    said = "One metre eighty-two from head to toe. Danae likes jazz."
    request(w, "req-1", said, (("health", "height"), "1.82 m"))
    turn_rows(w, "req-1", said, "Noted.", "c1")
    out = request(w, "req-3", "Forget how tall I am.", (("health", "height"), "", True))
    assert stores(w)["talks"][0] == said and "says it in other words" in out and "eighty-two" in out, out


def test_the_readers_quote_finds_the_sentence(w):
    """Fails where the owner's clause that the reader kept with a value is not used: the message has the date in words."""
    said = "Danae likes jazz. I was born on the fifth of May 1980."
    token = O.message_read.set(("req-1", said, 1.0))
    try:
        w.pm.add_only("root", "birthdate", "1980-05-05",
                      source={"req_id": "req-1", "said": "I was born on the fifth of May 1980", "via": "extractor"})
    finally:
        O.message_read.reset(token)
    turn_rows(w, "req-1", said, "Noted.", "c1")
    request(w, "req-3", "Forget my birth date.", (("root", "birthdate"), "", True))
    assert stores(w)["talks"][0] == "Danae likes jazz."


def test_a_value_is_whole_words():
    """Fails where "41" is found in "411" or "Vesper" in "Vespers", or a value of two words in either half."""
    for value, text, there in (("41", "Room 411.", False), ("Vesper", "The Vespers begin.", False), ("Dr Rose", "Rose, Dr Kos", False),
                               ("Dr Rose", "ask dr. ROSE now", True), ("A", "a boat", False), ("A", "type A", True), ("–", "a – b", False)):
        assert O.holds(text, [O.value_fp(value)]) is there, (value, text)


def test_a_value_said_twice(w):
    """Fails where the second message wrote nothing ("already has it") and so was not known as an origin."""
    for rid, said in (("req-1", "I live in Paris."), ("req-2", "As I said, Paris is my home.")):
        request(w, rid, said, (("root", "city"), "Paris"))
        turn_rows(w, rid, said, "Noted.", "c1")
    request(w, "req-3", "Forget the city.", (("root", "city"), "", True))
    assert _with(w, "Paris") == {}


def test_the_relation_of_a_replaced_value_goes_too(w):
    """Fails where the graph dropped the current relation and kept the expired one with the berth before it."""
    request(w, "req-1", "The boat lies in berth 41.", (BERTH, "41"))
    with sqlite3.connect(w.gm.db_path) as c:
        c.execute("INSERT INTO triplets (subject, predicate, object, valid_until) VALUES "
                  "('user', 'HAS_RELATIONSHIPS_SISTER_BOAT_BERTH', '7', '2026-01-01 00:00:00')")
    request(w, "req-3", FORGET, (BERTH, "", True))
    assert stores(w)["graph"] == []


def test_another_entrys_history_does_not_quote_it(w):
    """Fails where the row of the berth still quoted the sentence with the boat's name."""
    request(w, "req-1", SAID, (NAME, "Vesper"))
    token = O.message_read.set(("req-1", SAID, 1.0))
    w.pm.add_only(*BERTH, "41", source={"req_id": "req-1", "said": SAID, "via": "extractor"})
    O.message_read.reset(token)
    assert "Vesper" in " ".join(r["said"] for r in w.led.history(*BERTH, limit=9))
    request(w, "req-3", "Forget the boat's name.", (NAME, "", True))
    rows = w.led.history(*BERTH, limit=9)
    assert rows and "Vesper" not in " ".join(r["said"] for r in rows) and rows[0]["value"] == "41"


# ── changes and moves ────────────────────────────────────────────────────────
def test_no_longer_true_is_a_change_not_a_deletion(w):
    """Fails where "I no longer work at Acme" counted as a request to forget."""
    request(w, "req-1", "I work at Acme.", (("work", "employer"), "Acme"))
    turn_rows(w, "req-1", "I work at Acme.", "Noted.", "c1")
    out = request(w, "req-3", "I no longer work at Acme.", (("work", "employer"), ""))
    assert "past value" in out and "Acme" in " ".join(stores(w)["history"]) and "I work at Acme." in stores(w)["talks"]
    assert O.deletions(w.pm) == []
    # …and when the owner then does want it forgotten, the entry is already gone
    out = request(w, "req-4", "Forget it altogether.", (("work", "employer"), "", True))
    assert "Acme" not in " ".join(stores(w)["history"] + stores(w)["talks"][:1]), out


@pytest.mark.parametrize("message, forget, gone", [
    ("I left Acme. Please remove the reminder for the tyres.", None, False), ("Forget where I work.", None, False),
    ("Forget where I work.", False, False), ("Βγάλ' το.", True, True), ("Take it out.", "true", True)])
def test_only_the_flag_decides_that_it_is_forgotten(w, message, forget, gone):
    """Fails where a word in the message decides: "remove the reminder" erased where the owner worked."""
    request(w, "req-1", "I work at Acme.", (("work", "employer"), "Acme"))
    request(w, "req-3", message, (("work", "employer"), "", forget))
    assert ("Acme" not in " ".join(stores(w)["history"])) is gone


@pytest.mark.parametrize("order", ["new first", "old first"])
def test_a_rename_is_a_move(w, order):
    """Fails where the value under a better key lost where it was told, so that forgetting it later left that message."""
    request(w, "req-1", "The boat is called Vesper.", (("assets", "boat"), "Vesper"))
    turn_rows(w, "req-1", "The boat is called Vesper.", "Noted.", "c1")
    calls = [(NAME, "Vesper"), (("assets", "boat"), "")]
    request(w, "req-3", "Not 'boat': file Vesper as my sister's boat name.", *(calls if order == "new first" else calls[::-1]))
    assert "The boat is called Vesper." in stores(w)["talks"] and w.pm.load()["relationships"]["sister_boat_name"] == "Vesper"
    # its origin moved with it: deleting the new key later finds the first message
    request(w, "req-4", "Forget the boat's name.", (NAME, "", True))
    assert "The boat is called Vesper." not in stores(w)["talks"] and "Vesper" not in " ".join(stores(w)["episodes"])
    assert "Vesper" not in " ".join(stores(w)["history"])


def test_the_same_value_under_another_key_is_no_move(w):
    """Fails where "forget my shoe size, my bus line is 41" kept the shoe size, because 41 was saved elsewhere."""
    request(w, "req-1", "My shoe size is 41.", (("root", "shoe_size"), "41"))
    turn_rows(w, "req-1", "My shoe size is 41.", "Noted.", "c1")
    request(w, "req-3", "Forget my shoe size. My bus line is 41.", (("work", "bus_line"), "41"), (("root", "shoe_size"), "", True))
    assert not [t for s in ("history", "talks", "episodes", "diary", "graph") for t in stores(w)[s] if "shoe" in t]
    assert w.pm.load()["work"]["bus_line"] == "41"


def test_the_same_key_written_again_is_a_replacement(w):
    """Fails where delete-then-write, one way to correct a value, wiped the past value."""
    request(w, "req-1", "Berth 41.", (BERTH, "41"))
    request(w, "req-3", "It is berth 43.", (BERTH, ""), (BERTH, "43"))
    assert w.pm.load()["relationships"]["sister_boat_berth"] == "43" and "41" in " ".join(stores(w)["history"])
    assert O.deletions(w.pm) == []


@pytest.mark.parametrize("calls", [[(BERTH, "", True), (BERTH, "12")], [(BERTH, "12", True)]])
def test_forget_the_old_one_the_new_one_is(w, calls):
    """Fails where a new value under the same key turned "forget berth 41 completely" into a change: 41 stayed everywhere."""
    _tell(w)
    out = request(w, "req-3", "Forget berth 41 completely. The new berth is 12.", *calls)
    _take_the_offer(w, out)
    assert _with(w, "41") == {} and w.pm.load()["relationships"]["sister_boat_berth"] == "12"
    assert {"history", "graph", "notes"} <= set(_with(w, "12")) and "41" not in out.split("STILL STORED")[0]


def test_forgotten_and_told_again_in_one_request_stays(w):
    """Fails where "forget it — no, keep it" lost the entry the request had saved again."""
    request(w, "req-1", "Berth 41.", (BERTH, "41"))
    request(w, "req-3", "Forget the berth. No, keep it.", (BERTH, "", True), (BERTH, "41"))
    assert w.pm.load()["relationships"]["sister_boat_berth"] == "41" and O.deletions(w.pm) == []
    assert "history" in _with(w, "41")


DENTIST = ("medical", "dentist")


@pytest.mark.parametrize("bus", [False, True])
def test_a_correction_replaces_and_without_the_flag_both_are_said(w, bus):
    """Fails where "my dentist is Dr. Markos now" was filed beside Dr. Kosmas and reported as updated: a new conversation
    named the old one first."""
    from ghost_agent.core.bus import MemoryBus
    b = MemoryBus(vector_memory=w.vm, graph_memory=w.gm, profile_memory=w.pm, episodic_memory=w.ep, fact_ledger=w.led) if bus else None

    def put(rid, message, value, **kw):
        return str(_in(rid, lambda: M.tool_update_profile(*DENTIST, value, profile_memory=w.pm, memory_system=w.vm, graph_memory=w.gm,
                                                          memory_bus=b, owner_context=w.ctx, **kw), message))
    put("req-1", "My dentist is Dr. Kosmas.", "Dr. Kosmas")
    out = put("req-2", "Correction: my dentist is Dr. Markos now.", "Dr. Markos")
    assert w.pm.load()["medical"]["dentist"] == ["Dr. Kosmas", "Dr. Markos"]
    assert "BOTH values are stored" in out and "Dr. Kosmas" in out and "replace=true" in out, out
    out = put("req-2", "Correction: my dentist is Dr. Markos now.", "Dr. Markos", replace=True)
    assert w.pm.load()["medical"]["dentist"] == "Dr. Markos" and "was: 'Dr. Kosmas'" in out and "BOTH" not in out, out
    assert [t for t in stores(w)["graph"]] == ["user HAS_MEDICAL_DENTIST dr. markos"]
    put("req-3", "My dentist is Dr. Danae now.", "Dr. Danae", replace=True)
    assert w.pm.load()["medical"]["dentist"] == "Dr. Danae"
    assert "PAST" in _recall(w, "who was my dentist") or "Kosmas" in " ".join(stores(w)["history"])
    # …and all of them can be forgotten
    put("req-4", "Forget my dentist.", "", forget=True)
    for _ in range(200):
        if "req-4" not in FE._WAITING:
            break
        time.sleep(0.02)


HOBBIES = ("interests", "hobbies")


def _hobbies(w, items):
    for n, x in enumerate(items):
        request(w, f"h{n}", f"I like {x}.", (HOBBIES, x))
        turn_rows(w, f"h{n}", f"I like {x}.", f"Nice, {x}.", "c")


def _held(w):
    got = w.pm.load().get("interests", {}).get("hobbies", [])
    return got if isinstance(got, list) else [got]


@pytest.mark.parametrize("items, given, goes", [
    (["sailing", "chess"], "chess", "chess"), (["sailing", "chess"], "Chess ", "chess"), (["sailing", "Chess"], "chess", "Chess"),
    (["chess", "speed chess", "sailing"], "chess", "chess"), (["speed chess", "chess", "sailing"], "SPEED CHESS", "speed chess"),
    (["C", "C++", "C#"], "C", "C"), (["sailing", "chess", "cooking", "jazz", "speed chess"], "chess", "chess"), (["chess"], "chess", "chess")])
def test_forget_one_of_several_values(w, items, given, goes):
    """Fails where ``hobbies="chess", forget=true`` erased sailing and kept chess, or where "chess" takes "speed chess"."""
    _hobbies(w, items)
    left = [x for x in items if x != goes]
    out = request(w, "d", "Forget that one.", (HOBBIES, given, True))
    assert _held(w) == left and "Nothing was erased" not in out, out
    got = stores(w)
    for x in left:
        assert f"I like {x}." in got["talks"] and f"Nice, {x}." in got["talks"], x
        assert [t for t in got["episodes"] if f"I like {x}." in t] and [t for t in got["diary"] if f"I like {x}." in t], x
        assert [t for t in got["history"] if t.startswith(f"hobbies {x} ")] and x in out, x
    assert f"I like {goes}." not in " ".join(got["talks"] + got["episodes"] + got["diary"])
    assert not [t for t in got["history"] if t.startswith(f"hobbies {goes} ")]
    assert len(got["graph"]) == len(left)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_a_value_that_is_not_stored_erases_nothing(w, n):
    """Fails where ``hobbies="tennis", forget=true`` emptied the list: which of them was meant is not known."""
    items = ["sailing", "chess", "cooking", "jazz", "speed chess"][:n]
    _hobbies(w, items)
    before = stores(w)
    out = request(w, "d", "Forget the old one, I play tennis now.", (HOBBIES, "tennis", True))
    assert _held(w) == [*items, "tennis"] and stores(w)["talks"] == before["talks"] and O.deletions(w.pm) == []
    assert "Nothing was erased" in out and all(x in out for x in items) and "forget=true" in out, out
    assert _held(w) and request(w, "e", "Forget my hobbies.", (HOBBIES, "", True)) and _held(w) == []
    assert _with(w, *items, "tennis") == {}


def test_two_values_in_one_message_that_contain_each_other(w):
    """Fails where forgetting "chess" cut "I also like speed chess" out of the message that said both."""
    said = "I like chess. I also like speed chess."
    request(w, "a", said, (HOBBIES, "chess"), (HOBBIES, "speed chess"))
    turn_rows(w, "a", said, "Chess it is. Speed chess too.", "c")
    w.vm.add("The user likes speed chess.", {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "req_id": "a"})
    w.journal.append("smart_memory", {"text": f"USER: {said}", "user": said, "model": "m", "req_id": "a"})
    ask = "Forget chess. Keep speed chess."
    request(w, "d", ask, (HOBBIES, "chess", True))
    turn_rows(w, "d", ask, "Done.", "c2")
    got = stores(w)
    assert {"I also like speed chess.", "Speed chess too."} < set(got["talks"]) and "Chess it is." not in " ".join(got["talks"]) and "The user likes speed chess." in got["notes"]
    assert "I also like speed chess." in got["episodes"][0] and json.loads(got["queue"][0])["user"] == "I also like speed chess."
    assert O.without_deleted(w.pm, "d", ask) == "Keep speed chess."


def test_a_sentence_noted_for_both_values_stays_for_the_longer_one(w):
    """Fails where the origin of "chess" also names "Speed chess is fun." (no clause known), and that sentence went with it."""
    said = "Speed chess is fun. Chess as well."
    vals = O.value_parts("chess")
    longer = [[*vals[0], [O.value_fp("speed chess")]]]
    both = O.message_marks(said, ["chess"])["sents"]
    assert len(both) == 2
    assert O.without_sentences(said, both, longer) == "Speed chess is fun." and O.without_sentences(said, both) == ""
    assert O.without_numbers(said, [0, 1], longer) == "Speed chess is fun."
    assert O.message_marks(said, ["chess"], parts=longer)["sents"] == both[1:]


def test_both_flags_on_a_list_erase_nothing(w):
    """Fails where "only chess from now on" (replace and forget) erased the chess."""
    _hobbies(w, ["sailing", "chess"])
    out = request(w, "d", "Only chess from now on.", (HOBBIES, "chess", True, True))
    assert _held(w) == ["chess"] and "was: 'sailing'" in out and "sailing" in " ".join(stores(w)["history"]), out


def test_a_bare_number_counts_only_beside_another_part(w):
    """Fails where the part "41" of "41, Vesper" took "Bus 41 is late" along."""
    boat = ("assets", "boat")
    said = "My boat Vesper lies there. Bus 41 is late. The Vesper has number 41."
    request(w, "a", said, (boat, "41, Vesper"))
    turn_rows(w, "a", said, "Bus 41 noted. Vesper noted.", "c")
    turn_rows(w, "o", "Bus 41 stops at the museum.", "Yes.", "c2")
    out = request(w, "d", "Forget the boat.", (boat, "", True))
    assert set(stores(w)["talks"]) == {"Bus 41 is late.", "Bus 41 noted.", "Bus 41 stops at the museum.", "Yes."} and "museum" not in out, out
    v = O.value_parts("41, Vesper")
    assert O.holds("The Vesper is 41 feet.", v[1:2]) and not O.holds("The Vesper sails. Bus 41 is late.", v[1:2])
    assert O.holds("Berth 41 is free.", O.value_parts("Vesper, berth 41")) and O.holds("Bus 41.", O.value_parts("41"))


def test_replace_takes_the_place_of_a_whole_list(w):
    """Fails where the new value replaced one item and left the other old one standing."""
    for v in ("Dr. Kosmas", "Dr. Rose"):
        request(w, f"req-{v}", f"My dentist is {v}.", (DENTIST, v))
    out = request(w, "req-3", "I have one dentist now, Dr. Markos.", (DENTIST, "Dr. Markos", None, True))
    assert w.pm.load()["medical"]["dentist"] == "Dr. Markos" and "Dr. Kosmas, Dr. Rose" in out, out
    request(w, "req-4", "Forget my dentists.", (DENTIST, "", True))
    assert _with(w, "Kosmas", "Rose", "Markos") == {}


def test_one_item_of_a_list(w):
    """Fails where forgetting one hobby took the history of the others."""
    request(w, "req-1", "I like sailing. I like chess.", (("interests", "hobbies"), "sailing"), (("interests", "hobbies"), "chess"))
    turn_rows(w, "req-1", "I like sailing. I like chess.", "Noted.", "c1")
    listed = _forget(w, "sailing", message="Forget sailing.", items="list")
    n = re.search(r"(?m)^(\d+)\. profile", listed).group(1)
    _forget(w, confirm=re.search(r"confirm='(\w+)'", listed).group(1), items=n, message="Forget sailing.")
    assert "sailing" not in " ".join(stores(w)["history"] + stores(w)["talks"])
    assert "chess" in " ".join(stores(w)["history"]) and stores(w)["talks"][0] == "I like chess."


def test_the_value_it_had_before_goes_too(w):
    """Fails where the berth of last year came back once the current one was forgotten."""
    request(w, "req-0", "The boat lies in berth 12.", (BERTH, "12"))
    turn_rows(w, "req-0", "The boat lies in berth 12.", "Noted.", "c1")
    request(w, "req-1", "Not 12 any more, berth 41.", (BERTH, ""), (BERTH, "41"))
    request(w, "req-3", FORGET, (BERTH, "", True))
    assert not [t for s in ("history", "graph", "talks", "episodes", "diary") for t in stores(w)[s] if re.search(r"\b(12|41)\b", t)]


def _older(w):
    """As every entry was stored before origins were noted."""
    (w.root / O.FILENAME).unlink(missing_ok=True)


@pytest.mark.parametrize("found_by", ["past request", "conversation"])
def test_an_older_entrys_message_is_found_by_its_history(w, found_by):
    """Fails where the message of an entry stored earlier was only counted: "I live in Paris." stayed and recall quoted it."""
    said, other = "I live in Paris. The dentist is on Monday.", "We are moving the meeting to Paris."
    request(w, "req-1", said, (("root", "city"), "Paris"))
    turn_rows(w, "req-1", said, "Paris, noted.", "c1")
    turn_rows(w, "req-2", other, "Noted.", "c1")
    _older(w)
    if found_by == "conversation":
        w.ep.delete_episodes([r["id"] for r in w.ep.every_row() if "I live" in r["trigger"]], w.vm)
    out = request(w, "req-3", "Forget the city.", (("root", "city"), "", True))
    left = {t for texts in _with(w, "Paris").values() for t in texts}
    assert left and all("meeting" in t for t in left), left
    assert stores(w)["talks"][0] == "The dentist is on Monday." and "the sentence it was told in" in out, out


def test_an_older_sentence_that_backs_another_entry_stays(w):
    """Fails where the history rows of a second entry from the same message are not looked at."""
    said = "My daughter is called Paris and we live in Paris."
    request(w, "req-1", said, (("relationships", "daughter_name"), "Paris"), (("root", "city"), "Paris"))
    turn_rows(w, "req-1", said, "Noted.", "c1")
    _older(w)
    request(w, "req-3", "Forget the city.", (("root", "city"), "", True))
    assert stores(w)["talks"][0] == said


def test_an_older_entry_whose_message_is_unknown_names_every_text(w):
    """Fails where the result counted "I live in Paris." among texts that "do not name this entry"."""
    w.pm.update("root", "city", "Paris")
    turn_rows(w, "req-1", "I live in Paris.", "Noted.", "c1")
    _older(w)
    out = request(w, "req-3", "Forget the city.", (("root", "city"), "", True))
    assert "I live in Paris." in out and "was not found" in out and "do not name" not in out, out
    _take_the_offer(w, out)
    assert _with(w, "Paris") == {}


def test_an_older_short_clause_does_not_match_inside_a_sentence(w):
    """Fails where the clause "yes" of an old entry took "yes, send the letter" out of the same conversation, or where a
    conversation of another month is searched."""
    request(w, "req-1", "yes", (("assets", "has_garage"), "yes"))
    for n, text in enumerate(("yes, send the letter", "yes")):
        w.ss._write(Session(id=f"c{n}", title="x", messages=[{"role": "user", "content": text}]))
    meta = w.ss.list(limit=9)[0]
    said = {"session_store": w.ss, "self_model": w.sm}
    turn_rows(w, "req-2", "In the garden.", "Noted.")
    assert set(FE._said_that_day(meta["updated_at"], said)) == {"yes, send the letter", "yes", "In the garden."}
    assert FE._said_that_day(meta["updated_at"] + 40 * 86400, said) == [] == FE._said_that_day(meta["created_at"] - 40 * 86400, said)
    with sqlite3.connect(w.led.path) as c:
        c.execute("UPDATE ledger SET said = 'yes'")
    _older(w)
    found = FE._from_history(w.pm.canonicalize("assets", "has_garage"), ["yes"], FE.stores_of(w.ctx)[0], said, set())
    assert {m["msg"] for m in found} == {O.message_fp("yes")}


def test_the_same_message_filed_in_two_requests(w):
    """Fails where the note of the first request with that very message stayed, because its key was another one."""
    request(w, "req-1", SAID, (NAME, "Vesper"))
    note = "The sister sails the Vesper."
    w.vm.add(note, {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "req_id": "req-1"})
    request(w, "req-2", SAID, (("family", "sister_boat"), "Vesper, berth 41"))
    request(w, "req-3", FORGET, (("family", "sister_boat"), "", True))
    assert note in stores(w)["notes"]                           # the name is still an entry of its own, said in that sentence
    request(w, "req-4", "The boat was sold.", (NAME, ""))
    request(w, "req-5", SAID, (("family", "sister_boat"), "Vesper, berth 41"))
    request(w, "req-6", FORGET, (("family", "sister_boat"), "", True))
    assert note not in stores(w)["notes"]


def test_what_the_new_value_repeats_stays(w):
    """Fails where "Vesper, berth 41" → "Vesper, berth 12" also took the new note, because the name is part of the old value."""
    boat = ("family", "sister_boat")
    request(w, "req-1", "Vesper, berth 41.", (boat, "Vesper, berth 41"))
    w.vm.add("The boat Vesper is blue.", {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "field": ".".join(boat)})
    request(w, "req-3", "Forget the berth, it is 12 now.", (boat, "Vesper, berth 12", True))
    assert "The boat Vesper is blue." in stores(w)["notes"] and _with(w, "41") == {}


def test_the_row_of_the_new_value_does_not_keep_the_one_before(w):
    """Fails where the history of berth 12 still said "was 41"."""
    request(w, "req-1", "Berth 41.", (BERTH, "41"))
    request(w, "req-2", "Berth 12 now.", (BERTH, "12", None, True))
    assert [r["prev_value"] for r in w.led.history(*BERTH) if r["value"] == "12"] == ["41"]
    w.pm.drop_previous(*BERTH)
    d = _in("req-3", lambda: FE.forget_now([(*BERTH, ["41"], False, False)], *FE.stores_of(w.ctx), "req-3"), "Forget 41.")
    rows = w.led.history(*BERTH)
    assert [(r["value"], r["prev_value"]) for r in rows] == [("12", "")], d


def test_an_old_entry_without_an_origin(w):
    """Fails where an entry from before this was recorded either kept its certain copies or lost more than those."""
    w.pm.update("relationships", "sister_boat_name", "Vesper")
    _in("req-1", lambda: M.sync_owner_mirrors(*NAME, w.pm, w.gm, w.vm))
    w.vm.add("The boat Vesper is blue.", {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "field": ".".join(NAME)})
    turn_rows(w, "req-1", "The boat is Vesper.", "Noted.", "c1")
    (w.root / O.FILENAME).unlink(missing_ok=True)
    out = request(w, "req-3", FORGET, (NAME, "", True))
    got = _with(w, "Vesper")
    assert set(got) == {"twins", "episodes", "diary", "talks"}, got
    assert "was not found" in out and "The boat is Vesper." in out, out


# ── later, and at the same time ──────────────────────────────────────────────
def test_a_later_message_with_the_same_words_is_not_hidden(w):
    """Fails where a rule of words hides what the owner says afterwards."""
    request(w, "req-1", "I live in Paris.", (("root", "city"), "Paris"))
    turn_rows(w, "req-1", "I live in Paris.", "Noted.", "c1")
    request(w, "req-3", "Forget the city.", (("root", "city"), "", True))
    later = "We are moving the meeting to Paris, room 7."
    turn_rows(w, "req-4", later, "Noted, Paris.", "c2")
    turn_rows(w, "req-5", "I live in Paris.", "Noted, in Paris.", "c3")
    assert later in _recall(w, "where is the meeting, which room") and later in _diary(w, query="meeting room")
    assert stores(w)["talks"].count("Noted, Paris.") == 1 and "Noted, in Paris." in stores(w)["talks"]
    item = {"ts": 9e12, "data": {"user": "I live in Paris.", "text": "USER: I live in Paris.", "req_id": "req-5"}}
    assert w.journal.after_forgets(item) == item
    request(w, "req-5", "I live in Paris.", (("root", "city"), "Paris"))
    assert w.pm.load()["root"]["city"] == "Paris"


def test_a_waiting_message_does_not_write_it_back(w):
    """Fails where the extraction that was already reading the message stored the berth again after the deletion."""
    request(w, "req-1", SAID, (NAME, "Vesper"), (BERTH, "41"))
    note = "The user's sister has a boat called Vesper."

    async def reader_wins():                 # it was past its check when the owner's request began
        w.pm.add_only(*NAME, "Vesper", source={"req_id": "req-1", "said": SAID, "via": "extractor"})
        await M.sync_owner_mirrors(*NAME, w.pm, w.gm, w.vm, additive=True)
        w.vm.add(note, {"type": "auto", "timestamp": "2026-12-29T11:00:00Z", "req_id": "req-1"})
    token = O.message_read.set(("req-1", SAID, 1.0))
    try:
        request(w, "req-3", FORGET, (NAME, "", True), (BERTH, "", True), meanwhile=reader_wins)
    finally:
        O.message_read.reset(token)
    assert _with(w, "Vesper", "41") == {}
    assert O.deleted_since(w.pm, "req-1", 1.0, note) and not O.deleted_since(w.pm, "req-7", 9e12, note)
    assert O.deleted_since(w.pm, "req-0", 1.0, "Vesper", ".".join(NAME))         # an older message, the same entry
    assert not O.deleted_since(w.pm, "req-0", 1.0, "Vesper", "pet.cat_name")
    item = {"ts": 1.0, "data": {"user": SAID, "text": f"USER: {SAID}", "req_id": "req-1"}}
    assert w.journal.after_forgets(item) is None


def test_the_rows_of_the_request_that_asked(w):
    """Fails where "forget that the berth is 41" was itself remembered, with its number."""
    request(w, "req-1", "The boat is in berth 41.", (BERTH, "41"))
    ask = "Forget that it is berth 41. Then tell me the weather."
    request(w, "req-3", ask, (BERTH, "", True))
    assert O.without_deleted(w.pm, "req-3", ask) == "Then tell me the weather."
    assert O.without_deleted(w.pm, "req-4", ask) == ask
    item = {"ts": 9e12, "data": {"user": ask, "text": f"USER: {ask}", "req_id": "req-3"}}
    assert w.journal.after_forgets(item)["data"]["text"] == "USER: Then tell me the weather."


def test_a_crash_before_the_end_is_finished_at_the_next_start(w):
    """Fails where the profile entry was gone, the rest was not, and nothing ever came back to it."""
    _tell(w)

    async def dies():
        w.agent.turn_registry.register("req-3")
        await _put(w, NAME, "", True)
        await _put(w, BERTH, "", True)
    _in("req-3", dies, FORGET)
    FE._WAITING.clear()
    assert "history" in _with(w, "Vesper", "41")
    x = world(w.root)
    assert asyncio.run(FE.finish_open(x.ctx)) == 2
    assert set(_with(x, "Vesper", "41")) == {"episodes", "diary", "talks"}             # "Berth 41.", the other answer
    assert not [t for texts in _with(x, "Vesper", "41").values() for t in texts if SAID in t]
    assert asyncio.run(FE.finish_open(x.ctx)) == 0


def test_a_store_that_fails_is_said_and_tried_again(w, monkeypatch):
    """Fails where a locked database was reported as removed."""
    _tell(w)
    monkeypatch.setattr(w.ep, "rewrite_episodes", lambda *a, **k: (_ for _ in ()).throw(OSError("locked")))
    listed = _forget(w, "boat", items="list")
    out = _forget(w, confirm=re.search(r"confirm='(\w+)'", listed).group(1), items=",".join(re.findall(r"(?m)^(\d+)\. profile", listed)))
    assert "past requests: NOT cleaned" in out, out
    monkeypatch.undo()
    assert asyncio.run(FE.finish_open(w.ctx)) == 2
    assert not [t for t in stores(w)["episodes"] if "Vesper" in t]


def test_every_row_can_be_brought_back(w):
    """Fails where a row was changed or removed before its copy was written."""
    _tell(w)
    before = stores(w)
    request(w, "req-3", FORGET, (NAME, "", True), (BERTH, "", True))
    kept = [json.loads(x) for x in (w.root / O.ARCHIVE).read_text().splitlines()]
    assert {"history", "notes", "diary", "waiting messages"} <= {r["store"] for r in kept} and all(r["removed_at"] for r in kept)
    assert [r["row"]["text"] for r in kept if r["store"] == "notes"][0] in before["notes"]
    assert SAID in w.ep._archive_path().read_text()
    assert w.ss.get("conv1").messages[0]["content"] == SAID            # the stored conversation itself is not rewritten


# ── whose ────────────────────────────────────────────────────────────────────
def test_a_member_cannot_delete_the_owners(w, monkeypatch):
    """Fails where a member's "forget" reached the owner's entry or its traces."""
    _tell(w)
    before = stores(w)
    monkeypatch.setattr(M, "_owner_write_block", lambda: "Error: the owner's profile")
    assert "owner's profile" in request(w, "req-3", FORGET, (NAME, "", True))
    monkeypatch.undo()
    monkeypatch.setattr(M, "_confirm_allowed", lambda *a, **k: "not the owner")
    out = request(w, "req-4", FORGET, (("root", "nothing"), "", True))
    assert "STILL STORED" not in out and O.deletions(w.pm) == [] and stores(w) == before


def test_the_origin_file_holds_no_text(w):
    """Fails where the record of what was deleted keeps the deleted text."""
    _tell(w)
    request(w, "req-3", FORGET, (NAME, "", True))
    raw = (w.root / O.FILENAME).read_bytes()
    assert b"Vesper" not in raw and b"berth 41" not in raw


def test_a_hidden_value_is_not_quoted(w):
    """Fails where the list of what is still stored printed the street the owner keeps hidden."""
    said = "My home address is Kaledonias 83."
    request(w, "req-1", said, (("root", "address"), "Kaledonias 83"))
    w.vm.add("The parcel went to the address Kaledonias 83.", {"type": "auto", "timestamp": "2026-12-01T10:00:00Z", "req_id": "r"})
    out = request(w, "req-3", "Forget my address.", (("root", "address"), "", True))
    assert "STILL STORED" in out and "Kaledonias" not in out.split("STILL STORED")[1], out


# ── through the agent's own paths ────────────────────────────────────────────
def _reader(w, on_call=lambda label: None, value="Vesper", fact="The user's sister has a boat called Vesper."):
    """A `GhostAgent` over the stores whose model takes ``value`` and ``fact`` out of a message."""
    from unittest.mock import AsyncMock, MagicMock
    from ghost_agent.core.agent import GhostAgent, GhostContext
    ctx = MagicMock(spec=GhostContext)
    ctx.args, ctx.memory_system, ctx.graph_memory, ctx.profile_memory = MagicMock(smart_memory=0.5), w.vm, w.gm, w.pm
    ctx.journal, ctx.llm_client, ctx.episodic_memory = w.journal, MagicMock(), w.ep
    ctx.adaptive_threshold = ctx.project_store = ctx.current_project_id = None

    async def chat(payload, **kw):
        await asyncio.to_thread(on_call, kw["task_label"])
        body = ({"score": 0.95, "fact": fact, "profile_update": dict(zip(("category", "key", "value"), (*NAME, value)))}
                if kw["task_label"] == "memory extract" else {"same_as": 0, "ongoing": False, "lasting": True})
        return {"choices": [{"message": {"content": json.dumps(body)}}]}
    ctx.llm_client.chat_completion = AsyncMock(side_effect=chat)
    return GhostAgent(ctx)


def _gone(w, rid="req-3"):
    """The entry is deleted, in full, from another thread."""
    if w.pm.load().get("relationships", {}).get(NAME[1]):
        request(w, rid, FORGET, (NAME, "", True))


HEARD = "Remember that my sister's boat is called Vesper."


@pytest.mark.parametrize("when", ["memory extract", "memory matter", "never"])
def test_the_extraction_does_not_write_a_deleted_value_back(w, when):
    """Fails where the reader's check looks at waiting messages only: it was already reading, and stored the note, the
    entry and the relation again."""
    request(w, "req-1", HEARD, (NAME, "Vesper"))
    agent = _reader(w, lambda label: _gone(w) if label == when else None)
    asyncio.run(agent.run_smart_memory_task(f"USER: {HEARD}", "m", 0.5, as_of=1.0, req_id="req-1", owner_text=HEARD))
    left = _with(w, "Vesper")
    assert (left == {}) if when != "never" else {"notes", "profile", "graph"} <= set(left), left
    if when == "never":                      # its note knows the request it came from
        assert [m["req_id"] for t, m in _notes(w) if m["type"] == "auto"] == ["req-1"]
        request(w, "req-3", FORGET, (NAME, "", True))
        assert _with(w, "Vesper") == {}


def test_an_older_message_does_not_fill_the_deleted_entry_a_later_one_does(w):
    """Fails where the owner had said it twice and only the first message was known, or where it can never be learned again."""
    request(w, "req-1", HEARD, (NAME, "Vesper"))
    _gone(w)
    agent = _reader(w)
    asyncio.run(agent.run_smart_memory_task(f"USER: {HEARD}", "m", 0.5, as_of=1.0, req_id="req-0", owner_text=HEARD))
    assert _with(w, "Vesper") == {}
    asyncio.run(agent.run_smart_memory_task(f"USER: {HEARD}", "m", 0.5, as_of=time.time() + 60, req_id="req-8", owner_text=HEARD))
    assert w.pm.load()["relationships"]["sister_boat_name"] == "Vesper" and "notes" in _with(w, "Vesper")
    # …and what the reader learned has an origin like any other
    turn_rows(w, "req-8", HEARD, "Noted.", "c1")
    request(w, "req-9", FORGET, (NAME, "", True))
    assert _with(w, "Vesper") == {}


def test_a_value_deleted_while_it_was_being_written_is_taken_out_again(w, monkeypatch):
    """Fails where the deletion fell between the reader's check and its write."""
    request(w, "req-1", HEARD, (NAME, "Vesper"))
    real_add, real_only = w.vm.add, w.pm.add_only

    def add_only(*a, **k):
        _gone(w)
        return real_only(*a, **k)
    monkeypatch.setattr(w.pm, "add_only", add_only)
    asyncio.run(_reader(w).run_smart_memory_task(f"USER: {HEARD}", "m", 0.5, as_of=1.0, req_id="req-1", owner_text=HEARD))
    assert _with(w, "Vesper").keys() <= {"history"} and "sister_boat_name" not in json.dumps(w.pm.load())
    monkeypatch.undo()
    request(w, "req-5", HEARD, (NAME, "Vesper"))

    def add(text, meta, **k):
        out = real_add(text, meta, **k)
        if meta.get("type") == "auto":
            _gone(w, "req-6")
            real_add(text, meta, **k)
        return out
    monkeypatch.setattr(w.vm, "add", add)
    asyncio.run(_reader(w).run_smart_memory_task(f"USER: {HEARD}", "m", 0.5, as_of=time.time(), req_id="req-5", owner_text=HEARD))
    assert "notes" not in _with(w, "Vesper")


def test_the_past_request_of_the_deletion_itself(w):
    """Fails where the row written after the deletion still quoted what was deleted."""
    request(w, "req-1", HEARD, (NAME, "Vesper"))
    _gone(w)
    ask = "Forget Vesper. What time is it in Kos?"
    asyncio.run(_reader(w)._record_episode_safe(ask, [{"name": "system_utility", "content": "ok"}], "Vesper is forgotten. It is noon.",
                                                req_id="req-3"))
    got = stores(w)["episodes"]
    assert got and "It is noon." in got[-1] and "Vesper" not in got[-1], got


def _in_talk(w, rid, message, reply, session):
    """A turn after the deletion, stored the way the agent stores it."""
    from ghost_agent.utils.logging import active_session_context
    tok = active_session_context.set(session)
    try:
        asyncio.run(_reader(w)._record_episode_safe(message, [{"name": "system_utility", "content": "ok"}], reply, req_id=rid))
        shown = O.without_deleted(w.pm, rid, reply, session)
    finally:
        active_session_context.reset(tok)
    old = w.ss.get(session)
    w.ss._write(Session(id=session, title="t", messages=(old.messages if old else []) + [
        {"role": "user", "content": message}, {"role": "assistant", "content": reply}]))
    return shown, w.ep.every_row()[-1]["outcome"] if hasattr(w.ep, "every_row") else stores(w)["episodes"][-1]


def test_the_reply_that_repeats_what_was_forgotten_in_its_conversation(w):
    """Fails where "my past search matched nothing for “sister boat Vesper berth 41”", said after the deletion, was stored as a
    past request and read out in a new conversation."""
    boat = ("relationships", "sister_boat")
    request(w, "a", "My sister's boat is Vesper, berth 41.", (boat, "Vesper, berth 41"))
    from ghost_agent.utils.logging import active_session_context
    tok = active_session_context.set("c1")
    try:
        request(w, "d", "Forget the boat.", (boat, "", True))
        _in_talk(w, "d", "Forget the boat.", "Forgotten: Vesper, berth 41. Anything else?", "c1")
    finally:
        active_session_context.reset(tok)
    said = "Nothing is left. My past search matched nothing for “sister boat Vesper berth 41”."
    for rid, reply, left in (("e", said, "Nothing is left."), ("f", "Forgotten: Vesper, berth 41.", ""),
                             ("g", "Bus 41 is late. The film Vesper is long.", "Bus 41 is late. The film Vesper is long.")):
        shown, row = _in_talk(w, rid, "Is it gone? Vesper, berth 41.", reply, "c1")
        assert shown == left and "berth 41" not in row, (rid, shown, row)
    got = stores(w)["talks"]
    assert "Anything else?" in got and "Nothing is left." in got and "Bus 41 is late. The film Vesper is long." in got
    assert got.count("Is it gone? Vesper, berth 41.") == 3 and not [t for t in got if "orgotten:" in t or "matched" in t], got
    assert "matched" not in str(_in("x", lambda: M.tool_expand_evidence("session:c1", w.ep, w.ss, w.pm)))
    # another conversation is not bound, and telling it again ends it here
    assert _in_talk(w, "h", "Which boat?", "It is Vesper, berth 41.", "c2")[0] == "It is Vesper, berth 41."
    again = "I want it back: Vesper, berth 41."
    request(w, "i", again, (boat, "Vesper, berth 41"))
    assert _in_talk(w, "i", again, "Saved: Vesper, berth 41.", "c1")[0] == "Saved: Vesper, berth 41."
    got = stores(w)["talks"]
    assert "Saved: Vesper, berth 41." in got and not [t for t in got if "matched" in t], got


def test_a_streamed_reply_knows_its_conversation():
    """Fails where the streamed reply is stored outside the request's context: its conversation is then unknown."""
    from ghost_agent.utils.logging import active_session_context
    from tests.test_4ko_stream_orphan_think import AsyncMock, MagicMock, _state, make_stream_agent, sse
    a, seen = make_stream_agent(), []
    a.context.args.no_verifier = True
    a.context.metacog, a.context.journal = MagicMock(enabled=False), MagicMock()
    a._journal_append_safe = a._record_episode_safe = a._write_project_work_log_safe = AsyncMock()
    a._judge_hydration_safe = a._attach_late_verdict_handler = MagicMock()
    a._record_turn_trajectory = lambda **k: seen.append(active_session_context.get())
    a._record_aborted_turn = lambda **k: seen.append(active_session_context.get())
    a._compute_verifier_verdict = AsyncMock(return_value=None)

    async def final_stream(p, use_coding=False):
        yield sse({"content": "Forgotten."})
        yield b"data: [DONE]\n\n"
    a.context.llm_client.stream_chat_completion = final_stream
    a.context.llm_client.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": "R"}}]})

    async def go(whole):
        reg = MagicMock()
        reg.is_cancelled.return_value = False
        tok = active_session_context.set("c1")
        gen, _, _ = a._stream_final_generation(_state(reg, []))
        active_session_context.reset(tok)
        async for _chunk in gen:
            if not whole:
                break
        await gen.aclose()
    asyncio.run(go(True))
    asyncio.run(go(False))
    assert seen == ["c1", "c1"]


def test_a_forgotten_number_or_a_longer_value_does_not_empty_the_replies(w):
    """Fails where the berth "41" took "Bus 41 is late" out of every later reply, or "chess" took "speed chess"."""
    from ghost_agent.utils.logging import active_session_context
    request(w, "a", "Berth 41. I like chess and speed chess.", (BERTH, "41"), (HOBBIES, "chess"), (HOBBIES, "speed chess"))
    tok = active_session_context.set("c1")
    try:
        request(w, "d", "Forget the berth and chess.", (BERTH, "", True), (HOBBIES, "chess", True))
    finally:
        active_session_context.reset(tok)
    for reply, left in (("Bus 41 is late.", "Bus 41 is late."), ("Speed chess stays.", "Speed chess stays."), ("Chess is gone. Done.", "Done.")):
        assert O.without_deleted(w.pm, "e", reply, "c1") == left


def test_the_tool_the_model_is_given_reaches_every_store(w):
    """Fails where the registered tool lacks the context: only the profile, notes and graph were cleaned."""
    from unittest.mock import MagicMock
    from ghost_agent.tools.registry import TOOL_DEFINITIONS, get_available_tools
    _tell(w)
    ctx = MagicMock()
    for k, v in vars(w.ctx).items():
        setattr(ctx, k, v)
    ctx.memory_bus, ctx.agent, ctx.sandbox_dir, ctx.memory_dir = None, None, w.root / "box", w.root
    tool = get_available_tools(ctx)["update_profile"]
    out = _in("req-3", lambda: tool(category=NAME[0], key=NAME[1], value="", forget=True), FORGET)
    assert "Removed with it" in out and "past requests: 1" in out and "diary: 1" in out, out
    assert not [t for texts in _with(w, "Vesper").values() for t in texts]
    params = next(t for t in TOOL_DEFINITIONS if t["function"]["name"] == "update_profile")["function"]["parameters"]
    assert params["properties"]["forget"]["type"] == "boolean" and "forget" not in params["required"]


def test_undo_copies_leave_after_thirty_days(w):
    """Fails where the undo file of a deletion is kept for ever."""
    from ghost_agent.core.dream import Dreamer
    p = w.root / O.ARCHIVE
    p.write_text('{"removed_at": 1.0, "row": "old"}\n{"removed_at": 9e12, "row": "new"}\n')
    d = Dreamer.__new__(Dreamer)
    d.context = SimpleNamespace(memory_dir=w.root, episodic_memory=None)
    d._purge_forget_archives()
    assert "new" in p.read_text() and "old" not in p.read_text()


def test_reset_all_takes_the_history_and_the_queue(w):
    """Fails where a wiped fact came back from its history or a waiting message."""
    _tell(w)
    w.gm.add_triplets([{"subject": "Vesper", "predicate": "IS_BOAT_OF", "object": "Danae"}])
    out = str(_in("req-3", lambda: M.tool_knowledge_base(
        action="reset_all", sandbox_dir=w.root / "box", memory_system=w.vm, profile_memory=w.pm, graph_memory=w.gm,
        journal=w.journal, episodic_memory=w.ep), "Reset all."))
    assert "KEPT: the profile" in out, out
    assert w.journal.load() == [] and _rows(w.led.path, "SELECT id FROM ledger WHERE store = 'graph'") == []
