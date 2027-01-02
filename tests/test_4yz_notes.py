"""§4YZ: a request is not stored as a fact about the owner, and a recall about the owner that nothing answered shows the
newest notes. All names and facts are invented."""
import json
import types
from unittest.mock import MagicMock

import pytest

from ghost_agent.core.agent import GhostAgent
from ghost_agent.memory import attribution as A
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.tools import memory as M


# ── a request is not a fact ─────────────────────────────────────────────────

@pytest.mark.parametrize("fact,asked", [
    ("The user requested a healthcheck.", True), ("The user wants to start a new project called Moss.", True),
    ("The user mentioned a story about a senator.", True), ("The user would like a poem.", True),
    ("The user's mother is in the hospital.", False), ("The user stated that RAM is always high.", False),
    ("The user uses Fedora now.", False), ("The user wants replies in English from now on.", False)])
def test_only_a_note_worded_like_a_request_is_asked_about(fact, asked):
    assert A.maybe_a_request(fact) is asked


def _agent(tmp_path, *replies):
    """An agent whose worker answers ``replies`` in turn (the last one again after that)."""
    said = list(replies)

    async def chat(payload, **kw):
        agent.calls.append((kw.get("task_label"), payload["messages"][0]["content"], kw))
        r = said.pop(0) if len(said) > 1 else said[0]
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r if isinstance(r, str) else json.dumps(r)}}]}
    ctx = MagicMock()
    ctx.args = types.SimpleNamespace(smart_memory=0.9)
    ctx.llm_client.chat_completion = chat
    ctx.memory_system.add = MagicMock(return_value="added")
    ctx.memory_system.collection.get = MagicMock(return_value={"ids": [], "documents": [], "metadatas": []})
    ctx.profile_memory = ProfileMemory(tmp_path)
    ctx.graph_memory = ctx.adaptive_threshold = ctx.project_store = ctx.journal = ctx.current_project_id = None
    agent = GhostAgent(ctx)
    agent.calls = []
    return agent


async def _extract(agent, said):
    await agent.run_smart_memory_task("USER: " + said, "m", 0.9)
    return [c.args[0] for c in agent.context.memory_system.add.call_args_list if c.args[1].get("type") == "auto"]


def _found(fact, up=None):
    return {"score": 0.95, "fact": fact, "profile_update": up, "graph_triplets": []}


NO_MATTER = {"same_as": 0, "ongoing": False}


async def test_a_request_is_not_stored(tmp_path):
    a = _agent(tmp_path, _found("The user requested a healthcheck."), {"about_user": False})
    assert await _extract(a, "i want a healthcheck of my server") == []
    label, prompt, kw = a.calls[1]
    assert label == "memory about" and "The user requested a healthcheck." in prompt
    assert "i want a healthcheck of my server" in prompt and kw["off_main_only"] is True and len(a.calls) == 2


@pytest.mark.parametrize("answer", [{"about_user": True}, {}, {"about_user": "no"}, "not json", RuntimeError("down")])
async def test_anything_but_a_clear_no_stores_it(tmp_path, answer):
    a = _agent(tmp_path, _found("The user wants to learn to sail."), answer, NO_MATTER)
    assert await _extract(a, "i want to learn to sail this summer") == ["The user wants to learn to sail."]


async def test_a_plain_fact_is_stored_without_the_question(tmp_path):
    a = _agent(tmp_path, _found("The user started sailing in 2001."), NO_MATTER)
    assert await _extract(a, "i started sailing in 2001") == ["The user started sailing in 2001."]
    assert "memory about" not in [c[0] for c in a.calls]


async def test_what_the_owner_asked_to_remember_is_stored_without_the_question(tmp_path):
    a = _agent(tmp_path, _found("The user needs a new passport."), NO_MATTER)
    assert await _extract(a, "remember that i need a new passport") == ["The user needs a new passport."]
    assert "memory about" not in [c[0] for c in a.calls]


async def test_a_fact_a_profile_field_was_written_with_is_stored_without_the_question(tmp_path):
    up = {"category": "pet", "key": "dog", "value": "Bruno"}
    a = _agent(tmp_path, _found("The user mentioned that their dog is Bruno.", up), {"lasting": True}, NO_MATTER)
    assert await _extract(a, "my dog is Bruno") == ["The user mentioned that their dog is Bruno."]
    assert a.context.profile_memory.load()["pet"]["dog"] and "memory about" not in [c[0] for c in a.calls]


# ── the newest notes, when nothing answered ─────────────────────────────────

VOLVO = "The user said they are going to get the Volvo and go on their own."


def _notes(*rows):
    return {"ids": [str(i) for i in range(len(rows))], "documents": [r[0] for r in rows],
            "metadatas": [{"type": "auto", "timestamp": r[1], **(r[2] if len(r) > 2 else {})} for r in rows]}


def _store(rows, hits=()):
    vm = MagicMock()
    vm.search_advanced = MagicMock(side_effect=lambda *a, **k: [] if k.get("where") == {"type": "identity"}
                                   else [dict(h) for h in hits])
    vm.collection.get = MagicMock(return_value=_notes(*rows))
    vm.get_library = MagicMock(return_value=[])
    return vm


def _profile(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "address", "Kaledonias 83, Kalopetres 10101")
    pm.update("pet", "dog", "Bruno")
    return pm


HEAD = M.LATEST_NOTES_HEAD


@pytest.mark.parametrize("q", ["what do you remember about my trip ?", "my trip", "Elena holiday",
                               "what do you know about me ?", "does the user have a boat",
                               "which car do I have"])
async def test_a_question_nothing_answers_shows_the_newest_notes(tmp_path, q):
    out = str(await M.tool_recall(query=q, memory_system=_store([(VOLVO, "2026-12-20T05:00:00Z")]),
                                  profile_memory=_profile(tmp_path)))
    assert f"{HEAD} (from my notes, NOT graded against the query" in out and f"- 2026-12-20: {VOLVO}" in out


@pytest.mark.parametrize("q", ["postgres vacuum settings", "how do i vacuum postgres", "I/O scheduler linux",
                               "user permissions in linux", "owner of a file chown", "our solar system",
                               "tell me about postgres vacuum", "give me the vacuum settings", "user guide postgres",
                               "how do I install nginx"])
async def test_a_question_not_about_the_owner_does_not(tmp_path, q):
    out = str(await M.tool_recall(query=q, memory_system=_store([(VOLVO, "2026-12-20")]),
                                  profile_memory=_profile(tmp_path)))
    assert HEAD not in out


async def test_an_answered_question_does_not(tmp_path):
    pm, rows = _profile(tmp_path), [(VOLVO, "2026-12-20")]
    assert HEAD not in str(await M.tool_recall(query="what is my dog called ?", memory_system=_store(rows),
                                               profile_memory=pm))
    hit = {"id": "9", "score": 0.2, "metadata": {"type": "auto"}, "text": "The user is going to Volos by train."}
    assert HEAD not in str(await M.tool_recall(query="my trip", memory_system=_store(rows, [hit]), profile_memory=pm))


async def test_newest_first_at_most_five_and_never_a_hidden_or_replaced_one(tmp_path):
    rows = [(f"The user told news number {i}.", f"2026-12-0{i}") for i in range(1, 8)]
    rows += [("The parcel went to Kaledonias 83, Kalopetres 10101.", "2026-12-20"),
             ("The user drives a Yaris.", "2026-12-21", {"superseded": "2026-12-22"})]
    out = str(await M.tool_recall(query="my trip", memory_system=_store(rows), profile_memory=_profile(tmp_path)))
    shown = [ln for ln in out.split(HEAD)[1].splitlines() if ln.startswith("- ")]
    assert shown == [f"- 2026-12-0{i}: The user told news number {i}." for i in (7, 6, 5, 4, 3)]


async def test_a_note_already_shown_is_not_said_twice_and_a_broken_store_changes_nothing(tmp_path):
    pm = _profile(tmp_path)
    weak = {"id": "0", "score": 0.42, "metadata": {"type": "auto"}, "text": VOLVO}
    out = str(await M.tool_recall(query="Elena trip", memory_system=_store([(VOLVO, "2026-12-20")], [weak]),
                                  profile_memory=pm))
    assert out.count(VOLVO) == 1 and HEAD not in out
    vm = _store([])
    vm.collection.get = MagicMock(side_effect=RuntimeError("x"))
    assert HEAD not in str(await M.tool_recall(query="my trip", memory_system=vm, profile_memory=pm))


async def test_what_the_owner_asked_to_remember_is_one_of_them_and_a_scheduled_job_is_not(tmp_path):
    rows = [("The passport is in the blue drawer.", "2026-12-20", {"type": "manual"}),
            ("Job backup-check runs daily.", "2026-12-21", {"type": "manual", "task_id": "7"})]
    vm = _store(rows)
    out = str(await M.tool_recall(query="my trip", memory_system=vm, profile_memory=_profile(tmp_path)))
    assert "- 2026-12-20: The passport is in the blue drawer." in out and "backup-check" not in out
    assert vm.collection.get.call_args.kwargs["where"] == {"type": {"$in": ["auto", "manual"]}}


async def test_a_profile_that_cannot_be_read_shows_none(tmp_path, monkeypatch):
    from ghost_agent.memory import recall_rules as rr
    vm, rows = _store([("Markos is tall with a scar.", "2026-12-20"), ("Bought 12 apples.", "2026-12-19")]), None
    pm = _profile(tmp_path)
    idx = rr.owner_index(pm)
    idx.rule_failures = ["x"]
    monkeypatch.setattr(rr, "owner_index", lambda p: idx)
    assert HEAD not in str(await M.tool_recall(query="my trip", memory_system=vm, profile_memory=pm))

    def broken(p):
        raise ValueError("corrupt")
    monkeypatch.setattr(rr, "owner_index", broken)
    out = str(await M.tool_recall(query="my trip", memory_system=vm, profile_memory=pm))
    assert HEAD not in out and "scar" not in out and "held back" not in out


async def test_neither_an_older_value_nor_the_same_question_asked_before_counts_as_an_answer(tmp_path):
    pm, vm = _profile(tmp_path), _store([(VOLVO, "2026-12-20")], [
        {"id": "9", "score": 0.2, "metadata": {"type": "auto", "superseded": "2026-12-01"}, "text": "The trip is by train."}])
    assert VOLVO in str(await M.tool_recall(query="my trip", memory_system=vm, profile_memory=pm))
    past = types.SimpleNamespace(search_messages=lambda q, n, exclude_session_id="": [
        {"text": "what do you remember about my trip?", "role": "user", "session_id": "s1", "title": "t", "updated_at": 1.0}])
    out = str(await M.tool_recall(query="my trip", memory_system=_store([(VOLVO, "2026-12-20")]), profile_memory=pm,
                                  session_store=past))
    assert "PAST CONVERSATIONS" in out and VOLVO in out


async def test_the_text_does_not_say_not_stored_before_the_notes_are_read(tmp_path):
    q = "what is my shoe size ?"
    out = str(await M.tool_recall(query=q, memory_system=_store([(VOLVO, "2026-12-20")]), profile_memory=_profile(tmp_path)))
    assert "When the notes at the end do not answer it either, say that it is not stored" in out
    out = str(await M.tool_recall(query=q, memory_system=_store([]), profile_memory=_profile(tmp_path)))
    assert " Say that it is not stored instead of repeating the recall." in out


async def test_the_evidence_check_does_not_call_the_shown_notes_nothing(tmp_path):
    from ghost_agent.core import evidence_gate as eg
    pm = _profile(tmp_path)
    shown = str(await M.tool_recall(query="my trip", memory_system=_store([(VOLVO, "2026-12-20")]), profile_memory=pm))
    none = str(await M.tool_recall(query="my trip", memory_system=_store([]), profile_memory=pm))
    assert "nothing found" in eg._empty_reason("recall", {}, none, False)
    assert not eg._empty_reason("recall", {}, shown, False)


@pytest.mark.parametrize("note,shown", [
    ("The user said Markos has a scar on the left cheek and is tall.", False), ("Markos: tall, scar on left cheek", False),
    ("The user lives on Kaledonias street in Kalopetres.", False), ("The user's gate code is the word heron.", False),
    ("Markos is going to Volos.", True), ("The user has a tall bookcase.", True)])
async def test_a_reworded_private_value_is_kept_back(tmp_path, note, shown):
    pm = _profile(tmp_path)
    pm.update("relationships", "husband_description", "tall, scar on left cheek")
    pm.update("root", "gate_description", "heron")
    out = str(await M.tool_recall(query="my trip", memory_system=_store([(note, "2026-12-20")]), profile_memory=pm))
    assert (note in out) is shown


async def test_a_graph_fact_that_was_shown_is_an_answer(tmp_path):
    gm = MagicMock()
    gm.get_neighborhood = MagicMock(return_value=["(Trip to Volos) -[STARTS_ON]-> (Friday)"])
    gm.owner_facts_matching = MagicMock(return_value=[])
    out = str(await M.tool_recall(query="my trip to volos", memory_system=_store([(VOLVO, "2026-12-20")]),
                                  graph_memory=gm, profile_memory=_profile(tmp_path)))
    assert "STARTS_ON" in out and HEAD not in out
