"""§4YT: the owner told of one relative's bad news, and hours later the agent asked how ANOTHER relative was doing. The
news had been dropped by the attribution gate, and the "how are you" overview listed three messages of the talk
without the one that named the person. Every person, place and event here is invented."""
import asyncio
import datetime as dt
import hashlib
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ghost_agent.core.agent import GhostAgent, GhostContext
from ghost_agent.memory import attribution as AT
from ghost_agent.memory import matters as M
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.selfhood.model import SelfModel
from ghost_agent.selfhood.schema import Experience
from ghost_agent.tools import introspect as I
from ghost_agent.tools.introspect import tool_introspect

NEWS = "i probably have to go to volos to visit my cousin, he's in the clinic , recovering slowly"
FACT = "The user needs to go to Volos to visit their cousin, who is in the clinic and recovering slowly."
DAY = 86400.0


def _said(message, fact):
    return AT.fact_said(fact, AT.owner_claims("USER: " + message))


# ── the gate: a fact that joins the clauses of one sentence ─────────────────

def test_the_news_told_in_three_clauses_is_the_owners_statement():
    assert _said(NEWS, FACT) == "stated"


@pytest.mark.parametrize("message,fact", [
    # a word the owner never said is one fifth of a long fact at most
    (NEWS, "The user needs to fly to Volos because their cousin caught pneumonia in the clinic and wants visitors."),
    # one of the clauses says "not": which part it denies is lost once they are joined
    ("i went to volos to see my cousin, he is not in the clinic, he was practically dancing", FACT),
    # clauses of two sentences are two statements
    ("I might visit Volos soon. My cousin called, nothing new. The clinic, practically finished, opens on Monday.",
     "The user will visit Volos clinic with their cousin practically soon on Monday."),
    # a place the owner never named
    (NEWS, FACT.replace("Volos", "Patras")),
])
def test_clauses_read_together_do_not_state_more_than_the_owner_said(message, fact):
    assert _said(message, fact) is None


def test_exactly_four_fifths_of_the_words_is_enough():
    cs = [AT.Claim("alpha bravo", False, "", sentence=1), AT.Claim("carol delta", False, "", sentence=1)]
    assert AT._sentence_states("alpha bravo carol delta extra", cs)
    assert not AT._sentence_states("alpha bravo carol other extra", cs)
    assert not AT._sentence_states("alpha bravo carol delta", [AT.Claim("alpha bravo carol delta", False, "")])


# ── the tag on the stored fact ──────────────────────────────────────────────

class _Rows:
    """The part of a chroma collection `open_matters` reads."""

    def __init__(self, rows):
        self.rows = rows

    def get(self, where=None, include=None):
        assert where == {"matter_at": {"$gt": 0}}
        return {"documents": [t for t, _m in self.rows], "metadatas": [m for _t, m in self.rows]}


    def update(self, ids, metadatas):
        for (text, meta) in self.rows:
            if hashlib.md5(text.encode("utf-8")).hexdigest() == ids[0]:
                meta.update(metadatas[0])


def _ms(*rows):
    """Rows as (text, name of the matter, said at, more metadata); a matter's id is made from its first-said fact."""
    first = {}
    for t, name, at, _more in sorted(rows, key=lambda r: r[2]):
        first.setdefault(name, M.matter_id(t))
    return SimpleNamespace(collection=_Rows([(t, {"type": "auto", "matter": first[name], "matter_at": at, **more})
                                             for t, name, at, more in rows]))


def _texts(ms, now=None):
    return [[t for _a, t in m["notes"]] for m in M.open_matters(ms, NOW if now is None else now)]


NOW = 1_800_000_000.0


def test_a_matter_ends_by_silence_and_its_newest_note_decides():
    ms = _ms(("old", "a", NOW - 40 * DAY, {}), ("old, again", "a", NOW - 20 * DAY, {}),
             ("over", "b", NOW - 22 * DAY, {}))
    assert _texts(ms) == [["old", "old, again"]]


def test_a_replaced_fact_and_another_kind_of_row_are_no_matter():
    ms = _ms(("gone", "a", NOW, {"superseded": "2026-12-20"}), ("doc", "b", NOW, {"type": "document"}),
             ("kept", "c", NOW, {"superseded": ""}))
    assert _texts(ms) == [["kept"]]


def test_the_five_most_recently_mentioned_are_kept():
    ms = _ms(*[(f"m{i}", f"id{i}", NOW - i * DAY, {}) for i in range(8)])
    assert _texts(ms) == [[f"m{i}"] for i in range(5)]


def test_an_unreadable_store_shows_nothing():
    assert M.open_matters(SimpleNamespace(collection=None), NOW) == [] and M.render(None, NOW) == ""


@pytest.mark.parametrize("answer,want", [
    ({"same_as": 1, "ongoing": False}, "first"), ({"same_as": 2, "ongoing": True}, "second"),
    ({"same_as": 0, "ongoing": True}, "new"), ({"same_as": 3, "ongoing": True}, "new"),
    ({"same_as": True, "ongoing": False}, None), ({"same_as": -1}, None), ({"same_as": 0, "ongoing": "yes"}, None),
    ({"same_as": 0, "ongoing": False}, None), (None, None), ([], None),
])
def test_only_a_clear_answer_tags(answer, want):
    tag = M.tag_for("a fact", answer, [{"id": "first"}, {"id": "second"}], 5.0)
    if want is None:
        assert tag == {}
    else:
        assert tag["matter_at"] == 5.0
        assert tag["matter"] == want if want != "new" else tag["matter"] not in ("first", "second", "")


def test_the_worker_reads_the_open_list_and_a_fact_with_braces():
    p = M.build_prompt("The user likes {braces}.", [{"id": M.matter_id(FACT), "notes": [(1.0, FACT)]}])
    assert "1. " + FACT in p and "NEW FACT:\nThe user likes {braces}." in p and '{"same_as": 0' in p
    assert "OPEN list:\n(empty)" in M.build_prompt("x", [])


def test_the_first_note_is_always_shown_because_it_names_the_person():
    ms = _ms(*[(f"note {i}", "a", NOW - (9 - i) * 3600, {}) for i in range(6)])
    out = M.render(ms, NOW)
    assert "  - note 0 (said 9 hours ago)" in out and "later: note 4" in out and "later: note 5 (said 4 hours ago)" in out
    assert "note 1" not in out and "note 3" not in out


@pytest.mark.parametrize("ago,words", [(60, "within the last hour"), (3700, "1 hour ago"), (23 * 3600, "23 hours ago"),
                                       (DAY, "1 day ago"), (9 * DAY, "9 days ago"), (-50, "within the last hour")])
def test_the_age_is_said_in_words(ago, words):
    assert f"(said {words})" in M.render(_ms(("x", "a", NOW - ago, {})), NOW)


def test_a_value_the_profile_hides_is_not_shown():
    ms = _ms(("secret street", "a", NOW, {}), ("plain", "b", NOW, {}))
    out = M.render(ms, NOW, hidden=lambda t: "secret" in t)
    assert "plain" in out and "secret" not in out
    assert M.render(ms, NOW, hidden=lambda t: True) == ""


# ── the whole path, on real stores ──────────────────────────────────────────

@pytest.fixture
def agent(tmp_path):
    from ghost_agent.memory.vector import VectorMemory
    ctx = MagicMock(spec=GhostContext)
    ctx.args = MagicMock(smart_memory=0.9)
    ctx.llm_client = MagicMock()
    ctx.memory_system = VectorMemory(tmp_path / "v", "http://mock-url")
    ctx.graph_memory = GraphMemory(tmp_path)
    ctx.profile_memory = ProfileMemory(tmp_path)
    ctx.profile_memory.update("root", "name", "Elena")
    ctx.profile_memory.update("relationships", "husband", "Markos")
    ctx.adaptive_threshold = ctx.project_store = ctx.current_project_id = None
    return GhostAgent(ctx)


def _tell(agent, message, fact, matter, as_of):
    """One owner message through the extractor; ``matter``: the worker's second answer, or an exception."""
    from ghost_agent.memory.attribution import maybe_a_request
    # §4YZ: a note worded like a request ("needs to …") is first asked about: it is about the owner
    about = [{"about_user": True}] if maybe_a_request(fact) else []
    answers = [{"score": 1.0, "fact": fact, "profile_update": None, "graph_triplets": []}, *about, matter]
    replies = [a if isinstance(a, Exception) else {"choices": [{"message": {"content": json.dumps(a)}}]}
               for a in answers]
    agent.context.llm_client.chat_completion = AsyncMock(side_effect=replies)
    return asyncio.run(agent.run_smart_memory_task("USER: " + message, "m", 0.9, as_of=as_of))


def _overview(agent, sm, **kw):
    ctx = SimpleNamespace(memory_dir=None, args=None, activity_log=None, memory_system=agent.context.memory_system,
                          profile_memory=agent.context.profile_memory)
    return asyncio.run(I._render_overview(sm, ctx, **kw))


def test_the_cousins_illness_is_kept_followed_shown_in_private_only_and_forgotten(agent, tmp_path):
    now = time.time()
    sm = SelfModel(root=tmp_path / "self")
    _tell(agent, NEWS, FACT, {"same_as": 0, "ongoing": True}, now - 2 * DAY)
    call = agent.context.llm_client.chat_completion.await_args
    assert call.kwargs["off_main_only"] and call.kwargs["is_background"]       # never the model that answers the owner
    _tell(agent, "I said he is home now", "The user said he is home now.", {"same_as": 1, "ongoing": False}, now - 3700)
    assert "1. " + FACT in agent.context.llm_client.chat_completion.await_args.args[0]["messages"][0]["content"]
    out = _overview(agent, sm, public=False)
    assert f"  - {FACT} (said 2 days ago)\n      later: The user said he is home now. (said 1 hour ago)" in out
    assert "clinic" not in _overview(agent, sm, public=True)
    # the tag lives on the remembered fact: whatever removes the fact removes the matter
    ms = agent.context.memory_system
    ms.collection.delete(ids=ms.collection.get(where={"matter_at": {"$gt": 0}})["ids"])
    assert "Going on" not in _overview(agent, sm, public=False)


@pytest.mark.parametrize("answer", [{"same_as": 0, "ongoing": False}, RuntimeError("nova is down"), "not json", None])
def test_the_fact_is_stored_whatever_the_second_answer_is(agent, answer):
    assert _tell(agent, NEWS, FACT, answer, time.time()) == "extracted"
    got = agent.context.memory_system.collection.get(where={"type": "auto"}, include=["documents", "metadatas"])
    assert got["documents"] == [FACT] and "matter" not in got["metadatas"][0]


def test_a_fact_that_is_not_stored_asks_nothing_more(agent):
    _tell(agent, "I like tea", "The user owns a horse in Patras.", {"same_as": 0, "ongoing": True}, time.time())
    assert agent.context.llm_client.chat_completion.await_count == 1


def test_no_other_section_pays_for_what_is_going_on(agent, tmp_path, monkeypatch):
    sm = SelfModel(root=tmp_path / "self")
    monkeypatch.setattr(I, "_overview_workspace", lambda ctx: "W" * I._OVERVIEW_MAX_CHARS)
    before = _overview(agent, sm, public=False)
    monkeypatch.setattr(I, "_overview_matters", lambda ctx, sm=None: "M" * 700)
    after = _overview(agent, sm, public=False)
    assert after.count("W") >= before.count("W") - 2 and "M" * 700 in after


# ── the recap: the talk the three listed messages belong to ─────────────────

def _talk(sm, *rows):
    for words, minutes_ago, tools in rows:
        t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=minutes_ago)
        sm.autobio.append(Experience(summary=f'I worked on "{words}".', user_first_words=words, tools_used=list(tools),
                                     timestamp=t.replace(tzinfo=None).isoformat() + "Z"))


async def _lately(sm):
    ctx = SimpleNamespace(memory_dir=None, args=None, activity_log=None)
    return await tool_introspect(action="overview", self_model=sm, context=ctx)


COUSIN = '    - earlier in that conversation the owner said: "my cousin is in the clinic"'


async def test_the_message_that_named_him_stands_before_the_three(tmp_path):
    sm = SelfModel(root=tmp_path / "self")
    _talk(sm, ("yesterday's question", 900, ()), ("good morning", 634, ("introspect",)),
          ("my cousin is in the clinic", 633, ()), ("i will take the car", 632, ()), ("no fixed time", 631, ()),
          ("six weeks now", 630, ()))
    out = await _lately(sm)
    assert COUSIN in out and out.index(COUSIN) < out.index("i will take the car") < out.index("six weeks now")
    assert out.count("earlier in that conversation") == 1        # not the greeting, not another day's question


async def test_a_long_silence_starts_another_conversation(tmp_path):
    for gap, there in ((29, True), (31, False)):
        sm = SelfModel(root=tmp_path / f"self{gap}")
        _talk(sm, ("my cousin is in the clinic", 10 + gap, ()), ("a", 10, ()), ("b", 9, ()), ("c", 8, ()))
        assert (COUSIN in await _lately(sm)) is there


async def test_at_most_five_earlier_messages_oldest_first(tmp_path):
    sm = SelfModel(root=tmp_path / "self")
    _talk(sm, *[(f"line {i}", 30 - i, ()) for i in range(12)])
    said = [l.split('"')[1] for l in (await _lately(sm)).split("\n") if "earlier in that conversation" in l]
    assert said == [f"line {i}" for i in range(4, 9)]


async def test_a_diary_row_that_cannot_be_placed_costs_only_these_lines(tmp_path, monkeypatch):
    sm = SelfModel(root=tmp_path / "self")
    _talk(sm, *[(f"line {i}", 30 - i, ()) for i in range(5)])
    monkeypatch.setattr(I, "_earlier_in_that_talk", lambda *a: 1 / 0)
    out = await _lately(sm)
    assert 'I worked on "line 4"' in out and "How I am: unavailable" not in out


def test_a_matter_is_raised_once_a_day_and_again_after_news(agent, tmp_path, monkeypatch):
    sm, now = SelfModel(root=tmp_path / "self"), time.time()
    clock = SimpleNamespace(time=lambda: clock.now, now=now)
    monkeypatch.setattr(M, "time", clock)
    _tell(agent, NEWS, FACT, {"same_as": 0, "ongoing": True}, now - 3 * 3600)      # read from the journal hours later
    seen = []
    for hours in (0.1, 0.2, 9, 18.0, 18.3, 20):
        clock.now = now + hours * 3600
        out = _overview(agent, sm, public=False)
        assert FACT in out
        seen.append(M.ASKED in out)
    assert seen == [False, True, True, True, False, True]          # the day runs from the time it was raised
    clock.now = now + 21 * 3600
    _tell(agent, "he is home now, i said", "The user said he is home now.", {"same_as": 1}, now + 19 * 3600)
    assert M.ASKED not in _overview(agent, sm, public=False)       # news stored since: worth a question


def test_a_store_that_cannot_be_marked_still_shows_the_matter():
    ms = _ms(("x", "a", NOW, {}))
    ms.collection.update = None
    assert "  - x" in M.render(ms, NOW)


# ── gaps the mutants found ──────────────────────────────────────────────────

@pytest.mark.parametrize("message", [
    "i went to volos to visit my cousin, he's not recovering slowly, he is in the clinic",     # one clause denies it
    "i go to volos to visit. my cousin called, the clinic, recovering slowly",                   # two sentences
])
def test_a_denied_part_and_a_second_sentence_do_not_fill_the_fact(message):
    assert _said(message, FACT) is None


def test_clauses_of_an_unknown_sentence_are_never_joined():
    assert not AT._sentence_states("alpha bravo carol delta", [AT.Claim("alpha bravo", False, ""), AT.Claim("carol delta", False, "")])


def test_notes_are_in_the_order_they_were_said_whatever_the_store_returns():
    out = M.render(_ms(("home now", "a", NOW - 3600, {}), ("in clinic", "a", NOW - 5 * DAY, {})), NOW)
    assert "  - in clinic (said 5 days ago)\n      later: home now" in out


async def test_a_slow_talk_is_one_talk_while_each_pause_is_short(tmp_path):
    sm = SelfModel(root=tmp_path / "self")
    _talk(sm, ("my cousin is in the clinic", 60, ()), ("still waiting", 35, ()), ("a", 10, ()), ("b", 9, ()), ("c", 8, ()))
    assert COUSIN in await _lately(sm)


def test_a_fact_with_the_owners_street_is_left_out_of_the_overview(agent, tmp_path):
    sm = SelfModel(root=tmp_path / "self")
    ms = agent.context.memory_system
    for i, text in enumerate(("The user's pipes burst at Kaledonias 83.", "The user's son has an exam.")):
        ms.add(text, {"type": "auto", "matter": M.matter_id(text), "matter_at": time.time() - 60})
    agent.context.profile_memory.update("root", "address", "Kaledonias 83, Kalopetres 10101")
    out = _overview(agent, sm, public=False)
    assert "has an exam" in out and "Kaledonias" not in out


# ── the independent review's cases ──────────────────────────────────────────

@pytest.mark.parametrize("message,fact", [
    ("i could sell the car, buy a boat, move to volos", "The user will sell the car, buy a boat and move to Volos."),
    ("if my cousin gets worse, i sell the flat, move to volos",
     "The user sells the flat and moves to Volos because their cousin gets worse."),
    ("my cousin cannot walk, he stays in the clinic, practically alone",
     "The user's cousin can walk and stays in clinic alone."),
    ("my cousin can't walk, he stays in the clinic, practically alone",
     "The user's cousin walks and stays in the clinic practically alone."),
    ("my cousin went to volos, my wife is in the clinic, my father is recovering slowly",
     "The user's wife is recovering slowly in Volos clinic."),
])
def test_what_is_supposed_denied_or_about_two_relatives_is_not_joined(message, fact):
    assert _said(message, fact) is None


def test_forgetting_the_first_fact_ends_the_matter(agent, tmp_path):
    sm, now = SelfModel(root=tmp_path / "self"), time.time()
    _tell(agent, NEWS, FACT, {"same_as": 0, "ongoing": True}, now - 2 * DAY)
    _tell(agent, "I said he is home now", "The user said he is home now.", {"same_as": 1}, now - 3700)
    ms = agent.context.memory_system
    ms.collection.delete(ids=[hashlib.md5(FACT.encode()).hexdigest()])
    out = _overview(agent, sm, public=False)
    assert "Going on" not in out and "home now" not in out         # a note that names nobody is not shown


def test_a_probe_sees_no_matter_and_does_not_use_up_the_question(agent, tmp_path):
    from ghost_agent.utils.logging import request_id_context
    sm = SelfModel(root=tmp_path / "self")
    _talk(sm, ("my cousin is in the clinic", 12, ()), ("a", 10, ()), ("b", 9, ()), ("c", 8, ()))
    _tell(agent, NEWS, FACT, {"same_as": 0, "ongoing": True}, time.time() - 3600)
    token = request_id_context.set("probe-abc")
    try:
        out = _overview(agent, sm, public=False)
    finally:
        request_id_context.reset(token)
    assert "Going on" not in out and "earlier in that conversation" not in out
    out = _overview(agent, sm, public=False)
    assert FACT in out and M.ASKED not in out and COUSIN in out


def test_an_old_journal_item_does_not_move_a_matter_back(agent):
    now = time.time()
    _tell(agent, NEWS, FACT, {"same_as": 0, "ongoing": True}, now - 3600)
    _tell(agent, NEWS, FACT, {"same_as": 0, "ongoing": False}, now - 30 * DAY)
    assert _texts(agent.context.memory_system, now) == [[FACT]]
    _tell(agent, NEWS, FACT, {"same_as": 0, "ongoing": False}, now)               # said again: its date moves on
    assert M.open_matters(agent.context.memory_system, now)[0]["notes"][0][0] == pytest.approx(now)


async def test_an_earlier_message_with_the_owners_street_is_left_out(tmp_path):
    sm, pm = SelfModel(root=tmp_path / "self"), ProfileMemory(tmp_path)
    pm.update("root", "address", "Kaledonias 83, Kalopetres 10101")
    _talk(sm, ("a parcel is at Kaledonias 83", 13, ()), ("my cousin is in the clinic", 12, ()), ("a", 10, ()),
          ("b", 9, ()), ("c", 8, ()))
    ctx = SimpleNamespace(memory_dir=None, args=None, activity_log=None, profile_memory=pm)
    out = await tool_introspect(action="overview", self_model=sm, context=ctx)
    assert COUSIN in out and "Kaledonias" not in out


def test_later_notes_stand_in_order_and_a_hidden_one_is_left_out():
    ms = _ms(("he is home", "a", NOW - 3600, {}), ("moved to a ward at secret street", "a", NOW - DAY, {}),
             ("in clinic", "a", NOW - 30 * DAY, {}))
    assert _texts(ms) == [["in clinic", "moved to a ward at secret street", "he is home"]]
    out = M.render(ms, NOW, hidden=lambda t: "secret" in t)
    assert "in clinic" in out and "he is home" in out and "secret" not in out
