"""§4YU: "my cousin is home from the clinic" was filed in the profile as `relationships.cousin = is home from the
clinic`, where nothing ever ends it. A value that says how things are at the moment stays a dated remembered fact.
Every person and place here is invented."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ghost_agent.core.agent import GhostAgent, GhostContext
from ghost_agent.memory import matters as M
from ghost_agent.memory.graph import GraphMemory
from ghost_agent.memory.profile import ProfileMemory


@pytest.fixture
def agent(tmp_path):
    ctx = MagicMock(spec=GhostContext)
    ctx.args = MagicMock(smart_memory=0.5)
    ctx.llm_client = MagicMock()
    ctx.memory_system = MagicMock()
    ctx.memory_system.add = MagicMock(return_value=True)
    ctx.graph_memory = GraphMemory(tmp_path)
    ctx.profile_memory = ProfileMemory(tmp_path)
    ctx.adaptive_threshold = ctx.project_store = ctx.current_project_id = None
    return GhostAgent(ctx)


@pytest.fixture
def logged(monkeypatch):
    from ghost_agent.core import agent as A
    lines = []
    monkeypatch.setattr(A, "pretty_log", lambda title, text="", **kw: lines.append((title, text)))
    return lines


async def _tell(agent, message, fact, key, value, lasting, category="relationships", score=0.9, bar=0.5):
    """One extraction; ``lasting(value)`` is the worker's answer to the question. Returns the questions asked."""
    asked = []

    async def chat(payload, **kw):
        label = kw.get("task_label")
        if label == "memory extract":
            body = {"score": score, "fact": fact,
                    "profile_update": {"category": category, "key": key, "value": value}}
        elif label == "memory lasting":
            asked.append((payload["messages"][0]["content"], {**kw, "model": payload["model"]}))
            body = lasting(payload["messages"][0]["content"].split("VALUE TO FILE:\n")[1])
        else:
            body = {"same_as": 0, "ongoing": False}
        return {"choices": [{"message": {"content": body if isinstance(body, str) else json.dumps(body)}}]}

    agent.context.llm_client.chat_completion = AsyncMock(side_effect=chat)
    await agent.run_smart_memory_task("USER: " + message, "m", bar)
    return asked


def _held(agent, category="relationships"):
    return json.dumps(agent.context.profile_memory.load().get(category) or {}, ensure_ascii=False)


HOME = ("my cousin is home from the clinic", "The user's cousin is home from the clinic.", "cousin",
        "is home from the clinic")


async def test_a_passing_state_is_kept_as_a_fact_and_not_in_the_profile(agent):
    asked = await _tell(agent, *HOME, lambda v: {"lasting": False})
    assert len(asked) == 1 and "clinic" not in _held(agent)
    assert agent.context.memory_system.add.call_args[0][0] == HOME[1]            # true, and dated: it stays a fact
    text, kw = asked[0]
    assert "THE USER SAID:\nmy cousin is home from the clinic\n" in text
    assert text.endswith("relationships.cousin = is home from the clinic\n")
    assert kw["model"] == "m" and kw["use_worker"] and kw["is_background"] and kw["off_main_only"]


@pytest.mark.parametrize("answer", [{"lasting": True}, {}, {"lasting": None}, {"lasting": 0}, {"lasting": "false"},
                                    "no idea", "[1]"])
async def test_only_a_clear_no_keeps_a_value_out(agent, answer, logged):
    await _tell(agent, *HOME, lambda v: answer)
    assert "home from the clinic" in _held(agent)
    assert len([1 for title, _t in logged if title == "Profile Check"]) == (answer != {"lasting": True})


async def test_a_worker_that_does_not_answer_changes_nothing_and_is_logged(agent, logged):
    def dead(_v):
        raise RuntimeError("nova is away")
    await _tell(agent, *HOME, dead)
    assert "home from the clinic" in _held(agent)
    (line,) = [t for title, t in logged if title == "Profile Check"]
    assert "relationships.cousin" in line and "RuntimeError" in line and "clinic" not in line   # no value in the log


async def test_each_value_is_judged_on_its_own(agent):
    await _tell(agent, "my hobbies are chess and sailing", "The user's hobbies are chess and sailing.", "hobbies",
                ["chess", "sailing"], lambda v: {"lasting": "sailing" not in v}, category="interests")
    assert "chess" in _held(agent, "interests") and "sailing" not in _held(agent, "interests")


async def test_a_value_the_profile_already_holds_is_not_asked_about(agent):
    agent.context.profile_memory.update("relationships", "cousin", "Markos")
    asked = await _tell(agent, "my cousin is Markos", "The user's cousin is Markos.", "cousin", "Markos",
                        lambda v: {"lasting": False})
    assert asked == [] and "Markos" in _held(agent)


@pytest.mark.parametrize("n,questions", [(5, 5), (6, 0)])
async def test_a_long_list_is_a_list_of_things_and_is_not_asked_about(agent, n, questions):
    names = ["chess", "sailing", "hiking", "pottery", "cooking", "fencing"][:n]
    asked = await _tell(agent, f"my hobbies are {' and '.join(names)}", "", "hobbies", names,
                        lambda v: {"lasting": True}, category="interests")
    assert len(asked) == questions and all(x in _held(agent, "interests") for x in names)


def test_the_question_takes_any_text_and_is_bounded():
    q = M.build_lasting_prompt("a {b} %s " + "x" * 900, "work.boss", "{y} %d " + "z" * 900)
    assert "a {b} %s " in q and "work.boss = {y} %d " in q and q.count("x" * 400) == 0 and q.count("z" * 200) == 0


def test_an_answer_that_is_no_object_is_not_a_no():
    assert M.is_passing({"lasting": False}) is True
    assert not any(M.is_passing(a) for a in (None, [], "false", False, {}))


# ── the independent review's cases ──────────────────────────────────────────

@pytest.mark.parametrize("message,category,key,value", [
    ("I live at Kaledonias 83 in Kalopetres while our house is being painted", "root", "address",
     "Kaledonias 83, Kalopetres"),
    ("my cousin's temporary address is Kaledonias 83, she is there for two weeks", "relationships", "cousin_address",
     "Kaledonias 83"),
    ("my cousin is at Kaledonias 83, Kalopetres 10101 this week", "relationships", "cousin",
     "Kaledonias 83, Kalopetres 10101"),
])
async def test_an_address_is_never_asked_about_and_stays_hidden(agent, message, category, key, value):
    asked = await _tell(agent, message, "The user said: " + message, key, value, lambda v: {"lasting": False},
                        category=category)
    assert asked == [] and "Kaledonias" in _held(agent, category)
    agent.context.memory_system.add.assert_not_called()              # the street is no ordinary memory
    assert agent.context.profile_memory.egress_scrubber()[0]


@pytest.mark.parametrize("score,lasting,kept", [(0.8, False, True), (0.5, False, True), (0.49, False, False),
                                                (0.8, True, False)])
async def test_a_value_kept_out_is_remembered_below_the_usual_bar(agent, score, lasting, kept):
    await _tell(agent, *HOME, lambda v: {"lasting": lasting}, score=score, bar=0.9)
    assert agent.context.memory_system.add.called is kept
    assert ("clinic" in _held(agent)) is lasting


async def test_nothing_is_asked_when_the_field_already_holds_another_value(agent):
    agent.context.profile_memory.update("relationships", "cousin", "Markos")
    assert await _tell(agent, *HOME, lambda v: {"lasting": False}) == []
    assert "Markos" in _held(agent) and "clinic" not in _held(agent)


async def test_a_worker_that_is_away_is_asked_once(agent):
    def dead(_v):
        raise RuntimeError("nova is away")
    asked = await _tell(agent, "my hobbies are chess and sailing", "", "hobbies", ["chess", "sailing"], dead,
                        category="interests")
    assert len(asked) == 1 and "sailing" in _held(agent, "interests")


async def test_the_question_quotes_all_the_owner_said_or_one_clause_of_a_long_message(agent):
    short = "i have to go to volos to visit my cousin, he's in the clinic"
    ((text, _kw),) = await _tell(agent, short, "", "cousin", "in Volos", lambda v: {"lasting": False})
    assert "visit my cousin, he's in the clinic\n" in text
    long = short + "".join(f", i saw film number {n} with my friends" for n in range(14))
    ((text, _kw),) = await _tell(agent, long, "", "cousin", "in Volos", lambda v: {"lasting": False})
    assert "THE USER SAID:\ni have to go to volos to visit my cousin\n" in text


async def test_an_item_a_list_already_holds_is_not_asked_about(agent):
    agent.context.profile_memory.update("interests", "hobbies", ["chess at the club", "hiking"])
    asked = await _tell(agent, "my hobbies are chess and sailing", "", "hobbies", ["chess", "sailing"],
                        lambda v: {"lasting": True}, category="interests")
    assert len(asked) == 1 and "hobbies = sailing" in asked[0][0]
