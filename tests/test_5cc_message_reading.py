"""§5CC — the main model reads the owner's messages (`selfhood.reading`), in place of the three classifiers of the
sentiment-service: the prompt and its line, the call, the journal row, what the reading does to the mood, the reply's
pitch, the correction judge's gate and the day's counts. The model is a fake client that answers a line; everything
else is the real path. Replaces the tests of §4TW and §4VE that pinned the classifiers and the word rules behind them.
All text is fictional (Elena, Markos, her dog Bruno)."""
import asyncio
import datetime as dt
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.helpers import sentiment_rows
from ghost_agent.selfhood import intent as I
from ghost_agent.selfhood import mood as M
from ghost_agent.selfhood import reading as R
from ghost_agent.selfhood import sentiment as C
from ghost_agent.selfhood.state import SelfStateThread


def line(intent="chat", badnews="no", urgent="no", toward="none", feeling="none"):
    return f"intent={intent} badnews={badnews} urgent={urgent} toward={toward} feeling={feeling}"


def read(**kw):
    """The reading of a line, as every consumer gets it."""
    return R.as_answer(R.parse(line(**kw)))


THANKS = line("thanks", toward="pleased", feeling="grateful")
SAD = line("confiding", badnews="yes", feeling="sad")
PLAIN = line("question")


class FakeLLM:
    """The agent's client with a worker pool on another machine; answers ``says`` (or raises it)."""

    def __init__(self, says=THANKS):
        self.says, self.calls = says, []
        self.upstream_url = "http://main.test:8088"
        self.worker_clients = [{"url": "http://worker.test:8088"}]

    async def chat_completion(self, payload, **kw):
        self.calls.append((payload, kw))
        if isinstance(self.says, Exception):
            raise self.says
        if self.says == "hang":
            await asyncio.sleep(30)
        return {"choices": [{"message": {"content": self.says}}]}


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    C.BREAKER.reset()
    for k in ("GHOST_INTENT", "GHOST_INTENT_MOOD", "GHOST_INTENT_REGISTER", "GHOST_INTENT_MEMBERS", "GHOST_INTENT_JUDGE",
              "GHOST_INTENT_CHARACTER", C.ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GHOST_INTENT", "1")
    yield
    C.BREAKER.reset()


@pytest.fixture
def llm():
    return FakeLLM()


def _model(tmp_path):
    from ghost_agent.selfhood import SelfModel
    return SelfModel(tmp_path / "selfhood")


# ── the prompt and its line ─────────────────────────────────────────────────

def test_the_prompt_names_every_field_and_every_word_it_may_hold():
    """A word the code knows and the prompt does not ask for can never come; one only the prompt has is refused."""
    form = R.PROMPT.splitlines()[1]
    assert re.findall(r"(\w+)=<", form) == list(R.FIELDS)
    for field, words in R.FIELDS.items():
        said = next(x for x in R.PROMPT.splitlines() if x.startswith(field + ":"))
        if field in ("intent", "feeling"):
            assert tuple(re.findall(r"[a-z]+", said.split(":", 1)[1].split(".")[0])) == words
        elif field == "toward":
            assert all(re.search(rf"\b{w}\b", said) for w in words)


def test_every_example_of_the_prompt_is_a_line_the_code_reads():
    examples = re.findall(r'^".*" -> (.*)$', R.PROMPT, re.M)
    assert len(examples) == 5
    for x in examples:
        assert " ".join(f"{k}={v}" for k, v in R.parse(x).items()) == x


@pytest.mark.parametrize("said,want", [
    (THANKS, {"intent": "thanks", "badnews": "no", "urgent": "no", "toward": "pleased", "feeling": "grateful"}),
    ("  Intent=Thanks, badnews=no, urgent=no, toward=pleased, feeling=grateful.\n", "same"),
    ("Answer: " + THANKS, "same"),
    (THANKS.replace("urgent=no", "urgent=no urgent=no"), "same"),                 # seen live: a field said twice
    ("intent=thanks toward=pleased feeling=grateful", "same"),                    # seen live: fields left out
    ("toward=pleased feeling=grateful", None), ("", None), (None, None), (5, None), ("thanks", None),
    (THANKS.replace("urgent=no", "urgent=no urgent=yes"), None),                   # … twice, and not the same
    (THANKS.replace("intent=thanks", "intent=rant"), None),
    ("`" + THANKS + "`", "same"), (THANKS.replace("badnews=no", "badnews=none"), "same"),
])
def test_the_line_is_read_or_refused_whole(said, want):
    assert R.parse(said) == (R.parse(THANKS) if want == "same" else want)


def test_a_word_of_the_models_own_is_nothing_said():
    assert R.parse(THANKS.replace("toward=pleased", "toward=neutral"))["toward"] == "none"
    assert R.parse(line(urgent="maybe"))["urgent"] == "no"
    assert R.parse(line("confiding", badnews="yes", feeling="surprised"))["feeling"] == "none"


@pytest.mark.parametrize("kw,label,emotions", [
    (dict(), "neutral", {"neutral"}),
    (dict(intent="thanks", toward="pleased", feeling="grateful"), "positive", {"gratitude"}),
    (dict(toward="pleased"), "positive", {"admiration"}),                # praise without a feeling still counts as warm
    (dict(feeling="happy"), "positive", {"joy"}), (dict(feeling="proud"), "positive", {"pride"}),
    (dict(feeling="amused"), "positive", {"amusement"}),
    (dict(badnews="yes", feeling="sad"), "negative", {"sadness"}),
    (dict(badnews="yes"), "negative", {"sadness"}), (dict(badnews="yes", feeling="tired"), "negative", {"sadness"}),
    (dict(feeling="worried"), "negative", {"nervousness"}), (dict(feeling="tired"), "neutral", {"neutral"}),
    (dict(feeling="confused"), "neutral", {"confusion"}),
    # annoyed with their own things is not annoyed with the agent …
    (dict(feeling="frustrated"), "negative", {"frustration"}), (dict(feeling="angry"), "negative", {"frustration"}),
    # … and with the agent it is
    (dict(toward="displeased"), "negative", {"annoyance"}),
    (dict(toward="displeased", feeling="frustrated"), "negative", {"annoyance"}),
    (dict(toward="displeased", feeling="angry"), "negative", {"anger"}),
    # bad news told with thanks, or with a laugh: both sides are kept, the tone is the news
    (dict(badnews="yes", toward="pleased", feeling="sad"), "negative", {"sadness", "gratitude"}),
    (dict(badnews="yes", feeling="amused"), "negative", {"amusement", "sadness"}),
])
def test_what_a_line_says_about_the_tone(kw, label, emotions):
    got = read(**kw)
    assert (got["label"], set(got["emotions"])) == (label, emotions)


@pytest.mark.parametrize("feeling", R.FEELINGS)
@pytest.mark.parametrize("toward", R.TOWARD)
@pytest.mark.parametrize("badnews", ["yes", "no"])
def test_only_displeasure_with_the_agent_is_cold_and_every_tone_has_a_feeling_behind_it(feeling, toward, badnews):
    """Every line there is: the mood refuses a tone with nothing on its side, so a tone without one would be lost."""
    got = read(feeling=feeling, toward=toward, badnews=badnews)
    assert bool(set(got["emotions"]) & M.SENTIMENT_COLD) is (toward == "displeased")
    assert (M.sentiment_event(got["label"], got["score"], got["emotions"]) is None) is (got["label"] == "neutral")


@pytest.mark.parametrize("word", R.INTENTS)
def test_every_intent_is_one_the_effects_know(word):
    got = read(intent=word, urgent="yes")
    assert I.top(got) == ("reply" if word == "chat" else word) and I.top(got) in I.LABELS and I.urgent(got)
    assert not I.urgent(read(intent=word))


def test_a_long_message_keeps_its_start_and_its_end():
    text = "start " + "x" * 5000 + " and that is why I am asking"
    said = R.messages(text)[1]["content"]
    assert said.startswith("MESSAGE:\nstart ") and said.endswith("that is why I am asking")
    assert len(said) < R.MAX_CHARS + 20 and R.messages("short")[1]["content"] == "MESSAGE:\nshort"


# ── the call ────────────────────────────────────────────────────────────────

async def test_the_call_is_small_has_no_thinking_and_carries_the_message_alone(llm):
    from ghost_agent.core.model_profile import no_think_kwargs
    got = await C.classify("thanks, that worked", llm=llm)
    assert got["label"] == "positive" and got["intent"] == {"thanks": 1.0} and C.BREAKER.scored == 1
    (payload, kw), = llm.calls
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    assert payload["messages"][1]["content"] == "MESSAGE:\nthanks, that worked"
    assert payload["temperature"] == 0.0 and payload["max_tokens"] == R.MAX_TOKENS
    assert payload["chat_template_kwargs"] == no_think_kwargs()
    assert kw["use_worker"] is True and kw["off_main_only"] is True and kw["is_background"] is True


async def test_on_the_main_server_the_call_does_not_wait_for_the_reply(llm, monkeypatch):
    """A background call to a pool on the main server waits for the request to end; the pitch waits for this one."""
    from ghost_agent.core import engine
    llm.worker_clients = [{"url": llm.upstream_url}]
    monkeypatch.setattr(engine, "is_splash", lambda: True)
    assert await C.classify("hi", llm=llm) is not None
    assert llm.calls[0][1]["is_background"] is False


@pytest.mark.parametrize("pool,splash,env,on", [
    ([{"url": "http://worker.test:8088"}], False, None, True),
    ([{"url": "http://main.test:8088"}], True, None, True),
    ([{"url": "http://main.test:8088"}], False, None, False),            # one slot: the call would wait for the reply
    ([], True, None, False), (None, True, None, False), ("mock", True, None, False),
    ([{"url": "http://worker.test:8088"}], False, "0", False), ([{"url": "http://worker.test:8088"}], False, "off", False),
])
async def test_when_messages_are_read(llm, monkeypatch, pool, splash, env, on):
    from ghost_agent.core import engine
    monkeypatch.setattr(engine, "is_splash", lambda: splash)
    llm.worker_clients = MagicMock() if pool == "mock" else pool
    if env is not None:
        monkeypatch.setenv(C.ENV, env)
    assert C.enabled(llm) is on
    assert (await C.classify("hi", llm=llm) is not None) is on and bool(llm.calls) is on
    assert (C.health_text(llm) is not None) is on
    assert C.enabled(None) is False


@pytest.mark.parametrize("says,why", [(RuntimeError("no: Elena's words"), "RuntimeError"), ("", "unreadable"),
                                      ("I think this person is happy", "unreadable")])
async def test_a_failed_call_is_no_answer_and_says_the_kind_only(llm, says, why):
    llm.says = says
    assert await C.classify("great", llm=llm) is None
    assert why in C.BREAKER.last_fail_why and "Elena" not in C.BREAKER.last_fail_why


@pytest.mark.parametrize("body", [None, {}, {"choices": []}, {"choices": [{}]}, {"choices": [{"message": {"content": None}}]}])
async def test_an_answer_of_another_shape_is_no_answer(llm, body):
    llm.chat_completion = AsyncMock(return_value=body)
    assert await C.classify("great", llm=llm) is None


async def test_a_hanging_call_is_cut(llm, monkeypatch):
    llm.says = "hang"
    monkeypatch.setattr(C, "TOTAL_TIMEOUT_S", 0.1)
    assert await asyncio.wait_for(C.classify("great", llm=llm), 5) is None
    assert "Timeout" in C.BREAKER.last_fail_why


async def test_three_failures_pause_the_asking_and_it_resumes_by_itself(llm, caplog):
    llm.says = RuntimeError("down")
    clock = [1000.0]
    now = lambda: clock[0]  # noqa: E731
    for _ in range(C.BREAKER_FAILS):
        assert await C.classify("great", llm=llm, now_fn=now) is None
    assert C.BREAKER.may_ask(now()) is False
    clock[0] += 10
    assert await C.classify("great", llm=llm, now_fn=now) is None and len(llm.calls) == C.BREAKER_FAILS
    assert "PAUSED" in C.health_text(llm, now_fn=now)
    clock[0] += C.BREAKER_PAUSE_S
    llm.says = THANKS
    assert await C.classify("great", llm=llm, now_fn=now) is not None and C.BREAKER.fails == 0


async def test_with_the_intent_off_the_reading_has_none(llm, monkeypatch):
    monkeypatch.setenv("GHOST_INTENT", "0")
    got = await C.classify("thanks", llm=llm)
    assert got["label"] == "positive" and "intent" not in got and "urgent" not in got


# ── whose words ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("content,text", [
    ("hi there", "hi there"),
    ([{"type": "text", "text": "look at this"}, {"type": "image_url", "image_url": {"url": "data:x"}}], "look at this"),
    (None, ""), (5, ""), ([{"type": "image_url"}], ""),
    # a channel member's row (the bot labels it) is never the owner's words
    ("[message from another channel member — not the owner; Kosmas]\nthis bot is useless", ""),
    ("  [message from the owner of this assistant]\nfine", ""),
    # the clients' notes are taken out
    ("thanks!\n\n[SYSTEM NOTE: The user attached a file named 'plan.pdf'. It has been uploaded to your sandbox. "
     "Use your file_system or knowledge_base tools to interact with it.]", "thanks!"),
    ("[SYSTEM NOTE: The user attached a file named 'big.mov' but it could NOT be ingested (too large or the "
     "fetch failed).]", ""),
    ("read this\n\n(File just uploaded to the sandbox: notes.txt)", "read this"),
    ("<@U0ABC123> perfect, ship it", "perfect, ship it"), ("<@U0ABC123|ghost>", "")])
def test_message_text(content, text):
    assert C.message_text(content) == text


@pytest.mark.parametrize("name", ["v1.].txt", "a.] b.].pdf", "x'.].png"])
def test_a_file_name_holding_dot_bracket_leaves_no_note_behind(name):
    for note in (f"[SYSTEM NOTE: The user attached a file named '{name}'. It has been uploaded to your sandbox. "
                 f"Use your file_system or knowledge_base tools to interact with it.]",
                 f"[SYSTEM NOTE: The user attached a file named '{name}'. If it is an image, inspect it with "
                 f"vision_analysis (target='{name}').]",
                 f"[SYSTEM NOTE: The user attached a file named '{name}' but it could NOT be ingested (too "
                 f"large or the fetch failed).]"):
        assert C.message_text(f"ok\n\n{note}") == "ok", note


# ── the journal row ─────────────────────────────────────────────────────────

async def test_a_read_message_writes_one_private_row(llm, tmp_path):
    assert await C.score_message("thanks, that worked", tmp_path, request_id="web-abc", llm=llm) is True
    path = tmp_path / C.JOURNAL_FILENAME
    assert path.stat().st_mode & 0o777 == 0o600
    (row,) = sentiment_rows(tmp_path)
    assert row["label"] == "positive" and row["request_id"] == "web-abc" and row["reader"] == "model"
    assert row["text"] == "thanks, that worked" and row["chars"] == 19 and row["ts"].endswith("+00:00")
    assert row["intent"] == {"thanks": 1.0} and row["emotions"] == {"gratitude": 1.0}


async def test_the_row_keeps_only_the_start_of_a_long_message(llm, tmp_path):
    await C.score_message("great " * 200, tmp_path, llm=llm)
    (row,) = sentiment_rows(tmp_path)
    assert len(row["text"]) == C.JOURNAL_TEXT_CHARS and row["chars"] == len(("great " * 200).strip())


async def test_nothing_to_read_or_nobody_to_ask_writes_no_row(llm, tmp_path):
    assert await C.score_message("   ", tmp_path, llm=llm) is False and llm.calls == []
    assert await C.score_message("great", tmp_path, llm=None) is False
    assert not (tmp_path / C.JOURNAL_FILENAME).exists()


async def test_a_full_journal_is_moved_aside_and_a_new_one_started(llm, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "JOURNAL_MAX_BYTES", 100)
    for _ in range(3):
        await C.score_message("thanks, that worked", tmp_path, llm=llm)
    assert (tmp_path / (C.JOURNAL_FILENAME + ".1")).exists() and 1 <= len(sentiment_rows(tmp_path)) < 3


async def test_an_unwritable_journal_never_raises(llm, tmp_path):
    (tmp_path / "file").write_text("")
    assert await C.score_message("great", tmp_path / "file" / "sub", llm=llm) is False


def test_journal_writers_take_turns(tmp_path):
    # fails if two writers can reach the size check at once (both moved the full file over ".1")
    done = threading.Event()
    with C._JOURNAL_LOCK:
        t = threading.Thread(target=lambda: (C._append(tmp_path / "j.jsonl", {"a": 1}), done.set()))
        t.start()
        assert not done.wait(0.3)
    assert done.wait(5)
    t.join()


# ── the mood: one tone per message ──────────────────────────────────────────

@pytest.mark.parametrize("says,text,dp,cause", [
    (THANKS, "that is exactly what Elena needed", M.EV_SENTIMENT_POSITIVE[0], "the owner's message sounded upbeat"),
    (SAD, "my flight got cancelled", M.EV_SENTIMENT_NEGATIVE[0], "the owner's message sounded unhappy"),
    (line("venting", feeling="frustrated"), "what a week", M.EV_SENTIMENT_NEGATIVE[0],
     "the owner's message sounded unhappy"),
    (line("advice"), "which of the two?", I.EV_ASKED[0], I.CAUSE_ASKED),
    (line("confiding"), "between us, I applied elsewhere", I.EV_CONFIDED[0], I.CAUSE_CONFIDED),
    (line("banter"), "race you to it", I.EV_BANTER[0], I.CAUSE_BANTER),
    (PLAIN, "what time is it in Kos?", 0.0, None), (line("instruction"), "list the files", 0.0, None),
])
async def test_what_a_message_does_to_the_mood(llm, tmp_path, says, text, dp, cause):
    llm.says = says
    sm = _model(tmp_path)
    assert await C.score_message(text, sm.root, self_model=sm, llm=llm) is True
    assert sm.mood().p == pytest.approx(dp)
    (row,) = sentiment_rows(sm.root)
    assert row["nudge"] == pytest.approx(dp)
    if cause:
        assert sm.mood().recent[-1]["cause"] == cause and sm.mood().recent[-1]["kind"] == M.KIND_SENTIMENT
        assert C.BREAKER.moved == 1
    else:
        assert row["held"] == "neutral" and C.BREAKER.moved == 0


async def test_thanks_about_trouble_lift_the_mood(llm, tmp_path):
    """The word rule this replaces held "thank you for catching that bug!" as possible sarcasm."""
    sm = _model(tmp_path)
    sm.note_owner_reaction(M.KIND_THUMB_DOWN, reply_id="web-prev")           # … and everything right after trouble
    before = sm.mood().p
    await C.score_message("thank you for catching that bug!", sm.root, self_model=sm, llm=llm, request_id="web-n")
    assert sm.mood().p > before and sentiment_rows(sm.root)[0]["held"] == ""


async def test_a_message_the_praise_check_counted_is_not_counted_twice(llm, tmp_path):
    sm = _model(tmp_path)
    for says in (THANKS, line("banter")):
        llm.says = says
        await C.score_message("haha thanks, perfect", sm.root, self_model=sm, praised=True, llm=llm)
    assert sm.mood().p == 0.0
    tone, joke = sentiment_rows(sm.root)
    assert tone["held"] == C.HELD_PRAISED and joke["intent_held"] == C.HELD_PRAISED


async def test_the_tone_and_the_intent_of_one_message_are_one_event(llm, tmp_path):
    llm.says = line("venting", badnews="yes", feeling="sad")
    sm = _model(tmp_path)
    await C.score_message("what an awful week", sm.root, self_model=sm, llm=llm, request_id="web-v")
    assert sm.mood().p == pytest.approx(M.EV_SENTIMENT_NEGATIVE[0])
    assert sentiment_rows(sm.root)[0]["intent_held"] == C.INTENT_HELD_TONE
    sm.note_owner_reaction(M.KIND_CORRECTION, request_id="web-v")            # … and one verdict with a correction
    assert sm.mood().p == pytest.approx(M.EV_CORRECTION[0])


async def test_the_tone_alone_takes_the_mood_no_further_than_its_share(llm, tmp_path):
    sm = _model(tmp_path)
    for _ in range(3):
        await C.score_message("finally got the promotion today!", sm.root, self_model=sm, llm=llm)
    assert sm.mood().p == pytest.approx(M.SENTIMENT_SHARE_MAX) and sm.mood().intensity == 0


@pytest.mark.parametrize("says", [SAD, line("advice")])                       # a tone's event, and an intent's
async def test_a_mood_the_owner_set_holds(llm, tmp_path, monkeypatch, says):
    llm.says = says
    key = "held" if says == SAD else "intent_held"
    sm = _model(tmp_path / "a")
    sm.state.set_owner_mood("calm", M.resolve_label("calm")[1], 1, now=dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5))
    before = sm.mood().p
    await C.score_message("the flight", sm.root, self_model=sm, llm=llm)
    assert sm.mood().p == before and sentiment_rows(sm.root)[0][key] == SelfStateThread.HELD_OWNER_HOLD
    # … and "neutral", said while the reading was on its way, is not undone by it
    sm = _model(tmp_path / "b")
    sm.state.nudge(-0.5, 0.2, "trouble", M.KIND_TURN)
    real = C.classify

    async def _slow(text, **kw):
        sm.state.reset_mood()
        return await real(text, **kw)
    monkeypatch.setattr(C, "classify", _slow)
    await C.score_message("be normal", sm.root, self_model=sm, llm=llm)
    assert sm.mood().neutral and sentiment_rows(sm.root)[0][key] == SelfStateThread.HELD_OWNER_LATER


async def test_without_a_mood_or_with_a_broken_one_the_reading_is_still_journalled(llm, tmp_path):
    class Broken:
        def note_owner_sentiment(self, *a, **k):
            raise RuntimeError("state file locked")
    for i, sm in enumerate((None, Broken())):
        for says, key in ((THANKS, "held"), (line("advice"), "intent_held")):
            llm.says = says
            root = tmp_path / f"{i}{key}"
            assert await C.score_message("great news today", root, self_model=sm, llm=llm) is True
            (row,) = sentiment_rows(root)
            assert row["nudge"] == 0.0 and row[key] == C.HELD_NO_MOOD


@pytest.mark.parametrize("env,held", [({"GHOST_INTENT": "journal"}, C.INTENT_HELD_JOURNAL),
                                      ({"GHOST_INTENT_MOOD": "0"}, C.INTENT_HELD_OFF)])
async def test_switched_off_the_intent_moves_nothing_and_says_so(llm, tmp_path, monkeypatch, env, held):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    llm.says = line("advice", feeling="worried").replace("feeling=worried", "feeling=confused")
    sm = _model(tmp_path)
    await C.score_message("which one should I take?", sm.root, self_model=sm, llm=llm, register_audience="owner")
    (row,) = sentiment_rows(sm.root)
    assert sm.mood().p == 0.0 and (row["intent_effect"], row["intent_held"]) == (I.CAUSE_ASKED, held)
    assert row["register"] == "patient"


def test_the_switches(monkeypatch):
    assert I.acts("mood") and I.acts("register") and not I.acts("members") and not I.acts("nonsense")
    monkeypatch.setenv("GHOST_INTENT_MOOD", "0")
    assert not I.acts("mood") and I.acts("judge")
    monkeypatch.setenv("GHOST_INTENT", "garbage")          # unreadable: the safe default
    assert I.mode() == "journal" and not I.acts("judge") and I.would("judge") and not I.would("members")


def test_every_intent_has_a_decided_outcome():
    assert set(I.MOOD_OUTCOMES) == set(I.REGISTER_OUTCOMES) == set(I.LABELS) == {
        "reply" if w == "chat" else w for w in R.INTENTS}
    assert I.EVENT_CAUSES == set(I.CAUSE_SHORT) == set(I._EVENTS) == {c for c in I.MOOD_OUTCOMES.values() if c}
    for lab in I.LABELS:
        ev, why = I.mood_event({"intent": {lab: 1.0}})
        assert (ev.cause if ev else None) == I.MOOD_OUTCOMES[lab] and why == ("" if ev else I.WHY_NO_EFFECT)


@pytest.mark.parametrize("lab,tone,moves", [("banter", "negative", False), ("venting", "positive", False),
                                            ("banter", "positive", True), ("venting", "negative", True),
                                            ("advice", "negative", True), ("confiding", "negative", True)])
def test_a_joke_under_an_unhappy_tone_is_not_believed(lab, tone, moves):
    ev, why = I.mood_event({"intent": {lab: 1.0}, "label": tone})
    assert bool(ev) is moves and why == ("" if moves else I.WHY_TONE_AGAINST)


@pytest.mark.parametrize("bad", [None, 5, {}, {"intent": None}, {"intent": {}}, {"intent": {"rant": 1.0}},
                                 {"intent": {"advice": "1"}}, {"intent": {"advice": True}}, {"intent": {"advice": 1.2}},
                                 {"intent": {"advice": float("nan")}}, {"intent": {"advice": 10 ** 400}},
                                 {"intent": {"advice": 0.49}}])
def test_a_damaged_reading_is_none(bad):
    """A journal row is read back too: nothing in it is trusted."""
    assert I.top(bad) == "" and I.mood_event(bad)[0] is None and I.may_correct(bad) is False
    assert I.register(bad, audience="owner", text="hi") == ("", "") and I.line_part(bad) == ""


# ── the reply's pitch ───────────────────────────────────────────────────────

@pytest.mark.parametrize("kw,text,key", [
    (dict(intent="instruction"), "restart the server", "brief"),
    (dict(intent="instruction"), "write 300 words about Kos", ""),                       # §5BH: a text was asked for
    (dict(intent="instruction"), "explain the failure", ""),
    (dict(intent="instruction", feeling="frustrated"), "just fix it", ""),               # no "brief" to somebody upset
    (dict(intent="instruction", urgent="yes"), "restart it", "urgent"),                  # brief is never said beside another
    (dict(intent="question"), "what time is it?", ""),
    (dict(intent="question", feeling="confused"), "what does this even mean?", "patient"),
    (dict(intent="question", urgent="yes", feeling="confused"), "what now?", "urgent+patient"),
    (dict(intent="advice"), "red or blue?", ""), (dict(intent="advice", feeling="worried"), "am I right?", "patient+acknowledge"),
    (dict(intent="confiding", badnews="yes", feeling="sad"), "Bruno is ill", "acknowledge"),
    (dict(intent="confiding"), "I like the sea", ""),
    (dict(intent="venting", feeling="frustrated"), "what a week", "acknowledge"),
    (dict(intent="confiding", badnews="yes", urgent="yes"), "Bruno is ill, help", "urgent"),
    # bad news in a message that is something else
    (dict(intent="chat", badnews="yes"), "I did not sleep", "acknowledge"),
    (dict(intent="instruction", badnews="yes"), "the site is down, restart it", ""),
    (dict(intent="question", badnews="yes"), "the site is down, why?", ""),
    (dict(intent="correcting", badnews="yes", toward="displeased"), "no", ""),
    (dict(intent="chat", badnews="yes", feeling="amused"), "lol I fell in the pool", ""),  # humour, not bad news
    (dict(intent="chat", toward="displeased"), "useless", ""),                           # annoyance is not their news
    (dict(intent="banter", feeling="amused"), "race you", "joke"), (dict(intent="banter"), "race you", "joke"),
    (dict(intent="banter", toward="displeased"), "great, you broke it again", ""),
    (dict(intent="thanks", toward="pleased"), "cheers", ""), (dict(intent="greeting"), "hi", ""),
])
def test_the_pitch(kw, text, key):
    got, said = I.register(read(**kw), audience="owner", humour=0, text=text)
    assert got == key and bool(said) is bool(key)
    assert [k for k in I.CLAUSES if k in got.split("+")] == [k for k in got.split("+") if k]


def test_only_the_combinations_meant_can_occur():
    seen = {I.register(read(intent=i, badnews=b, urgent=u, toward=t, feeling=f), audience="owner", humour=0, text="do it")[0]
            for i in R.INTENTS for b in ("yes", "no") for u in ("yes", "no") for t in R.TOWARD for f in R.FEELINGS}
    assert seen == {"", *I.CLAUSES, "urgent+patient", "urgent+joke", "patient+acknowledge"}


@pytest.mark.parametrize("humour,offered", [
    (None, True), (0, True), (2, True), (1, True), (-1, False), (-2, False),
    (float("nan"), False), (True, False), ("1", False), (1.0, False), (3, False), (-3, False)])
def test_the_joke_needs_a_real_humour_dial_or_none(humour, offered):
    got = read(intent="banter")
    assert (I.register(got, audience="owner", humour=humour)[0] == "joke") is offered
    assert I.register(got, audience="others", humour=humour)[0] == "joke"
    assert I.register(got, audience="slack", humour=None) == ("", "")


def test_the_pitch_keeps_the_work_and_says_no_number():
    for kw in (dict(intent="instruction", urgent="yes"), dict(intent="banter"), dict(intent="venting", feeling="sad")):
        said = I.register(read(**kw), audience="owner", text="x")[1].lower()
        assert re.search(r"\bthe same facts, checks, tool use\b", said) and not re.search(r"[0-9%]", said)
        assert not re.search(r"\b(skip|omit|drop|fewer|less|classifier|model|intent|sentiment|emotion)\b", said), said


async def test_the_row_says_what_the_reply_heard(llm, tmp_path, monkeypatch):
    from ghost_agent.selfhood import character as CH
    monkeypatch.setattr(CH, "dials", lambda home: {"warmth": 0, "humour": -1, "directness": 0})
    monkeypatch.setattr(CH, "enabled", lambda: True)
    llm.says = line("banter")

    async def key(name, **kw):
        sm = _model(tmp_path / name)
        await C.score_message("race you", sm.root, self_model=sm, llm=llm, **kw)
        return sentiment_rows(sm.root)[0]["register"]
    assert await key("a", register_audience="owner") == ""                      # the owner's humour dial says no joke
    assert await key("b", register_audience="public") == "joke"
    assert await key("c", register_audience="owner", register_humour=None) == "joke"
    assert await key("d") == ""                                                # nobody said who hears it
    monkeypatch.setenv("GHOST_INTENT_REGISTER", "0")
    assert await key("e", register_audience="public") == ""


async def test_a_queued_message_keeps_the_requests_own_reading(llm, tmp_path):
    sm = _model(tmp_path)
    C.expect_reading("web-q")
    llm.says = line("venting", feeling="sad")
    await C.score_message("this week has been awful", sm.root, self_model=sm, request_id="web-q", llm=llm)
    llm.says = line("banter")
    await C.score_message("anyway", sm.root, self_model=sm, request_id="web-q", llm=llm)
    assert (await C.reading_for("web-q", part="all"))["intent"] == {"venting": 1.0}
    assert [r["intent_effect"] for r in sentiment_rows(sm.root)] == [I.CAUSE_VENTED, I.CAUSE_BANTER]


async def test_a_failed_reading_lets_the_reply_go_at_once(llm, tmp_path):
    llm.says = RuntimeError("down")
    C.expect_reading("web-f")
    await C.score_message("hello", tmp_path, request_id="web-f", llm=llm)
    assert await asyncio.wait_for(C.reading_for("web-f", wait_s=30, part="all"), 1.0) is None


async def test_a_late_reading_says_its_pitch_was_not_offered(llm, tmp_path):
    for rid, late in (("web-late", True), ("web-intime", False)):
        C.expect_reading(rid)
        if late:
            C.note_reply_stopped_waiting(rid)
        llm.says = line("instruction")
        await C.score_message("list the files", tmp_path / rid, request_id=rid, llm=llm, register_audience="owner")
        assert sentiment_rows(tmp_path / rid)[0].get("register_late", False) is late
    C.note_reply_stopped_waiting("web-unknown")
    assert not C._reply_stopped_waiting("web-unknown")                            # nothing kept for an id it does not hold


# ── read for the reply only (a probe; a member, once allowed) ───────────────

async def test_read_only_keeps_the_reading_and_writes_nothing(llm, tmp_path, monkeypatch):
    from ghost_agent.utils import logging as L
    lines = []
    monkeypatch.setattr(L, "pretty_log", lambda title, content=None, icon="", **kw: lines.append(content))
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    llm.says = line("instruction", urgent="yes")
    C.expect_reading("probe-1")
    assert await C.read_only("make Elena's chart bigger", request_id="probe-1", llm=llm) is True
    assert (await C.reading_for("probe-1", part="all"))["intent"] == {"instruction": 1.0}
    assert not [f for f in tmp_path.rglob("*") if f.is_file()]
    assert lines == ["read for the reply only: neutral · intent: instruction, urgent · nothing kept"]


@pytest.mark.parametrize("env,role", [({"GHOST_INTENT": "journal"}, ""), ({"GHOST_INTENT_REGISTER": "0"}, ""), ({}, "member")])
async def test_read_only_asks_nothing_when_nobody_may_hear_it(llm, monkeypatch, env, role):
    """… above all a member's words, which are not read until the operator says so."""
    from ghost_agent.utils.logging import request_id_context, requester_role_context
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    t1, t2 = requester_role_context.set(role), request_id_context.set("slack-m")
    try:
        C.expect_reading("slack-m")
        assert await C.read_only("make the chart bigger", request_id="slack-m", llm=llm) is False and llm.calls == []
        assert await asyncio.wait_for(C.reading_for("slack-m", wait_s=30, part="all"), 1.0) is None
        if role:
            monkeypatch.setenv("GHOST_INTENT_MEMBERS", "1")
            assert await C.read_only("make the chart bigger", request_id="slack-m", llm=llm) is True
    finally:
        requester_role_context.reset(t1)
        request_id_context.reset(t2)


async def test_a_forgotten_reading_is_not_kept_when_it_lands():
    C.expect_reading("probe-3")
    C.forget_reading("probe-3")
    C._note_reading("probe-3", {"joy": 0.9}, reading=read(feeling="happy"))
    assert "probe-3" not in C._READINGS


# ── the correction judge's gate ─────────────────────────────────────────────

@pytest.mark.parametrize("word", R.INTENTS)
def test_the_judge_sees_every_message_but_plain_thanks_and_greetings(word):
    assert I.may_correct(read(intent=word)) is (word not in ("thanks", "greeting"))
    assert I.may_correct(read(intent=word, toward="displeased")) is True       # "thanks for breaking the build again"


def _judge_agent(answer):
    from ghost_agent.core.agent import GhostAgent
    agent = SimpleNamespace(context=SimpleNamespace(verifier=SimpleNamespace(
        llm_client=object(), _call_llm=AsyncMock(return_value={"corrects": answer}))))
    agent._message_may_correct = lambda: GhostAgent._message_may_correct(agent)
    agent._prior_exchange = GhostAgent._prior_exchange
    return agent, lambda text, msgs: GhostAgent._adjudicate_correction(agent, msgs, text)


@pytest.mark.parametrize("says,env,asked", [
    (line("chat"), {}, True), (line("question"), {}, True), (THANKS, {}, False), (None, {}, False),
    (line("chat"), {"GHOST_INTENT_JUDGE": "0"}, False), (line("chat"), {"GHOST_INTENT": "journal"}, False)])
async def test_a_message_that_opens_like_nothing_reaches_the_judge(monkeypatch, says, env, asked):
    """"the dashboard is still empty" has no correction phrase: the reading lets it in, and the judge rules."""
    from ghost_agent.utils.logging import request_id_context
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    agent, ask = _judge_agent(True)
    msgs = [{"role": "user", "content": "fill Elena's dashboard"}, {"role": "assistant", "content": "Done, it shows 12 rows."}]
    tok = request_id_context.set("web-j")
    try:
        C.forget_reading("web-j")
        if says is not None:
            C.expect_reading("web-j")
            C._note_reading("web-j", None, reading=R.as_answer(R.parse(says)))
        assert (await ask("the dashboard is still empty", msgs)) is (True if asked else None)
        assert agent.context.verifier._call_llm.await_count == int(asked)
        # a correction phrase needs no reading
        assert await ask("no, that's wrong", msgs) is True
    finally:
        request_id_context.reset(tok)
        C.forget_reading("web-j")


@pytest.mark.parametrize("says,text,answer,moved", [
    (line("chat"), "the dashboard is still empty", True, "maybe"),                         # the judge alone
    (line("chat", toward="displeased"), "the dashboard is still empty", True, "corrected"),
    (line("correcting"), "it was Kos, and it shows Lyon", True, "corrected"),
    (line("chat"), "no, that's wrong", True, "corrected"),                                # a correcting phrase
    (line("chat", toward="displeased"), "the dashboard is still empty", False, "")])
async def test_a_correction_only_the_judge_saw_is_a_small_tone(monkeypatch, tmp_path, caplog, says, text, answer, moved):
    """Fails where one wrong yes of the judge put the agent in a bad mood (-0.27 where a mood needs 0.20)."""
    import logging
    from ghost_agent.core import agent as A
    from ghost_agent.utils.logging import request_id_context
    agent, ask = _judge_agent(answer)
    sm = _model(tmp_path)
    G = A.GhostAgent
    monkeypatch.setattr(A, "mood_moves_on_this_request", lambda ctx: True)
    monkeypatch.setattr(A, "_mood_model", lambda ctx: sm)
    agent._prior_turn_changed_mid_turn = lambda m: False
    agent._adjudicate_correction = lambda m, t: G._adjudicate_correction(agent, m, t)
    agent._correction_has_a_second_sign = lambda m, t: G._correction_has_a_second_sign(agent, m, t)
    agent._mood_owner_reaction = lambda kind: G._mood_owner_reaction(agent, kind)
    agent._mood_maybe_corrected = lambda: G._mood_maybe_corrected(agent)
    agent._maybe_promote_prior_turn_via_user_correction = lambda *a, **k: None
    msgs = [{"role": "user", "content": "fill Elena's dashboard"}, {"role": "assistant", "content": "Done, it shows 12 rows."}]
    caplog.set_level(logging.DEBUG, logger="GhostAgent")
    tok = request_id_context.set("web-j2")
    try:
        C.expect_reading("web-j2")
        C._note_reading("web-j2", None, reading=R.as_answer(R.parse(says)))
        await G._promote_prior_turn_after_judge(agent, msgs, text)
    finally:
        request_id_context.reset(tok)
        C.forget_reading("web-j2")
    p = sm.mood().p
    if moved == "corrected":
        assert p <= M.EV_CORRECTION[0] * 0.5
    else:
        assert p == pytest.approx(M.EV_SENTIMENT_NEGATIVE[0] if moved else 0.0, abs=1e-3) and sm.mood().intensity == 0
    # a no never prints the owner's words
    ruled = [r.getMessage() for r in caplog.records if "contradicts=" in r.getMessage()]
    assert len(ruled) == 1 and (text in ruled[0]) is answer


def test_a_message_that_is_not_the_owners_moves_nothing(monkeypatch, tmp_path):
    from ghost_agent.core import agent as A
    sm = _model(tmp_path)
    monkeypatch.setattr(A, "mood_moves_on_this_request", lambda ctx: False)
    monkeypatch.setattr(A, "_mood_model", lambda ctx: sm)
    A.GhostAgent._mood_maybe_corrected(SimpleNamespace(context=None))
    assert sm.mood().p == 0.0


def test_a_maybe_is_no_second_tone_of_the_day():
    from ghost_agent.selfhood import days as D
    assert D._is_intent_cause(M.maybe_corrected_event().cause) and not D._is_intent_cause("the owner's message sounded unhappy")


def test_the_old_rows_that_were_doubted_are_not_counted(tmp_path):
    """Fails where the day of the change counted "delete the failed jobs" of the classifiers as an unhappy message."""
    from ghost_agent.selfhood import days as D
    for held in ("upbeat words about trouble (it may be sarcasm)", "the wording of a task, not a feeling"):
        for key in ("held", "intent_held"):
            old = {"label": "negative", "text": "delete the failed jobs", key: held}
            assert D._said_row(old) is None
            assert D._said_row({**old, "reader": C.READER}) == (False, True)
    assert D._said_row({"label": "negative", "text": "x", "held": "neutral"}) == (False, True)
    home = tmp_path
    (home / D.SELFHOOD_REL).mkdir(parents=True)
    row = {"ts": "2026-11-13T09:00:00+00:00", "label": "negative", "emotions": {"annoyance": 0.9}, "text": "kill the jobs",
           "intent": {"instruction": 1.0}, "held": held}
    day = dt.date(2026, 11, 13)
    (home / D.SELFHOOD_REL / C.JOURNAL_FILENAME).write_text(json.dumps(row) + "\n")
    assert D.owner_tones(home, day, tz=dt.timezone.utc) == (0, 0, 0, 0)
    assert D.owner_intents(home, day, tz=dt.timezone.utc) is None


def test_a_message_the_reading_let_in_never_relabels_the_turn():
    from ghost_agent.distill.user_correction import classify_user_correction
    got = classify_user_correction(prev_user_request="fill Elena's dashboard", prev_assistant_response="Done, it shows 12 rows.",
                                   current_user_text="the dashboard is still empty", contradicts=True)
    assert got.is_correction is False


def test_the_judge_is_told_that_fixing_ones_own_words_is_no_correction():
    from ghost_agent.distill.user_correction import adjudication_prompt
    said = adjudication_prompt(prev_user_request="call Hana", prev_assistant_response="Calling Hana.",
                               current_user_text="I meant Anna")
    rules = said[said.index("It is NOT a correction"):said.index("PREVIOUS USER REQUEST")]
    assert "fixing their OWN words" in rules and "assistant misread it, it IS a correction\n\n" in rules


# ── the day's counts ────────────────────────────────────────────────────────

_DAY = dt.date(2026, 11, 20)


def _rows(tmp_path, *kws):
    root = tmp_path / "system" / "selfhood"
    root.mkdir(parents=True, exist_ok=True)
    with open(root / C.JOURNAL_FILENAME, "w") as f:
        for i, kw in enumerate(kws):
            text = kw.pop("text", "")
            f.write(json.dumps({"ts": f"2026-11-20T12:{i:02d}:00+00:00", "text": text, **read(**kw)}) + "\n")


def test_a_days_counts(tmp_path):
    """The counts of a fixed table, pinned to the rules' versions: change one without the other and this fails."""
    from ghost_agent.selfhood import days as D
    _rows(tmp_path, dict(intent="thanks", toward="pleased", feeling="grateful"),
          dict(intent="chat", badnews="yes", toward="pleased", feeling="sad"),       # sad, and warm to the agent: thanks
          dict(intent="chat", badnews="yes", text="thanks, perfect"),                # … said in words: thanks
          dict(intent="chat", toward="displeased"), dict(intent="banter"), dict(intent="confiding"),
          dict(intent="question", urgent="yes"), dict(intent="venting", feeling="frustrated"), dict(intent="instruction"))
    tz = dt.timezone.utc
    got = D.owner_intents(tmp_path, _DAY, tz=tz)
    counts = got.pop("intent")
    assert got == {"intent_rated": 9, "urgent": 1, "talk_readable": 9, "talk_read": 9, "talk_emotions": 9, "talk_warm": 4,
                   "talk_thanks": 3, "talk_cold": 1, "talk_banter": 1, "talk_version": 3}
    assert {k: v for k, v in counts.items() if v} == {"thanks": 1, "reply": 3, "banter": 1, "confiding": 1, "question": 1,
                                                     "venting": 1, "instruction": 1} and set(counts) == set(I.LABELS)
    assert D.owner_tones(tmp_path, _DAY, tz=tz) == (9, 2, 1, 2)
    assert D.owner_said(tmp_path, _DAY, tz=tz) == {"said_read": 9, "said_upbeat": 3, "said_unhappy": 1,
                                                  "said_version": D.SAID_COUNT_VERSION}


# ── what the log and the health check say ───────────────────────────────────

@pytest.mark.parametrize("says,kw,said", [
    (THANKS, {}, "positive · feeling: gratitude (counts as warm) · intent: thanks · mood nudged up +0.08"),
    (PLAIN, {}, "neutral · intent: question · mood unchanged: a neutral message"),
    (line("chat", toward="displeased"), {},
     "negative · feeling: annoyance (counts as annoyed) · intent: reply · mood nudged down −0.08"),
    (line("advice", urgent="yes"), {"register_audience": "owner"},
     "neutral · intent: advice, urgent · pitch: urgent · mood nudged up +0.02 (asked for my opinion)"),
    (THANKS, {"praised": True},
     "positive · feeling: gratitude (counts as warm) · intent: thanks · mood unchanged: the praise check counted it"),
])
async def test_the_one_line_of_a_message(llm, tmp_path, monkeypatch, says, kw, said):
    from ghost_agent.utils import logging as L
    out = []
    monkeypatch.setattr(L, "pretty_log", lambda title, content=None, icon="", **k: out.append((title, content, icon)))
    llm.says = says
    sm = _model(tmp_path)
    await C.score_message("Markos loved the new garden", sm.root, self_model=sm, llm=llm, **kw)
    assert out == [("Sentiment", said, "💗")]                                       # never the words


def test_a_failing_log_line_never_raises(monkeypatch):
    from ghost_agent.utils import logging as L
    monkeypatch.setattr(L, "pretty_log", MagicMock(side_effect=RuntimeError("stream closed")))
    C.log_rating(read(feeling="happy"))


def test_the_sentiment_icon_is_its_own_and_wide():
    from ghost_agent.utils.logging import Icons, _icon_display_width
    others = [v for k, v in vars(Icons).items() if k.isupper() and k != "SENTIMENT" and isinstance(v, str)]
    assert Icons.SENTIMENT == "💗" and Icons.SENTIMENT not in others and _icon_display_width(Icons.SENTIMENT) == 2


async def test_the_health_check_says_what_was_read(llm):
    from ghost_agent.tools import health_internals as H
    await C.classify("great", llm=llm)
    out = H._Parts()
    H._models(SimpleNamespace(llm_client=llm), out)
    assert any(p.startswith("message reading: 1 read since start, 0 moved the mood") for p in out.parts) and out.problems == []
    C.BREAKER.failed("ConnectError", C.BREAKER.last_ok + 30)
    assert "last call failed (ConnectError" in C.health_text(llm, now_fn=lambda: C.BREAKER.last_ok + 60)


# ── the hook in handle_chat: owner messages only, never in the reply's way ──

def _hooked_agent(monkeypatch, tmp_path, pool=True, score=None):
    from ghost_agent.selfhood import SelfModel
    from tests.test_requester_role import _marked_agent, _resp
    agent, ctx, _ = _marked_agent(monkeypatch, tmp_path)
    ctx.llm_client.chat_completion = AsyncMock(return_value=_resp("Here you go."))
    ctx.llm_client.upstream_url = "http://main.test:8088"
    ctx.llm_client.worker_clients = [{"url": "http://worker.test:8088"}] if pool else []
    ctx.self_model = SelfModel(tmp_path / "selfhood")
    seen = []

    async def _score(content, root, *, request_id="", llm=None, self_model=None, praised=None, **_kw):
        seen.append((content, Path(root), request_id, llm, self_model, praised))
        return True
    monkeypatch.setattr(C, "score_message", score or _score)
    return agent, ctx, seen


async def _chat(agent, text, rid, role="owner"):
    from tests.helpers import FakeBgTasks
    out = await asyncio.wait_for(agent.handle_chat({"messages": [{"role": "user", "content": text}]}, FakeBgTasks(),
                                                   request_id=rid, requester_role=role), 60)
    await asyncio.sleep(0)
    return str(out[0])


@pytest.mark.parametrize("text,praised", [("thanks, the garden plan for Elena is perfect", False), ("thanks, perfect", True)])
async def test_an_owner_message_is_read_in_the_background(monkeypatch, tmp_path, text, praised):
    agent, ctx, seen = _hooked_agent(monkeypatch, tmp_path)
    await _chat(agent, text, "web-5cc-owner")
    assert seen == [(text, ctx.self_model.root, "web-5cc-owner", ctx.llm_client, ctx.self_model, praised)]


@pytest.mark.parametrize("rid,role,pool", [("slack-5cc", "member", True), ("web-5cc", "owner", False)] + [
    (f"{k}-5cc", "owner", True) for k in ("probe", "sched", "sub", "sim", "job", "bench", "replay")])
async def test_nobody_elses_message_is_read(monkeypatch, tmp_path, rid, role, pool):
    agent, _, seen = _hooked_agent(monkeypatch, tmp_path, pool=pool)
    await _chat(agent, "thanks, that is perfect", rid, role)
    assert seen == []


async def test_the_reply_never_waits_for_the_mood_and_survives_a_failing_hook(monkeypatch, tmp_path):
    gate, started = asyncio.Event(), []

    async def _hanging(content, root, *, request_id="", **_kw):
        started.append(request_id)
        await gate.wait()
    agent, _, _ = _hooked_agent(monkeypatch, tmp_path, score=_hanging)
    assert "Here you go." in await _chat(agent, "thanks, that is perfect", "web-5cc-hang")
    assert started == ["web-5cc-hang"]
    gate.set()
    await asyncio.sleep(0)
    monkeypatch.setattr(C, "enabled", MagicMock(side_effect=RuntimeError("config read failed")))
    assert "Here you go." in await _chat(agent, "thanks", "web-5cc-boom")


# ── what the removed tests of the classifiers also covered (§5CD review) ────

def test_only_a_tone_is_taken_as_the_messages_event(tmp_path):
    sm = _model(tmp_path)
    got = sm.note_owner_sentiment("neutral", 0.0, request_id="r1", event=M.Event(0.3, 0.0, "x", M.KIND_THUMB_UP))
    assert got == (None, 0.0, sm.HELD_NOT_A_TONE) and sm.mood().p == 0.0


def test_the_late_marks_go_with_their_slots():
    C.note_reply_stopped_waiting("never-expected")
    assert "never-expected" not in C._LATE
    for i in range(C.READINGS_MAX * 2):
        C.expect_reading(f"web-leak-{i}")
        C.note_reply_stopped_waiting(f"web-leak-{i}")
    assert len(C._LATE) <= C.READINGS_MAX and set(C._LATE) <= set(C._READINGS)
    for rid in list(C._READINGS):
        C.forget_reading(rid)
    assert not C._LATE


@pytest.mark.parametrize("nudge,shown", [(0.02, "up +0.02"), (0.004, "up +0.004"), (-0.004, "down −0.004")])
def test_a_small_step_is_never_said_as_zero(nudge, shown):
    got = C.rating_line(read(intent="advice"), nudge, "neutral", intent_effect=I.CAUSE_ASKED, intent_held="")
    assert got.endswith(f" · mood nudged {shown} (asked for my opinion)")


def test_the_line_of_journal_mode_says_what_would_have_happened(monkeypatch):
    monkeypatch.setenv("GHOST_INTENT", "journal")
    got = C.rating_line(read(intent="advice"), 0.0, "neutral", intent_effect=I.CAUSE_ASKED,
                        intent_held=C.INTENT_HELD_JOURNAL, register="patient")
    assert " · pitch: patient (journal only) · " in got
    assert got.endswith("mood unchanged; intent would nudge up (+0.02 before caps, journal only)")


def test_switched_off_the_line_says_nothing_of_the_intent(monkeypatch):
    monkeypatch.setenv("GHOST_INTENT", "0")
    got = C.rating_line(read(intent="correcting", urgent="yes"), 0.0, "neutral", intent_effect=I.CAUSE_ASKED,
                        intent_held=C.INTENT_HELD_JOURNAL, register="urgent")
    assert got == "neutral · mood unchanged: a neutral message"


def test_a_reason_is_said_once():
    held = SelfStateThread.HELD_OWNER_HOLD
    got = C.rating_line(read(intent="venting", feeling="sad"), 0.0, held, intent_effect=I.CAUSE_VENTED, intent_held=held)
    assert got.count(held) == 1
    other = C.rating_line(read(intent="venting"), 0.0, "neutral", intent_effect=I.CAUSE_VENTED, intent_held=held)
    assert other.endswith(f"mood unchanged: a neutral message; intent held: {held}")


def test_the_intents_reason_is_what_happened_to_the_tone(tmp_path):
    sm = _model(tmp_path)
    sm.state.set_owner_mood("calm", M.resolve_label("calm")[1], 1,
                            now=dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5))
    got = C._feed(read(intent="venting", badnews="yes", feeling="sad"), sm, False)
    assert got["held"] == got["intent_held"] == SelfStateThread.HELD_OWNER_HOLD


def test_health_says_how_many_had_an_intent(llm):
    with C.BREAKER.lock:
        C.BREAKER.intents = 0
    assert "intent reading" not in C.health_text(llm)
    with C.BREAKER.lock:
        C.BREAKER.intents = 2
    assert ", 2 with an intent reading" in C.health_text(llm)
