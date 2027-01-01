"""§5CD: on the owner's bad news a bright mood steps back for that one reply."""
import asyncio
import time
from types import SimpleNamespace

import pytest

from ghost_agent.core import agent as A
from ghost_agent.selfhood import days as D
from ghost_agent.selfhood import intent as I
from ghost_agent.selfhood import mood as M
from ghost_agent.selfhood import reading as R
from ghost_agent.selfhood import sentiment as C
from tests.test_4tc_tone_line import _ctx as _mood_ctx
from tests.test_4tx_mood_review import _req

RID = "web-5cd-elena"
BACK = "but not for this reply"


def read(intent="confiding", badnews="yes", urgent="no", toward="none", feeling="sad"):
    return R.as_answer(R.parse(
        f"intent={intent} badnews={badnews} urgent={urgent} toward={toward} feeling={feeling}"))


def _ctx(tmp_path, label="cheerful", n=2, manner=""):
    return _mood_ctx(tmp_path, label, n, manner)


def _heard(bad=True, rid=RID, key="", audience="owner"):
    with A._MOOD_MEMO_LOCK:
        A._INTENT_REGISTER_BY_REQ[rid] = ("a line" if key else "", key, audience, time.monotonic(), bad)


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("GHOST_INTENT", "1")
    monkeypatch.delenv("GHOST_INTENT_MEMBERS", raising=False)
    yield
    with A._MOOD_MEMO_LOCK:
        for memo in (A._INTENT_REGISTER_BY_REQ, A._MOOD_TONE_BY_REQ, A._MOOD_HEARD_BY_CONV, A._MOOD_SHADE_BY_REQ,
                     A._BAD_NEWS_BY_CONV, A._INTENT_READ_ONLY_REQ):
            memo.clear()
    C.forget_reading(RID)


# ── which messages ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("says,bad", [
    (dict(), True),
    (dict(intent="instruction"), True),                                # "my cat died, move my meetings"
    (dict(intent="question", feeling="worried"), True),
    (dict(intent="instruction", urgent="yes", feeling="worried"), True),
    (dict(intent="confiding", urgent="yes"), True),
    (dict(intent="confiding", badnews="no", feeling="sad"), True),     # lonely tonight
    (dict(feeling="none"), True),
    (dict(toward="pleased", feeling="sad"), True),                     # sad, and thankful for the company
    (dict(intent="venting", badnews="no", toward="displeased", feeling="angry"), False),   # at the agent
    (dict(intent="correcting", toward="displeased", feeling="frustrated"), False),
    (dict(feeling="amused"), False),                                   # laughing about it
    (dict(intent="thanks", badnews="no", toward="pleased", feeling="grateful"), False),
    (dict(intent="question", badnews="no", feeling="none"), False),
])
def test_bad_news_is_read_from_the_message_and_not_from_the_pitch(says, bad):
    assert I.tells_bad_news(read(**says)) is bad


def test_no_reading_is_no_bad_news():
    assert not any(I.tells_bad_news(x) for x in (None, {}, "sad", {"label": "negative"}))


@pytest.mark.parametrize("says,back", [(dict(intent="instruction", urgent="yes"), True),
                                       (dict(intent="instruction", badnews="no", feeling="none"), False)])
async def test_the_request_path_keeps_it_beside_the_pitch(tmp_path, monkeypatch, says, back):
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(A, "_register_wait_s", lambda *a, **k: 0.5)
    with _req(rid=RID):
        C.expect_reading(RID)
        C._note_reading(RID, None, reading=read(**says))
        await A._intent_register_prepare(ctx, "my cat Miro died, move my meetings")
        assert (BACK in A._mood_tone_block(ctx)) is back


# ── the line ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("label", ["cheerful", "content", "curious"])
def test_a_bright_mood_steps_back(label):
    line = M.tone_line(label, 2, bad_news=True)
    assert line.startswith(f"YOUR MOOD RIGHT NOW: {label}, 2 of 3, {BACK}")
    for said in (f"Do not sound {label}", "do not mention your mood", "no jokes and no pep talk", "warm and gentle",
                 "in proportion", "Then whatever was asked, in full", M.WHY_OWNER, "the same facts, numbers, tool use"):
        assert said in line
    assert "Speak in that mood" not in line and "remark or two" not in line and "serious ones included" not in line
    assert M.tone_line(label, 2).endswith("serious ones included.") and "Speak in that mood" in M.tone_line(label, 2)


@pytest.mark.parametrize("label", ["calm", "down", "tired", "irritable", "restless", "bored"])
def test_the_other_moods_stay(label):
    assert M.tone_line(label, 2, bad_news=True) == M.tone_line(label, 2)


def test_a_manner_the_owner_set_stays_and_the_mood_goes():
    assert M.tone_line("cheerful", 2, "dry", 2, bad_news=True) == M.tone_line("neutral", 0, "dry", 2)
    assert M.tone_line("neutral", 0, bad_news=True) == ""


# ── the reply, and the next one ─────────────────────────────────────────────

def test_the_reply_to_bad_news_and_the_next_one(tmp_path):
    ctx = _ctx(tmp_path)
    _heard()
    with _req(rid=RID, conv="c-5cd"):
        block = A._mood_tone_block(ctx)
        assert BACK in block and block == A._mood_tone_block(ctx)          # the same bytes on every step
    assert A.mood_tone_heard(RID)["stepped_back"] is True
    # the mood comes back at another level than it left: still without a cheerful remark, on every step
    ctx.self_model.state.set_owner_mood("cheerful", M.resolve_label("cheerful")[1], 3)
    with _req(rid=RID + "-2", conv="c-5cd"):
        after = A._mood_tone_block(ctx)
        assert after == A._mood_tone_block(ctx)
        assert "Speak in that mood" in after and "3 of 3" in after and "do not announce it again" in after
        ctx.self_model.state.set_owner_mood("cheerful", M.resolve_label("cheerful")[1], 2)     # … nor when it moves
        assert "so no remark about it" in A._mood_tone_block(ctx)
    assert "stepped_back" not in A.mood_tone_heard(RID + "-2")
    with _req(rid=RID + "-3", conv="c-other"):
        assert "do not announce it again" not in A._mood_tone_block(ctx)


def test_only_the_next_reply_and_only_a_bright_mood_goes_unremarked(tmp_path):
    ctx = _ctx(tmp_path)

    def says(n, label, level, bad=False):
        ctx.self_model.state.set_owner_mood(label, M.resolve_label(label)[1], level)
        _heard(bad, rid=f"{RID}-{n}")
        with _req(rid=f"{RID}-{n}", conv="c-next"):
            return A._mood_tone_block(ctx)
    says(1, "cheerful", 2, bad=True)
    assert "with a remark or two" in says(2, "irritable", 2)               # another mood is said as ever
    assert "with a remark or two" in says(3, "content", 2)                 # … and the reply after the next
    says(4, "cheerful", 2, bad=True)
    A.forget_mood_heard("c-next")                                          # /clear
    assert "with a remark or two" in says(5, "cheerful", 2)


def test_a_mood_back_after_a_neutral_reply_to_bad_news_is_unremarked_too(tmp_path):
    ctx = _ctx(tmp_path)
    real = ctx.self_model.mood
    ctx.self_model.mood = lambda **k: SimpleNamespace(neutral=True, manner="", label="neutral", intensity=0)
    _heard()
    with _req(rid=RID, conv="c-n"):
        assert A._mood_tone_block(ctx) == ""
    ctx.self_model.mood = real
    with _req(rid=RID + "-2", conv="c-n"):
        assert "so no remark about it" in A._mood_tone_block(ctx)


@pytest.mark.parametrize("manner", ["sarcastic", "formal", "funny"])
def test_a_manner_heard_before_is_not_announced_again_to_bad_news(tmp_path, manner):
    ctx = _ctx(tmp_path, manner=manner)
    with _req(rid=RID + "-0", conv="c-m"):
        assert "already showed" not in A._mood_tone_block(ctx)
    _heard()
    with _req(rid=RID, conv="c-m"):
        block = A._mood_tone_block(ctx)
    assert "already showed earlier" in block and "YOUR MOOD" not in block and "remark or two" not in block


def test_a_manner_set_after_bad_news_is_not_called_already_shown(tmp_path):
    _heard()
    with _req(rid=RID, conv="c-new-manner"):
        assert BACK in A._mood_tone_block(_ctx(tmp_path / "a"))
    with _req(rid=RID + "-2", conv="c-new-manner"):
        assert "already showed" not in A._mood_tone_block(_ctx(tmp_path / "b", manner="sarcastic"))


def test_another_message_leaves_the_mood(tmp_path):
    ctx = _ctx(tmp_path)
    for key in ("", I.REG_JOKE, I.REG_ACKNOWLEDGE):
        _heard(False, key=key)
        with _req(rid=RID):
            assert BACK not in A._mood_tone_block(ctx)


@pytest.mark.parametrize("members", ["0", "1"])
@pytest.mark.parametrize("who,audience", [(dict(role="member"), "others"), (dict(surface="public"), "public"),
                                          (dict(role="member"), "owner"), (dict(surface="public"), "owner")])
def test_nobody_else_hears_the_owners_line(tmp_path, monkeypatch, who, audience, members):
    monkeypatch.setenv("GHOST_INTENT_MEMBERS", members)
    ctx = _ctx(tmp_path)
    _heard(audience=audience)
    with _req(rid=RID, **who):
        block = A._mood_tone_block(ctx)
        assert BACK not in block and M.WHY_OWNER not in block


def test_only_with_the_reading_acting(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    _heard()
    monkeypatch.setenv("GHOST_INTENT", "0")
    with _req(rid=RID):
        assert BACK not in A._mood_tone_block(ctx)


def test_no_pride_beside_bad_news_and_it_is_not_used_up(monkeypatch):
    took = []
    name = ["proud"]
    store = SimpleNamespace(take=lambda: took.append(1) or name[0], taken_at=lambda: "",
                            current=lambda: {"shade": name[0]})
    monkeypatch.setattr(A, "mood_tasks_done_so_far", lambda rid: 1)
    monkeypatch.setattr(A, "_mood_model", lambda c: SimpleNamespace(shade=store, may_shade_now=lambda: True))
    monkeypatch.setattr(A, "mood_moves_on_this_request", lambda c: True)
    ctx = SimpleNamespace()
    _heard()
    with _req(rid=RID):
        assert A._mood_shade_block(ctx) == "" and not took
    _heard(False)
    with _req(rid=RID):
        assert A._mood_shade_block(ctx) and took
    name[0] = "chastened"                                                  # the message also corrected a reply
    _heard(rid=RID + "-2")
    with _req(rid=RID + "-2"):
        assert A._mood_shade_block(ctx)


# ── whose reading it is ─────────────────────────────────────────────────────

async def test_a_message_sent_meanwhile_does_not_take_the_requests_reading(tmp_path, monkeypatch):
    async def classify(text, **k):
        return read(intent="thanks", badnews="no", toward="pleased", feeling="grateful")
    monkeypatch.setattr(C, "classify", classify)
    C.expect_reading(RID)
    await C.score_message("thanks a lot", tmp_path, request_id=RID, own=False)
    assert C._READINGS[RID] is C._PENDING
    await C.score_message("thanks a lot", tmp_path, request_id=RID)
    assert (await C.reading_for(RID, wait_s=0.0, part="all"))["intent"] == {"thanks": 1.0}


@pytest.mark.parametrize("queued", [True, False])
async def test_the_request_path_says_which_message_is_its_own(tmp_path, monkeypatch, queued):
    got = []

    async def score(content, root, **k):
        got.append(k.get("own", True))
    monkeypatch.setattr(C, "score_message", score)
    monkeypatch.setattr(C, "enabled", lambda llm: True)
    monkeypatch.setattr(A, "mood_moves_on_this_request", lambda c: True)
    ag = A.GhostAgent.__new__(A.GhostAgent)
    ag.context = _ctx(tmp_path)
    with _req(rid=RID, conv=f"c-own-{queued}"):
        ag._mood_read_owner_words("the table is still empty", queued=queued)
        await asyncio.sleep(0.02)
    assert got == [not queued]


async def test_a_message_sent_again_is_still_read_for_the_pitch(tmp_path, monkeypatch):
    """Sent while a turn ran, counted by the mood, then cut and sent again as a request of its own."""
    scored, read_ = [], []

    async def score(*a, **k):
        scored.append(1)

    async def read_only(content, **k):
        read_.append(content)
    monkeypatch.setattr(C, "score_message", score)
    monkeypatch.setattr(C, "read_only", read_only)
    monkeypatch.setattr(C, "enabled", lambda llm: True)
    monkeypatch.setattr(A, "mood_moves_on_this_request", lambda c: True)
    monkeypatch.setattr(A, "_mood_queued_read", lambda *a, **k: False)
    ag = A.GhostAgent.__new__(A.GhostAgent)
    ag.context = _ctx(tmp_path)
    with _req(rid=RID):
        ag._mood_read_owner_words("the chart is still blank")
        await asyncio.sleep(0.02)
        assert (scored, read_) == ([], ["the chart is still blank"])
        A.intent_register_end(RID, memo=False)                             # the judge may still wait for it
        assert RID in C._READINGS
        ag._mood_read_owner_words("the chart is still blank", queued=True)
        await asyncio.sleep(0.02)
    assert (scored, read_) == ([], ["the chart is still blank"])


async def test_the_judge_waits_as_long_as_the_reading_may_take(monkeypatch):
    waits = []

    async def reading_for(rid, *, wait_s=None, part=""):
        waits.append(wait_s)
    monkeypatch.setattr(C, "reading_for", reading_for)
    await A.GhostAgent.__new__(A.GhostAgent)._message_may_correct()
    assert waits and waits[0] > C.TOTAL_TIMEOUT_S


def test_thanks_beside_bad_news_count_as_warm():
    got = read(toward="pleased", feeling="sad")
    assert got["label"] == "negative" and got["emotions"] == {"sadness": 1.0, "gratitude": 1.0}
    assert D._said_row({**got, "text": "a hard day, good that you are here", "reader": "model"}) == (True, False)
