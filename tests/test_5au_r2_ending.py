"""§5AU round 2: who may read what the system writes when a request ends without its
answer, and what a waiting request, a client that stopped reading, and /clear wait for.
"""
import asyncio
import json
import time

import httpx
import pytest

import ghost_agent.core.agent as A
from ghost_agent.api import routes as R
from ghost_agent.utils.logging import reply_surface_context, requester_role_context
from tests._5ao_app import MEMBER, OWNER, PROBE
from tests.test_5au_ending import (DONE, Env, LONG, Q, REPORT_TURNS, _env, call, dies, frames, shown, sse, text,  # noqa: F401
                                   until)

PUBLIC = {**OWNER, "X-Ghost-Surface": "public"}
CANARY = "CANARYKOS77"          # stands in every tool result and every tool target
DRAFT = "DRAFTKOS88"            # stands in an answer the last checks never finished
READERS = {"owner": OWNER, "member": MEMBER, "public": PUBLIC}


async def tool(**k):
    return f"Page about replication {CANARY} for {k.get('query')}"


async def constant(**k):
    return "The same page, word for word, about replication slots."


async def failing(**k):
    return f"Error: no such host {CANARY}"


def http_error(code, body):
    req = httpx.Request("POST", "http://upstream.invalid")
    return httpx.HTTPStatusError("x", request=req, response=httpx.Response(code, text=body, request=req))


def searches(n, q="{i}"):
    return [call("web_search", {"query": f"{CANARY} " + q.format(i=i)}, f"c{i}") for i in range(n)]


NARRATION = frames(sse({"content": "Let me look at that."}), sse({}, "stop"))


def ending(*last, turns=None, tools=None, before=None, side=None, patch=None):
    def build(tmp):
        E = Env(tmp, list(before if before is not None else searches(1)) + list(last),
                {"web_search": tool, **(tools or {})})
        if turns:
            E.agent.max_turns_override = turns
        if side:
            async def again(p):
                return {"choices": [{"message": {"content": side}}]}
            E.llm.sidefn = again
        if patch:
            patch(E)
        return E
    return build


def _finalize_dies(E):
    E.agent._finalize_and_return = dies()


def _loop_dies(E):
    real, n = E.agent._turn_generate, []

    async def second(*a, **k):
        n.append(1)
        if len(n) == 2:
            raise KeyError("defect")
        return await real(*a, **k)
    E.agent._turn_generate = second


#: every way the SYSTEM words the end of a request that had already used tools
WORDED = {
    "server unreachable": ending(frames(exc=httpx.ConnectError("x"))),
    "server answers 500": ending(frames(exc=http_error(500, "boom"))),
    "server breaks oddly": ending(frames(exc=ValueError("x"))),
    "prompt too long, recovery fails": ending(frames(exc=http_error(400, "context too long")), patch=lambda E: setattr(
        E.llm, "sidefn", dies())),
    "empty replies": ending(*[frames(sse({}, "stop"))] * 4),
    "failure cap": ending(before=searches(12), tools={"web_search": failing}),
    "same call again and again": ending(before=searches(9, "same")),
    "no progress": ending(before=[call("file_system", {"operation": "list_files", "path": CANARY}, f"c{i}")
                                  for i in range(9)], tools={"file_system": constant}),
    "turn budget": ending(before=searches(3), turns=3),
    "report turn, no answer": ending(NARRATION, NARRATION, NARRATION, before=searches(REPORT_TURNS - 2),
                                     turns=REPORT_TURNS, side="Let me look at that."),
    "report turn, server down": ending(frames(exc=httpx.ConnectError("x")), before=searches(REPORT_TURNS - 2),
                                       turns=REPORT_TURNS),
    "defect in the loop": ending(text("never"), patch=_loop_dies),
    "defect after the answer": ending(text(f"The slot lags {DRAFT}."), patch=_finalize_dies),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("name", WORDED)
async def test_only_the_owner_reads_what_a_failed_request_did(name, stream, tmp_path):
    """World where it fails: the model server goes down and a member, or everybody in a
    public channel, reads the raw page, command output or file path the agent had read."""
    for who, headers in READERS.items():
        folder = tmp_path / who
        folder.mkdir()
        E = WORDED[name](folder)
        r = E.req(headers=headers, stream=stream)
        await r.task
        await E.settled()
        told = "\n".join(str(x) for x in shown(r))
        assert sum(shown(r)[i] != "" for i in (0, 2)), (name, who, "nothing was said")
        if name == "no progress" and who != "member":
            assert "I repeated the same" in told, told
        if who != "owner":
            assert CANARY not in told and DRAFT not in told, (name, who, told[-600:])


@pytest.fixture
def reader():
    """Sets who reads the reply, for the wordings that need no request."""
    toks = []

    def be(who):
        toks.append((requester_role_context, requester_role_context.set("member" if who == "member" else "owner")))
        toks.append((reply_surface_context, reply_surface_context.set("public" if who == "public" else "")))
    yield be
    for var, tok in reversed(toks):
        var.reset(tok)


def runs(*rows):
    from ghost_agent.tools.outcome import ToolOutcome
    out = []
    for name, args, body in rows:
        c = ToolOutcome(body)
        c.call_args = args
        out.append({"name": name, "content": c})
    return out


WORK = runs(("web_search", {"query": CANARY}, CANARY),
            ("file_system", {"operation": "write", "path": f"{CANARY}.md"}, f"SUCCESS: Wrote 12 chars to '{CANARY}.md'. "))
WORDINGS = {
    "evidence": lambda: A.evidence_digest(WORK, ask=CANARY),
    "steps": lambda: A.steps_done(WORK),
    "no answer": lambda: A._no_answer_fallback_reply(WORK, ask=CANARY, stopped_by=CANARY),
    "loop": lambda: A.cross_turn_loop_fallback(A._no_answer_fallback_reply(WORK, head_key="no_answer_loop")),
    "report loop": lambda: A.forced_final_loop_fallback(A._no_answer_fallback_reply(WORK)),
    "hard limit": lambda: A.cancel_note(f"{A.HARD_LIMIT_REASON} (1 h)", WORK, has_text=False),
    "refused write": lambda: A._dead_end_reply(f"Error: not allowed for {CANARY}"),
    "wall": lambda: A._wall_cap_note(f"refused: {CANARY}"),
    "dropped write": lambda: A._dropped_mutation_note(["file_system"], [f"{CANARY}.md"], [f"{CANARY}2.md"]),
}


@pytest.mark.parametrize("name", WORDINGS)
def test_each_wording_asks_who_reads_it(name, reader):
    """World where it fails: one of the system's own sentences names a file, a target or a
    refusal's text to a member, or no longer names it to the owner."""
    reader("owner")
    assert CANARY in WORDINGS[name]()
    for who in ("member", "public"):
        reader(who)
        said = WORDINGS[name]()
        assert not [w for w in (CANARY, "evidence", "gathered") if w in said], (who, said)


def test_the_plain_sentence_is_still_no_answer(reader):
    """World where it fails: a member's request that got no answer is booked as answered."""
    from ghost_agent.core.reply_shape_check import refute_no_answer_fallback, refute_raw_tool_dump, system_authored_reply
    reader("member")
    said = A._no_answer_fallback_reply(WORK)
    assert refute_no_answer_fallback(said) and system_authored_reply(said) and not refute_raw_tool_dump(said)


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["owner", "member", "public"])
async def test_a_reply_without_words_is_no_copy_of_the_tool_output(who, monkeypatch, tmp_path):
    """World where it fails: the model writes nothing after a tool and a member gets the
    tool's raw output as the reply."""
    E = Env(tmp_path, [call("web_search", {"query": "x"}), text("[ x ]")], {"web_search": tool})
    monkeypatch.setattr(A, "_truncate_prompt_bleed", lambda s: "")
    r = E.req(headers=READERS[who], stream=False)
    await r.task
    assert (CANARY in shown(r)[0]) is (who == "owner") and shown(r)[0]


# ── the owner's short list ─────────────────────────────────────────────────

def test_the_steps_are_short_masked_and_said_once(reader):
    """World where it fails: after a long request the failure text is pages of raw output,
    repeats itself, or shows a password."""
    reader("owner")
    many = runs(*[("web_search", {"query": f"question number {i} about the harbour of Kos"}, "RAWBODY " * 90)
                  for i in range(40)])
    said = A.steps_done(many)
    assert len(said) <= A.STEPS_DONE_MAX_CHARS and "RAWBODY" not in said
    assert "question number 39" in said and "earlier step(s)" in said.splitlines()[0]
    said = A.steps_done(runs(("web_search", {"query": "x"}, "fine"), ("web_search", {"query": "x"}, "fine"),
                             ("execute", {"command": "cat a"}, "EXIT CODE: 1\nSTDOUT/STDERR:\nno such file"),
                             ("execute", {"command": "mysql --password swordfish99 kos"}, "EXIT CODE: 0\nok"),
                             ("file_system", {"path": "kos/.env"}, "text")))
    assert said.splitlines()[:2] == ["- `web_search` (x): ok ×2", "- `execute` (cat a): failed"]
    assert "swordfish99" not in said and ".env" not in said and said.count("\n") == 3


# ── nobody waits for a client ──────────────────────────────────────────────

def _slow_store(E, s):
    real = E.ctx.session_store.append_turn

    def late(*a, **k):
        time.sleep(s)
        return real(*a, **k)
    E.ctx.session_store.append_turn = late


@pytest.mark.asyncio
async def test_a_client_that_stopped_reading_holds_nobody(tmp_path):
    """World where it fails: a phone that lost its connection mid-reply keeps every other
    request of the agent waiting."""
    E = Env(tmp_path, [text("Report text. " * 30), text("beta answer")]).forced_final()
    gate = asyncio.Event()

    async def stall(r, b):
        if b"Report" in b:
            await gate.wait()
    a = E.req(rid="a1", on_send=stall)
    await until(lambda: b"Report" in b"".join(a.sent))
    t0, n = time.monotonic(), len(E.llm.payloads)
    b = E.req("beta", rid="b1")
    await until(lambda: len(E.llm.payloads) > n)
    assert time.monotonic() - t0 < .8
    await b.task
    gate.set()
    await a.task
    await E.settled()
    assert sorted(t for ro, t in E.store() if ro == "user") == ["beta", Q]


@pytest.mark.asyncio
async def test_a_finished_reply_is_stored_while_its_client_stalls(tmp_path):
    """World where it fails: the next request of the conversation does not know the reply
    that was finished, because its client had not read it yet."""
    E = Env(tmp_path, [text("Alpha is the codename. " + LONG, .005), text("ok")])
    gate = asyncio.Event()

    async def stall(r, b):
        if b"codename" in b or b"Sentence" in b:
            await gate.wait()
    a = E.req(rid="a1", on_send=stall)
    await until(lambda: E.llm.payloads)
    b = E.req("and then?", rid="b1")
    await b.task
    assert "Alpha is the codename." in json.dumps(E.llm.payloads[-1]["messages"])
    gate.set()
    await a.task
    await E.settled()
    assert [ro for ro, _ in E.store()] == ["user", "assistant", "user", "assistant"]


@pytest.mark.asyncio
async def test_a_waiting_request_knows_the_one_that_broke(tmp_path):
    """World where it fails: a request ends on a defect, and the one waiting behind it does
    not know it was asked."""
    E = Env(tmp_path, [text("Alpha.", .1), text("ok")])
    real, n = E.agent._finalize_and_return, []

    async def first_dies(*a, **k):
        n.append(1)
        if len(n) == 1:
            raise KeyError("defect")
        return await real(*a, **k)
    E.agent._finalize_and_return = first_dies
    _slow_store(E, .1)
    a = E.req("what is Alpha", rid="a1")
    await until(lambda: E.llm.payloads)
    b = E.req("and then?", rid="b1")
    await asyncio.gather(a.task, b.task)
    assert "what is Alpha" in json.dumps(E.llm.payloads[-1]["messages"])
    await E.settled()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_an_ordinary_reply_ends_once_it_is_stored(stream, tmp_path):
    """World where it fails: the client is told the reply is over while it is still being
    written, so a page reloaded at that moment shows the question without it."""
    E = Env(tmp_path, [text("Alpha is the codename.")])
    _slow_store(E, .3)
    got = {}

    def on_send(r, b):
        if (b"[DONE]" in b or not stream) and b and "s" not in got:
            got["s"] = E.store()
    await E.req(stream=stream, on_send=on_send).task
    assert got["s"] and got["s"][-1] == ("assistant", "Alpha is the codename.")


@pytest.mark.asyncio
async def test_a_slow_disk_costs_the_next_request_one_second_at_most(tmp_path):
    """World where it fails: a disk that hangs holds the turn lock, so the agent answers nobody."""
    E = Env(tmp_path, [text("Alpha.", .03), text("ok")])
    _slow_store(E, 4)
    a = E.req(rid="a1")
    real = E.ctx.session_store.get
    await until(lambda: E.llm.payloads)
    b = E.req("and then?", rid="b1")
    await until(lambda: E.reg.get("b1"))
    await asyncio.sleep(.05)            # its first read is over; the disk hangs from here

    def hang(*a, **k):
        time.sleep(4)
        return real(*a, **k)
    E.ctx.session_store.get = hang
    await until(lambda: E.reg.get("a1") is None)
    t0 = time.monotonic()
    await until(lambda: len(E.llm.payloads) == 2)
    assert time.monotonic() - t0 < R.HISTORY_WAIT_S + .6
    E.ctx.session_store.get = real
    await asyncio.gather(a.task, b.task)
    await E.settled()


@pytest.mark.asyncio
async def test_a_stop_and_a_hangup_in_the_last_checks_free_the_agent(tmp_path):
    """World where it fails: the owner stops a request in its last checks and closes the
    page, and the next one waits until those checks end."""
    E = Env(tmp_path, [text("The answer is 42."), text("ok")])
    hit = []

    async def slow(**k):
        hit.append(1)
        if len(hit) == 1:
            await asyncio.sleep(6)
    E.agent._write_project_work_log_safe = slow
    r = E.req(rid="r1")
    await until(lambda: hit)
    E.reg.cancel("r1")
    r.gone.set()
    await r.task
    t0 = time.monotonic()
    b = E.req("next", rid="r2")
    await until(lambda: len(E.llm.payloads) == 2)
    assert time.monotonic() - t0 < 1
    await b.task
    await E.settled()
    assert E.store()[0] == ("user", Q) and len(E.rows()) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["owner", "probe"])
async def test_clear_works_while_a_left_request_is_finishing(who, tmp_path):
    """World where it fails: the owner closes the page and /clear answers "a request is still
    running"; or a probe's /clear ends the owner's request; or the cleared text comes back."""
    E = Env(tmp_path, [text("The answer is 42.")])
    hit = []

    async def slow(**k):
        hit.append(1)
        await asyncio.sleep(3)
    E.agent._write_project_work_log_safe = slow
    r = E.req()
    await until(lambda: hit)
    r.gone.set()
    await r.task
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=E.app), base_url="http://t") as c:
        code = (await c.delete("/api/sessions/sx", headers=OWNER if who == "owner" else PROBE)).status_code
    assert (code in (200, 404)) if who == "owner" else code in (403, 409)
    await E.settled()
    assert bool(E.store()) is (who == "probe")


@pytest.mark.asyncio
async def test_a_question_that_left_the_queue_is_stored_once(tmp_path):
    """World where it fails: a message whose client hung up in the queue is sent again with
    the next one, and stands twice in the conversation."""
    E = Env(tmp_path, [text("Answer A. " * 10, .03), text("Answer C.")])
    _slow_store(E, .15)

    def u(t):
        return {"role": "user", "content": t}
    a = E.req("A?", rid="a1")
    await until(lambda: E.llm.payloads)
    b = E.req("B?", rid="b1")
    await until(lambda: E.reg.get("b1"))
    b.gone.set()
    await b.task
    c = E.req(messages=[u("B?"), u("C?")], rid="c1")
    await asyncio.gather(a.task, c.task)
    await E.settled()
    assert [t for ro, t in E.store() if ro == "user"] == ["A?", "B?", "C?"]


@pytest.mark.asyncio
async def test_a_late_store_of_a_question_already_there_adds_nothing(tmp_path):
    """World where it fails: the request in front is still being read by a slow client, so the
    one that hung up behind it is stored after a later one that carried the same question."""
    E = Env(tmp_path, [text("Report text. " * 30), text("Answer C.")]).forced_final()
    gate, ran = asyncio.Event(), []

    async def slow(**k):
        ran.append(1)
        await asyncio.sleep(.3)
        return "x"
    E.agent.available_tools = {"web_search": slow}

    async def stall(r, b):
        if b"Report" in b:
            await gate.wait()
    a = E.req("A?", rid="a1", on_send=stall)
    await until(lambda: ran)
    b = E.req("B?", rid="b1")
    await until(lambda: E.reg.get("b1"))
    b.gone.set()
    await b.task
    await until(lambda: b"Report" in b"".join(a.sent))
    c = E.req(messages=[{"role": "user", "content": t} for t in ("B?", "C?")], rid="c1")
    await c.task
    gate.set()
    await a.task
    await E.settled()
    assert sorted(t for ro, t in E.store() if ro == "user") == ["A?", "B?", "C?"]


@pytest.mark.asyncio
async def test_the_question_stays_when_the_first_frame_cannot_be_sent(tmp_path):
    """World where it fails: the connection breaks as the reply opens and the question is lost."""
    E = Env(tmp_path, [text("never")])

    def broken(r, b):
        raise OSError("broken pipe")
    r = E.req(on_send=broken)
    await asyncio.gather(r.task, return_exceptions=True)
    await E.settled()
    assert E.store() == [("user", Q), ("assistant", R.STREAM_CUT_NOTE)] and not E.llm.payloads
    assert not E.agent.__dict__.get("_session_writes")


@pytest.mark.asyncio
async def test_a_request_alone_reads_its_conversation_once(tmp_path):
    """World where it fails: every request reads the conversation a second time while it
    holds the turn lock, so a slow disk delays all of them."""
    E = Env(tmp_path, [text("one"), text("two")])
    await E.req().task
    await E.settled()
    real, n = E.ctx.session_store.get, []

    def counted(*a, **k):
        if len(E.llm.payloads) == 1:            # before the model is asked (the write reads too)
            n.append(1)
        return real(*a, **k)
    E.ctx.session_store.get = counted
    await E.req("again", rid="r2").task
    assert len(n) == 1
    await E.settled()
