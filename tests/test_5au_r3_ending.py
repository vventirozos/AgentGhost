"""§5AU round 3: does a request know the exchange before it, whatever the client in front
does and however close together the two arrive; and four texts a request ends with.
"""
import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest

import ghost_agent.core.agent as A
from ghost_agent.api import routes as R
from ghost_agent.core import request_scope
from ghost_agent.tools.outcome import ToolOutcome
from tests._5ao_app import OWNER
from tests.test_5au_ending import DONE, Env, _env, call, frames, shown, sse, text, until  # noqa: F401
from tests.test_5au_r2_ending import CANARY, READERS, WORK, _slow_store, reader, tool  # noqa: F401

FIRST = "Alpha is the codename. " + "Filler sentence about lag. " * 12


def turns_of(E):
    """The stored conversation, in its order: a question whole, a reply by its first word."""
    return [c if r == "user" else c.split()[0] for r, c in E.store() or []]


def seen(payload):
    """The same, of what one model call was given, each at its first place (a reminder of the
    work before it names the last question again)."""
    out = []
    for m in payload["messages"]:
        c = str(m.get("content") or "")
        out += [w for w in ("Q0", "Zero", "Q1", "Alpha", "Q2", "Second")
                if m["role"] != "system" and w in c and w not in out]
    return out


# ── the client in front ────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("disk", [0, .1])
@pytest.mark.parametrize("follow", ["during", "queued", "full"])
@pytest.mark.parametrize("client", ["fast", "slow", "stall", "leave"])
@pytest.mark.parametrize("final", [True, False])
async def test_the_next_request_knows_the_one_in_front(final, client, follow, disk, tmp_path):
    """World where it fails: a second message sent while the reply is still being written is
    answered without it, and stands before it in the conversation; or a phone that lost its
    connection keeps that second message waiting."""
    E = Env(tmp_path, [text(FIRST, .004), text("Second answer.")])
    if final:
        E.forced_final()
    if disk:
        _slow_store(E, disk)
    gate = asyncio.Event()

    async def on_send(r, b):
        if client == "slow" and b"data" in b:
            await asyncio.sleep(.01)
        if client == "stall" and b"Filler" in b:
            await gate.wait()
        if client == "leave" and b"Filler" in b:
            r.gone.set()
    a = E.req("Q1", rid="a", on_send=on_send)
    ask = [{"role": "user", "content": "Q2"}]
    if follow == "queued":
        await until(lambda: E.llm.payloads)
    elif follow == "during":
        await until(lambda: b"Filler" in b"".join(a.sent))
    else:                                       # a client that sends its history back, once it has the reply
        await (until(lambda: b"Filler" in b"".join(a.sent)) if client == "stall" else asyncio.wait({a.task}))
        ask = [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": shown(a)[0]}] + ask
    b = E.req(messages=ask, rid="b")
    await b.task
    told = seen(E.llm.payloads[-1])
    gate.set()
    await a.task
    await E.settled()
    if final and client == "stall":             # nobody waits for it: its exchange is stored when it reads on
        assert told[-1] == "Q2" and sorted(set(turns_of(E))) == ["Alpha", "Q1", "Q2", "Second"]
        assert ("Alpha" in told) is (follow == "full")
    else:
        assert told == ["Q1", "Alpha", "Q2"]
        assert turns_of(E) == ["Q1", "Alpha", "Q2", "Second"]
        assert ("cut off" in E.store()[1][1]) is (client == "leave")


async def _started(E, n, t0):
    await until(lambda: len(E.llm.payloads) > n)
    return time.monotonic() - t0


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled_for", [0, .7])
async def test_a_stalled_client_costs_half_a_second_at_most(stalled_for, tmp_path):
    """World where it fails: every message after a lost connection starts seconds late; or one
    sent long after the client stopped still pays for it."""
    E = Env(tmp_path, [text(FIRST), text("Second answer.")]).forced_final()
    gate = asyncio.Event()

    async def stall(r, b):
        if b"Filler" in b:
            await gate.wait()
    a = E.req("Q1", rid="a", on_send=stall)
    await until(lambda: b"Filler" in b"".join(a.sent))
    await asyncio.sleep(stalled_for)
    t0, n = time.monotonic(), len(E.llm.payloads)
    b = E.req("Q2", rid="b")
    took = await _started(E, n, t0)
    assert took < (R.STALLED_CLIENT_WAIT_S + .3 if not stalled_for else .3), took
    await b.task
    gate.set()
    await a.task
    await E.settled()


@pytest.mark.asyncio
async def test_a_model_that_pauses_is_not_a_client_that_stalls(tmp_path):
    """World where it fails: the model stops to think in the middle of its report, and the next
    message is answered without it."""
    async def pausing():
        yield sse({"content": "Alpha is the codename. Filler."})
        await asyncio.sleep(R.STALLED_CLIENT_WAIT_S + .4)
        yield sse({"content": " That is all."})
        yield sse({}, "stop")
        yield DONE
    E = Env(tmp_path, [pausing, text("Second answer.")]).forced_final()
    a = E.req("Q1", rid="a")
    await until(lambda: b"Filler" in b"".join(a.sent))
    b = E.req("Q2", rid="b")
    await asyncio.gather(a.task, b.task)
    await E.settled()
    assert "That is all." in json.dumps(E.llm.payloads[-1]["messages"])
    assert turns_of(E) == ["Q1", "Alpha", "Q2", "Second"]


def test_only_a_reply_being_written_is_waited_for(monkeypatch):
    """World where it fails: a request that ended with nothing to store, or one still waiting
    for its own turn, keeps the one behind it for fifteen seconds."""
    w = R._SessionWrite()
    assert not w.being_answered()
    w.ran = True
    assert w.being_answered()
    w.done.set()
    assert not w.being_answered()


@pytest.mark.asyncio
async def test_a_reply_that_goes_on_and_on_is_not_waited_for_for_ever(monkeypatch, tmp_path):
    """World where it fails: a very long report keeps the next message waiting until it ends."""
    monkeypatch.setattr(R, "STREAMED_REPLY_WAIT_S", .4)
    E = Env(tmp_path, [text(FIRST * 4, .02), text("Second answer.")]).forced_final()
    a = E.req("Q1", rid="a")
    await until(lambda: b"Filler" in b"".join(a.sent))
    t0, n = time.monotonic(), len(E.llm.payloads)
    b = E.req("Q2", rid="b")
    assert .3 < await _started(E, n, t0) < 1.0
    await asyncio.gather(a.task, b.task)
    await E.settled()


@pytest.mark.asyncio
async def test_a_stop_ends_the_wait_for_the_one_in_front(tmp_path):
    """World where it fails: Stop on a message that waits for the reply before it does nothing
    until that reply is over."""
    E = Env(tmp_path, [text(FIRST * 4, .03), text("Second answer.")]).forced_final()
    a = E.req("Q1", rid="a")
    await until(lambda: b"Filler" in b"".join(a.sent))
    b = E.req("Q2", rid="b")
    await until(lambda: E.reg.get("b") and E.reg.get("b").running)
    t0 = time.monotonic()
    await E.stop("b")
    await b.task
    assert time.monotonic() - t0 < 1.0 and not a.task.done()
    await a.task
    await E.settled()


@pytest.mark.asyncio
@pytest.mark.parametrize("over", [False, True])
async def test_the_lock_decides_who_was_first(over, tmp_path):
    """World where it fails: a message listed first is overtaken because its connection opens
    slowly, and then answers without the reply that overtook it."""
    E = Env(tmp_path, [text(FIRST, .004), text("Second answer.")]).forced_final()

    async def opens_slowly(r, b):
        if b"processing request" in b:
            await until(lambda: a and (a.task.done() if over else E.reg.get("a")))
    a = None
    b = E.req("Q2", rid="b", on_send=opens_slowly)
    await until(lambda: E.agent.__dict__.get("_session_writes"))
    a = E.req("Q1", rid="a")
    await asyncio.gather(a.task, b.task)
    await E.settled()
    assert seen(E.llm.payloads[-1]) == ["Q1", "Alpha", "Q2"]
    assert turns_of(E) == ["Q1", "Alpha", "Q2", "Second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("left", ["before", "behind"])
async def test_a_message_given_up_in_the_queue(left, tmp_path):
    """World where it fails: the question of a client that hung up while it waited is not known
    to the one after it; or the one before it waits for it, while it waits for that one."""
    E = Env(tmp_path, [text("Alpha is it.", .05), text("Second.")])
    _slow_store(E, .1)
    a = E.req("Q0", rid="a")
    await until(lambda: E.llm.payloads)
    asked = {}
    for rid, q in (("b", "Q1"), ("c", "Q2")):
        asked[rid] = E.req(q, rid=rid)
        await until(lambda: E.reg.get(rid))
    gone, stays = ("b", "c") if left == "before" else ("c", "b")
    asked[gone].gone.set()
    await asked[gone].task
    await until(lambda: E.reg.get("a") is None)
    took = await _started(E, 1, time.monotonic())
    await asyncio.gather(a.task, asked[stays].task)
    await E.settled()
    assert took < .6, took
    assert seen(E.llm.payloads[-1]) == (["Q0", "Alpha", "Q1", "Q2"] if left == "before" else ["Q0", "Alpha", "Q1"])


# ── two that arrive together ───────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("write", [0, .1])
@pytest.mark.parametrize("gap", [0, .003, .04])
@pytest.mark.parametrize("read", [0, .005, .05])
async def test_two_that_arrive_together_know_each_other(read, gap, write, tmp_path):
    """World where it fails: two messages sent at once both read the conversation before
    either is listed, so the second answer does not know the first."""
    E = Env(tmp_path, [text("Alpha is it.", .005), text("Second.", .002)])
    E.ctx.session_store.append_turn("sx", [{"role": "user", "content": "Q0"}], "Zero is what it was.")
    real = E.ctx.session_store.get

    def slow(*a, **k):
        time.sleep(read)
        return real(*a, **k)
    E.ctx.session_store.get = slow
    if write:
        _slow_store(E, write)
    a = E.req("Q1", rid="a")
    await asyncio.sleep(gap)
    b = E.req("Q2", rid="b")
    await asyncio.gather(a.task, b.task)
    await E.settled()
    one, two = map(seen, E.llm.payloads)
    # who gets the lock first is the arrival's own race; what follows from it is not
    x, y = ("Q1", "Q2") if one[-1] == "Q1" else ("Q2", "Q1")
    assert one == ["Q0", "Zero", x]
    assert two == ["Q0", "Zero", x, "Alpha", y]
    assert turns_of(E) == ["Q0", "Zero", x, "Alpha", y, "Second."]
    if gap >= .04 and read < gap:
        assert x == "Q1"


@pytest.mark.asyncio
async def test_a_request_with_nobody_in_front_starts_at_once(tmp_path):
    """World where it fails: every message, or one after another conversation's reply that is
    still being read, pays for the wait."""
    E = Env(tmp_path, [text(FIRST, .02), text("Second."), text("Third.")]).forced_final()
    a = E.req("Q1", rid="a")
    await until(lambda: b"Filler" in b"".join(a.sent))
    for sid in ("sy", "sz"):
        t0, n = time.monotonic(), len(E.llm.payloads)
        b = E.req(rid=sid, body={"messages": [{"role": "user", "content": "Q2"}], "stream": True, "session_id": sid})
        assert await _started(E, n, t0) < .3
        await b.task
    assert not a.task.done()
    await a.task
    await E.settled()


# ── what a failed request had done ─────────────────────────────────────────

def _ran(name, content, **args):
    c = content if isinstance(content, ToolOutcome) else ToolOutcome.coerce(content)
    c.call_args = args
    return {"name": name, "content": c}


def _out(code, body):
    return f"--- EXECUTION RESULT ---\nEXIT CODE: {code}\nSTDOUT/STDERR:\n{body}"


@pytest.mark.parametrize("name, content, args, line", [
    ("execute", _out(0, "app.log:12: error: slot lag\nconnection failed"), {"command": "grep error app.log"},
     "- `execute` (grep error app.log): ok"),
    ("execute", _out(0, "12 passed, 0 failed in 1.2s"), {"command": "pytest -q"}, "- `execute` (pytest -q): ok"),
    ("execute", _out(1, ""), {"command": "test -f a"}, "- `execute` (test -f a): failed"),
    ("execute", ToolOutcome.failed("it was stopped"), {"command": "sleep 9"}, "- `execute` (sleep 9): failed"),
    ("file_system", ToolOutcome.rejected("Not deleted: the file is the owner's"),
     {"operation": "delete", "path": "old.md"}, "- `file_system` delete (old.md): failed"),
    ("file_system", "an error note\nit failed twice", {"operation": "read", "path": "n.md"},
     "- `file_system` read (n.md): ok"),
    ("browser", "a page", {"operation": "navigate", "query": "kos"}, "- `browser` (kos): ok"),
    ("web_search", ToolOutcome.unresolved("still running"), {"query": "lag"}, "- `web_search` (lag): ok"),
])
def test_a_step_failed_when_its_tool_says_so(name, content, args, line, reader):
    """World where it fails: a search of a log that found error lines is reported to the
    owner as a failed step, or a deleted file reads the same as a read one."""
    reader("owner")
    assert A.steps_done([_ran(name, content, **args)]) == line


# ── /clear ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_refused_clear_changes_nothing(tmp_path):
    """World where it fails: /clear answers "a request is still running", and the finished
    reply of the one before it is stored as cut off."""
    E = Env(tmp_path, [text("Answer one."), text("Answer two.")])
    hit = []

    async def slow(**k):
        hit.append(1)
        await asyncio.sleep(.5 if len(hit) == 1 else 0)
    E.agent._write_project_work_log_safe = slow
    a = E.req("Q1", rid="a")
    await until(lambda: hit)
    b = E.req("Q2", rid="b")
    await until(lambda: E.reg.get("b"))
    a.gone.set()
    await a.task
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=E.app), base_url="http://t") as c:
        assert (await c.delete("/api/sessions/sx", headers=OWNER)).status_code == 409
    await b.task
    await E.settled()
    assert [t for _, t in E.store()] == ["Q1", "Answer one.", "Q2", "Answer two."]


# ── who reads it ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("label", ["ptask", "leaf", ""])
def test_a_project_tasks_report_is_the_owners(label, reader):
    """World where it fails: a project task started from a channel ends without an answer and
    the project keeps a sentence that says nothing; or the channel's own reply shows the work."""
    token = request_scope.install(request_scope.RequestScope(context=SimpleNamespace(turn_origin_label=label)))
    try:
        reader("public")
        assert (CANARY in A.steps_done(WORK)) is bool(label)
        reader("member")
        assert A.steps_done(WORK) == ""
    finally:
        request_scope.reset(token)


@pytest.mark.parametrize("who", READERS)
def test_the_note_asks_who_reads_it(who, reader):
    """World where it fails: a member (whose answers get no such note today) or a channel is
    given the judge's reason."""
    reader(who)
    assert (CANARY in A._verifier_note_block(CANARY)) is (who == "owner")


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["owner", "public"])
async def test_the_note_under_an_answer_quotes_the_evidence_to_the_owner_only(who, tmp_path):
    """World where it fails: a check refutes an answer in a public channel and the note under
    it quotes the private file the check read; or the owner no longer reads why."""
    from ghost_agent.core.verifier import VerifyResult, VerifyVerdict
    from ghost_agent.core.reply_smoothing import strip_system_notes
    E = Env(tmp_path, [call("web_search", {"query": "x"}), text("The slot lags.")], {"web_search": tool})
    E.ctx.verifier = SimpleNamespace(llm_client=E.llm)

    async def refuted(*a, **k):
        return VerifyResult(verdict=VerifyVerdict.REFUTED, confidence=.9, issues=[f"it says {CANARY}"]), None
    E.agent._critic_async_enabled = lambda: False
    E.agent._compute_verifier_verdict = refuted
    E.agent.max_turns_override = 2
    r = E.req(headers=READERS[who], stream=False)
    await r.task
    said = shown(r)[0]
    assert "**Not corrected:**" in said and (CANARY in said) is (who == "owner"), said
    assert (A.VERIFIER_NOTE_PLAIN in said) is (who != "owner")
    assert strip_system_notes(said).strip() == "The slot lags."


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["owner", "public"])
async def test_a_call_the_final_may_not_make_is_not_sent_to_the_client(who, tmp_path):
    """World where it fails: the arguments of a call on the report turn (a path, a file's text)
    are readable in the stream of a public channel's client."""
    def one(**delta):
        return sse({"tool_calls": [{"index": 0, "id": "z", "function": {
            "name": "file_system", "arguments": json.dumps({"path": f"{CANARY}.md"})}}], **delta})
    E = Env(tmp_path, [frames(sse({"content": "The slot lags by two hours. "}), one(), one(content=None),
                              sse({"content": "That is all."}), sse({}, "stop"))]).forced_final()
    r = E.req(headers=READERS[who])
    await r.task
    raw = b"".join(r.sent).decode()
    assert CANARY not in raw and "tool_calls" not in raw
    assert shown(r)[0].startswith("The slot lags by two hours. That is all.") and raw.endswith(DONE.decode())
    await E.settled()
