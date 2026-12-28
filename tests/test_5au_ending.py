"""§5AU: every way a request can end, through the real chat route.

For each ending: the question is in the conversation, what is stored is what was
shown (with a mark when it was cut), exactly one trajectory row with the right
outcome, the turn lock and the registry are free, and the next request knows what
happened. Drives `create_app()` over ASGI with a scripted model server; nothing
of the agent or the route is replaced.
"""
import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

import ghost_agent.core.agent as A
from ghost_agent.api import routes as R
from ghost_agent.api.app import create_app
from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.sessions import SessionStore
from ghost_agent.core.turns import get_turn_registry
from ghost_agent.distill.collector import TrajectoryCollector
from ghost_agent.memory.scratchpad import Scratchpad
from tests._5ao_app import KEY, MEMBER, OWNER, PROBE
from tests.helpers import make_context

DONE = b"data: [DONE]\n\n"
LONG = "".join(f"Sentence number {i} about replication slots and lag. " for i in range(40))
Q = "what is replication for Elena"
REPORT_TURNS = A.REPORT_TURN_MIN_TURN + 1


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("GHOST_EVIDENCE_GATE", "0")
    monkeypatch.setenv("GHOST_QUEUED_MESSAGES", "1")


def sse(delta=None, fin=None, **kw):
    d = kw or {"choices": [{"delta": delta or {}, "finish_reason": fin}]}
    return f"data: {json.dumps(d)}\n\n".encode()


def text(t, delay=0.0):
    async def g():
        yield sse({"reasoning_content": "thinking"})
        for i in range(0, len(t), 12):
            yield sse({"content": t[i:i + 12]})
            await asyncio.sleep(delay)
        yield sse({}, "stop")
        yield DONE
    return g


def call(name, args, cid="c1"):
    async def g():
        yield sse({"reasoning_content": "t"})
        yield sse({"tool_calls": [{"index": 0, "id": cid,
                                   "function": {"name": name, "arguments": json.dumps(args)}}]})
        yield sse({}, "tool_calls")
        yield DONE
    return g


def frames(*fs, exc=None, hang=0.0):
    async def g():
        for f in fs:
            yield f
        if hang:
            await asyncio.sleep(hang)
        if exc is not None:
            raise exc
        yield DONE
    return g


class LLM:
    upstream_url = "http://upstream.invalid"

    def __init__(self, script):
        self.script, self.payloads, self.side = list(script), [], []
        self.foreground_requests = self.foreground_tasks = 0
        self.sidefn = None

    def stream_chat_completion(self, payload, use_coding=False, **k):
        self.payloads.append(json.loads(json.dumps(payload, default=str)))
        return (self.script.pop(0) if self.script else text("spare answer"))()

    async def chat_completion(self, payload, *a, **k):
        self.side.append(json.loads(json.dumps(payload, default=str)))
        if self.sidefn:
            return await self.sidefn(payload)
        return {"choices": [{"message": {"content": "ok", "tool_calls": []}}]}

    def usage_for(self, r):
        return {}

    async def stream_openai(self, model, content, created, req_id, extra=None):
        yield sse(id=f"chatcmpl-{req_id}", choices=[{"delta": {"content": content}}])
        yield DONE

    def __getattr__(self, n):
        if n.startswith("_"):
            raise AttributeError(n)
        return AsyncMock(return_value=None)


class Env:
    def __init__(self, tmp, script, tools=None):
        (tmp / "sandbox").mkdir(exist_ok=True)
        self.tmp = tmp
        c = self.ctx = make_context(sandbox_dir=str(tmp / "sandbox"))
        c.args.model, c.args.api_key, c.args.max_context = "m", KEY, 60000
        c.args.native_tools = True
        c.llm_client = self.llm = LLM(script)
        c.memory_system = c.graph_memory = c.journal = c.project_store = None
        c.sandbox_manager = c.self_model = c.workspace_model = None
        c.memory_dir = tmp / "system" / "memory"
        c.scratchpad = Scratchpad()
        c._read_budget = None
        c.trajectory_collector = TrajectoryCollector(tmp / "traj")
        c.session_store = SessionStore(tmp / "sessions")
        self.agent = GhostAgent(c)
        self.agent.available_tools = tools or {}
        self.app = create_app()
        self.app.state.agent, self.app.state.context, self.app.state.args = self.agent, c, c.args
        self.reg = get_turn_registry(self.agent)

    def req(self, msg=Q, rid="r1", stream=True, headers=None, on_send=None,
            path="/api/chat", body=None, messages=None):
        r = SimpleNamespace(gone=asyncio.Event(), sent=[], status=None)
        raw = json.dumps(body if body is not None else {
            "messages": messages or [{"role": "user", "content": msg}],
            "stream": stream, "session_id": "sx"}).encode()
        h = {**(headers or OWNER), "content-type": "application/json",
             "content-length": str(len(raw)), "X-Request-ID": rid}
        first = [True]

        async def receive():
            if first.pop() if first else False:
                return {"type": "http.request", "body": raw, "more_body": False}
            await r.gone.wait()
            return {"type": "http.disconnect"}

        async def send(m):
            if m["type"] == "http.response.start":
                r.status = m["status"]
                return
            r.sent.append(m.get("body", b""))
            if on_send:
                x = on_send(r, m.get("body", b""))
                if asyncio.iscoroutine(x):
                    await x

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
                 "method": "POST", "path": path, "raw_path": path.encode(), "query_string": b"",
                 "root_path": "", "scheme": "http", "server": ("t", 80), "client": ("100.64.0.9", 1),
                 "app": self.app, "headers": [(k.lower().encode(), v.encode()) for k, v in h.items()]}
        r.task = asyncio.ensure_future(asyncio.wait_for(self.app(scope, receive, send), 20))
        return r

    async def stop(self, rid="r1", hard=False):
        await self.req(path="/api/turn/cancel", body={"request_id": rid, "hard": hard}, rid="stop").task

    def store(self):
        x = self.ctx.session_store.get("sx")
        return [(m["role"], m["content"]) for m in x.messages] if x else None

    def rows(self):
        return [json.loads(line) for p in sorted((self.tmp / "traj").rglob("*.jsonl"))
                for line in p.read_text().splitlines()]

    def forced_final(self):
        """The next script is tool calls up to the reserved report turn (a streamed final)."""
        self.agent.max_turns_override = REPORT_TURNS
        self.agent.available_tools = {"web_search": self._tool}
        self.llm.script = [call("web_search", {"query": f"x{i}"}, f"c{i}")
                           for i in range(REPORT_TURNS - 2)] + self.llm.script
        self.final_at = REPORT_TURNS - 1
        return self

    async def _tool(self, **k):
        return f"tool result for {k.get('query')}"

    async def settled(self):
        from ghost_agent.utils.logging import _BG_TASKS, _BG_SERVICE
        await until(lambda: not self.reg.list() and not self.agent.agent_semaphore.locked()
                    and not [t for t in _BG_TASKS - _BG_SERVICE if not t.done()], 12)


async def until(f, t=8.0):
    end = time.monotonic() + t
    while not f():
        assert time.monotonic() < end, "timed out waiting"
        await asyncio.sleep(0.01)


def shown(r):
    """What a client that honours retract shows, and whether the stream ended properly.
    Text after an error frame is dropped, as the web pages do."""
    raw, out, done, err = b"".join(r.sent).decode(), "", False, ""
    if raw and not raw.startswith((":", "data", "event")):
        d = json.loads(raw)
        return (d.get("message") or {}).get("content") or "", True, (d.get("error") or {}).get("message", "")
    for line in raw.split("\n"):
        if not line.startswith("data:"):
            continue
        p = line[5:].strip()
        if p == "[DONE]":
            done = True
            continue
        d = json.loads(p)
        if (d.get("ghost") or {}).get("retract"):
            out = ""
        if "error" in d and not err:
            err = d["error"].get("message") if isinstance(d["error"], dict) else str(d["error"])
        for c in d.get("choices") or []:
            if not err:
                out += (c.get("delta") or {}).get("content") or ""
    return out, done, err


def dies(where=""):
    async def boom(*a, **k):
        raise KeyError("defect" + where)
    return boom


# ── the endings ────────────────────────────────────────────────────────────
# Each returns (env, response, what the owner must find stored as the reply:
#   "shown" = exactly what was shown; None = no reply, the question alone; or a
#   text the stored reply must contain), the expected outcome).

async def e_normal(t):
    E = Env(t, [text(LONG)]); r = E.req(); await r.task
    return E, r, "shown", "unknown"


async def e_normal_not_streamed(t):
    E = Env(t, [text(LONG)]); r = E.req(stream=False); await r.task
    return E, r, "shown", "unknown"


async def e_final(t):
    E = Env(t, [text(LONG)]).forced_final(); r = E.req(); await r.task
    return E, r, "shown", None


async def e_connect_error(t):
    E = Env(t, [frames(exc=httpx.ConnectError("x"))]); r = E.req(); await r.task
    return E, r, "shown", "failed"


async def e_down_after_work(t):
    E = Env(t, [call("web_search", {"query": "x"}), frames(exc=httpx.ConnectError("x"))])
    E.agent.available_tools = {"web_search": E._tool}
    r = E.req(); await r.task
    assert "CRITICAL:" in shown(r)[0] and "- `web_search` (x): ok" in shown(r)[0], "a failure says what was done"
    return E, r, "shown", "failed"


async def e_error_frame(t):
    # the continuation after the cut dies too
    cut = frames(sse({"reasoning_content": "t"}), sse({"content": LONG[:600]}), sse(error="stream idle"))
    E = Env(t, [cut]); E.llm.sidefn = dies(); r = E.req(); await r.task
    return E, r, "shown", "failed"


async def e_stop_text(t):
    E = Env(t, [text(LONG, .03)]); r = E.req()
    await until(lambda: "Sentence" in shown(r)[0]); await E.stop(); await r.task
    return E, r, "shown", "failed"


async def e_stop_tool(t):
    E = Env(t, [call("web_search", {"query": "x"})])
    ran = []

    async def slow(**k):
        ran.append(1); await asyncio.sleep(1); return "late"
    E.agent.available_tools = {"web_search": slow}
    r = E.req(); await until(lambda: ran); await E.stop(); await r.task
    return E, r, None, "failed"


def _hard(stream, headers=None):
    async def go(t):
        E = Env(t, [frames(hang=20)]); r = E.req(stream=stream, headers=headers)
        await until(lambda: E.llm.payloads); await E.stop(hard=True); await r.task
        return E, r, None, "failed"
    return go


def _gone_in_tool(headers=None):
    async def go(t):
        E = Env(t, [call("web_search", {"query": "x"})])
        ran = []

        async def slow(**k):
            ran.append(1); await asyncio.sleep(20)
        E.agent.available_tools = {"web_search": slow}
        r = E.req(headers=headers); await until(lambda: ran); r.gone.set(); await r.task
        return E, r, R.STREAM_CUT_NOTE, "unknown"
    return go


async def e_gone_text(t):
    E = Env(t, [text(LONG, .03)]); r = E.req()
    await until(lambda: "Sentence" in shown(r)[0]); r.gone.set(); await r.task
    return E, r, R.STREAM_CUT_NOTE, "unknown"


async def e_gone_in_finalize(t):
    E = Env(t, [text("The slot is lagging by 42 MB.")])
    hit, real = [], E.agent._write_project_work_log_safe

    async def slow(**k):
        hit.append(1); await asyncio.sleep(.4); return await real(**k)
    E.agent._write_project_work_log_safe = slow
    r = E.req(); await until(lambda: hit); r.gone.set(); await r.task
    return E, r, "=The slot is lagging by 42 MB.", "unknown"


async def e_final_stop_silent(t):
    E = Env(t, [frames(sse({"reasoning_content": "t"}), hang=20)]).forced_final()
    r = E.req(); await until(lambda: len(E.llm.payloads) == E.final_at)
    await asyncio.sleep(.1); t0 = time.monotonic(); await E.stop(); await r.task
    assert time.monotonic() - t0 < 2, "the stop waited for the server"
    assert not E.llm.side, "a stopped report was generated again"
    return E, r, None, "failed"


async def e_final_stop_text(t):
    E = Env(t, [text(LONG, .03)]).forced_final(); r = E.req()
    await until(lambda: "Sentence" in shown(r)[0]); await E.stop(); await r.task
    return E, r, "shown", "failed"


async def e_final_stop_retry(t):
    E = Env(t, [frames(sse({"content": "Let me look at that."}), sse({}, "stop"))]).forced_final()

    async def slow(p):
        await asyncio.sleep(20)
    E.llm.sidefn = slow
    r = E.req(); await until(lambda: E.llm.side); t0 = time.monotonic(); await E.stop(); await r.task
    assert time.monotonic() - t0 < 2, "the stop waited for the second attempt"
    return E, r, "shown", "failed"


async def e_final_cut(t):
    E = Env(t, [frames(sse({"reasoning_content": "t"}), sse({"content": LONG[:400]}),
                       sse(error="stream idle"))]).forced_final()
    r = E.req(); await r.task
    assert "cut off" in shown(r)[0] and not E.llm.side
    return E, r, "shown", "failed"


async def e_final_down(t):
    E = Env(t, [frames(exc=httpx.ConnectError("x"))]).forced_final(); r = E.req(); await r.task
    s = shown(r)[0]
    assert "CRITICAL:" in s and "- `web_search` (x0): ok" in s, "a failure says what was done"
    return E, r, "shown", "failed"


async def e_final_gone_silent(t):
    E = Env(t, [frames(sse({"reasoning_content": "t"}), hang=20)]).forced_final()
    r = E.req(); await until(lambda: len(E.llm.payloads) == E.final_at)
    r.gone.set(); await r.task
    return E, r, R.STREAM_CUT_NOTE, "unknown"


async def e_final_gone_text(t):
    E = Env(t, [text(LONG, .03)]).forced_final(); r = E.req()
    await until(lambda: "Sentence" in shown(r)[0]); r.gone.set(); await r.task
    return E, r, R.STREAM_CUT_NOTE, "unknown"


def _broken_loop(stream):
    async def go(t):
        E = Env(t, [call("web_search", {"query": "x"}), text("never")])
        E.agent.available_tools = {"web_search": E._tool}
        real, n = E.agent._turn_generate, []

        async def second_dies(*a, **k):
            n.append(1)
            if len(n) == 2:
                raise KeyError("defect")
            return await real(*a, **k)
        E.agent._turn_generate = second_dies
        r = E.req(stream=stream); await r.task
        assert "error_id=" in shown(r)[2] and "- `web_search` (x): ok" in shown(r)[2]
        return E, r, "error_id=", "failed"
    return go


def _broken_finalize(stream):
    async def go(t):
        E = Env(t, [text("The slot is lagging by 42 MB.")])
        E.agent._finalize_and_return = dies()
        r = E.req(stream=stream); await r.task
        assert "lagging by 42 MB" in shown(r)[0] and "error_id=" in shown(r)[0] and not shown(r)[2]
        return E, r, "shown", "failed"
    return go


async def e_final_defect(t):
    E = Env(t, [frames(sse({"content": "Let me look at that."}), sse({}, "stop"))]).forced_final()

    async def answer(p):
        return {"choices": [{"message": {"content": "The slot is lagging by 42 MB."}}]}
    E.llm.sidefn = answer
    with pytest.MonkeyPatch.context() as mp:
        def boom(*a, **k):
            raise KeyError("defect")
        mp.setattr(A, "_drop_missing_download_links", boom)
        r = E.req(); await r.task
        await E.settled()
    assert "error_id=" in shown(r)[2]
    assert E.store()[-1][1].startswith("Let me look at that.")
    return E, r, "an internal error ended it, error_id=", "failed"


async def e_final_check_defect(t):
    E = Env(t, [text(LONG[:300])]).forced_final()
    with pytest.MonkeyPatch.context() as mp:
        def boom(*a, **k):
            raise KeyError("defect")
        mp.setattr(A, "screen_contradiction_footer", boom)
        r = E.req(); await r.task
        await E.settled()
    assert not shown(r)[2]
    return E, r, "shown", None


ENDINGS = {
    "normal": e_normal, "normal, not streamed": e_normal_not_streamed, "streamed final": e_final,
    "server down": e_connect_error,
    "server down after a tool": e_down_after_work, "server cuts the reply": e_error_frame,
    "stop mid text": e_stop_text, "stop in a tool": e_stop_tool,
    "hard stop": _hard(True), "hard stop, plain stream": _hard(True, {**OWNER, "X-Ghost-Stream": "final"}),
    "hard stop, not streamed": _hard(False),
    "gone in a tool": _gone_in_tool(), "gone in a tool, plain": _gone_in_tool({**OWNER, "X-Ghost-Stream": "final"}),
    "gone mid text": e_gone_text, "gone in finalize": e_gone_in_finalize,
    "final stopped while silent": e_final_stop_silent, "final stopped mid text": e_final_stop_text,
    "final stopped in the second attempt": e_final_stop_retry,
    "final cut by the server": e_final_cut, "final, server down": e_final_down,
    "final, gone while silent": e_final_gone_silent, "final, gone mid text": e_final_gone_text,
    "final, defect while it streams": e_final_defect, "final, a late check breaks": e_final_check_defect,
    "defect in the loop": _broken_loop(True), "defect in the loop, not streamed": _broken_loop(False),
    "defect after the answer": _broken_finalize(True),
    "defect after the answer, not streamed": _broken_finalize(False),
}


async def check(E, r, stored, outcome, n=1):
    await E.settled()
    s = E.store()
    text_shown, done, _err = shown(r)
    assert s and ("user", Q) in s, f"the question is not in the conversation: {s}"
    assert n > 1 or s.count(("user", Q)) == 1, f"the question is stored twice: {s}"
    last = s[-1]
    if stored is None:
        assert last == ("user", Q)
    elif stored == "shown":
        assert last == ("assistant", text_shown), (last, text_shown)
    elif stored.startswith("="):
        assert last == ("assistant", stored[1:])
    else:
        assert last[0] == "assistant" and stored in last[1]
        if stored == R.STREAM_CUT_NOTE:
            assert last[1].count(stored) == 1 and last[1].endswith(stored)
    if not r.gone.is_set():
        assert done, "the stream has no end"
    rows = E.rows()
    assert len(rows) == n, [(x["outcome"], x["final_response"][-80:]) for x in rows]
    assert rows[-1]["user_request"] == Q
    if outcome:
        assert rows[-1]["outcome"] == outcome, rows[-1]["final_response"][-200:]
    assert E.ctx._read_budget is None and E.llm.foreground_requests == 0
    assert not E.agent.__dict__.get("_session_writes"), "a request left its place in the conversation"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(ENDINGS))
async def test_every_ending_keeps_the_invariants(name, tmp_path):
    """World where it fails: an ending loses the question, stores something other than what
    was shown, writes no row or two, or leaves the lock or the stream open; or the next
    request does not know what happened."""
    E, r, stored, outcome = await ENDINGS[name](tmp_path)
    await check(E, r, stored, outcome)
    # the next request sees the question and what was stored; the store then grows by two
    before = E.store()
    E.llm.script, E.llm.sidefn = [text("Second answer.")], None
    E.agent.__dict__.pop("_finalize_and_return", None)
    E.agent.__dict__.pop("_turn_generate", None)
    r2 = E.req("and now?", rid="r2")
    await r2.task
    await E.settled()
    sent = [str(m["content"]) for m in E.llm.payloads[-1]["messages"]]
    assert any(Q in c for c in sent)
    assert E.store() == before + [("user", "and now?"), ("assistant", "Second answer.")]
    assert len(E.rows()) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["hard stop", "gone in a tool", "final, server down", "defect in the loop"])
async def test_two_endings_in_a_row(name, tmp_path):
    """World where it fails: the second bad ending in one conversation drops its question,
    or repeats the first one's rows."""
    for i in (1, 2):
        E, r, stored, outcome = await ENDINGS[name](tmp_path)
        await check(E, r, stored, outcome, n=i)
        assert [c for ro, c in E.store() if ro == "user"] == ([Q] if name == "hard stop" else [Q] * i)
        # (a stopped question sent again is the same unanswered row)


@pytest.mark.asyncio
@pytest.mark.parametrize("has_question", [True, False])
async def test_full_history_client_after_a_hangup(has_question, tmp_path):
    """World where it fails: a client that sends its whole history after a disconnect gets
    the question twice in the conversation, or loses it."""
    E, r, *_ = await ENDINGS["gone in a tool"](tmp_path)
    await E.settled()
    E.llm.script = [text("ok then")]
    msgs = ([{"role": "user", "content": Q}] if has_question else []) + [{"role": "user", "content": "and now?"}]
    await E.req(messages=msgs, rid="r2").task
    await E.settled()
    assert [c for ro, c in E.store() if ro == "user"] == [Q, "and now?"]


@pytest.mark.asyncio
async def test_state_of_work_survives_a_hangup(tmp_path):
    """World where it fails: after a disconnect in the middle of the work and a restart,
    the next request does not know what had been done."""
    from ghost_agent.core import step_memory
    E = Env(tmp_path, [call("web_search", {"query": "x"}), frames(hang=20)])
    E.agent.available_tools = {"web_search": E._tool}
    r = E.req()
    await until(lambda: len(E.llm.payloads) == 2)
    r.gone.set()
    await r.task
    await E.settled()
    step_memory._LAST_WORK.clear()
    E.llm.script = [text("ok")]
    await E.req("continue", rid="r2").task
    sent = json.dumps(E.llm.payloads[-1]["messages"], ensure_ascii=False)
    assert "did not finish" in sent and "web_search ×1" in sent


@pytest.mark.asyncio
async def test_a_member_defect_shows_no_draft_and_stores_nothing(tmp_path):
    """World where it fails: the answer that finalize had not yet cleaned for a member is
    sent to the member, or a member's request enters the owner's conversation."""
    E = Env(tmp_path, [text("Markos lives at 5 Invented Street.")])
    E.agent._finalize_and_return = dies()
    r = E.req(headers=MEMBER)
    await r.task
    await E.settled()
    assert b"Invented Street" not in b"".join(r.sent) and b"error_id=" in b"".join(r.sent)
    assert E.store() is None


@pytest.mark.asyncio
async def test_a_probe_hangup_stays_in_a_probe_session(tmp_path):
    """World where it fails: the store after a disconnect makes a probe's conversation the owner's."""
    E, r, *_ = await _gone_in_tool(PROBE)(tmp_path)
    await E.settled()
    assert E.ctx.session_store.get("sx").kind == "probe" and ("user", Q) in E.store()


# ── two requests of one conversation ───────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("fat", [False, True])
@pytest.mark.parametrize("slow_disk", [False, True])
async def test_a_waiting_request_reads_what_the_first_one_stored(fat, slow_disk, tmp_path):
    """World where it fails: a request sent while another one runs answers without the first
    question and its answer (also when the first one's write is slow), or has them twice."""
    E = Env(tmp_path, [text("Alpha is the codename. " * 3, .03), text("ok")])
    if slow_disk:
        real = E.ctx.session_store.append_turn

        def late(*a, **k):
            time.sleep(.3)
            return real(*a, **k)
        E.ctx.session_store.append_turn = late
    a = E.req(rid="a1")
    await until(lambda: E.llm.payloads)
    msgs = ([{"role": "user", "content": Q}] if fat else []) + [{"role": "user", "content": "what does it mean"}]
    b = E.req(messages=msgs, rid="b1")
    await a.task
    await b.task
    await E.settled()
    sent = json.dumps(E.llm.payloads[1]["messages"])
    assert sent.count(Q) == 1 and sent.count("Alpha is the codename. Alpha") == 1
    assert [ro for ro, _ in E.store()] == ["user", "assistant"] * 2
    assert [c for ro, c in E.store() if ro == "user"] == [Q, "what does it mean"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", [False, True])
async def test_a_request_sent_on_done_of_a_streamed_final_has_its_answer(cut, tmp_path):
    """World where it fails: the end marker of a streamed final goes out before the reply is
    stored, so a request sent on it misses the answer."""
    words = "Alpha is the codename. " * 3
    E = Env(tmp_path, [frames(sse({"content": words}), sse(error="gone")) if cut else text(words)]).forced_final()
    real, got = E.ctx.session_store.append_turn, {}

    def late(*a, **k):
        time.sleep(.2)
        return real(*a, **k)
    E.ctx.session_store.append_turn = late

    def on_done(r, b):
        if b"[DONE]" in b and "s" not in got:
            got["s"] = E.store()
    await E.req(on_send=on_done).task
    assert got["s"] and got["s"][-1][0] == "assistant" and "Alpha" in got["s"][-1][1]


@pytest.mark.asyncio
async def test_an_unchanged_history_is_not_rebuilt(tmp_path):
    """World where it fails: every request of a conversation rebuilds its prompt list, so the
    model server re-reads what it holds."""
    E = Env(tmp_path, [text("one"), text("two")])
    await E.req().task
    seen = {}
    real = E.agent.handle_chat

    async def spy(body, *a, **k):
        seen["before"] = body["messages"]
        refresh = body["_history_refresh"]

        async def wrapped():
            await refresh()
            seen["after"] = body["messages"]
        body["_history_refresh"] = wrapped
        return await real(body, *a, **k)
    E.agent.handle_chat = spy
    await E.req("next", rid="r2").task
    assert seen["after"] is seen["before"]


@pytest.mark.asyncio
async def test_a_client_value_for_the_refresh_is_dropped(tmp_path):
    """World where it fails: a request body carrying the route's own key breaks the turn."""
    E = Env(tmp_path, [text("fine")])
    r = E.req(body={"messages": [{"role": "user", "content": Q}], "stream": False, "_history_refresh": "x"})
    await r.task
    assert shown(r)[0] == "fine"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["stop", "gone"])
async def test_a_request_ended_in_the_queue_is_stored_after_the_one_in_front(how, tmp_path):
    """World where it fails: a request stopped or left while it waited vanishes from the
    conversation, is stored before the one in front, or clears the running one's read budget."""
    E = Env(tmp_path, [call("web_search", {"query": "x"}), text("first answer")])
    seen, go = {}, asyncio.Event()

    async def tool(**k):
        seen["armed"] = E.ctx._read_budget
        await go.wait()
        seen["after"] = E.ctx._read_budget
        return "x"
    E.agent.available_tools = {"web_search": tool}
    a = E.req(rid="a1")
    await until(lambda: "armed" in seen)
    b = E.req("the second question", rid="b1")
    await until(lambda: len(E.reg.list()) == 2)
    if how == "stop":
        await E.stop("b1")
    else:
        b.gone.set()
    await b.task
    go.set()
    await a.task
    await E.settled()
    assert seen["armed"] is not None and seen["after"] is seen["armed"]
    s = E.store()
    assert s[:3] == [("user", Q), ("assistant", "first answer"), ("user", "the second question")]
    assert len(E.rows()) == 2


@pytest.mark.asyncio
async def test_a_draining_final_leaves_the_next_requests_read_budget(tmp_path):
    """World where it fails: the end of a streamed final clears the read budget of the
    request that runs by then."""
    E = Env(tmp_path, [text("The report. " * 6)]).forced_final()
    seen, go, held = {}, asyncio.Event(), asyncio.Event()

    async def hold(r, b):
        if b"The report" in b and not held.is_set():
            held.set()
            await go.wait()
    a = E.req(rid="a1", on_send=hold)
    await held.wait()

    async def tool(**k):
        seen["armed"] = E.ctx._read_budget
        go.set()
        await a.task
        seen["after"] = E.ctx._read_budget
        return "x"
    E.agent.max_turns_override = None
    E.agent.available_tools = {"web_search": tool}
    E.llm.script = [call("web_search", {"query": "y"}), text("ok")]
    b = E.req(rid="b1", body={"messages": [{"role": "user", "content": "other"}], "stream": True,
                              "session_id": "other"})
    await b.task
    assert seen["armed"] is not None and seen["after"] is seen["armed"]


@pytest.mark.asyncio
async def test_a_final_closed_before_its_first_chunk_is_recorded(tmp_path):
    """World where it fails: the client leaves between the turn and the first chunk of its
    streamed final: no row, and the read budget stays armed for whatever runs next."""
    E = Env(tmp_path, [text(LONG)]).forced_final()
    final, *_ = await E.agent.handle_chat(
        {"messages": [{"role": "user", "content": Q}], "stream": True, "session_id": "sx"}, None, request_id="r1")
    assert E.ctx._read_budget is not None
    await final.aclose()
    assert [x["outcome"] for x in E.rows()] == ["unknown"]
    assert E.ctx._read_budget is None and not E.reg.list()


# ── one row, and the forced report ─────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", [False, True])
async def test_shutdown_then_cancel_writes_one_row(stopped, tmp_path):
    """World where it fails: a restart during a request books it as the agent's failure, or
    writes the row twice (the shutdown's, then the cancel's)."""
    from ghost_agent import main as M
    E = Env(tmp_path, [frames(hang=20)])
    r = E.req()
    await until(lambda: E.llm.payloads)
    if stopped:
        E.reg.get("r1")._cancel = True
    M.record_turns_cut_by_shutdown(E.agent)
    r.gone.set()
    await r.task
    await E.settled()
    assert [x["outcome"] for x in E.rows()] == ["failed" if stopped else "unknown"]


def _refuted(E):
    """The check of the finished answer says it breaks a rule of the request."""
    from ghost_agent.core.verifier import VerifyResult, VerifyVerdict

    async def verdict(*a, **k):
        return VerifyResult(verdict=VerifyVerdict.REFUTED, confidence=0.95, reasoning="too long",
                            issues=["the reply breaks the word limit"]), None
    E.agent._critic_async_enabled = lambda: False
    E.agent._compute_verifier_verdict = verdict


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["language", "claim", "refuted"])
async def test_a_reply_is_kept_when_no_turn_is_left_to_rewrite_it(why, monkeypatch, tmp_path):
    """World where it fails: an answer that breaks a rule on the last turn is thrown away for
    a repair that has no turn to run in, and the owner gets only the budget note."""
    answer = "The slot is lagging by 42 MB and Elena should drop it."
    if why == "language":
        monkeypatch.setattr("ghost_agent.core.reply_language.reply_language_mismatch",
                            lambda *a, **k: ("English", "Greek"))
    E = Env(tmp_path, [call("web_search", {"query": "x"}), text(answer)])
    E.agent.available_tools = {"web_search": E._tool}
    E.agent.max_turns_override = 2
    if why == "refuted":
        _refuted(E)
    if why == "claim":
        monkeypatch.setattr("ghost_agent.core.code_claims.unbacked_claim_directive",
                            lambda *a, **k: "SYSTEM ALERT: run it")
    r = E.req(stream=False)
    await r.task
    assert answer in shown(r)[0] and "TURN BUDGET" not in shown(r)[0]


@pytest.mark.asyncio
async def test_a_forced_report_is_not_thrown_away(tmp_path):
    """World where it fails: a check refutes the forced report, which is discarded and the
    tools given back; the owner gets the budget note alone."""
    report = "Here is where the work stands: the slot is lagging by 42 MB."
    E = Env(tmp_path, [text(report), call("web_search", {"query": "z"})]).forced_final()
    _refuted(E)
    r = E.req(stream=False)
    await r.task
    assert report in shown(r)[0] and len(E.llm.payloads) == E.final_at


@pytest.mark.asyncio
async def test_a_refuted_answer_with_one_turn_left_is_rewritten_without_tools(tmp_path):
    """World where it fails: the one turn left to correct a refuted answer goes to a tool
    call, and the owner gets the budget note alone."""
    E = Env(tmp_path, [call("web_search", {"query": "x"}), text("The slot is lagging by 42 MB, a long answer."),
                       text("Lagging by 42 MB.")])
    E.agent.available_tools = {"web_search": E._tool}
    E.agent.max_turns_override = 3
    _refuted(E)
    r = E.req(stream=False)
    await r.task
    assert "Lagging by 42 MB." in shown(r)[0] and "a long answer" not in shown(r)[0]
    assert E.llm.payloads[-1].get("tool_choice") == "none" or not E.llm.payloads[-1].get("tools")


@pytest.mark.asyncio
async def test_a_draft_sent_to_repair_is_kept_when_the_budget_ends(monkeypatch, tmp_path):
    """World where it fails: the repair round spends the last turn on a tool call and the
    owner gets the budget note without the answer that existed."""
    answer = "The slot is lagging by 42 MB, tested."
    E = Env(tmp_path, [call("web_search", {"query": "x"}), text(answer), call("web_search", {"query": "y"}, "c2")])
    E.agent.available_tools = {"web_search": E._tool}
    E.agent.max_turns_override = 3
    monkeypatch.setattr("ghost_agent.core.code_claims.unbacked_claim_directive",
                        lambda *a, **k: "SYSTEM ALERT: run it")
    r = E.req(stream=False)
    await r.task
    assert len(E.llm.payloads) == 3 and shown(r)[0].count(answer) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("dead", [True, False])
async def test_a_right_answer_in_the_wrong_language_survives_a_failed_rewrite(stream, dead, monkeypatch, tmp_path):
    """World where it fails: the answer is dropped to be written in the owner's language, the
    server dies in that round or writes nothing, and the owner gets the error alone."""
    answer = "The slot is lagging by 42 MB."
    monkeypatch.setattr("ghost_agent.core.reply_language.reply_language_mismatch",
                        lambda *a, **k: ("English", "Greek"))
    nothing = frames(sse({"content": "Let me look at that."}), sse({}, "stop"))
    E = Env(tmp_path, [text(answer)] + ([frames(exc=httpx.ConnectError("x"))] if dead else [nothing, nothing]))

    async def nothing_again(p):
        return {"choices": [{"message": {"content": "Let me look at that."}}]}
    E.llm.sidefn = nothing_again
    r = E.req(stream=stream)
    await r.task
    assert shown(r)[0].count(answer) == 1 and ("CRITICAL:" in shown(r)[0]) is dead


# ── the edges of a stop and of a cut ───────────────────────────────────────

@pytest.mark.asyncio
async def test_a_stop_after_the_last_word_cuts_nothing(tmp_path):
    """World where it fails: a streamed answer the server had finished is marked as cancelled."""
    async def done_late():
        yield sse({"content": LONG[:300]})
        yield sse({}, "stop")
        await asyncio.sleep(.6)
        yield DONE
    E = Env(tmp_path, [done_late]).forced_final()
    r = E.req()
    await until(lambda: b'"stop"' in b"".join(r.sent) or len(shown(r)[0]) > 200)
    await asyncio.sleep(.1)
    await E.stop()
    await r.task
    await E.settled()
    assert shown(r)[:2] == (LONG[:300].rstrip(), True) or shown(r)[:2] == (LONG[:300], True)
    assert "cancelled" not in E.store()[-1][1] and E.rows()[-1]["outcome"] != "failed"


@pytest.mark.asyncio
async def test_a_final_whose_server_sends_no_end_still_ends(tmp_path):
    """World where it fails: the server closes without its end marker and the client waits."""
    async def no_end():
        yield sse({"content": LONG[:300]})
        yield sse({}, "stop")
    E = Env(tmp_path, [no_end]).forced_final()
    r = E.req()
    await r.task
    assert shown(r)[1]


@pytest.mark.asyncio
async def test_a_cut_final_teaches_nothing(tmp_path):
    """World where it fails: half a reply goes to the long-term memory writer or is judged as an answer."""
    E = Env(tmp_path, [frames(sse({"content": LONG[:400]}), sse(error="stream idle"))]).forced_final()
    kept, judged = [], []

    async def journal(kind, *a, **k):
        kept.append(kind)

    async def verdict(*a, **k):
        judged.append(1)
        return None, None
    E.ctx.args.smart_memory, E.ctx.journal, E.ctx.verifier = 0.9, object(), object()
    E.ctx.args.no_verifier = False
    E.agent._journal_append_safe, E.agent._compute_verifier_verdict = journal, verdict
    r = E.req()
    await r.task
    await E.settled()
    assert "smart_memory" not in kept and not judged


@pytest.mark.asyncio
async def test_the_state_of_work_outlives_a_request_that_only_saw_it(tmp_path):
    """World where it fails: the note of unfinished work is shown to a request that is stopped
    at once, and the one after it knows nothing."""
    E = Env(tmp_path, [call("web_search", {"query": "x"}), frames(hang=20), frames(hang=20)])
    E.agent.available_tools = {"web_search": E._tool}
    for n in (2, 3):
        r = E.req(f"question {n}", rid=f"r{n}")
        await until(lambda: len(E.llm.payloads) == n)
        r.gone.set()
        await r.task
        await E.settled()
    assert "web_search" in json.dumps(E.ctx.scratchpad._data, default=str)


@pytest.mark.asyncio
async def test_a_reply_left_while_it_is_stored_is_stored_once_and_whole(tmp_path):
    """World where it fails: a client that leaves on the last word, while the reply is being
    written, gets it stored as cut, twice, or not at all."""
    E = Env(tmp_path, [text(LONG[:300])]).forced_final()
    real, hit = E.ctx.session_store.append_turn, []

    def late(*a, **k):
        hit.append(1)
        time.sleep(.3)
        return real(*a, **k)
    E.ctx.session_store.append_turn = late
    r = E.req()
    await until(lambda: hit)
    r.gone.set()
    await r.task
    await E.settled()
    assert len(hit) == 1 and [ro for ro, _ in E.store()] == ["user", "assistant"]
    assert R.STREAM_CUT_NOTE not in E.store()[-1][1]


@pytest.mark.asyncio
async def test_a_client_that_leaves_on_the_cancel_note_leaves_one_note(tmp_path):
    """World where it fails: the note of the stop is stored twice."""
    E = Env(tmp_path, [text(LONG, .03)]).forced_final()

    async def leave(r, b):
        if b"Turn cancelled" in b:
            r.gone.set()
            await asyncio.sleep(.5)
    r = E.req(on_send=leave)
    await until(lambda: "Sentence" in shown(r)[0])
    await E.stop()
    await r.task
    await E.settled()
    assert E.store()[-1][1].count("Turn cancelled") == 1 and len(E.rows()) == 1


@pytest.mark.asyncio
async def test_an_error_after_the_reply_was_stored_stores_nothing_more(tmp_path):
    """World where it fails: the reply is stored, sending it breaks, and the request is stored
    a second time with the error."""
    E = Env(tmp_path, [text("The slot is lagging.")])

    async def broken(*a, **k):
        raise KeyError("defect")
        yield b""
    E.llm.stream_openai = broken
    r = E.req(headers={**OWNER, "X-Ghost-Stream": "final"})
    await r.task
    await E.settled()
    assert "error_id=" in shown(r)[2]
    assert E.store() == [("user", Q), ("assistant", "The slot is lagging.")]


@pytest.mark.asyncio
async def test_a_waiting_request_does_not_store_the_system_prompt_again(tmp_path):
    """World where it fails: two overlapping requests of a client that sends its system prompt
    each time leave it twice in the conversation."""
    E = Env(tmp_path, [text("Alpha is the codename. " * 3, .03), text("ok")])

    def msgs(q):
        return [{"role": "system", "content": "Be brief."}, {"role": "user", "content": q}]
    a = E.req(messages=msgs(Q), rid="a1")
    await until(lambda: E.llm.payloads)
    b = E.req(messages=msgs("and then?"), rid="b1")
    await a.task
    await b.task
    await E.settled()
    assert [ro for ro, _ in E.store()] == ["system", "user", "assistant", "user", "assistant"]
