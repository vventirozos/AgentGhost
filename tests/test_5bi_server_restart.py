"""§5BI: the end of an answer, and a model server that goes away, over real connections (`_5bi_server`)."""
import asyncio
import json
import time
from unittest.mock import patch

import httpx
import pytest

import ghost_agent.core.agent as A
import ghost_agent.core.engine as EN
import ghost_agent.core.llm as L
import ghost_agent.core.server_wait as SW
from ghost_agent.api import routes as R
from ghost_agent.core.llm import LLMClient
from ghost_agent.utils.logging import request_id_context
from tests._5ao_app import OWNER
from tests._5bi_server import (DONE, KEEPALIVE, LOADING, ROLE, Chunked, Down, Fast, Loading, Pause, Reset, Server, Status, answer,
                               call, ch, end, error, refused, text, think, tool)
from tests.test_5au_ending import REPORT_TURNS, Env, shown

HALF = "You must NOT delete the backup unless the"
MAKE = call("execute", {"command": "make"})


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("GHOST_EVIDENCE_GATE", "0")
    monkeypatch.setenv("GHOST_QUEUED_MESSAGES", "1")
    monkeypatch.setattr(A, "SERVER_FAULT_PAUSE_S", 0.05, raising=False)
    real, clock = getattr(SW.ServerWait, "sleep"), Fast()
    monkeypatch.setattr(SW, "time", clock)

    async def quick(self, seconds, label=""):
        clock.ahead += seconds * 19 / 20
        await real(self, seconds / 20, label)
    monkeypatch.setattr(SW.ServerWait, "sleep", quick)
    tok = request_id_context.set("r-test")
    yield
    request_id_context.reset(tok)


async def read(client, **k):
    """(thinking, text, arguments, finish, error, exception, lines about the server) of one stream."""
    got = {"r": "", "t": "", "a": "", "fin": None, "err": None, "exc": None, "lines": []}
    try:
        async for x in client.stream_chat_completion({"messages": [{"role": "user", "content": "q"}]}, **k):
            line = SW.wait_text(x)
            if line is not None:
                got["lines"].append(line)
            x = x.decode()
            if not x.startswith("data: {"):
                continue
            try:
                d = json.loads(x[6:])
            except ValueError:              # the half frame of a killed server
                continue
            got["err"] = d.get("error") or got["err"]
            for c in d.get("choices") or []:
                got["r"] += c["delta"].get("reasoning_content") or ""
                got["t"] += c["delta"].get("content") or ""
                for t in c["delta"].get("tool_calls") or []:
                    got["a"] += t["function"].get("arguments") or ""
                got["fin"] = c["finish_reason"] or got["fin"]
    except Exception as e:  # noqa: BLE001
        got["exc"] = e
    return got


async def one(step, **k):
    s = await Server([step]).start()
    c = LLMClient(s.url)
    try:
        return await read(c, **k), s
    finally:
        await c.close()
        s.stop()


# ── the end of an answer ────────────────────────────────────────────────────
WHOLE = {
    "splash": [ROLE, think("a\n"), text("Lima."), end()],
    "splash, keep-alives and empty deltas": [KEEPALIVE, KEEPALIVE, ROLE, ch({}), text("Lima."), ch({}), end()],
    "splash without usage": [ROLE, text("Lima."), ch({}, "stop"), DONE],
    "splash, killed after the finish": [ROLE, text("Lima."), ch({}, "stop")],
    "splash, reset after the finish": [ROLE, text("Lima."), ch({}, "stop"), Reset()],
    "splash, silent after the finish": [ROLE, text("Lima."), ch({}, "stop"), Pause(2)],
    "at the limit": [ROLE, text("Lima."), end("length")],
    "llama-server": Chunked([ROLE, text("Lima."), end()]),
    "llama-server, dead after the finish": Chunked([ROLE, text("Lima."), ch({}, "stop")], whole=False),
    "only [DONE]": [ROLE, text("Lima."), DONE],
    "only usage": [ROLE, text("Lima."), ch({}, usage={"prompt_tokens": 1, "completion_tokens": 1})],
    "no last line end": [ROLE, text("Lima."), b"data: [DONE]"],
}


@pytest.mark.parametrize("name", WHOLE)
async def test_a_whole_answer_is_never_called_cut(name, monkeypatch):
    """Fails where one of the endings the engines really send is taken for a break."""
    monkeypatch.setattr(L, "_STREAM_IDLE_TIMEOUT", 0.3)
    got, s = await one(WHOLE[name])
    assert (got["t"], got["err"], got["exc"], len(s.asked)) == ("Lima.", None, None, 1)


CUT = {
    "splash killed in the text": [ROLE, think("a\n"), text(HALF)],
    "splash killed in thinking": [ROLE, think("a")],
    "splash killed inside a chunk": [ROLE, text(HALF), text("world")[:-20]],
    "splash killed in a tool call": [ROLE, tool(0, "execute", "", "c1"), tool(0, None, '{"command":"rm -r')],
    "reset": [ROLE, text(HALF), Reset()],
    "llama-server": Chunked([ROLE, text(HALF)], whole=False),
}


@pytest.mark.parametrize("name", CUT)
async def test_a_stream_without_its_end_is_a_break(name):
    """Fails where a killed Splash (it closes a stream that has no length) reads as a finished answer, and where a half
    answer is asked again (the second one would follow the first half)."""
    got, s = await one(CUT[name])
    assert "broke mid-response" in str(got["err"]) and got["fin"] is None and len(s.asked) == 1


@pytest.mark.parametrize("step", [[KEEPALIVE, KEEPALIVE], [KEEPALIVE, ROLE], [], [Reset()], [KEEPALIVE, Reset()],
                                  [KEEPALIVE, error("the inference engine stopped unexpectedly. Retry the request")],
                                  [ROLE, error("engine is recovering", code="engine_recovering")],
                                  [ROLE, error("server is shutting down", "unavailable_error", 503)],      # llama-server
                                  refused("engine is recovering; retry shortly", "engine_recovering"), LOADING])
async def test_nothing_of_the_answer_yet_is_asked_again(step):
    """Fails where a keep-alive or the role chunk counts as the answer having begun, or where a refusal that comes as
    an event is handed on as an empty answer."""
    got, s = await one(step)
    assert (got["t"], got["err"], len(s.asked)) == ("All done.", None, 2)


async def test_too_long_said_as_an_event_is_the_http_400():
    """Fails where Splash's late refusal (200, a keep-alive, then the event) does not reach the pruning."""
    got, s = await one([KEEPALIVE, error("prompt does not fit in this server's memory; shorten the conversation",
                                         "invalid_request_error", "context_length_exceeded")])
    e = got["exc"]
    assert isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 400 and "context" in e.response.text
    assert len(s.asked) == 1


async def test_an_error_after_a_part_of_the_answer_is_handed_on():
    """Fails where a fault in the middle is asked again and the answer comes twice."""
    got, s = await one([ROLE, text(HALF), error("the inference engine stopped unexpectedly")])
    assert got["err"]["code"] == "runtime_unavailable" and got["t"] == HALF and len(s.asked) == 1


@pytest.mark.parametrize("framed", [list, Chunked])
async def test_a_line_separator_inside_the_text_costs_nothing(framed):
    """Fails where lines are cut at U+2028 / U+2029 / U+0085: the chunk "not needed" vanished."""
    got, _ = await one(framed([ROLE, text("a change is "), text("not\u2028need\u2029ed\u0085"), text(" today."), end()]))
    assert got["t"] == "a change is not\u2028need\u2029ed\u0085 today."


def test_the_stored_reply_keeps_a_chunk_with_a_line_separator():
    """Fails where the route's reader cuts the frame at U+2028 and stores the reply without it."""
    assert R._sse_delta_text(text("not\u2028needed")) == "not\u2028needed"


async def test_a_large_line_in_pieces():
    """Fails where a line is taken before its end arrived."""
    whole = ROLE + text("Γειά 🙂 " + "x" * 5000) + end()
    for cut in (3, len(ROLE) + 160, len(whole) - 4):
        got, _ = await one([whole[:cut], Pause(0.01), whole[cut:]])
        assert got["t"] == "Γειά 🙂 " + "x" * 5000 and got["err"] is None


@pytest.mark.parametrize("splash", [True, False])
async def test_the_first_byte_limit_covers_the_headers_on_splash(splash, monkeypatch):
    """Fails where a Splash that accepts and stays silent is waited for until the client's 1200 s, and where a
    llama-server that reads a long prompt (no headers until then) is cut at the limit."""
    monkeypatch.setattr(L, "_STREAM_FIRST_BYTE_TIMEOUT", 0.3)
    monkeypatch.setattr(EN, "is_splash", lambda: splash)
    got, _ = await one([Pause(0.9), ROLE, text("Lima."), end()])
    assert ("no response headers" in str(got["err"])) is splash and got["t"] == ("" if splash else "Lima.")


async def test_a_cut_stream_is_not_recorded_as_a_clean_one(monkeypatch):
    """Fails where the recording of a stream the server broke, or failed in, has no mark."""
    monkeypatch.setenv("GHOST_LLM_RECORD", "1")
    seen = []
    monkeypatch.setattr(LLMClient, "_maybe_record_call", staticmethod(lambda *a, **k: seen.append(k.get("ended"))))
    for step in (CUT["splash killed in the text"], [ROLE, text(HALF), error("engine died", code="x")], WHOLE["splash"]):
        await one(step)
    assert seen == ["aborted", "aborted", None]


# ── who waits how long ──────────────────────────────────────────────────────
class _Clock:
    def __init__(self, monkeypatch):
        self.now = 1000.0
        monkeypatch.setattr(SW.time, "monotonic", lambda: self.now)


class _Client:
    upstream_url = "http://127.0.0.1:1"

    def __init__(self):
        self.circuit_breaker = L.NodeCircuitBreaker()


GONE = httpx.ConnectError("refused")


def waited(w, clock, exc=GONE):
    total = 0.0
    while (p := w.pause(exc)) is not None:
        assert 0 < p <= 3
        clock.now += p
        total += p
        assert total < 1000
    w.close()
    return total


def test_a_request_waits_a_minute_in_all(monkeypatch):
    """Fails where each call of a request has its own 60 seconds, or where another request pays for this one."""
    clock, c = _Clock(monkeypatch), _Client()
    assert waited(SW.ServerWait(c, "r1"), clock) == 60
    assert waited(SW.ServerWait(c, "r1"), clock) == 0
    assert waited(SW.ServerWait(c, "r2"), clock) == 60


def test_two_calls_at_once_share_the_minute_once(monkeypatch):
    """Fails where the seconds of two calls that wait side by side are added up, also when one began later."""
    clock, c = _Clock(monkeypatch), _Client()
    a, b = SW.ServerWait(c, "r1"), SW.ServerWait(c, "r1")
    for i in range(10):
        assert a.pause(GONE) and (i < 3 or b.pause(GONE))
        clock.now += 3
    a.close(), b.close()
    assert waited(SW.ServerWait(c, "r1"), clock) == pytest.approx(33, abs=1)      # 27 s seen so far, not 36 or 54


def test_a_closed_step_list_leaves_the_line_to_the_stream():
    """Fails where the line goes into a list nobody reads any more, and the stream is told that it was shown."""
    from ghost_agent.core import progress as PG
    n = PG.ProgressNarrator.__new__(PG.ProgressNarrator)
    n.closed, n._late, n._waits, n._wait_seq, n.seq = True, None, 0, 0, 4
    tok = PG._PARENT.set(n)
    try:
        assert PG.server_wait_line(SW.RESTARTING) is False
        n.late_frames()
        assert PG.server_wait_line(SW.RESTARTING) and PG.server_wait_line("")
        assert [f.get("label") or f.get("gone") for f in n.take_late()] == [SW.RESTARTING, True] and n.take_late() == []
    finally:
        PG._PARENT.reset(tok)


def test_a_complete_answer_gives_the_minute_back(monkeypatch):
    """Fails where a long task may survive only one restart."""
    clock, c = _Clock(monkeypatch), _Client()
    waited(SW.ServerWait(c, "r1"), clock)
    SW.ServerWait(c, "r1").answered()
    assert waited(SW.ServerWait(c, "r1"), clock) == 60


def test_a_server_that_answers_and_dies_again_is_not_waited_for_without_end(monkeypatch):
    """Fails where a first sign of life (`hide`) starts the minute anew."""
    clock, c = _Clock(monkeypatch), _Client()
    w = SW.ServerWait(c, "r1")
    n = 0
    while (p := w.pause(GONE)) is not None:
        clock.now += p
        w.hide()
        n += 1
        assert n < 100


def test_background_calls_share_the_outage(monkeypatch):
    """Fails where a server that is gone costs every helper a minute, one after the other."""
    clock, c = _Clock(monkeypatch), _Client()
    assert waited(SW.ServerWait(c, "job-1", background=True), clock) == 60
    assert [waited(SW.ServerWait(c, r, background=b), clock) for r, b in (("job-2", True), ("SYSTEM", False), ("", False))] \
        == [0, 0, 0]
    clock.now += SW.OUTAGE_FORGOTTEN_S + 1
    assert waited(SW.ServerWait(c, "job-3", background=True), clock) == 60


def test_no_wait_past_the_calls_own_deadline(monkeypatch):
    """Fails where a helper with 5 seconds waits longer than those."""
    clock, c = _Clock(monkeypatch), _Client()
    assert waited(SW.ServerWait(c, "r1", deadline=clock.now + 5), clock) == 5


def test_a_full_queue_is_not_a_restart(monkeypatch):
    """Fails where a server that is only busy is called restarting, or counts as an outage for the others."""
    def http(code, body):
        q = httpx.Request("POST", "http://x")
        return httpx.HTTPStatusError("x", request=q, response=httpx.Response(code, json=body, request=q))
    busy = http(503, {"error": {"code": "frontend_overloaded", "message": "request queue is full"}})
    assert SW.away_line(busy) == SW.BUSY
    assert SW.away_line(http(503, LOADING.body)) == SW.away_line(http(503, "x")) == SW.RESTARTING
    assert SW.away_line(http(500, {})) == SW.away_line(httpx.PoolTimeout("")) == SW.away_line(httpx.ReadTimeout("")) == ""
    clock, c = _Clock(monkeypatch), _Client()
    w = SW.ServerWait(c, "r1")
    assert w.pause(busy) and not SW.known(c).since


async def test_a_background_call_stands_back_when_the_server_returns():
    """Fails where the helper that waited takes the returning server before the owner's request."""
    s = await Server(plain=[Down(0.1, Status(503, {})), answer("helper")]).start()
    c = LLMClient(s.url)
    t = asyncio.ensure_future(c.chat_completion({"messages": []}, is_background=True, task_label="job"))
    await asyncio.sleep(0.03)
    c.foreground_requests = 1
    await asyncio.sleep(0.6)
    assert len(s.asked) == 1 and not t.done()
    c.foreground_requests = 0
    assert (await asyncio.wait_for(t, 8))["choices"][0]["message"]["content"] == "helper"
    await c.close()
    s.stop()


@pytest.mark.parametrize("step", [refused("engine is recovering", "engine_recovering"), LOADING, [Reset()]])
async def test_a_plain_call_waits_too(step):
    """Fails where only the streams wait: the rest of a cut answer is asked for without one."""
    s = await Server(plain=[Down(0.3, step), answer("back")]).start()
    c = LLMClient(s.url)
    assert (await c.chat_completion({"messages": []}, timeout=30))["choices"][0]["message"]["content"] == "back"
    assert len(s.asked) == 2
    await c.close()
    s.stop()


async def test_a_picture_look_on_the_main_server_waits_and_another_node_does_not():
    """Fails where a look of the running request dies in a restart, or where a dead vision machine costs a minute."""
    s = await Server(plain=[Down(0.3, refused("x", "engine_recovering")), answer("a square")]).start()
    c = LLMClient(s.url, visual_nodes=[{"url": s.url, "model": "m"}])
    assert (await c.chat_completion({"messages": []}, use_vision=True))["choices"][0]["message"]["content"] == "a square"
    await c.close()
    c = LLMClient("http://127.0.0.1:9", visual_nodes=[{"url": s.url, "model": "m"}])
    s.plain = [refused("x", "engine_recovering"), answer("late")]
    with pytest.raises(Exception, match="no vision node"):
        await c.chat_completion({"messages": []}, use_vision=True)
    await c.close()
    s.stop()


async def test_the_helpers_on_the_same_server_come_back_with_it():
    """Fails where the helpers' breaker stays open for its minute after the main server answered again."""
    s = await Server(plain=[refused("x", "engine_recovering"), answer("back")]).start()
    c = LLMClient(s.url, worker_nodes=[{"url": s.url + "/", "model": "m"}, {"url": "http://127.0.0.1:9", "model": "o"}])
    urls = [n["url"] for n in c.worker_clients]
    for u in urls * 3:
        c.circuit_breaker.record_failure(u)
    await c.chat_completion({"messages": []})
    assert [c.circuit_breaker.is_available(u) for u in urls] == [True, False]
    await c.close()
    s.stop()


async def test_a_stream_without_a_step_list_hands_the_line_on():
    """Fails where the reader of the streamed final gets no word, or the line never goes."""
    s = await Server([Down(0.4, [])]).start()
    c = LLMClient(s.url)
    got = await read(c)
    assert got["lines"] == [SW.RESTARTING, ""] and got["t"] == "All done."
    await c.close()
    s.stop()


# ── whole requests, through the chat route ──────────────────────────────────
def steps_shown(r):
    out = []
    for x in b"".join(r.sent).decode().split("\n"):
        if x.startswith('data: {"ghost": {"progress"'):
            p = json.loads(x[6:])["ghost"]["progress"]
            out.append("gone" if p.get("gone") else p.get("label") or p.get("summary"))
    return out


async def ask(tmp_path, streams, plain=(), final=False, during=None, stream=True, steps=True, tools=None, ctx=None):
    e, ran = Env(tmp_path, []), []
    if ctx:
        ctx(e)

    async def run(**k):
        ran.append(k)
        return "EXIT CODE: 0\nok"

    async def look(**k):
        return f"result {k.get('query')}"
    e.agent.available_tools = {"execute": run, "web_search": look, **(tools or {})}
    e.agent._rebuild_available_tools = lambda: None
    pre = []
    if final:
        e.agent.max_turns_override = REPORT_TURNS
        pre = [call("web_search", {"query": f"x{i}"}, f"c{i}") for i in range(REPORT_TURNS - 2)]
    s = await Server(pre + list(streams), plain or [answer(None)] * 20).start()
    c = e.ctx.llm_client = e.llm = LLMClient(s.url)
    defs = [{"type": "function", "function": {"name": k, "parameters": {"type": "object", "properties": {}}}}
            for k in e.agent.available_tools]
    with patch("ghost_agent.core.agent.get_active_tool_definitions", return_value=defs):
        r = e.req(stream=stream, headers={**OWNER, **({"X-Ghost-Progress": "steps"} if steps else {})})
        if during:
            await during(e, r, s)
        await r.task
        await e.settled()
    await c.close()
    s.stop()
    return e, r, s, ran


async def test_a_restart_between_two_steps_is_waited_for(tmp_path):
    """Fails where an absence of some seconds ends the request, a tool runs twice, or nothing is said."""
    e, r, s, ran = await ask(tmp_path, [Down(0.5, MAKE)])
    assert shown(r)[0] == "All done." and len(ran) == 1
    assert steps_shown(r)[-2:] == [SW.RESTARTING, "gone"]
    assert "server_wait" not in b"".join(r.sent).decode()


async def test_a_client_without_steps_gets_none(tmp_path):
    """Fails where the line reaches a client that did not ask for steps."""
    e, r, s, ran = await ask(tmp_path, [Down(0.5, MAKE)], steps=False)
    raw = b"".join(r.sent).decode()
    assert shown(r)[0] == "All done." and "restarting" not in raw and "server_wait" not in raw


async def test_a_server_killed_in_the_answer(tmp_path):
    """Fails where the half answer is taken for the whole, is lost, or is written twice."""
    e, r, s, ran = await ask(tmp_path, [Down(0.5, [ROLE, think("a\n"), text(HALF)])], [answer(" copy is verified.")])
    assert shown(r)[0] == HALF + " copy is verified."
    assert SW.RESTARTING in steps_shown(r)


async def test_a_server_killed_in_the_answer_that_stays_away(tmp_path, monkeypatch):
    """Fails where the cut is not said, or the request counts as done."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 3.0)
    e, r, s, ran = await ask(tmp_path, [Down(None, [ROLE, think("a\n"), text(HALF)])])
    assert shown(r)[0].startswith(HALF + "\n\n" + A.TRUNCATED_ANSWER_NOTE)
    assert e.rows()[-1]["outcome"] == "failed"


async def test_a_server_that_stays_away_ends_with_the_steps_done(tmp_path, monkeypatch):
    """Fails where the honest error, its finished steps or the end of the line is missing."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 5.0)
    e, r, s, ran = await ask(tmp_path, [Down(None, MAKE)])
    t = shown(r)[0]
    assert t.startswith("CRITICAL: The upstream LLM server is unreachable") and "- `execute` (make): ok" in t
    assert steps_shown(r)[-2:] == [SW.RESTARTING, "gone"] and A.is_outage_reply(t.split("\n")[0])


async def test_stop_ends_the_waiting_at_once(tmp_path):
    """Fails where a Stop is read only when the server is back."""
    async def during(e, r, s):
        while SW.RESTARTING not in steps_shown(r):
            await asyncio.sleep(0.02)
        during.at = time.monotonic()
        await e.stop()
        await asyncio.wait({r.task}, timeout=8)
        during.took = time.monotonic() - during.at
    e, r, s, ran = await ask(tmp_path, [Down(None, MAKE)], during=during)
    assert during.took < 1.5 and "cancelled by user" in shown(r)[0]


@pytest.mark.parametrize("case", ["headers", "continuation", "pruned"])
async def test_stop_while_the_server_is_silent(tmp_path, case):
    """Fails where the Stop waits for the next chunk, for the rest of a cut answer, or for the answer to a pruned
    conversation, and where the reply then says "cut off"."""
    silent = Pause(6)
    streams, plain, n = {
        "headers": ([silent], (), 1),
        "continuation": ([[ROLE, think("a\n"), text("Part one of the answer. " * 20), end("length")]], [silent], 2),
        "pruned": ([MAKE, refused("prompt exceeds the context window", "context_length_exceeded", 400)], [silent], 3)}[case]

    async def during(e, r, s):
        while len(s.asked) < n:
            await asyncio.sleep(0.02)
        t = time.monotonic()
        await e.stop()
        await asyncio.wait({r.task}, timeout=8)
        during.took = time.monotonic() - t
    e, r, s, ran = await ask(tmp_path, streams, plain, during=during)
    assert during.took < 2 and "cancelled by user" in shown(r)[0] and "cut off" not in shown(r)[0]
    assert case != "continuation" or shown(r)[0].startswith("Part one of the answer.")


async def test_a_stopped_request_has_its_tokens(tmp_path):
    """Fails where the row of a stopped request is written before the stream's count lands."""
    many = [x for i in range(200) for x in (think(f"w{i} "), Pause(0.02))]

    async def during(e, r, s):
        while not s.asked:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.4)
        await e.stop()
    e, r, s, ran = await ask(tmp_path, [[ROLE] + many], during=during)
    assert e.rows()[-1]["tokens_out"] > 5


async def test_a_fault_in_the_thinking_is_the_servers(tmp_path):
    """Fails where the model is told that it stopped, where it is asked again without a pause, or where the reply does
    not name the server."""
    broken = [ROLE, think("let me"), error("the inference engine stopped at /opt/x", code="internal_server_error")]
    e, r, s, ran = await ask(tmp_path, [broken] * 9)
    t = shown(r)[0]
    assert len(s.asked) == 2 and "model server broke off its reply twice (the inference engine stopped at)" in t
    assert "stopped abruptly" not in json.dumps([b for _, b in s.asked]) and A.is_outage_reply(t)
    e, r, s, ran = await ask(tmp_path, [broken])
    assert shown(r)[0] == "All done."


async def test_too_long_as_an_event_is_pruned_and_answered(tmp_path):
    """Fails where the owner reads "empty replies, try again" for a conversation that does not fit."""
    long = [KEEPALIVE, error("prompt does not fit in this server's memory", "invalid_request_error",
                             "context_length_exceeded")]
    e, r, s, ran = await ask(tmp_path, [MAKE, long], [answer("Recovered answer.")])
    assert shown(r)[0] == "Recovered answer."


async def test_a_streamed_final_cut_at_the_limit_says_so(tmp_path):
    """Fails where a report that ends in the middle of a sentence is shown and booked as complete."""
    e, r, s, ran = await ask(tmp_path, [[ROLE, think("a\n"), text("Elena, the disk is full because the"), end("length")]],
                             final=True)
    assert shown(r)[0].startswith("Elena, the disk is full because the\n\n" + A.TRUNCATED_ANSWER_NOTE)
    assert e.rows()[-1]["outcome"] == "failed"


@pytest.mark.parametrize("words", ["Let me check the logs.", "The logs fill the disk, and the old ones can go."])
async def test_a_narrated_final_at_the_limit_keeps_its_retry(tmp_path, words):
    """Fails where a call that was cut at the limit is called a cut answer and the retry that answers is lost."""
    e, r, s, ran = await ask(tmp_path, [[ROLE, think("a\n"), text(words + '\n<tool_call>\n<function name='
                                                                 '"execute">\n<parameter name="command">df'),
                                         end("length")]], [answer("The disk is full because of logs.")] * 3, final=True)
    assert "The disk is full because of logs." in shown(r)[0] and A.TRUNCATED_ANSWER_NOTE not in shown(r)[0]


async def test_a_streamed_final_survives_a_restart_in_its_thinking(tmp_path):
    """Fails where the work of a long request is lost because the server restarted before the report began."""
    e, r, s, ran = await ask(tmp_path, [Down(1.0, [ROLE, think("a")])], [answer("The disk is full because of logs.")],
                             final=True)
    assert shown(r)[0].strip() == "The disk is full because of logs."
    assert e.rows()[-1]["outcome"] != "failed" and steps_shown(r)[-2:] == [SW.RESTARTING, "gone"]


async def test_a_streamed_final_waits_before_it_begins(tmp_path):
    """Fails where the final's own waiting reaches the client as a raw frame, or not at all."""
    e, r, s, ran = await ask(tmp_path, [Down(1.0, [KEEPALIVE])], final=True)
    assert shown(r)[0] == "All done." and steps_shown(r)[-2:] == [SW.RESTARTING, "gone"]
    assert "server_wait" not in b"".join(r.sent).decode()


async def test_a_streamed_final_that_never_comes(tmp_path, monkeypatch):
    """Fails where the second failure leaves the reply empty, or without the steps done."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 5.0)
    e, r, s, ran = await ask(tmp_path, [Down(None, [ROLE, think("a")])], final=True)
    t = shown(r)[0]
    assert t.strip().startswith("CRITICAL: The final answer was not written") and "- `web_search` (x0): ok" in t
    assert t.count("CRITICAL") == 1 and e.rows()[-1]["outcome"] == "failed"


# ── tokens ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("usage,chunks,want", [
    ({"completion_tokens": 400}, (40, 0, 0), (400, 0, 400)),
    ({"completion_tokens": 400}, (30, 10, 0), (300, 100, 400)),
    ({"completion_tokens": 400, "completion_tokens_details": {"reasoning_tokens": 350}}, (30, 5, 5), (350, 25, 400)),
    (None, (30, 10, 5), (30, 10, 45)), ({"completion_tokens": "x"}, (3, 1, 0), (3, 1, 4)), ({}, (0, 0, 0), (0, 0, 0))])
def test_tokens_are_the_servers_count(usage, chunks, want):
    """Fails where chunks are called tokens: 400 tokens in 40 chunks read as 40, and the rate as a tenth."""
    assert A._tokens_by_channel(usage, *chunks) == want


async def test_the_rate_uses_the_servers_count(tmp_path, monkeypatch):
    """Fails where the report reserve of a request with a deadline, or the log line, is written from the chunk count."""
    from ghost_agent.core import task_state
    seen = []
    monkeypatch.setattr(task_state, "note_reply_tokens", lambda rid, n, s: seen.append(n))
    lines, real = [], A.pretty_log
    monkeypatch.setattr(A, "pretty_log", lambda t, c="", **k: (lines.append(str(c)), real(t, c, **k))[1])
    await ask(tmp_path, [[ROLE] + [think("w " * 10)] * 40 + [think("\n"), text("Lima."), end(out=400, thought=390)]])
    assert seen == [400]
    assert any("reasoning: 390 tokens / 801 chars" in x and "content: 10 tokens / 5 chars" in x for x in lines)


# ── a server that takes the connection and answers nothing (Splash while it loads its model) ────────────────────
@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(SW, "SILENT_S", 0.15)
    monkeypatch.setattr(SW, "SAY_S", 0.1)
    monkeypatch.setattr(SW, "PING_S", 0.4)


async def test_a_restart_that_takes_connections_is_said_and_waited_for(tmp_path, fast):
    """Fails where a loading Splash is a request that hangs without a word."""
    e, r, s, ran = await ask(tmp_path, [Loading(0.9, MAKE)])
    assert shown(r)[0] == "All done." and len(ran) == 1 and len(s.asked) == 2
    assert steps_shown(r)[-2:] == [SW.RESTARTING, "gone"]


@pytest.mark.parametrize("final", [False, True])
async def test_a_server_that_only_takes_connections_ends_like_one_that_is_gone(tmp_path, monkeypatch, fast, final):
    """Fails where the silence is not part of the minute (two first-byte limits, 6 minutes), or where the reply says
    that an answer "broke off" that never began."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 1.5)
    t = time.monotonic()
    e, r, s, ran = await ask(tmp_path, [Loading(None, MAKE)] if not final else [Loading(None, [ROLE, think("a")])],
                             final=final)
    x = shown(r)[0].strip()
    assert time.monotonic() - t < 5 and "broke off" not in x and "ok" in x
    assert x.startswith("CRITICAL: The final answer was not written" if final
                        else "CRITICAL: The upstream LLM server is unreachable")
    assert steps_shown(r)[-2:] == [SW.RESTARTING, "gone"] and e.rows()[-1]["outcome"] == "failed"


@pytest.mark.parametrize("splash", [True, False])
@pytest.mark.parametrize("way", ["stream", "plain", "look", "helper"])
async def test_a_working_server_may_be_silent_for_longer(monkeypatch, fast, way, splash):
    """Fails where a queue, a long prompt, a picture or an answer that is not streamed is taken for a restart."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 0.3)
    monkeypatch.setattr(EN, "is_splash", lambda: splash)
    s = await Server([[Pause(1.2), ROLE, text("late"), end()]]).start()
    c = LLMClient(s.url, visual_nodes=[{"url": s.url, "model": "m"}], worker_nodes=[{"url": s.url, "model": "m"}])
    if way == "stream":
        got = await read(c)
        assert (got["t"], got["lines"], got["exc"]) == ("late", [], None)
    else:
        real = s._serve

        async def slow(r, w):
            head = await r.readuntil(b"\r\n\r\n")
            if head.startswith(b"POST"):
                await asyncio.sleep(1.2)
            q = asyncio.StreamReader()
            q.feed_data(head + (await r.readexactly(int(head.lower().split(b"content-length:")[1].split()[0]))
                                if head.startswith(b"POST") else b""))
            await real(q, w)
        s.stop()
        s.srv = await asyncio.start_server(slow, "127.0.0.1", s.port)
        k = {"plain": {}, "look": {"use_vision": True}, "helper": {"use_worker": True}}[way]
        assert (await c.chat_completion({"messages": []}, **k))["choices"][0]["message"]["content"] == "helper"
    assert s.pinged == 1 and len(s.asked) == 1 and not SW.known(c).since
    await c.close()
    s.stop()


async def test_a_server_that_says_it_is_loading_is_away(monkeypatch, fast):
    """Fails where the 503 of a loading server is read as "it answers": the request then waits without an end."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 0.6)
    s = await Server([[Pause(6), ROLE]]).start()
    s.health = Status(503, {})
    c = LLMClient(s.url)
    t = time.monotonic()
    got = await read(c)
    assert isinstance(got["exc"], httpx.ConnectTimeout) and time.monotonic() - t < 3 and got["lines"]
    await c.close()
    s.stop()


async def test_a_question_that_could_not_be_asked_says_nothing(monkeypatch, fast):
    """Fails where our own full connection pool is read as a server that is away."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 0.3)
    s = await Server([[Pause(1.0), ROLE, text("late"), end()]]).start()
    c = LLMClient(s.url)

    async def full(*a, **k):
        raise httpx.PoolTimeout("")
    monkeypatch.setattr(c.http_client, "get", full)
    got = await read(c)
    assert (got["t"], got["lines"], got["exc"]) == ("late", [], None)
    await c.close()
    s.stop()


async def test_a_helper_on_the_loading_server_uses_the_same_minute(monkeypatch, fast):
    """Fails where a helper pool on the main server hangs until its own timeout, and the request's minute begins after."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 1.0)
    s = await Server().start()
    s.loaded.clear()
    c = LLMClient(s.url, worker_nodes=[{"url": s.url, "model": "m"}])
    c._node_slot_caps[s.url] = 1
    t = time.monotonic()
    with pytest.raises(httpx.ConnectTimeout):
        await c.chat_completion({"messages": []}, use_worker=True, timeout=30)
    assert time.monotonic() - t < 2.5
    await c.close()
    s.stop()


async def test_the_minute_begins_at_the_send(monkeypatch, fast):
    """Fails where the seconds before the first question are waited on top of the minute."""
    monkeypatch.setattr(SW, "SILENT_S", 1.0)
    monkeypatch.setattr(SW, "WAIT_MAX_S", 1.05)
    s = await Server().start()
    s.loaded.clear()
    c = LLMClient(s.url)
    t = time.monotonic()
    assert isinstance((await read(c))["exc"], httpx.ConnectTimeout) and time.monotonic() - t < 1.9
    await c.close()
    s.stop()


async def test_a_refused_helper_still_falls_back_at_once():
    """Fails where a helper waits for the main server although its caller has a way without it."""
    c = LLMClient("http://127.0.0.1:9", worker_nodes=[{"url": "http://127.0.0.1:9", "model": "m"}])
    c._node_slot_caps["http://127.0.0.1:9"] = 1
    t = time.monotonic()
    with pytest.raises(Exception):
        await c.chat_completion({"messages": []}, use_worker=True, off_main_only=True)
    assert time.monotonic() - t < 1.0
    await c.close()


@pytest.mark.parametrize("stream", [True, False])
async def test_a_request_nobody_waits_for_is_closed(fast, stream):
    """Fails where giving up, or a Stop, leaves the sent request open: the server would answer it to nobody."""
    s = await Server().start()
    s.loaded.clear()
    c = LLMClient(s.url)
    t = asyncio.ensure_future(read(c) if stream else c.chat_completion({"messages": []}))
    await asyncio.sleep(0.4)
    t.cancel()
    await asyncio.wait({t})
    await asyncio.sleep(0.05)
    assert not c.http_client._transport._pool.connections
    await c.close()
    s.stop()


async def test_the_server_may_come_back_with_another_model(monkeypatch):
    """Fails where the waiting request goes out in the form of the model that is gone: Splash answers a request that
    names another model with a 404."""
    monkeypatch.setitem(EN._main, "engine", "llama")
    s = await Server([Down(0.2, [])]).start()
    c = LLMClient(s.url)
    asked = []

    async def back():
        asked.append(s.pinged)
        EN.set_main("splash")
    c.on_server_back = back
    async for _ in c.stream_chat_completion({"model": "old", "messages": [{"role": "user", "content": "q"}]}):
        pass
    assert [b.get("model") for _, b in s.asked] == ["old", None] and asked == [1]
    await c.close()
    s.stop()


async def test_a_request_held_by_the_loading_server_is_sent_again_for_another_model(monkeypatch, fast):
    """Fails where the request that waited inside the loading server keeps the form of the model that is gone."""
    monkeypatch.setitem(EN._main, "engine", "llama")
    s = await Server([[Pause(9), ROLE], [ROLE, text("new"), end()]]).start()
    s.loaded.clear()
    asyncio.get_running_loop().call_later(0.6, s.loaded.set)
    c = LLMClient(s.url)

    async def back():
        old = not EN.is_splash()
        EN.set_main("splash")
        return old
    c.on_server_back = back
    got, t = [], time.monotonic()
    async for x in c.stream_chat_completion({"model": "old", "messages": [{"role": "user", "content": "q"}]}):
        got.append(x)
    assert time.monotonic() - t < 4 and b"new" in b"".join(got) and [b.get("model") for _, b in s.asked] == ["old", None]
    await c.close()
    s.stop()


async def test_the_agent_asks_which_model_it_is_at_once(tmp_path, monkeypatch):
    """Fails where the re-sync after an outage waits out its minute, or where nobody asks."""
    from ghost_agent.core import model_boot as MB
    e, synced = Env(tmp_path, []), []
    monkeypatch.setitem(MB._state, "booted", True)
    monkeypatch.setitem(MB._state, "asked_at", time.monotonic())
    monkeypatch.setattr(MB, "_sync", lambda *a: synced.append(1) or {})
    a = A.GhostAgent(e.ctx)
    assert e.ctx.llm_client.on_server_back == a._model_after_outage
    await a._model_resync()
    assert not synced
    await a._model_after_outage()
    assert synced == [1]


async def test_stop_while_a_tool_runs(tmp_path):
    """Fails where a Stop during a tool starts another generation, or loses that it was a Stop."""
    async def slow(**k):
        await asyncio.sleep(0.6)
        return "EXIT CODE: 0\nok"

    async def during(e, r, s):
        while "Running execute…" not in steps_shown(r):
            await asyncio.sleep(0.02)
        await e.stop()
        await asyncio.wait({r.task}, timeout=8)
    e, r, s, ran = await ask(tmp_path, [MAKE], during=during, tools={"execute": slow})
    assert "cancelled by user" in shown(r)[0] and len(s.asked) == 1


# ── what a cut answer leaves behind ─────────────────────────────────────────
async def test_the_final_asked_again_says_its_cut_too(tmp_path):
    """Fails where the second try ends at the output limit and is shown and booked as complete."""
    e, r, s, ran = await ask(tmp_path, [[ROLE, think("a")]], [answer("Elena, the disk is full because the", "length")],
                             final=True)
    assert shown(r)[0].strip().startswith("Elena, the disk is full because the\n\n" + A.TRUNCATED_ANSWER_NOTE)
    assert e.rows()[-1]["outcome"] == "failed"


@pytest.mark.parametrize("cut", [True, False])
async def test_a_cut_answer_is_no_memory(tmp_path, cut):
    """Fails where half an answer and its note are journalled for the memory, or a whole answer is not."""
    kept = []

    def ctx(e):
        e.ctx.args.smart_memory, e.ctx.journal = 0.5, object()

        async def keep(kind, d, *a, **k):
            kept.append(kind)
        e.agent._journal_append_safe = keep
    e, r, s, ran = await ask(tmp_path, [[ROLE, think("a\n"), text(HALF)] + ([] if cut else [end()])], ctx=ctx)
    assert (A.TRUNCATED_ANSWER_NOTE in shown(r)[0]) is cut and ("smart_memory" in kept) is not cut


async def test_no_half_frame_reaches_the_client(tmp_path):
    """Fails where a streamed final killed inside a chunk hands the broken frame on."""
    e, r, s, ran = await ask(tmp_path, [[ROLE, think("a\n"), text(HALF), text("world")[:-20]]], final=True)
    for x in b"".join(r.sent).decode().split("\n"):
        if x.startswith("data: ") and x != "data: [DONE]":
            json.loads(x[6:])
    assert shown(r)[0].startswith(HALF)


@pytest.mark.parametrize("cut", [
    [ROLE, think("t\n"), tool(0, "execute", "", "c1"), tool(0, None, '{"command":"rm -r')],
    [ROLE, think("t\n"), tool(0, "execute", "", "c1"), tool(0, None, '{"command":"' + "echo one; " * 40)],
    [ROLE, think("t\n"), text('I run it.\n<tool_call>\n<function name="execute">\n<parameter name="command">rm -r')]])
async def test_a_call_the_server_cut_is_not_the_models_mistake(tmp_path, cut):
    """Fails where the model is told that its JSON, its XML or the length was wrong."""
    e, r, s, ran = await ask(tmp_path, [cut])
    told = json.dumps(s.asked[-1][1]["messages"], ensure_ascii=False)
    assert not ran and "the model server broke off while your" in told
    told = told[told.index("the model server broke off while your") - 200:]
    assert not any(w in told for w in ("Invalid JSON", "output limit", "shorten"))


async def test_a_write_the_server_cut_is_kept_and_no_limit_is_blamed(tmp_path):
    """Fails where the model is told of an output limit it never reached."""
    from ghost_agent.tools.file_system import tool_file_system
    box = tmp_path / "box"
    box.mkdir()

    async def fs(**k):
        return await tool_file_system(sandbox_dir=box, **k)
    args = json.dumps({"operation": "write", "path": "kos.txt", "content": "a line of the guide to Kos\n" * 60})
    e, r, s, ran = await ask(tmp_path, [[ROLE, think("t\n"), tool(0, "file_system", "", "c1"),
                                         tool(0, None, args[:-90])]], tools={"file_system": fs})
    told = json.dumps(s.asked[-1][1]["messages"])
    assert "was CUT OFF" in told and "output limit" not in told[told.index("was CUT OFF") - 200:]
    assert (box / "kos.txt").read_text().startswith("a line of the guide")


# ── pins for wrong versions a reader made ───────────────────────────────────
async def test_an_answer_that_ends_in_an_error_gives_no_minute_back():
    """Fails where a server that fails in every answer is waited for a minute each time."""
    s = await Server([[ROLE, text(HALF), error("engine died")]]).start()
    c = LLMClient(s.url)
    SW.known(c).request("r-test")["used"] = 40.0
    await read(c)
    assert SW.known(c).request("r-test")["used"] == 40.0
    await read(c)
    assert SW.known(c).request("r-test")["used"] == 0.0
    await c.close()
    s.stop()


def test_the_line_stays_until_the_last_waiting_call_is_done():
    """Fails where the first of two waiting calls takes the line away."""
    from ghost_agent.core import progress as PG
    n = PG.ProgressNarrator.__new__(PG.ProgressNarrator)
    n._waits, n._wait_seq, n.seq = 0, 0, 4
    first = n.wait_frame(SW.RESTARTING)
    assert first["seq"] == 5 and n.wait_frame(SW.RESTARTING) is None
    assert n.wait_frame("") is None and n.wait_frame("") == {"seq": 5, "gone": True} and n.wait_frame("") is None


async def test_the_next_try_has_only_what_is_left_of_the_calls_time():
    """Fails where a call with 20 seconds waits for the server and then has its 20 seconds again."""
    s = await Server(plain=[refused("x", "engine_recovering"), answer("back")]).start()
    c = LLMClient(s.url)
    seen, real = [], c.http_client.post

    async def post(*a, **k):
        seen.append(k["timeout"])
        return await real(*a, **k)
    c.http_client.post = post
    await c.chat_completion({"messages": []}, timeout=20)
    assert len(seen) == 2 and seen[1] <= seen[0] - 0.04
    await c.close()
    s.stop()


async def test_what_had_arrived_before_a_stop_is_kept():
    """Fails where the chunk that lay ready when the Stop came is dropped."""
    stop = []

    async def source():
        yield "a"
        yield "b"
        stop.append(1)
        await asyncio.sleep(5)
        yield "late"
    assert [x async for x in A._until_stopped(source(), lambda: bool(stop))] == ["a", "b"]


async def test_a_background_stream_shares_the_outage():
    """Fails where a background stream has a minute of its own while the server has been away for longer."""
    c = LLMClient("http://127.0.0.1:9")
    SW.known(c).since, SW.known(c).last = time.monotonic() - 61, time.monotonic()
    t = time.monotonic()
    got = {"exc": None}
    try:
        async for _ in c.stream_chat_completion({"messages": []}, is_background=True):
            pass
    except httpx.ConnectError as e:
        got["exc"] = e
    assert got["exc"] and time.monotonic() - t < 0.8
    await c.close()


# ── the server answers the question again, or late ──────────────────────────
def test_the_clock_stands_while_the_server_works(monkeypatch):
    """Fails where a slow answer to the question starts a clock that goes on while the server works."""
    for background in (False, True):
        clock, c = _Clock(monkeypatch), _Client()
        w = SW.ServerWait(c, "r1", background=background)
        assert w.pause(GONE, since=clock.now - 4)
        clock.now += 6
        w._is_back()
        assert not SW.known(c).since
        clock.now += 90
        assert waited(w, clock) == 50                                   # 10 s are kept, the 90 s of work are not waiting


def test_a_request_that_brings_the_server_down_is_not_sent_for_ever(monkeypatch):
    """Fails where the clock stands during the work and nothing else counts: 20 times two minutes."""
    clock, c = _Clock(monkeypatch), _Client()
    w, sent = SW.ServerWait(c, "r1"), 1
    while w.pause(GONE) is not None:
        sent += 1
        assert sent < 9
        clock.now += 2
        w._is_back()
        clock.now += 120
    assert sent == 3


async def test_an_old_slow_answer_does_not_end_a_background_call(fast):
    """Fails where one slow answer to the question is remembered as an outage by the background calls after it."""
    s = await Server([[Pause(1.0), ROLE, text("first"), end()], [Pause(1.0), ROLE, text("late"), end()]]).start()
    s.health_after = [0.2, 0.2]
    c = LLMClient(s.url)
    assert (await read(c))["t"] == "first" and not SW.known(c).since
    s.streams.insert(0, [Pause(1.0), ROLE, text("late"), end()])
    s.health_after = [0.2]
    w = SW.ServerWait(c, "", background=True)
    SW.known(c).since = SW.known(c).last = SW.time.monotonic() - 58
    sent = c.http_client.post("/v1/chat/completions", json={"stream": True})
    assert (await w.answer(sent)).status_code == 200 and not SW.known(c).since
    w.close()
    await c.close()
    s.stop()


async def test_the_line_goes_when_the_answer_comes_late(monkeypatch, fast):
    """Fails where a slow answer to the question counts as none (the healthy request ends at the minute), or where the
    line stays although the server answered."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 0.8)
    s = await Server([[Pause(1.5), ROLE, text("late"), end()]]).start()
    s.health_after = [0.25] * 9
    c = LLMClient(s.url)
    seen, at = [], []
    async for x in c.stream_chat_completion({"messages": []}):
        line = SW.wait_text(x)
        if line is not None or b"late" in x:
            seen.append("late" if line is None else line)
            at.append(time.monotonic())
    assert seen == [SW.RESTARTING, "", "late"] and s.pinged == 1
    assert at[2] - at[1] > 0.5                              # gone with the answer to the question, not with the first word
    await c.close()
    s.stop()


async def test_the_question_is_asked_again_when_it_could_not_be_asked(monkeypatch, fast):
    """Fails where one full connection pool ends the asking: a server that is away is then waited for without an end."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 1.0)
    s = await Server().start()
    s.loaded.clear()
    c = LLMClient(s.url)
    real, n = c.http_client.get, []

    async def first_full(*a, **k):
        n.append(1)
        if len(n) == 1:
            raise httpx.PoolTimeout("")
        return await real(*a, **k)
    monkeypatch.setattr(c.http_client, "get", first_full)
    got = await asyncio.wait_for(read(c), 5)
    assert isinstance(got["exc"], httpx.ConnectTimeout) and got["lines"] and len(n) > 1
    await c.close()
    s.stop()


async def test_real_seconds_count_not_planned_ones(monkeypatch, fast):
    """Fails where a server that says 503 to the question at once uses up its minute in half the time."""
    monkeypatch.setattr(SW, "WAIT_MAX_S", 2.0)
    s = await Server([[Pause(9), ROLE]]).start()
    s.health = Status(503, {})
    c = LLMClient(s.url)
    t = time.monotonic()
    assert isinstance((await read(c))["exc"], httpx.ConnectTimeout) and 1.9 < time.monotonic() - t < 3.2
    await c.close()
    s.stop()


async def test_a_helper_that_was_answered_gives_the_minute_back(fast):
    """Fails where the wait of a helper call stays on the request's minute after the server answered it."""
    s = await Server().start()
    s.loaded.clear()
    asyncio.get_running_loop().call_later(0.6, s.loaded.set)
    c = LLMClient(s.url, worker_nodes=[{"url": s.url, "model": "m"}])
    c._node_slot_caps[s.url] = 1
    SW.known(c).request("r-test")["used"] = 20.0
    await c.chat_completion({"messages": []}, use_worker=True)
    assert len(s.asked) == 1 and SW.known(c).request("r-test")["used"] == 0.0
    await c.close()
    s.stop()


async def test_an_answer_nobody_reads_any_more_is_closed():
    """Fails where an answer that came in the moment of a Stop keeps its connection."""
    s = await Server([[ROLE, Pause(9)]]).start()
    c = LLMClient(s.url)
    sent = asyncio.ensure_future(c.http_client.send(
        c.http_client.build_request("POST", "/v1/chat/completions", json={"stream": True}), stream=True))
    await asyncio.wait({sent})
    SW.let_go(sent)
    await asyncio.sleep(0.05)
    assert sent.result().is_closed and not c.http_client._transport._pool.connections
    await c.close()
    s.stop()


async def test_the_final_asked_again_closes_its_code(tmp_path):
    """Fails where the note of a cut stands inside the open code block and is read as code."""
    e, r, s, ran = await ask(tmp_path, [[ROLE, think("a")]],
                             [answer("Elena, run this:\n```sh\ndf -h | sort", "length")], final=True)
    assert "df -h | sort\n```\n\n" + A.TRUNCATED_ANSWER_NOTE in shown(r)[0]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("cured", [True, False])
async def test_a_name_the_new_model_does_not_know(monkeypatch, stream, cured):
    """Fails where a model that came during a tool step answers 404 to the old name and the request ends with it, or
    where it is asked again and again."""
    monkeypatch.setitem(EN._main, "engine", "llama")
    no = Status(404, {"error": {"message": "model old not found", "code": "model_not_found"}})
    s = await Server([no] if cured else [no] * 5, [no] if cured else [no] * 5).start()
    c = LLMClient(s.url)

    async def back():
        EN.set_main("splash")
        return True
    c.on_server_back = back
    p, bad = {"model": "old", "messages": [{"role": "user", "content": "q"}]}, None
    try:
        if stream:
            async for _ in c.stream_chat_completion(p):
                pass
        else:
            await c.chat_completion(p)
    except httpx.HTTPStatusError as e:
        bad = e.response.status_code
    assert [b.get("model") for _, b in s.asked] == ["old", None] and bad == (None if cured else 404)
    await c.close()
    s.stop()
