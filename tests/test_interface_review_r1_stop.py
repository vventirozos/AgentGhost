"""Review r1, findings 3, 4, 6b and 6c: a turn the agent stopped is a stopped task at the web server, however the
stop arrived and however late the agent said so.

Worlds where these fail:
  3   a stop WORD goes to the turn inbox, the agent answers `path: "cancel"`, and the web server passes the
      answer on and learns nothing: other readers get a clean end, and "Reply ready" is pushed.
  4   the agent ends the stream first and answers the cancel a moment later: the task is already "done", so
      it is not marked, a later reader gets a whole reply, and a push follows.
  6b  `data:[DONE]` (no space), or the marker followed by more bytes in one chunk, is not seen as the end
      marker: a stopped stream then says [DONE] twice.
  6c  a second Stop that arrives while the first still waits for the agent asks the agent again, is told
      "no such turn" and reports a stopped turn as not stopped.
"""
import asyncio
import itertools
import json
import re

import httpx
import pytest

from tests.test_interface_review_f1_f7 import (  # noqa: F401  (fixtures and the harness)
    DONE, STOPPED, _Req, _Turn, _frame, _iface, _isolated, _read, agent, pushes, server,
)


class _SessionTurn(_Turn):
    """A `_Turn` of one conversation, with what the agent's turn inbox answers."""

    def __init__(self, agent, inbox, cancel=None):
        async def _no(turn):
            return httpx.Response(404, json={"cancelled": False})
        super().__init__(agent, cancel or _no)
        self.inbox, base = inbox, self._answers

        async def answers(req):
            if req.url.path == "/api/turn/inbox":
                return await self.inbox(self, req)
            return await base(req)
        agent.on(answers)

    async def start(self, session="s-elena", headers=None):
        resp = await server.chat_proxy(_Req({"stream": True, "session_id": session,
                                             "messages": [{"role": "user", "content": "the question"}]}, headers))
        tid = resp.headers["X-Task-ID"]
        await asyncio.sleep(0.05)
        return tid, server.active_chat_tasks[tid]


def _stops(names, ends_first=True):
    """The agent's inbox: it stops the turn (the stream ends) and answers `cancel`, naming what ``names(task rid)`` gives."""
    async def inbox(turn, req):
        asked = json.loads(req.content)
        if ends_first:
            turn.finish.set()
            await asyncio.sleep(0.05)                    # the stream has ended by the time the answer is back
        return httpx.Response(200, json={"path": "cancel", "undelivered": [], **names(turn.rid, asked)})
    return inbox


@pytest.mark.parametrize("names", [
    lambda rid, asked: {"request_id": rid, "request_ids": [rid]},
    lambda rid, asked: {"request_id": "an-older-turn", "request_ids": ["an-older-turn", rid]},
    lambda rid, asked: {},                                           # the agent names none: the conversation is the name
], ids=["by its id", "among the ids", "by the conversation"])
@pytest.mark.parametrize("ends_first", [True, False], ids=["the stream ended first", "the stream still runs"])
async def test_a_stop_word_through_the_inbox_ends_the_task_as_stopped(agent, pushes, monkeypatch, names, ends_first):
    monkeypatch.setattr(server, "STOP_DRAIN_GRACE_S", 0.2)
    turn = _SessionTurn(agent, _stops(names, ends_first))
    tid, task = await turn.start()
    turn.rid = task["request_id"]
    other_tab = asyncio.ensure_future(_read(task))
    async with _iface() as c:
        answer = await c.post("/api/turn/inbox", json={"session_id": "s-elena", "text": "stop"})
        assert answer.json()["path"] == "cancel"                     # the agent's answer, as it was
        if ends_first and not names(turn.rid, {}):
            # round 2: with no turn named, only a reply still RUNNING is taken for the one stopped
            # (the newest finished reply of the conversation was marked: a whole reply shown as stopped)
            assert (await c.get(f"/api/chat/task/{tid}/state")).json()["cancelled"] is False
            other_tab.cancel()
            return
        assert (await c.get(f"/api/chat/task/{tid}/state")).json()["cancelled"] is True
        late = (await c.get(f"/api/chat/resume/{tid}?offset=0")).content
    assert late.count(STOPPED) == 1 and late.count(b"[DONE]") == 1
    if not ends_first:                                               # a reader still on the stream is told too
        assert (await asyncio.wait_for(other_tab, 3)).count(STOPPED) == 1
    other_tab.cancel()
    await asyncio.sleep(0.4)
    assert pushes == []


@pytest.mark.parametrize("answer, asked", [
    ({"path": "inject", "request_id": "RID"}, {"session_id": "s-elena", "text": "and Markos too"}),
    ({"path": "queue", "reason": "the turn is finishing"}, {"session_id": "s-elena", "text": "stop"}),
    ({"path": "cancel"}, {"session_id": "s-markos", "text": "stop"}),                      # another conversation's stop
    ({"path": "cancel", "request_id": "another-turn"}, {"session_id": "s-elena", "text": "stop"}),   # a turn that is not here
    ({"path": "cancel"}, {"text": "stop"}),
], ids=["inject", "queue", "another conversation", "another turn", "no conversation named"])
async def test_an_inbox_answer_that_stopped_nothing_here_marks_nothing(agent, pushes, answer, asked):
    async def inbox(turn, req):
        return httpx.Response(200, json={k: (turn.rid if v == "RID" else v) for k, v in answer.items()})
    turn = _SessionTurn(agent, inbox)
    tid, task = await turn.start()
    turn.rid = task["request_id"]
    async with _iface() as c:
        assert (await c.post("/api/turn/inbox", json=asked)).json()["path"] == answer["path"]
        await asyncio.sleep(0.05)
        assert not task.get("cancelled") and not task["done"]
        turn.finish.set()
        assert (await c.get(f"/api/chat/resume/{tid}?offset=0")).content == _frame("part one ") + _frame("part two") + DONE
    await asyncio.sleep(0.4)
    assert pushes == ["Reply ready — the question"]


@pytest.mark.parametrize("route", ["chat", "turn"])
async def test_a_cancel_answered_after_the_stream_ended_still_ends_the_task_as_stopped(agent, pushes, route):
    """A hard cancel: the agent tears the stream down at once and answers the cancel a moment later."""
    async def cancel(turn):
        turn.finish.set()
        await asyncio.sleep(0.1)
        return httpx.Response(200, json={"cancelled": True, "mode": "hard"})
    turn = _Turn(agent, cancel)
    tid, task = await turn.start()
    async with _iface() as c:
        if route == "chat":
            r = await c.post(f"/api/chat/cancel/{tid}")
            assert r.json()["status"] == "cancelled"
        else:
            r = await c.post("/api/turn/cancel", json={"request_id": task["request_id"]})
            assert r.json()["cancelled"] is True
        assert task["done"] is True
        assert (await c.get(f"/api/chat/task/{tid}/state")).json()["cancelled"] is True
        late = (await c.get(f"/api/chat/resume/{tid}?offset=0")).content
    assert late == _frame("part one ") + _frame("part two") + DONE + STOPPED
    await asyncio.sleep(0.4)
    assert pushes == []


@pytest.mark.parametrize("how", ["acked", "long ago", "another id"])
async def test_a_reply_that_was_read_or_is_old_stays_a_whole_reply_whatever_is_cancelled_later(agent, pushes, how):
    async def cancel(turn):
        return httpx.Response(200, json={"cancelled": True})
    turn = _SessionTurn(agent, _stops(lambda rid, asked: {}, ends_first=False), cancel)
    tid, task = await turn.start()
    turn.rid = task["request_id"]
    turn.finish.set()
    await asyncio.wait_for(asyncio.shield(task["background_task"]), 5)
    async with _iface() as c:
        if how == "acked":
            assert (await c.post(f"/api/chat/ack/{tid}")).status_code == 200
        elif how == "long ago":
            task["finished_at"] -= server.STOP_LATE_MARK_S + 1
        rid = "another-turn" if how == "another id" else task["request_id"]
        assert (await c.post("/api/turn/cancel", json={"request_id": rid})).json() == {"cancelled": True}
        if how != "another id":                  # and a stop word for the conversation, which names no turn
            assert (await c.post("/api/turn/inbox", json={"session_id": "s-elena", "text": "stop"})).json()["path"] == "cancel"
        await asyncio.sleep(0.05)
        assert (await c.get(f"/api/chat/task/{tid}/state")).json()["cancelled"] is False
        assert (await c.get(f"/api/chat/resume/{tid}?offset=0")).content == _frame("part one ") + _frame("part two") + DONE


# ── 6c ───────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("accepts", [True, False])
async def test_two_stops_at_once_ask_the_agent_once_and_get_the_same_verdict(agent, monkeypatch, accepts):
    async def cancel(turn):
        if turn.cancel_calls > 1:                # what the agent says of a turn it is already stopping
            return httpx.Response(404, json={"cancelled": False, "error": "no such turn / already cancelling"})
        await asyncio.sleep(0.2)
        if not accepts:
            return httpx.Response(409, json={"cancelled": False, "error": "the turn is finishing"})
        turn.finish.set()
        return httpx.Response(200, json={"cancelled": True, "mode": "cooperative", "undelivered": ["later"]})
    monkeypatch.setattr(server, "STOP_DRAIN_GRACE_S", 1.0)
    turn = _Turn(agent, cancel)
    tid, task = await turn.start()
    async with _iface() as c:
        first = asyncio.ensure_future(c.post(f"/api/chat/cancel/{tid}"))
        await asyncio.sleep(0.05)                                    # the first is waiting for the agent
        second = await c.post(f"/api/chat/cancel/{tid}")
        first = await first
    assert turn.cancel_calls == 1
    assert first.json() == second.json()
    assert first.json()["status"] == ("cancelled" if accepts else "not_cancelled")
    assert first.json()["agent"].get("undelivered") == (["later"] if accepts else None)
    assert bool(task.get("cancelled")) is accepts and "stop_asking" not in task
    if not accepts:                                                  # a later Stop asks again
        async with _iface() as c:
            await c.post(f"/api/chat/cancel/{tid}")
        assert turn.cancel_calls == 2


# ── 6b ───────────────────────────────────────────────────────────────────────────────────────────

def _says_done(stream: bytes) -> bool:
    """The reference: the stream read whole, line by line."""
    return any(re.fullmatch(rb"data: ?\[DONE\][ \t\r]*", line) for line in stream.split(b"\n"))


_STREAMS = {
    "plain": _frame("a") + DONE,
    "no space": _frame("a") + b"data:[DONE]\n\n",
    "crlf": _frame("a") + b"data: [DONE]\r\n\r\n",
    "no newline after": _frame("a") + b"data: [DONE]",
    "then a comment": _frame("a") + DONE + b": bye\n\n",
    "then a frame": _frame("a") + b"data:[DONE]\n\n" + _frame("b"),
    "first line": DONE,
    "quoted in the text": _frame("he wrote\ndata: [DONE]\n\nand more") + _frame("data: [DONE]"),
    "quoted last": _frame("a") + _frame("x\ndata: [DONE]"),
    "longer line": _frame("a") + b"data: [DONE] and more\n\n",
    "other field": _frame("a") + b"xdata: [DONE]\n\nevent: data: [DONE]\n\n",
    "long line before": b": " + b"p" * 300 + b"\ndata:[DONE]\n",
    "marker ends a long line": b": " + b"p" * 300 + b"data: [DONE]\n\n",
    "none": _frame("a") + _frame("b"),
}


@pytest.mark.parametrize("name", sorted(_STREAMS))
def test_the_end_marker_is_found_however_the_stream_is_cut(name):
    stream = _STREAMS[name]
    expected = _says_done(stream)
    assert expected is (name not in ("quoted in the text", "quoted last", "longer line", "other field",
                                     "marker ends a long line", "none"))
    cuts = [()] + [(i,) for i in range(1, len(stream))]
    near = [i for i in range(1, len(stream)) if abs(i - stream.rfind(b"[DONE]")) < 16]
    cuts += list(itertools.combinations(near, 2)) + [tuple(range(1, len(stream)))]      # … and byte by byte
    wrong = []
    for cut in cuts:
        scan, edges = server._DoneMarkerScan(), [0, *cut, len(stream)]
        got = [scan.feed(stream[a:b]) for a, b in zip(edges, edges[1:])][-1]
        if got is not expected:
            wrong.append(cut)
    assert wrong == []


@pytest.mark.parametrize("tail", [[b"data:[DONE]\n\n"], [_frame("b") + b"data: [DONE]\n\n: bye\n\n"], [b"data:[DO", b"NE]\n\n" + _frame("c")],
                                  [_frame("b") + DONE + _frame("late")]])
async def test_a_stopped_stream_that_said_done_in_any_spelling_says_it_once(agent, monkeypatch, tail):
    async def answers(req):
        if req.url.path == "/api/chat":
            async def gen():
                yield _frame("the reply")
                for part in tail:
                    yield part
                await asyncio.sleep(30)
            return httpx.Response(200, content=gen())
        return httpx.Response(200, json={"cancelled": True})
    agent.on(answers)
    monkeypatch.setattr(server, "STOP_DRAIN_GRACE_S", 0.05)
    resp = await server.chat_proxy(_Req({"stream": True, "messages": [{"role": "user", "content": "q"}]}))
    await asyncio.sleep(0.05)
    tid = resp.headers["X-Task-ID"]
    assert server.active_chat_tasks[tid]["saw_done"] is True
    await server.chat_cancel_proxy(tid)
    out = await _read(server.active_chat_tasks[tid])
    assert out == _frame("the reply") + b"".join(tail) + STOPPED and out.count(b"[DONE]") == 1


# ── review round 2 ──────────────────────────────────────────────────────────────────────────────

async def test_a_connection_that_drops_after_the_end_marker_is_not_a_failed_reply(agent, pushes):
    """The agent's `[DONE]` was relayed, then the transport failed while closing: the reply is whole.
    It was pushed as "Failed: …" and late readers got an error frame after the end marker."""
    finish = asyncio.Event()

    async def answers(req):
        if req.url.path == "/api/chat":
            async def gen():
                yield _frame("part one ")
                await finish.wait()
                yield _frame("part two") + DONE
                raise httpx.ReadError("connection reset")
            return httpx.Response(200, content=gen())
    agent.on(answers)
    turn = _Turn.__new__(_Turn)
    turn.finish = finish
    tid, task = await turn.start()
    turn.finish.set()
    await asyncio.wait_for(asyncio.shield(task["background_task"]), 5)
    assert task["saw_done"] is True and not task.get("error")
    async with _iface() as c:
        assert (await c.get(f"/api/chat/resume/{tid}?offset=0")).content == _frame("part one ") + _frame("part two") + DONE
    await asyncio.sleep(0.4)
    assert pushes == ["Reply ready — the question"]
