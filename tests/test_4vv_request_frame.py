"""§4VV — the request frame says when the request really ended.

Req 06f7f76a (2026-12-01): the console printed
`└─ 06  request finished  +4836s  14:24:11` while the request ran on until
14:35:13 (TOTAL 5499 s). A streamed final answer hands its generator back to
the route when the answer STARTS streaming; `handle_chat`'s finally printed
the END frame there. Now that point prints an "answer streaming" line inside
the frame, and the frame closes when the stream drains, with the true total.

Also: three report-forcing stops did not name themselves, so the state of
work said "it ran out of its budget" after a repetition loop; and the Slack
status tailer, which ends on any END frame, must not end on another request's
END frame now that a streamed turn closes after the next turn may have opened.

World where each test fails: the hand-off prints "request finished"; the
drain never closes the frame, closes it twice, or with the time to first
token; the close loses the origin; the hand-off keeps the request's state
(deadline checks would run during the drain); the Slack tailer stops on
another request's END frame; the loop breaker leaves its reason unnamed.
"""
import asyncio
import json
import logging
import re
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from ghost_agent.utils import logging as glog
from ghost_agent.utils.logging import pretty_log, request_id_context

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _plain(text):
    return [ANSI.sub("", ln) for ln in text.splitlines() if ln.strip()]


@pytest.fixture
def mirror(monkeypatch):
    """Every mirror line (the durable log) as text."""
    seen = []

    class _L:
        def log(self, level, fmt, *args):
            seen.append(fmt % args)
    monkeypatch.setattr(glog, "_MIRROR_LOGGER", _L())
    return seen


def _open(rid, origin="user"):
    tok = request_id_context.set(rid)
    try:
        pretty_log("Request Started", special_marker="BEGIN", origin=origin)
    finally:
        request_id_context.reset(tok)


def _mark(rid, marker):
    tok = request_id_context.set(rid)
    try:
        pretty_log("Request Finished", special_marker=marker)
    finally:
        request_id_context.reset(tok)


def _secs(line):
    return float(re.search(r"\+\s*([\d.]+)s", line).group(1))


# ── the logging layer ────────────────────────────────────────────────────

def test_a_plain_request_still_closes_with_request_finished(capsys, mirror):
    _open("vvplain1")
    _mark("vvplain1", "END")
    out = _plain(capsys.readouterr().out)
    assert any(l.startswith("└─") and "request finished" in l for l in out), out
    assert any("request finished" in m and "origin=user" in m for m in mirror), mirror
    assert glog.close_streamed_request("vvplain1") is False      # nothing was handed off


def test_the_hand_off_says_streaming_and_not_finished(capsys, mirror):
    _open("vvstrm01")
    _mark("vvstrm01", "STREAMING")
    out = _plain(capsys.readouterr().out)
    assert not any("request finished" in l for l in out), out
    assert not any(l.startswith("└─") for l in out), out
    hand = [l for l in out if "answer streaming" in l]
    assert len(hand) == 1 and "still running" in hand[0] and "📤" in hand[0], out
    assert hand[0].startswith("│")                               # inside the frame
    assert not any("request finished" in m for m in mirror), mirror
    assert any("answer streaming" in m and "still running" in m for m in mirror), mirror
    glog.close_streamed_request("vvstrm01")


def test_the_hand_off_releases_the_request_state_as_before(capsys):
    """Deadline, progress and extension checks read the request's state; the
    drain ran without it before and still does."""
    _open("vvstrm02")
    assert glog.request_elapsed_s("vvstrm02") is not None
    _mark("vvstrm02", "STREAMING")
    assert glog.request_elapsed_s("vvstrm02") is None
    assert glog.request_remaining_s("vvstrm02") is None
    glog.close_streamed_request("vvstrm02")


def test_the_close_prints_the_true_total_once_with_its_origin(capsys, mirror):
    _open("vvstrm03", origin="sim")
    glog._REQ_STATE["vvstrm03"]["started"] -= 40.0             # the answer starts at +40 s
    _mark("vvstrm03", "STREAMING")
    glog._STREAMING["vvstrm03"]["started"] -= 25.0             # and lands 25 s later
    capsys.readouterr(); mirror.clear()
    assert glog.close_streamed_request("vvstrm03") is True
    out = _plain(capsys.readouterr().out)
    end = [l for l in out if l.startswith("└─") and "request finished" in l]
    assert len(end) == 1, out
    assert 64.0 <= _secs(end[0]) < 70.0, end                    # 65 s, not 40
    assert end[0].rstrip().endswith("· sim")
    assert len(mirror) == 1 and mirror[0].startswith("[vvstrm03 +")
    assert "request finished — +" in mirror[0] and "origin=sim" in mirror[0]
    assert 64.0 <= _secs(mirror[0].split("request finished")[1]) < 70.0
    # once only
    assert glog.close_streamed_request("vvstrm03") is False
    assert not _plain(capsys.readouterr().out)


def test_the_mirror_close_still_parses_for_ghostlog(capsys, mirror):
    """scripts/ghostlog.py and the logslow probe read `request finished — +Ns`."""
    _open("vvstrm04")
    _mark("vvstrm04", "STREAMING")
    mirror.clear()
    glog.close_streamed_request("vvstrm04")
    assert re.search(r"\[vvstrm04 \+[\d.]+s\] request finished — \+[\d.]+s origin=user$", mirror[0]), mirror


def test_an_unknown_or_empty_id_closes_nothing(capsys):
    assert glog.close_streamed_request("never-opened") is False
    assert glog.close_streamed_request("") is False
    assert glog.close_streamed_request(None) is False
    assert not _plain(capsys.readouterr().out)


def test_streams_that_never_close_are_bounded(capsys):
    for i in range(glog._STREAMING_MAX + 10):
        rid = f"vvbound{i:03d}"
        _open(rid)
        _mark(rid, "STREAMING")
    assert len(glog._STREAMING) <= glog._STREAMING_MAX
    assert "vvbound000" not in glog._STREAMING                  # oldest first out
    assert f"vvbound{glog._STREAMING_MAX + 9:03d}" in glog._STREAMING
    for i in range(glog._STREAMING_MAX + 10):
        glog.close_streamed_request(f"vvbound{i:03d}")


def test_a_hand_off_for_an_unopened_request_keeps_nothing(capsys):
    _mark("vvnobeg1", "STREAMING")
    assert "vvnobeg1" not in glog._STREAMING
    assert glog.close_streamed_request("vvnobeg1") is False


# ── the drain closes the frame (the real streamed final) ─────────────────

def _drain_agent(deltas, pause=0.0):
    from tests.test_finalize_stream_pins import make_stream_agent, sse
    a = make_stream_agent()
    a.context.args.no_verifier = True
    a.context.journal = MagicMock()
    a.context.metacog = MagicMock(); a.context.metacog.enabled = False
    a._journal_append_safe = AsyncMock()
    a._record_episode_safe = AsyncMock()
    a._judge_hydration_safe = MagicMock()
    a._write_project_work_log_safe = AsyncMock()
    a._record_turn_trajectory = MagicMock()
    a._attach_late_verdict_handler = MagicMock()

    async def _fake_verdict(**kw):
        return None
    a._compute_verifier_verdict = _fake_verdict

    async def final_stream(p, use_coding=False):
        for d in deltas:
            if pause:
                await asyncio.sleep(pause)
            yield sse({"content": d})
        yield b"data: [DONE]\n\n"
    a.context.llm_client.stream_chat_completion = final_stream
    a.context.llm_client.chat_completion = AsyncMock(
        return_value={"choices": [{"message": {"content": "R"}}]})
    return a


def _hand_off(a, rid):
    """What handle_chat does: build the stream inside the open request, then
    its finally marks the hand-off."""
    from tests.test_stream_forced_final_retry import _state
    reg = MagicMock(); reg.is_cancelled.return_value = False
    ss = _state(reg, [])
    ss.req_id = rid
    tok = request_id_context.set(rid)
    try:
        gen, _, _ = a._stream_final_generation(ss)
    finally:
        request_id_context.reset(tok)
    _mark(rid, "STREAMING")
    return gen


async def test_the_frame_closes_after_the_last_chunk_with_the_drain_time(capsys, mirror):
    a = _drain_agent(["The answer ", "is ", "ready."], pause=0.15)
    _open("vvdrain1")
    gen = _hand_off(a, "vvdrain1")
    handed = _plain(capsys.readouterr().out)
    assert not any("request finished" in l for l in handed), handed
    assert any("answer streaming" in l for l in handed), handed
    t0 = time.monotonic()
    chunks = [c async for c in gen]
    took = time.monotonic() - t0
    assert chunks
    out = _plain(capsys.readouterr().out)
    end = [i for i, l in enumerate(out) if l.startswith("└─") and "request finished" in l]
    assert len(end) == 1, out
    assert _secs(out[end[0]]) >= took * 0.9                      # covers the drain
    drained = [i for i, l in enumerate(out) if "stream drained" in l]
    assert drained and drained[0] < end[0], out                 # the total line, then the close
    assert glog.close_streamed_request("vvdrain1") is False


async def test_a_client_that_hangs_up_mid_stream_still_closes_the_frame(capsys):
    a = _drain_agent(["one ", "two ", "three ", "four"], pause=0.05)
    _open("vvdrain2")
    gen = _hand_off(a, "vvdrain2")
    capsys.readouterr()
    async for _ in gen:
        break
    await gen.aclose()
    out = _plain(capsys.readouterr().out)
    assert sum(1 for l in out if l.startswith("└─") and "request finished" in l) == 1, out
    assert "vvdrain2" not in glog._STREAMING


async def test_a_stream_never_read_closes_through_its_unstarted_tail(capsys):
    """The route hangs up before pulling the first chunk: the drain's finally
    never runs; the close of an unstarted stream runs the tail, which closes
    the frame."""
    a = _drain_agent(["x"])
    _open("vvdrain3")
    gen = _hand_off(a, "vvdrain3")
    capsys.readouterr()
    await gen.aclose()
    out = _plain(capsys.readouterr().out)
    assert sum(1 for l in out if l.startswith("└─") and "request finished" in l) == 1, out
    assert "vvdrain3" not in glog._STREAMING


# ── the Slack status tailer ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def bot():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "interface/externals/slack_bot/main.py"
    spec = importlib.util.spec_from_file_location("slack_bot_main_4vv", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RID = "abc12345"
COL = "\x1b[38;5;33m"
RST = "\x1b[0m"


def test_the_tailer_arms_with_its_own_tag(bot):
    armed, ev = bot.scan_log_line(f"{COL}┌─ \x1b[1mAB{RST}{COL} {RID}{RST}  request started  12:00:00 ──", RID, False)
    assert armed == "AB" and ev is None


def test_another_requests_end_frame_does_not_end_ours(bot):
    armed, ev = bot.scan_log_line(f"{COL}└─ \x1b[1mZZ{RST}  request finished  +5499s  14:35:13 ──", RID, "AB")
    assert armed == "AB" and ev is None


def test_our_end_frame_ends_it(bot):
    armed, ev = bot.scan_log_line(f"{COL}└─ \x1b[1mAB{RST}  request finished  +12.0s  14:35:13 ──", RID, "AB")
    assert armed is False and ev == ("end",)


def test_status_lines_keep_the_tag(bot):
    armed, ev = bot.scan_log_line("│  AB  12:00:01  🐍  +1.00s  writing code", RID, "AB")
    assert armed == "AB" and ev and ev[0] == "status"


def test_a_line_without_a_frame_still_ends_it(bot):
    """The mirror form carries no frame: the old behaviour holds."""
    armed, ev = bot.scan_log_line(f"[{RID} +3.0s] request finished — +3.0s", RID, "AB")
    assert armed is False and ev == ("end",)


def test_the_answer_streaming_line_does_not_end_it(bot):
    armed, ev = bot.scan_log_line("│  AB  12:00:09  📤  +9.00s  answer streaming  handed to the client · the request is still running",
                                  RID, "AB")
    assert armed == "AB" and ev != ("end",)


# ── the stop that forced the report names itself ────────────────────────

def test_a_loop_stop_opens_with_the_loop_head():
    """Review r1: a named loop read as "A safety check stopped this turn"."""
    from ghost_agent.core import agent as A
    from ghost_agent.core.reply_shape_check import FALLBACK_HEADS
    for reason in (A.LOOP_REASON_CROSS_TURN, A.LOOP_REASON_THINKING, A.LOOP_REASON_THINK_CAP):
        text = A._no_answer_fallback_reply([], ask="retouch the UI", stopped_by=reason)
        assert text.startswith(FALLBACK_HEADS["no_answer_loop"]), text
        assert f"What stopped it: {reason}." in text
        assert "budget" not in text.split("\n")[0]


def test_another_named_stop_opens_with_the_check_head_and_its_reason():
    from ghost_agent.core import agent as A
    from ghost_agent.core.reply_shape_check import FALLBACK_HEADS
    reason = "every tool call in its last rounds was blocked before it ran"
    text = A._no_answer_fallback_reply([], ask="q", stopped_by=reason)
    assert text.startswith(FALLBACK_HEADS["no_answer_stopped"]) and f"What stopped it: {reason}." in text


async def test_a_repetition_loop_names_itself(monkeypatch, tmp_path):
    """Req 06f7f76a: the cross-turn breaker forced the report and the state of
    work said "it ran out of its budget"."""
    from tests.test_4km_open_items import _member_agent, _search_call, _resp, _N, FakeBgTasks
    agent, ctx, _ = _member_agent(monkeypatch, tmp_path)
    agent.available_tools = {"web_search": AsyncMock(side_effect=lambda **kw: f"### 1. hit {kw} {next(_N)}")}
    replies = iter([_search_call() for _ in range(3)] + [_resp("Here is the report."), _resp("x"), _resp("x")])
    ctx.llm_client.chat_completion = AsyncMock(side_effect=lambda *a, **k: next(replies))
    titles = []
    from ghost_agent.core import agent as agent_mod
    real = agent_mod.pretty_log

    def _log(title, content=None, **kw):
        titles.append(str(title))
        return real(title, content, **kw)
    monkeypatch.setattr(agent_mod, "pretty_log", _log)
    await agent.handle_chat({"messages": [{"role": "user", "content": "decrypt linear a"}]},
                            FakeBgTasks(), request_id="web-4vv-loop", requester_role="owner")
    assert "Loop Breaker" in titles, titles
    assert "Report Turn" in titles and "Turn Budget" not in titles, titles   # what forced it is not a budget
    from ghost_agent.core.agent import LOOP_REASON_CROSS_TURN
    assert ctx._breaker_reason == LOOP_REASON_CROSS_TURN
    assert "budget" not in str(ctx._breaker_reason or "")


async def _streamed_turn(monkeypatch, tmp_path, rid, setup_raises=False):
    """A real handle_chat: three repeated searches trip the repetition loop,
    the report turn streams."""
    from tests.test_4km_open_items import _member_agent, _search_call, _resp, _N, FakeBgTasks
    from tests.test_finalize_stream_pins import sse
    agent, ctx, _ = _member_agent(monkeypatch, tmp_path)
    agent.available_tools = {"web_search": AsyncMock(side_effect=lambda **kw: f"### 1. hit {kw} {next(_N)}")}
    ctx.llm_client.chat_completion = AsyncMock(return_value=_resp("x"))
    calls = {"n": 0}

    async def model_stream(*a, **k):
        # a streamed request streams every model call: three repeated searches, then the report
        calls["n"] += 1
        if calls["n"] <= 3:
            yield sse({"content": _search_call()["choices"][0]["message"]["content"]})
        else:
            for d in ("Here is ", "the report."):
                await asyncio.sleep(0.05)
                yield sse({"content": d})
        yield b"data: [DONE]\n\n"
    ctx.llm_client.stream_chat_completion = model_stream
    if setup_raises:
        def _boom(ss):
            raise RuntimeError("setup failed")
        agent._stream_final_generation = _boom
    out = await agent.handle_chat({"messages": [{"role": "user", "content": "decrypt linear a"}], "stream": True},
                                  FakeBgTasks(), request_id=rid, requester_role="owner")
    return out


def _ends(lines):
    return [l for l in lines if l.startswith("└─") and "request finished" in l]


async def test_a_streamed_handle_chat_closes_after_the_drain_not_at_the_hand_off(monkeypatch, tmp_path, capsys):
    out = await _streamed_turn(monkeypatch, tmp_path, "web-4vv-strm")
    gen = out[0] if isinstance(out, tuple) else out
    assert hasattr(gen, "__aiter__"), f"the report did not stream: {type(gen)}"
    handed = _plain(capsys.readouterr().out)
    assert not _ends(handed), handed
    assert any("answer streaming" in l for l in handed), handed
    async for _ in gen:
        pass
    assert len(_ends(_plain(capsys.readouterr().out))) == 1


async def test_a_stream_whose_setup_fails_closes_its_frame(monkeypatch, tmp_path, capsys):
    """Review: the flag said a stream would drain, nothing ever closed it, and
    the last line said the request was still running."""
    with pytest.raises(RuntimeError):
        await _streamed_turn(monkeypatch, tmp_path, "web-4vv-boom", setup_raises=True)
    out = _plain(capsys.readouterr().out)
    assert len(_ends(out)) == 1, out
    assert not any("answer streaming" in l for l in out), out
    assert "web-4vv-boom" not in glog._STREAMING


def test_another_requests_mirror_end_does_not_end_ours(bot):
    armed, ev = bot.scan_log_line("2026-12-01 14:35:13 - GhostStream - INFO - [zz999999 +5499s] request finished — +5499s",
                                  RID, "AB")
    assert armed == "AB" and ev is None


# ── each named stop, through its real path (review r2) ───────────────────

async def test_calls_refused_for_time_name_their_stop(monkeypatch):
    import ghost_agent.core.agent as A
    import tests.test_4jj_search_yield_steer as H
    from ghost_agent.core.strikes import StrikeLedger
    monkeypatch.setattr(A, "declared_wait_s", lambda fname, args: 999.0)
    monkeypatch.setattr(A, "wait_crosses_deadline", lambda *a, **k: True)
    monkeypatch.setattr(glog, "request_deadline_s", lambda rid: 10_000.0, raising=False)
    monkeypatch.setattr(glog, "request_remaining_s", lambda rid: 500.0, raising=False)

    async def tool(**kw):
        return "ran"
    agent = H._agent()
    agent.available_tools = {"browser": tool}
    led, st = StrikeLedger(), set()
    for i in range(4):
        ts = H._ts([("browser", {"operation": "navigate", "url": f"https://e.x/{i}"})], led, st)
        await agent._dispatch_and_process_tool_batch(ts)
        if ts.force_final_response:
            break
    assert ts.force_final_response
    # every call here was refused for time: the stop says so (review r3), not "blocked" and not a budget
    assert agent.context._breaker_reason == "its tool calls would not finish in the time left"


async def test_member_refusals_name_their_stop(monkeypatch, tmp_path):
    from tests.test_requester_role import _agent as _member_agent, _tc, _resp
    from tests.test_4km_open_items import FakeBgTasks
    agent, ctx, _ = _member_agent(monkeypatch, tmp_path)
    agent.available_tools = {"vision_analysis": AsyncMock(return_value="x")}
    n = {"i": 0}

    async def chat(payload, *a, **k):
        n["i"] += 1
        text = "\n".join(str(m.get("content")) for m in payload.get("messages") or [])
        if "SYSTEM ALERT (channel limits)" in text:
            return _resp("I can't read those files on this channel.")
        return _resp("", [_tc(f"c{n['i']}", "vision_analysis",
                              {"action": "describe_picture", "target": f"/projects/p1/photo{n['i']}.jpg"})])
    ctx.llm_client.chat_completion = AsyncMock(side_effect=chat)
    await agent.handle_chat({"messages": [{"role": "user", "content": "describe my photos"}]},
                            FakeBgTasks(), request_id="web-4vv-mref", requester_role="member")
    assert "refused in several rounds" in str(ctx._breaker_reason or ""), ctx._breaker_reason


async def test_a_failing_write_blocked_twice_names_its_stop():
    from tests.test_4ec_dispatch_pins import _dispatch_agent, _ts, _call, _afail
    agent = _dispatch_agent(); agent.available_tools = {"file_system": _afail}
    call = _call("file_system", {"operation": "write", "path": "notes/todo.md", "content": "x"})
    for _ in range(2):
        await agent._dispatch_and_process_tool_batch(_ts(tool_calls=[call]))
    ts = _ts(tool_calls=[call])
    for _ in range(3):
        await agent._dispatch_and_process_tool_batch(ts)
        if ts.force_final_response:
            break
    assert ts.preflight_blocks_this_request >= 2 and ts.force_final_response
    assert agent.context._breaker_reason == "a check blocked its tool calls twice"


def test_a_loop_on_a_closed_task_says_it_repeated_itself():
    """Review r2: the closed-task note read "stopped by a check" for a loop."""
    from ghost_agent.core import agent as A
    for reason in sorted(A.LOOP_STOP_REASONS):
        text = A._no_answer_fallback_reply([], ask="q", stopped_by=reason, task_closed=True)
        assert "kept repeating itself" in text and "stopped by a check" not in text, text
    text = A._no_answer_fallback_reply([], ask="q", stopped_by="a check blocked its tool calls twice", task_closed=True)
    assert "stopped by a check: a check blocked its tool calls twice." in text


def test_the_hand_off_does_not_claim_a_token(capsys, mirror):
    """Review r2: no model call has started at the hand-off."""
    _open("vvtoken1")
    _mark("vvtoken1", "STREAMING")
    out = _plain(capsys.readouterr().out)
    assert not any("first token" in l for l in out) and not any("first token" in m for m in mirror)
    assert any("handed to the client" in l for l in out)
    glog.close_streamed_request("vvtoken1")


async def test_a_loop_forced_report_with_no_answer_never_logs_a_budget(monkeypatch, tmp_path):
    """Review r3: after a loop forced the report, an empty report logged "Turn Budget"."""
    from tests.test_4km_open_items import _member_agent, _search_call, _resp, _N, FakeBgTasks
    from ghost_agent.core import agent as agent_mod
    agent, ctx, _ = _member_agent(monkeypatch, tmp_path)
    agent.available_tools = {"web_search": AsyncMock(side_effect=lambda **kw: f"### 1. hit {kw} {next(_N)}")}
    replies = iter([_search_call() for _ in range(3)] + [_resp("")] * 6)
    ctx.llm_client.chat_completion = AsyncMock(side_effect=lambda *a, **k: next(replies))
    titles = []
    real = agent_mod.pretty_log

    def _log(title, content=None, **kw):
        titles.append(str(title))
        return real(title, content, **kw)
    monkeypatch.setattr(agent_mod, "pretty_log", _log)
    final, _, _ = await agent.handle_chat({"messages": [{"role": "user", "content": "decrypt linear a"}]},
                                          FakeBgTasks(), request_id="web-4vv-empty", requester_role="owner")
    assert "Forced Final" in titles and "Turn Budget" not in titles, titles
    assert "What stopped it: " + agent_mod.LOOP_REASON_CROSS_TURN in final, final[:300]


async def test_a_repeated_search_with_no_new_result_names_its_stop():
    from tests.test_4ec_dispatch_pins import _dispatch_agent, _ts, _call

    async def same(**kw):
        return "the same contents"
    agent = _dispatch_agent(); agent.available_tools = {"web_search": same}
    ts = _ts(tool_calls=[_call("web_search", {"query": "q"})])
    for _ in range(4):
        ts.tool_calls = [_call("web_search", {"query": "q"})]
        await agent._dispatch_and_process_tool_batch(ts)
        if ts.force_final_response:
            break
    assert ts.force_final_response
    assert agent.context._breaker_reason == "the same action kept repeating without progress"


class TestAnIdempotentRepeatBlockedTwice:
    """The idempotency guard's second block forces the report: named, not "budget"."""

    @pytest.fixture
    def agent(self):
        return _idem_agent()

    async def test_it_names_its_stop(self, agent):
        from tests.test_profile_delete_and_idempotency import TestIdempotencyOnFailure as T
        t = T()
        await t._drive(agent, tool_results=["Removed from Profile: preferences.python_indentation"],
                       seq=[t._profile_call("t1"), t._profile_call("t2"), t._profile_call("t3"),
                            t._profile_call("t4"), t._final("Removed.")])
        assert agent.available_tools["update_profile"].await_count == 1
        assert agent.context._breaker_reason == "a check blocked its tool calls twice"


def _idem_agent():
    from ghost_agent.core.agent import GhostAgent, GhostContext
    ctx = MagicMock(spec=GhostContext)
    ctx.args = MagicMock()
    ctx.args.temperature = 0.7
    ctx.args.max_context = 8000
    ctx.args.smart_memory = 0.0
    ctx.args.model = "Qwen-Test"
    ctx.llm_client = MagicMock()
    ctx.profile_memory = MagicMock()
    ctx.profile_memory.get_context_string.return_value = ""
    ctx.memory_system = MagicMock()
    ctx.memory_system.search = MagicMock(return_value="")
    ctx.cached_sandbox_state = None
    ctx.sandbox_dir = "/tmp/sandbox"
    ctx.verifier = None
    return GhostAgent(ctx)
