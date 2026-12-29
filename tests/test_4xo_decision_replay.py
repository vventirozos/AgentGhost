"""§4XO (operator 12-13): LLM recordings are standing infrastructure (retention) and `scripts/decision_replay.py`
re-generates one recorded step per wording arm on the live model. Pure parts only — no model, no agent."""
import datetime
import importlib.util
import json
from pathlib import Path

import pytest

from ghost_agent.core import llm_recording as LR

_spec = importlib.util.spec_from_file_location("decision_replay",
                                               Path(__file__).resolve().parents[1] / "scripts" / "decision_replay.py")
DR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DR)


def _day(root, d, size=10):
    f = root / f"{d.isoformat()}.jsonl"
    f.write_bytes(b"x" * size)
    return f


def test_recordings_older_than_the_limit_are_pruned_and_today_is_kept(tmp_path, monkeypatch):
    monkeypatch.delenv("GHOST_LLM_RECORD_DAYS", raising=False)
    monkeypatch.delenv("GHOST_LLM_RECORD_MAX_MB", raising=False)
    today = datetime.date(2026, 12, 13)
    old = _day(tmp_path, today - datetime.timedelta(days=7))
    recent = _day(tmp_path, today - datetime.timedelta(days=6))
    keep = _day(tmp_path, today)
    (tmp_path / "notes.jsonl").write_text("not a day file")
    assert LR.prune_recordings(tmp_path, keep=keep, today=today) == [old.name]
    assert recent.exists() and keep.exists() and (tmp_path / "notes.jsonl").exists()


def test_recordings_over_the_size_cap_lose_the_oldest_first(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_LLM_RECORD_MAX_MB", "1")
    today = datetime.date(2026, 12, 13)
    a = _day(tmp_path, today - datetime.timedelta(days=3), 600_000)
    b = _day(tmp_path, today - datetime.timedelta(days=2), 600_000)
    keep = _day(tmp_path, today, 600_000)                 # today alone over the cap: still kept
    assert LR.prune_recordings(tmp_path, keep=keep, today=today) == [a.name, b.name]
    assert keep.exists()


def test_the_first_record_of_a_new_day_prunes(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(LR, "prune_recordings", lambda root, keep=None, today=None: seen.append(keep) or [])
    rec = LR.LLMRecorder(root=tmp_path)
    assert rec.record("chat_completion", {"messages": []}, {"x": 1})
    assert rec.record("chat_completion", {"messages": []}, {"x": 2})
    assert len(seen) == 1 and seen[0].name.endswith(".jsonl")


def _rec(req, ordinal, messages, resp):
    return {"ts": f"2026-12-13T20:30:{ordinal:02d}Z", "ordinal": ordinal, "request_id": req, "kind": "stream",
            "payload": {"messages": messages, "temperature": 1.0, "stream": True}, "response": resp}


def test_load_request_orders_its_calls_and_skips_others(tmp_path):
    f = tmp_path / "2026-12-13.jsonl"
    rows = [_rec("9a09de42abc", 2, [{"role": "user", "content": "b"}], {}),
            _rec("ffff0000", 1, [], {}), _rec("9a09de42abc", 1, [{"role": "user", "content": "a"}], {})]
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    got = DR.load_request(tmp_path, "9a09de42")
    assert [r["ordinal"] for r in got] == [1, 2]


def test_swaps_change_every_message_kind_and_count_hits():
    p = {"messages": [{"role": "system", "content": "do them yourself one by one"},
                      {"role": "tool", "content": [{"type": "text", "text": "do them yourself now"}]},
                      {"role": "user", "content": "proceed"}]}
    out, hits = DR.apply_swaps(p, [("do them yourself", "hand them to autoadvance"), ("absent", "x")])
    assert hits == {"do them yourself": 2, "absent": 0}
    assert out["messages"][0]["content"] == "hand them to autoadvance one by one"
    assert out["messages"][1]["content"][0]["text"] == "hand them to autoadvance now"
    assert p["messages"][0]["content"] == "do them yourself one by one"       # the control is untouched


def test_the_decider_reads_tool_calls_and_text():
    resp = {"choices": [{"message": {"content": "", "reasoning_content": "use autoadvance",
                                     "tool_calls": [{"function": {"name": "manage_projects",
                                                                  "arguments": "{\"action\": \"autoadvance\"}"}}]}}]}
    stream_rec = {"content": "ok", "tool_calls": {"0": {"function": {"name": "file_system",
                                                                      "arguments": {"operation": "write"}}}}}
    assert DR.make_decider("manage_projects:action=autoadvance")(resp)
    assert not DR.make_decider("manage_projects:action=ledger")(resp)
    assert DR.make_decider("file_system")(stream_rec) and not DR.make_decider("manage_projects")(stream_rec)
    assert DR.make_decider(regex=r"autoadvance")(resp) and not DR.make_decider(regex="holes")(resp)


def test_the_gate_waits_for_the_owner_and_remembers_it():
    answers = iter([{"foreground_requests": 1}, RuntimeError("down"), {"foreground_requests": 0}])

    def health():
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    slept = []
    g = DR.Gate("http://x", "k", health=health, sleep=slept.append)
    g.wait()
    assert g.owner_seen and len(slept) == 2                  # an agent that does not answer is not idle


def test_arms_interleave_and_errors_are_not_decisions():
    calls = []

    def gen(p):
        calls.append(p["arm"])
        if p["arm"] == "b" and len(calls) == 2:
            raise TimeoutError("slow")
        return {"choices": [{"message": {"content": "autoadvance" if p["arm"] == "b" else "no"}}]}
    gate = DR.Gate("http://x", "k", health=lambda: {"foreground_requests": 0})
    res = DR.run_arms({"a": {"arm": "a"}, "b": {"arm": "b"}}, 2, DR.make_decider(regex="autoadvance"), gate, gen)
    assert calls == ["a", "b", "a", "b"]
    assert [r["decided"] for r in res["b"]] == [False, True] and res["b"][0]["error"].startswith("TimeoutError")
    assert "1/1 decided  (1 errors)" in DR.summary(res)


# ------------------------------------------------------------------ review r1

def test_steps_another_model_served_or_with_elided_images_are_refused():
    main = {"meta": {}, "payload": {"messages": [{"role": "user", "content": "hi"}]}}
    assert DR.replay_refusal(main) == ""
    worker = dict(main, meta={"served_by": "worker"})
    assert "served by 'worker'" in DR.replay_refusal(worker) and DR.replay_refusal(worker, any_model=True) == ""
    assert DR.replay_refusal(dict(main, meta={"served_by": "vision"})) == ""
    img = {"meta": {}, "payload": {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<elided 9000 chars sha256:ab>"}}]}]}}
    assert "elided" in DR.replay_refusal(img)


def test_swaps_reach_the_tool_schemas():
    p = {"messages": [{"role": "user", "content": "go"}],
         "tools": [{"type": "function", "function": {"name": "manage_projects",
                                                     "description": "autoadvance runs tasks unattended"}}]}
    out, hits = DR.apply_swaps(p, [("unattended", "each in its own turn")])
    assert hits["unattended"] == 1
    assert out["tools"][0]["function"]["description"] == "autoadvance runs tasks each in its own turn"
    assert p["tools"][0]["function"]["description"].endswith("unattended")


def test_the_replay_sends_the_payload_as_the_agent_shapes_it(monkeypatch):
    import ghost_agent.core.model_profile as MP
    monkeypatch.setattr(MP, "shape_main", lambda body, quiet=False: dict(body, reasoning_effort="high", _q=quiet))
    body = DR.shaped({"messages": [], "reasoning_effort": "medium", "stream": True, "stream_options": {"x": 1}})
    assert body == {"messages": [], "reasoning_effort": "high", "_q": True, "stream": False}


def test_a_cut_generation_is_no_decision():
    gate = DR.Gate("http://x", "k", health=lambda: {"foreground_requests": 0})
    res = DR.run_arms({"a": {}}, 1, DR.make_decider(regex="x"), gate,
                      lambda p: {"choices": [{"message": {"content": "x"}, "finish_reason": "length"}]})
    assert res["a"][0]["decided"] is False and "max_tokens" in res["a"][0]["error"]


def test_the_restore_is_gated_on_the_owner_and_the_slot():
    idle = lambda: {"foreground_requests": 0}
    assert DR.restore_allowed(DR.Gate("x", "k", health=idle), lambda: [{"id": 0, "is_processing": False}])
    assert not DR.restore_allowed(DR.Gate("x", "k", health=idle), lambda: [{"id": 0, "is_processing": True}])
    assert not DR.restore_allowed(DR.Gate("x", "k", health=idle), lambda: (_ for _ in ()).throw(OSError("x")))
    seq = iter([{"foreground_requests": 1}, {"foreground_requests": 0}])
    g = DR.Gate("x", "k", health=lambda: next(seq), sleep=lambda s: None)
    assert not DR.restore_allowed(g, lambda: [])                      # an owner request during the last sample


def test_old_replay_slot_files_are_swept_and_nothing_else(tmp_path):
    import os
    import time
    old = tmp_path / "replay-9a-1.bin"
    new = tmp_path / "replay-9a-2.bin"
    head = tmp_path / "head-conv.bin"
    for f in (old, new, head):
        f.write_bytes(b"x")
    os.utime(old, (time.time() - 7 * 3600,) * 2)
    assert DR.sweep_slot_files(tmp_path, keep_newer_than=6 * 3600) == [old.name]
    assert DR.sweep_slot_files(tmp_path, keep_newer_than=0) == [new.name] and head.exists()


def test_recordings_are_owner_only_and_the_cap_is_checked_within_a_day(tmp_path, monkeypatch):
    import stat
    seen = []
    monkeypatch.setattr(LR, "prune_recordings", lambda root, keep=None, today=None: seen.append(1) or [])
    monkeypatch.setattr(LR, "_PRUNE_EVERY", 3)
    rec = LR.LLMRecorder(root=tmp_path / "rec")
    for _ in range(7):
        rec.record("chat_completion", {"messages": []}, {})
    assert len(seen) == 3                                      # new day (1st), then the 4th and the 7th record
    day = next((tmp_path / "rec").glob("*.jsonl"))
    assert stat.S_IMODE(day.stat().st_mode) == 0o600 and stat.S_IMODE((tmp_path / "rec").stat().st_mode) == 0o700


# ------------------------------------------------------------------ the stream record carries what a replay needs

def _stream_client(lines):
    import asyncio as _a
    from unittest.mock import MagicMock
    from ghost_agent.core.llm import LLMClient

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            return None

        async def aread(self):
            return b""

        async def aclose(self):
            return None

        def aiter_lines(self):
            async def _g():
                for ln in lines:
                    await _a.sleep(0)
                    yield ln
            return _g()

    class _Cl:
        def build_request(self, *a, **k):
            return MagicMock()

        async def send(self, req, stream=True):
            return _Resp()
    c = LLMClient.__new__(LLMClient)
    c.http_client = _Cl()
    c.coding_clients = None
    return c


def _sse(delta=None, finish=None):
    ch = {}
    if delta is not None:
        ch["delta"] = delta
    if finish:
        ch["finish_reason"] = finish
    return "data: " + json.dumps({"choices": [ch]})


@pytest.mark.asyncio
async def test_a_clean_stream_record_names_its_leg_profile_and_shaping(monkeypatch):
    from ghost_agent.core import llm as L
    import ghost_agent.core.model_profile as MP
    seen = []
    monkeypatch.setenv("GHOST_LLM_RECORD", "1")
    monkeypatch.setattr(L.LLMClient, "_maybe_record_call", staticmethod(lambda p, r, kind="", **m: seen.append((r, m))))
    monkeypatch.setattr(MP, "shape_main", lambda body, quiet=False: dict(body, reasoning_effort="high"))
    monkeypatch.setattr(MP, "main", lambda: type("P", (), {"name": "qwen4"})())
    c = _stream_client([_sse({"content": "hi"}), _sse({}, "stop"), "data: [DONE]"])
    async for _ in c._do_stream_chat_completion({"model": "m", "messages": [], "reasoning_effort": "medium"}):
        pass
    assert len(seen) == 1
    resp, meta = seen[0]
    assert resp["choices"][0]["message"]["content"] == "hi" and "ended" not in meta
    assert meta["served_by"] == "main" and meta["profile"] == "qwen4"
    assert meta["sent_changed"]["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_a_stream_the_consumer_abandons_is_still_recorded_as_aborted(monkeypatch):
    """§4XO: a loop abort closes the stream mid-generation — the step most worth replaying left no record."""
    from ghost_agent.core import llm as L
    seen = []
    monkeypatch.setenv("GHOST_LLM_RECORD", "1")
    monkeypatch.setattr(L.LLMClient, "_maybe_record_call", staticmethod(lambda p, r, kind="", **m: seen.append((p, r, m))))
    c = _stream_client([_sse({"reasoning_content": "think"}), _sse({"content": "par"}), _sse({"content": "tial"}),
                        _sse({}, "stop"), "data: [DONE]"])
    gen = c._do_stream_chat_completion({"model": "m", "messages": [{"role": "user", "content": "go"}]})
    async for chunk in gen:
        if b"par" in (chunk if isinstance(chunk, bytes) else chunk.encode()):
            break
    await gen.aclose()
    assert len(seen) == 1
    payload, resp, meta = seen[0]
    assert meta["ended"] == "aborted" and payload["messages"][0]["content"] == "go"
    assert resp["choices"][0]["message"]["reasoning_content"] == "think"


def test_a_step_recorded_under_another_profile_is_refused(monkeypatch):
    import ghost_agent.core.model_profile as MP
    monkeypatch.setattr(MP, "main", lambda: type("P", (), {"name": "qwen4"})())
    rec = {"meta": {"served_by": "main", "profile": "inkling2"}, "payload": {"messages": []}}
    assert "profile 'inkling2'" in DR.replay_refusal(rec) and DR.replay_refusal(rec, any_model=True) == ""
    assert DR.replay_refusal(dict(rec, meta={"served_by": "main", "profile": "qwen4"})) == ""
    aborted = {"meta": {"ended": "aborted"}, "payload": {"messages": [{"role": "user", "content": "go"}]},
               "response": {}, "kind": "chat_completion_stream"}
    assert "[aborted]" in DR.describe([aborted])[0]


def _seq_client(scripts):
    """Review r1: a fake upstream that answers each attempt from `scripts` [(status, lines), …]."""
    import asyncio as _a
    import httpx
    from unittest.mock import MagicMock
    from ghost_agent.core.llm import LLMClient, NodeCircuitBreaker
    it = iter(scripts)

    class _Resp:
        def __init__(self, sc, lines):
            self.status_code, self.lines = sc, lines

        def raise_for_status(self):
            if self.status_code >= 400:
                rq = httpx.Request("POST", "http://x/v1/chat/completions")
                raise httpx.HTTPStatusError("boom", request=rq,
                                            response=httpx.Response(self.status_code, request=rq, content=b"err"))

        async def aread(self):
            return b"err"

        async def aclose(self):
            return None

        def aiter_lines(self):
            async def g():
                for ln in self.lines:
                    await _a.sleep(0)
                    yield ln
            return g()

    class _Cl:
        def build_request(self, *a, **k):
            return MagicMock()

        async def send(self, req, stream=True):
            sc, lines = next(it)
            return _Resp(sc, lines)
    c = LLMClient.__new__(LLMClient)
    c.circuit_breaker = NodeCircuitBreaker()
    c.http_client = _Cl()
    c.coding_clients = None
    return c


async def _no_sleep(*a, **k):
    return None


@pytest.mark.asyncio
async def test_an_http_error_attempt_is_not_a_step_and_its_retry_records_once(monkeypatch):
    from ghost_agent.core import llm as L
    seen = []
    monkeypatch.setenv("GHOST_LLM_RECORD", "1")
    monkeypatch.setattr(L.LLMClient, "_maybe_record_call", staticmethod(lambda p, r, kind="", **m: seen.append((r, m))))
    monkeypatch.setattr(L.ServerWait, "sleep", _no_sleep)
    c = _seq_client([(503, []), (200, [_sse({"content": "hi"}), _sse({}, "stop")])])
    async for _ in c._do_stream_chat_completion({"model": "m", "messages": []}):
        pass
    assert [(r["choices"][0]["message"]["content"], m.get("ended")) for r, m in seen] == [("hi", None)]


@pytest.mark.asyncio
async def test_a_clean_empty_stream_is_recorded_as_empty_not_aborted(monkeypatch):
    from ghost_agent.core import llm as L
    seen = []
    monkeypatch.setenv("GHOST_LLM_RECORD", "1")
    monkeypatch.setattr(L.LLMClient, "_maybe_record_call", staticmethod(lambda p, r, kind="", **m: seen.append((r, m))))
    c = _seq_client([(200, [_sse({}, "stop"), "data: [DONE]"])])
    async for _ in c._do_stream_chat_completion({"model": "m", "messages": []}):
        pass
    assert [m.get("ended") for _, m in seen] == ["empty"]


def test_the_callers_request_id_wins_over_the_finalising_task(tmp_path):
    rec = LR.LLMRecorder(root=tmp_path)
    assert rec.record("chat_completion_stream", {"messages": []}, {}, request_id_hint="9a09de42abc", ended="aborted")
    row = json.loads(next(tmp_path.glob("*.jsonl")).read_text().splitlines()[0])
    assert row["request_id"] == "9a09de42abc" and "request_id_hint" not in row["meta"]
    assert row["meta"]["ended"] == "aborted"


def test_decide_tool_takes_alternatives_and_any():
    resp = {"choices": [{"message": {"content": "", "tool_calls": [
        {"function": {"name": "execute", "arguments": "{\"command\": \"grep -n corners js/mesher.js\"}"}}]}}]}
    reply = {"choices": [{"message": {"content": "Task done.", "tool_calls": []}}]}
    assert DR.make_decider("file_system|execute")(resp) and not DR.make_decider("file_system|browser")(resp)
    assert DR.make_decider("*")(resp) and not DR.make_decider("*")(reply)
    assert DR.make_decider("execute:command=grep -n corners js/mesher.js")(resp)


def test_the_live_profile_is_chosen_from_the_server_not_left_at_the_default(monkeypatch):
    """§4XO run 8: the harness never booted, so main() was the DEFAULT — a qwen4 step was refused as "live is
    qwen38", and shape_main would have shaped replays for the default."""
    from types import SimpleNamespace
    from ghost_agent.core import model_profile as mp
    picked = SimpleNamespace(name="qwen4")
    monkeypatch.setattr(mp, "probe_server", lambda base, timeout=3.0: {"model_path": "/m/Qwen4-35B-A3B.gguf", "n_ctx": 196608})
    monkeypatch.setattr(mp, "choose_main", lambda a, path, **k: (picked, f"file {path}", True))
    seen = {}
    monkeypatch.setattr(mp, "set_main", lambda p, why="": seen.update(p=p))
    assert DR.select_live_profile("http://127.0.0.1:1") == "qwen4" and seen["p"] is picked
    monkeypatch.setattr(mp, "probe_server", lambda base, timeout=3.0: {})
    assert DR.select_live_profile("http://127.0.0.1:1") == ""


def test_samples_keep_the_calls_arguments_for_an_audit():
    """§4XO run 8: names alone ("browser" ×12) could not tell a moved camera from a measured view."""
    from types import SimpleNamespace
    gate = SimpleNamespace(wait=lambda: None, owner_seen=False)
    resp = {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
        {"function": {"name": "browser", "arguments": "{\"operation\": \"interact\", \"actions\": "
                                                      "[{\"action\": \"evaluate\", \"script\": \"game.player.spawnAt(40,40)\"}]}"}}]}}]}
    res = DR.run_arms({"a": {}}, 1, DR.make_decider("*"), gate, lambda p: resp)
    c = res["a"][0]["calls"][0]
    assert c["name"] == "browser" and "spawnAt(40,40)" in c["args"]


def test_samples_keep_a_long_reply_whole_enough_to_audit():
    """§4XO: the batch-report replay — a mention of the screen warning at char ~1500 of a report was cut at 400."""
    from types import SimpleNamespace
    gate = SimpleNamespace(wait=lambda: None, owner_seen=False)
    long = "x" * 1500 + " the trees task's screenshot showed gray ground"
    resp = {"choices": [{"finish_reason": "stop", "message": {"content": long, "reasoning_content": "r" * 5000 + "END"}}]}
    s = DR.run_arms({"a": {}}, 1, DR.make_decider(regex="gray"), gate, lambda p: resp)["a"][0]
    assert "gray ground" in s["reply"] and s["reasoning"].endswith("END")


def test_the_preamble_decision_needs_a_call_and_text_beside_it():
    def resp(text, call=True):
        m = {"role": "assistant", "content": text}
        if call:
            m["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "introspect", "arguments": "{}"}}]
        return {"choices": [{"message": m}]}
    d = DR.make_decider(preamble=True)
    assert d(resp("Hello — checking in on myself first."))
    assert not d(resp("")) and not d(resp("Hello — checking in on myself first.", call=False))
