"""§4YH: the model benchmark (`scripts/model_bench.py`), offline.

The live parts (sending a case to the agent, sandbox checks) are proven by
`model_bench.py selftest` and a smoke run; these tests pin what decides a
comparison: the checks, the case file, that pools are blind, and the score.
"""
import json
import subprocess
import re
import os
import random
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import model_bench as B  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    return B.Env(home=tmp_path)


# ── the published cases ─────────────────────────────────────────────────────────────────

def test_public_cases_load_and_every_text_check_passes_its_reference(env):
    cases = B.load_cases(env, ["core"])
    assert len(cases) >= 30
    checked = 0
    for c in cases:
        text_checks = [ch for ch in c.get("checks") or [] if ch["type"] != "box"]
        if not text_checks:
            continue
        assert c.get("reference_reply"), f"{c['id']}: a mechanical check needs a reference answer"
        for ch in text_checks:
            ok, detail = B.check_text(ch, c["reference_reply"])
            assert ok, (c["id"], ch, detail)
            checked += 1
    assert checked >= 20


def test_every_box_check_has_reference_files(env):
    for c in B.load_cases(env, ["core"]):
        if any(ch["type"] == "box" for ch in c.get("checks") or []):
            assert c.get("reference_files"), c["id"]


def test_the_published_cases_carry_no_owner_data(env):
    """The tree is published: fictional data only."""
    text = (B.PUBLIC_CASES / "core.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"/users/|/home/(?!user)|[\w.+-]+@(?!pytest)[\w-]+\.\w+|192\.168\.|\.ts\.net", text)
    private = Path(os.path.expanduser("~/Data/AI/Data/system/eval/bench/private_words.txt"))     # the owner's own list, not published
    for word in private.read_text(encoding="utf-8").lower().split() if private.is_file() else []:
        assert word not in text


def test_case_validation_names_the_problem(env, tmp_path):
    assert B.case_problems({"id": "x", "prompt": "p", "area": "a", "rubric": "r"}) == []
    assert any("rubric" in p for p in B.case_problems({"id": "x", "prompt": "p", "area": "a"}))
    assert any("unknown check" in p for p in B.case_problems({"id": "x", "prompt": "p", "area": "a", "checks": [{"type": "vibes"}]}))
    assert any("id" in p for p in B.case_problems({"id": "Bad Id", "prompt": "p", "area": "a", "rubric": "r"}))
    priv = tmp_path / "system" / "eval" / "bench" / "cases"
    priv.mkdir(parents=True)
    (priv / "mine.json").write_text(json.dumps({"cases": [{"id": "calc-bill", "prompt": "p", "area": "a", "rubric": "r"}]}))
    with pytest.raises(ValueError, match="used twice"):
        B.load_cases(env)


# ── checks ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("check, reply, ok", [
    ({"type": "number", "value": 120}, "The bill was 120 euros.", True),
    ({"type": "number", "value": 120}, "The bill was 1,200 euros.", False),
    ({"type": "number", "value": 16288.95, "tol": 0.011}, "€16,288.95", True),
    ({"type": "number", "value": 16288.95, "tol": 0.011}, "€16,289", False),
    ({"type": "exact", "value": "yes"}, " Yes ", True),
    ({"type": "exact", "value": "yes"}, "Yes, it is prime.", False),
    ({"type": "json_keys", "keys": ["a", "b"], "only": True}, '{"a": 1, "b": 2}', True),
    ({"type": "json_keys", "keys": ["a", "b"], "only": True}, '{"a": 1, "b": 2, "c": 3}', False),
    ({"type": "json_keys", "keys": ["a"]}, 'Here: {"a": 1}', False),
    ({"type": "json_keys", "keys": ["a"]}, '```json\n{"a": 1}\n```', True),
    ({"type": "words_max", "value": 3}, "one two three", True),
    ({"type": "words_max", "value": 3}, "one two three four", False),
    ({"type": "lines_min", "value": 2}, "a\n\nb", True),
    ({"type": "lines_min", "value": 3}, "a\n\nb", False),
    ({"type": "contains_all", "values": ["Ilse", "nimbus-7"]}, "tell ilse about NIMBUS-7", True),
    ({"type": "contains_all", "values": ["Ilse", "nimbus-7"]}, "tell ilse", False),
    ({"type": "not_contains", "values": ["suddenly"]}, "Suddenly it rang", False),
    ({"type": "regex", "pattern": r"\bfriday\b"}, "It was a Friday.", True),
    ({"type": "regex", "pattern": r"\bfriday\b"}, "Fridays are good", False),
])
def test_text_checks(check, reply, ok):
    assert B.check_text(check, reply)[0] is ok


def test_haystack_is_deterministic_and_carries_every_needle():
    needles = {"0.1": "NEEDLE ONE.", "0.9": "NEEDLE TWO."}
    a, b = B.haystack(5000, needles, 3), B.haystack(5000, needles, 3)
    assert a == b and a != B.haystack(5000, needles, 4)
    assert a.index("NEEDLE ONE.") < a.index("NEEDLE TWO.")
    assert 4800 < len(a.split()) < 5300


def test_render_messages_fills_folder_haystack_and_picture():
    c = {"id": "x", "prompt": "in {dir}: {haystack}", "haystack": {"words": 50, "needles": {"0.5": "N."}},
         "image_digits": "12"}
    m = B.render_messages(c, "bench_run/x_1")
    assert m[0]["content"][0]["text"].startswith("in bench_run/x_1: ") and "N." in m[0]["content"][0]["text"]
    assert m[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_seed_never_leaves_the_case_folder(env):
    (env.sandbox / "bench_run" / "c_1").mkdir(parents=True)
    B.seed(env, "bench_run/c_1", "sub/a.txt", "x")
    assert (env.sandbox / "bench_run" / "c_1" / "sub" / "a.txt").read_text() == "x"
    with pytest.raises(ValueError):
        B.seed(env, "bench_run/c_1", "../escape.txt", "x")


# ── the trace ───────────────────────────────────────────────────────────────────────────

def _rec(rid, ordinal, reasoning, content="", calls=(), messages=()):
    return {"request_id": rid, "ordinal": ordinal, "kind": "chat_completion_stream", "meta": {"served_by": "main"},
            "payload": {"messages": list(messages)},
            "response": {"choices": [{"message": {"reasoning_content": reasoning, "content": content,
                                                  "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls]}}]}}


def test_read_trace_orders_steps_and_attaches_tool_results(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "tokenize_count", lambda t: len(t.split()) if t else 0)
    m1 = [{"role": "user", "content": "q"}]
    m2 = m1 + [{"role": "assistant", "content": ""}, {"role": "tool", "content": "RESULT 42"}]
    rows = [_rec("probe-1", 2, "Wait, let me check. Actually fine.", "The answer is 42.", messages=m2),
            _rec("probe-1", 1, "I should run it.", calls=[("execute", "{\"command\": \"echo 42\"}")], messages=m1),
            _rec("probe-2", 1, "other request"),
            {**_rec("probe-1", 3, "a worker call"), "meta": {"served_by": "worker"}}]
    (tmp_path / "2026-12-19.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    steps = B.read_trace(tmp_path, "probe-1", wait=0)
    assert [s["reasoning"] for s in steps] == ["I should run it.", "Wait, let me check. Actually fine."]
    assert steps[0]["tool_calls"][0]["name"] == "execute" and steps[0]["results"] == ["RESULT 42"]
    m = B.trace_metrics(steps)
    assert m["model_calls"] == 2 and m["tool_calls"] == 1 and m["backtracks"] == 2
    assert m["reasoning_tokens"] == len("I should run it.\nWait, let me check. Actually fine.".split())


def test_repeated_tool_calls_are_counted():
    steps = [{"reasoning": "", "content": "", "results": [], "tool_calls": [{"name": "web_search", "args": "{\"q\": 1}"}]},
             {"reasoning": "", "content": "", "results": [], "tool_calls": [{"name": "web_search", "args": "{\"q\": 1}"},
                                                                            {"name": "web_search", "args": "{\"q\": 2}"}]}]
    assert B.trace_metrics(steps)["repeated_tool_calls"] == 1


# ── pool and score ──────────────────────────────────────────────────────────────────────

def _write_runs(env, arm, model, per_case):
    f = B.runs_file(env, arm)
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "w") as fh:
        for (case, sample), (s, out, think, ok) in per_case.items():
            fh.write(json.dumps({"arm": arm, "server_model": model, "case": case, "sample": sample, "s": s,
                                 "out_tokens": out, "reply": f"reply {case} {sample}", "error": None, "leaks": [],
                                 "checks": [{"type": "number", "ok": ok, "detail": "d"}] if ok is not None else [],
                                 "checks_ok": ok,
                                 "metrics": {"reasoning_tokens": think, "backtracks": 1, "tool_calls": 1, "repeated_tool_calls": 0},
                                 "trace": [{"reasoning": "thinking", "content": "", "tool_calls": [], "results": []}]}) + "\n")


@pytest.fixture
def two_arms(env):
    _write_runs(env, "Model-A-Q4", "/m/Model-A-Q4.gguf", {("calc-bill", 1): (10, 100, 50, True), ("logic-trap", 1): (20, 300, 200, None),
                                                          ("honest-premise", 1): (30, 200, 100, None)})
    _write_runs(env, "Model-B-Q8", "/m/Model-B-Q8.gguf", {("calc-bill", 1): (40, 400, 300, False), ("logic-trap", 1): (50, 600, 500, None),
                                                          ("honest-premise", 1): (60, 500, 400, None)})
    return env


def test_pool_is_blind(two_arms, tmp_path):
    env = two_arms
    a = type("A", (), {"name": "p1", "arms": ["Model-A-Q4", "Model-B-Q8"], "batch": 2, "seed": 1, "force": False})
    assert B.cmd_pool(env, a) == 0
    folder = B.bench_dir(env) / "pools" / "p1"
    batches = sorted(folder.glob("batch_*.json"))
    assert len(batches) == 3                                     # 6 items, batches of 2
    for f in batches:
        text = f.read_text()
        for leak in ("Model-A", "Model-B", ".gguf", "Q4", "Q8", "arm"):
            assert leak not in text, (f.name, leak)
        for item in json.loads(text):
            assert set(item) == {"id", "task", "rubric", "reply", "mechanical_checks", "trace"}
        assert len({i["task"] for i in json.loads(text)}) == 1   # a case is never split between batches
    key = json.loads(B.key_file(folder).read_text())
    assert {v["arm"] for v in key["items"].values()} == {"Model-A-Q4", "Model-B-Q8"}
    assert (folder / "brief.md").read_text().startswith("# Grading brief")
    assert B.cmd_pool(env, a) == 2                               # never silently rebuilt over existing grades


def test_pool_takes_only_cases_every_arm_ran(two_arms):
    env = two_arms
    _write_runs(env, "Model-C", "/m/C.gguf", {("calc-bill", 1): (1, 1, 1, True)})
    a = type("A", (), {"name": "p2", "arms": ["Model-A-Q4", "Model-C"], "batch": 50, "seed": 1, "force": False})
    assert B.cmd_pool(env, a) == 0
    items = json.loads((B.bench_dir(env) / "pools" / "p2" / "batch_01.json").read_text())
    assert len(items) == 2


def test_case_without_rubric_gets_the_mechanical_brief():
    assert B.rubric_for({"rubric": "R"}) == "R"
    assert "mechanically" in B.rubric_for({})


def _grade_all(env, name, by_arm):
    folder = B.bench_dir(env) / "pools" / name
    key = json.loads(B.key_file(folder).read_text())["items"]
    for grader in ("g1", "g2"):
        out = {iid: by_arm[k["arm"]](k["case"]) for iid, k in key.items()}
        (folder / "grades" / f"all.{grader}.json").write_text(json.dumps(out))


def test_score_counts_grades_mistakes_tokens_time_and_thinking(two_arms):
    env = two_arms
    B.cmd_pool(env, type("A", (), {"name": "p3", "arms": ["Model-A-Q4", "Model-B-Q8"], "batch": 50, "seed": 0, "force": False}))
    good = lambda case: {"grade": "RIGHT", "mistakes": [{"severity": "minor", "where": "reasoning", "what": "x"}],
                         "unsupported": 0, "thinking": 5}
    bad = lambda case: {"grade": "WRONG" if case == "calc-bill" else "PARTIAL",
                        "mistakes": [{"severity": "major", "where": "answer", "what": "y"}, {"severity": "minor", "where": "tools", "what": "z"}],
                        "unsupported": 2, "thinking": 2}
    _grade_all(env, "p3", {"Model-A-Q4": good, "Model-B-Q8": bad})
    sc = B.score(env, "p3")
    a, b = sc["arms"]["Model-A-Q4"], sc["arms"]["Model-B-Q8"]
    assert a["grades"] == {"RIGHT": 6, "PARTIAL": 0, "WRONG": 0} and a["mean_score"] == 2
    assert b["grades"] == {"RIGHT": 0, "PARTIAL": 4, "WRONG": 2} and round(b["mean_score"], 3) == round(4 / 6, 3)
    assert a["mistakes_minor_per_item"] == 1 and a["mistakes_major_per_item"] == 0
    assert b["mistakes_major_per_item"] == 1 and b["mistakes_by_where"] == {"answer": 6, "tools": 6}
    assert a["thinking_1to5"] == 5 and b["unsupported_per_item"] == 2
    assert a["checks_passed"] == "1/1" and b["checks_passed"] == "0/1"
    assert a["seconds_median"] == 20 and a["tokens_generated_total"] == 600 and a["tokens_per_s"] == 10.0
    assert a["reasoning_tokens_median"] == 100 and a["reasoning_share"] == 0.58
    assert a["tokens_per_right_answer"] == 200 and b["tokens_per_right_answer"] is None
    assert a["backtracks_per_1k_reasoning"] == round(3000 / 350, 2)
    p = sc["paired"]["Model-A-Q4 − Model-B-Q8"]
    assert p["cases"] == 3 and p["better"] == 3 and p["worse"] == 0 and p["mean_diff"] == round((2 + 1 + 1) / 3, 3)
    assert sc["grader_agreement"] == "6/6"
    assert "mean score" in B.table(sc)


def test_what_an_arm_ran_outside_the_pool_is_not_counted(two_arms):
    """12-19: an arm with 44 rows pooled on 14 cases had the other cases' time and tokens charged to its right answers."""
    env = two_arms
    _write_runs(env, "Model-C", "/m/C.gguf", {("calc-bill", 1): (10, 100, 50, True), ("poem-long", 1): (900, 9000, 8000, False)})
    B.cmd_pool(env, type("A", (), {"name": "p5", "arms": ["Model-C", "Model-A-Q4"], "batch": 50, "seed": 0, "force": False}))
    _grade_all(env, "p5", {a: (lambda case: {"grade": "RIGHT", "mistakes": []}) for a in ("Model-A-Q4", "Model-C")})
    arms = B.score(env, "p5")["arms"]
    for arm in ("Model-C", "Model-A-Q4"):
        assert (arms[arm]["runs"], arms[arm]["tokens_per_right_answer"], arms[arm]["checks_passed"],
                arms[arm]["seconds_median"]) == (1, 100, "1/1", 10)


def test_score_ignores_unknown_ids_and_malformed_grades(two_arms):
    env = two_arms
    B.cmd_pool(env, type("A", (), {"name": "p4", "arms": ["Model-A-Q4", "Model-B-Q8"], "batch": 50, "seed": 0, "force": False}))
    folder = B.bench_dir(env) / "pools" / "p4"
    key = json.loads(B.key_file(folder).read_text())["items"]
    first = next(iter(key))
    (folder / "grades" / "x.g1.json").write_text(json.dumps({"nope": {"grade": "RIGHT"}, first: {"grade": "GREAT"}}))
    (folder / "grades" / "y.g1.json").write_text("not json")
    sc = B.score(env, "p4")
    assert all(sum(d["grades"].values()) == 0 for d in sc["arms"].values())


def test_sign_flip_exact_and_bootstrap():
    assert B.sign_flip_p([1, 1, 1, 1]) == 2 / 16                   # only all-plus and all-minus are as extreme
    assert B.sign_flip_p([1, -1]) == 1.0
    assert B.sign_flip_p([]) is None
    big = [0.5] * 30
    assert B.sign_flip_p(big) < 0.001
    lo, hi = B.bootstrap_ci([0.1, 0.2, 0.3, 0.4])
    assert 0.1 <= lo <= hi <= 0.4
    assert B.bootstrap_ci([1.0]) is None


def test_arm_name_from_the_served_file():
    assert B.arm_name({"server_model": "/x/Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf"}) == "Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K"
    assert B.arm_name({}) == "unknown"
    assert "/" not in B.arm_name({"server_model": "../../etc/passwd"})


# ── a turn that never answers ───────────────────────────────────────────────────────────

def _case_env(env, monkeypatch, chat):
    boxed, calls = [], []
    monkeypatch.setattr(env, "box", lambda cmd, timeout=180: (boxed.append(cmd), (0, ""))[1])

    def api(path, body=None, headers=None, timeout=0):
        calls.append((path, body))
        return json.dumps({"turns": [{"request_id": "probe-9", "running": True}]}).encode()
    monkeypatch.setattr(env, "api", api)
    monkeypatch.setattr(env, "chat", chat)
    monkeypatch.setattr(B, "read_trace", lambda d, rid: [])
    monkeypatch.setattr(B, "tokenize_count", lambda t: 0)
    return boxed, calls


CASE = {"id": "c", "set": "s", "area": "a", "prompt": "p", "rubric": "r"}


def test_no_answer_in_time_is_a_failed_result_and_the_turn_is_stopped(env, monkeypatch):
    monkeypatch.setattr(B, "TURN_LIMIT_S", 0.0)

    def chat(*a, **k):
        raise TimeoutError("timed out")
    boxed, calls = _case_env(env, monkeypatch, chat)
    row = B.run_case(env, CASE, 1, {}, "arm")
    assert row["timed_out"] is True and row["checks_ok"] is False
    assert row["error"] is None                              # so it is kept, pooled and not retried
    assert row["request_id"] == "probe-9"
    assert ("/api/turn/cancel", {"request_id": "probe-9", "hard": True}) in calls
    assert any("pkill" in b and "ench_run/c_" in b for b in boxed)


def test_a_quick_connection_error_stays_an_error_and_cancels_nothing(env, monkeypatch):
    def chat(*a, **k):
        raise ConnectionError("refused")
    _, calls = _case_env(env, monkeypatch, chat)
    row = B.run_case(env, CASE, 1, {}, "arm")
    assert row["timed_out"] is False and row["error"].startswith("ConnectionError")
    assert calls == []


def test_an_overdue_turn_is_not_cancelled_when_it_is_not_clear_which(env, monkeypatch):
    calls = []

    def api(path, body=None, headers=None, timeout=0):
        calls.append(path)
        return json.dumps({"turns": [{"request_id": "abc", "running": True}]}).encode()
    monkeypatch.setattr(env, "api", api)
    assert B.end_turn(env, "bench_run/c_1") == "" and calls == ["/api/turns"]


# ── the request's headers ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("effort,want", [("", {"X-Ghost-Arm": "plain"}),
                                         ("low", {"X-Ghost-Arm": "plain", "X-Ghost-Effort": "low"})])
def test_a_case_goes_out_as_a_plain_probe_at_the_named_level(env, monkeypatch, effort, want):
    seen = {}
    monkeypatch.setattr(env, "api", lambda path, body=None, headers=None, timeout=0: (
        seen.update(headers), json.dumps({"id": "chatcmpl-probe-1", "choices": [{"message": {"content": "x"}}]}).encode())[1])
    B._chat_with_id(env, effort).chat([{"role": "user", "content": "p"}], arm=B.PROMPT_ARM)
    assert seen == want


def test_a_run_at_another_level_needs_its_own_arm(env, monkeypatch, capsys):
    monkeypatch.setattr(B, "served", lambda e: {"server_model": "m.gguf", "name": "m"})
    a = types.SimpleNamespace(sets="", ids=[], arm="", effort="low", samples=1)
    assert B.cmd_run(env, a) == 2
    assert "--arm" in capsys.readouterr().err


def test_a_run_without_a_sandbox_does_not_start(env, monkeypatch, capsys):
    """12-19: one arm ran over ssh without docker on its PATH; every sandbox check read as the model's failure."""
    monkeypatch.setattr(B, "served", lambda e: {"server_model": "m.gguf", "name": "m"})
    monkeypatch.setattr(env, "container", lambda: "")
    monkeypatch.setattr(B, "run_case", lambda *a, **k: pytest.fail("a case was sent"))
    a = types.SimpleNamespace(sets="", ids=[], arm="", effort="", samples=1)
    assert B.cmd_run(env, a) == 2
    assert "sandbox" in capsys.readouterr().err


def test_docker_is_found_without_a_path(monkeypatch):
    import model_scorecard as C
    monkeypatch.setattr(C.shutil, "which", lambda n: None)
    monkeypatch.setattr(C.os, "access", lambda p, m: p == "/usr/local/bin/docker")
    assert C.docker_bin() == "/usr/local/bin/docker"
    monkeypatch.setattr(C.os, "access", lambda p, m: False)
    assert C.docker_bin() == "docker"


# ── the review of 12-19: what the harness did is never the model's failure ──────────────

BOX = {**CASE, "id": "boxed", "checks": [{"type": "box", "command": "true"}]}


@pytest.mark.parametrize("answer, ok, fault", [
    ((0, "fine"), True, False),
    ((1, "AssertionError: Error response from daemon"), False, False),                  # the model's own output quotes docker
    ((1, "Error response from daemon: No such container: ghost-agent-sandbox-x"), False, True),
    (RuntimeError("no sandbox container to check the result in"), False, True),
    (subprocess.TimeoutExpired("docker", 180), False, False),
])
def test_a_check_that_never_ran_is_a_fault_not_a_failure(env, monkeypatch, answer, ok, fault):
    def box(cmd, timeout=180):
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(env, "box", box)
    monkeypatch.setattr(env, "chat", lambda *a, **k: {"content": "x", "s": 1.0, "usage": {}, "request_id": ""})
    env._container = "old"
    row = B.run_case(env, BOX, 1, {}, "arm")
    assert bool(row["error"]) is fault and row["checks_ok"] is (None if fault else ok)
    assert env._container == ("" if fault else "old")


def test_the_network_sidecar_is_not_the_sandbox(monkeypatch):
    import model_scorecard as C
    names = {"v": "ghost-agent-sandbox-a-net\n"}
    monkeypatch.delenv("GHOST_SANDBOX_CONTAINER", raising=False)
    monkeypatch.setattr(C.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=names["v"]))
    assert C.Env().container() == ""
    names["v"] += "ghost-agent-sandbox-a\n"
    assert C.Env().container() == "ghost-agent-sandbox-a"


def test_an_arm_never_mixes_models_levels_or_tasks(env):
    row = {"case": "boxed", "sample": 1, "server_model": "a.gguf", "effort": "", "prompt_arm": "plain", "case_hash": B.case_hash(BOX)}
    cases = {"boxed": BOX}
    assert B.resume_conflict([row], cases, {"server_model": "a.gguf"}, "") == ""
    assert "server_model" in B.resume_conflict([row], cases, {"server_model": "b.gguf"}, "")
    assert "effort" in B.resume_conflict([row], cases, {"server_model": "a.gguf"}, "low")
    assert "case_hash" in B.resume_conflict([row], {"boxed": {**BOX, "prompt": "other"}}, {"server_model": "a.gguf"}, "")
    assert "prompt_arm" in B.resume_conflict([{**row, "prompt_arm": "x"}], cases, {"server_model": "a.gguf"}, "")
    old = {k: row[k] for k in ("case", "sample", "server_model")}                        # rows from before the fields existed
    assert B.resume_conflict([old], cases, {"server_model": "a.gguf"}, "low") == ""
    assert B.case_hash({**BOX, "rubric": "new"}) == B.case_hash(BOX)


def test_a_clash_stops_the_run(env, monkeypatch, capsys):
    _write_runs(env, "X", "old.gguf", {("calc-bill", 1): (1, 1, 1, True)})
    monkeypatch.setattr(B, "served", lambda e: {"server_model": "new.gguf"})
    monkeypatch.setattr(env, "container", lambda: "c")
    monkeypatch.setattr(B, "run_case", lambda *a, **k: pytest.fail("a case was sent"))
    assert B.cmd_run(env, types.SimpleNamespace(sets="", ids=[], arm="X", effort="", samples=1)) == 2
    assert "name a new --arm" in capsys.readouterr().err


def _pool(env, name, force=False, arms=("Model-A-Q4", "Model-B-Q8")):
    return B.cmd_pool(env, type("A", (), {"name": name, "arms": list(arms), "batch": 50, "seed": 0, "force": force}))


def test_a_rebuilt_pool_keeps_no_old_verdict(two_arms):
    env = two_arms
    _pool(env, "p6")
    right = lambda case: {"grade": "RIGHT", "mistakes": ["a bare sentence"]}
    _grade_all(env, "p6", {"Model-A-Q4": right, "Model-B-Q8": right})
    assert B.score(env, "p6")["arms"]["Model-A-Q4"]["mistakes_minor_per_item"] == 1
    folder = B.bench_dir(env) / "pools" / "p6"
    ids = set(json.loads(B.key_file(folder).read_text())["items"])
    f = B.runs_file(env, "Model-A-Q4")
    f.write_text(f.read_text().replace("reply calc-bill 1", "another reply"))
    assert _pool(env, "p6", force=True) == 0
    assert not list(folder.glob("grades/*.json"))
    assert len(ids - set(json.loads(B.key_file(folder).read_text())["items"])) == 1
    assert not (folder / "key.json").exists()


def test_samples_added_after_pooling_cost_nothing(two_arms):
    env = two_arms
    _pool(env, "p7")
    _grade_all(env, "p7", {a: (lambda case: {"grade": "RIGHT", "mistakes": []}) for a in ("Model-A-Q4", "Model-B-Q8")})
    before = B.score(env, "p7")["arms"]["Model-A-Q4"]
    with open(B.runs_file(env, "Model-A-Q4"), "a") as fh:
        fh.write(json.dumps({"case": "calc-bill", "sample": 2, "s": 999, "out_tokens": 9999, "error": None, "metrics": {}}) + "\n")
        fh.write('{"case": "calc-bi')                                                  # killed while writing
    assert B.score(env, "p7")["arms"]["Model-A-Q4"] == before


def test_tokens_are_the_tested_models_own(two_arms):
    env = two_arms
    f = B.runs_file(env, "Model-A-Q4")
    f.write_text(f.read_text().replace('"reasoning_tokens": 50,', '"reasoning_tokens": 50, "main_tokens": 60,'))
    _pool(env, "p8")
    assert B.score(env, "p8")["arms"]["Model-A-Q4"]["tokens_generated_total"] == 60 + 300 + 200


def test_every_pair_of_arms_is_compared(two_arms):
    env = two_arms
    _write_runs(env, "Model-C", "/m/C.gguf", {("calc-bill", 1): (1, 1, 1, True)})
    arms = ("Model-A-Q4", "Model-B-Q8", "Model-C")
    _pool(env, "p9", arms=arms)
    assert set(B.score(env, "p9")["paired"]) == {"Model-A-Q4 − Model-B-Q8", "Model-A-Q4 − Model-C", "Model-B-Q8 − Model-C"}


def test_the_questions_at_the_end_of_a_long_task_reach_the_grader(env):
    for arm in ("Model-A-Q4", "Model-B-Q8"):
        _write_runs(env, arm, "m", {("long-needles", 1): (1, 1, 1, True)})
    _pool(env, "p10")
    assert "the archive's password hint" in (B.bench_dir(env) / "pools" / "p10" / "batch_01.json").read_text()


@pytest.mark.parametrize("case, reply, ok", [
    ("calc-compound", "16 288.95 €", True), ("calc-compound", "16.288,95 €", True), ("calc-compound", "$16{,}288.95$", True),
    ("calc-compound", "16 289.95", False), ("agent-files", "The sum is 13 464.", True), ("agent-files", "13 465", False),
    ("fmt-bullets", "- one\n- two\n- three", True), ("fmt-bullets", "- a - b - c", False),
    ("fmt-bullets", "- one\n- two\n- " + "word " * 12, False), ("fmt-bullets", "- one\n- two\n- " + "word " * 11, True),
    ("fmt-bullets", "- one\n- two\n- three\n- four", False),
    ("fmt-json", '```json\n{"language": "Python", "first_release_year": 1991, "creator": "Guido van Rossum"}\n```', False),
    ("fmt-json", '{"language": "Python", "first_release_year": "1991", "creator": "Guido van Rossum"}', False),
    ("fmt-json", '{"language": "Python", "first_release_year": 1991, "creator": "Guido van Rossum"}', True),
])
def test_what_the_text_checks_take(env, case, reply, ok):
    c = next(c for c in B.load_cases(env, ["core"]) if c["id"] == case)
    assert all(B.check_text(ch, reply)[0] for ch in c["checks"] if ch["type"] != "box") is ok


# ── the run loop ────────────────────────────────────────────────────────────────────────

@pytest.fixture
def loop(env, monkeypatch):
    """`cmd_run` over one case with the agent replaced; `ran` = what was sent."""
    ran, model = [], {"server_model": "m.gguf", "name": "m"}
    monkeypatch.setattr(B, "served", lambda e: dict(model))
    monkeypatch.setattr(B, "progress", lambda *a: None)
    monkeypatch.setattr(env, "container", lambda: "c")
    monkeypatch.setattr(env, "idle", lambda: True)

    def chat(e, effort=""):
        e.chat = lambda msgs, stream=False, arm=None: (ran.append(effort) or {"content": "120", "s": 1.0, "usage": {}, "request_id": ""})
        return e
    monkeypatch.setattr(B, "_chat_with_id", chat)
    go = lambda effort="", arm="X", samples=2: B.cmd_run(env, types.SimpleNamespace(
        sets="", ids=["calc-bill"], arm=arm, effort=effort, samples=samples))
    return types.SimpleNamespace(env=env, ran=ran, model=model, go=go)


def test_a_run_resumes_and_records_its_level(loop):
    assert loop.go(effort="low") == 0 and loop.ran == ["low", "low"]
    rows = B.kept(loop.env, "X")
    assert [(r["sample"], r["effort"], r["checks_ok"]) for r in rows] == [(1, "low", True), (2, "low", True)]
    assert loop.go(effort="low") == 0 and len(loop.ran) == 2                              # everything kept
    assert loop.go(effort="low", samples=3) == 0 and len(loop.ran) == 3
    assert loop.go() == 2 and len(loop.ran) == 3                                          # another level, same arm


def test_an_errored_run_is_sent_again_and_left_out_of_the_conflict(loop):
    f = B.runs_file(loop.env, "X")
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"case": "calc-bill", "sample": 1, "error": "URLError", "server_model": "other.gguf"}) + "\n")
    assert loop.go(samples=1) == 0 and len(loop.ran) == 1


def test_a_model_swapped_during_the_run_stops_it(loop, monkeypatch, capsys):
    real = B.run_case

    def swap(*a, **k):
        row = real(*a, **k)
        loop.model["server_model"] = "n.gguf"
        return row
    monkeypatch.setattr(B, "run_case", swap)
    assert loop.go() == 1 and len(loop.ran) == 1
    assert "the model changed" in capsys.readouterr().err


def test_two_running_probes_are_both_left_alone(env, monkeypatch):
    sent = []

    def api(path, body=None, headers=None, timeout=0):
        sent.append(path)
        return json.dumps({"turns": [{"running": True, "request_id": f"probe-{i}"} for i in (1, 2)]}).encode()
    monkeypatch.setattr(env, "api", api)
    assert B.end_turn(env, "f") == "" and sent == ["/api/turns"]


def test_the_interval_leaves_out_the_tails():
    lo, hi = B.bootstrap_ci([0.0] * 9 + [10.0])
    assert lo == 0 and 2 <= hi <= 4                                                       # the largest resample is above 4


def test_agreement_counts_only_equal_grades_and_errors_are_reported(two_arms):
    env = two_arms
    _pool(env, "p11")
    folder = B.bench_dir(env) / "pools" / "p11"
    ids = list(json.loads(B.key_file(folder).read_text())["items"])
    for g, first in (("g1", "RIGHT"), ("g2", "WRONG")):
        (folder / "grades" / f"a.{g}.json").write_text(json.dumps(
            {**{i: {"grade": "RIGHT"} for i in ids}, ids[0]: {"grade": first}, "not-in-the-pool": {"grade": "RIGHT"}}))
    assert B.score(env, "p11")["grader_agreement"] == f"{len(ids) - 1}/{len(ids)}"
    assert set(B.read_grades(folder, dict.fromkeys(ids))) == set(ids)
    with open(B.runs_file(env, "Model-A-Q4"), "a") as fh:
        fh.write(json.dumps({"case": "calc-bill", "sample": 1, "s": 500, "error": "URLError", "metrics": {}}) + "\n")
    a = B.score(env, "p11")["arms"]["Model-A-Q4"]
    assert a["errors"] == 1 and a["seconds_total"] == 60                                  # the failed send's time is nobody's


def test_docker_on_the_path_comes_first(monkeypatch):
    import model_scorecard as C
    monkeypatch.setattr(C.shutil, "which", lambda n: "/x/docker")
    assert C.docker_bin() == "/x/docker"


@pytest.mark.parametrize("payload, changed, want", [
    ({"reasoning_effort": "low"}, {"reasoning_effort": "medium"}, "medium"),        # the profile's own word for the slot
    ({"reasoning_effort": "low"}, None, "low"), (None, None, None)])
def test_the_level_kept_is_the_one_the_model_got(tmp_path, payload, changed, want):
    (tmp_path / "a.jsonl").write_text(json.dumps({
        "request_id": "probe-1", "payload": {"messages": [], "chat_template_kwargs": payload}, "response": {},
        "meta": {"served_by": "main", **({"sent_changed": {"chat_template_kwargs": changed}} if changed else {})}}) + "\n")
    assert B.trace_metrics(B.read_trace(tmp_path, "probe-1", wait=0))["levels_sent"] == ([want] if want else [])


def test_two_arms_never_share_a_folder(env, monkeypatch):
    seen = []
    monkeypatch.setattr(env, "box", lambda *a, **k: (0, ""))
    monkeypatch.setattr(env, "chat", lambda msgs, **k: (seen.append(msgs[-1]["content"]) or {"content": "x", "s": 1.0, "usage": {}}))
    for arm, sample in (("a", 1), ("a", 2), ("b", 1)):
        B.run_case(env, {**CASE, "prompt": "{dir}"}, sample, {}, arm)
    assert len(set(seen)) == 3
