"""§5AO — a script's turn on a running agent is test traffic.

Seven scripts posted to the agent's chat route without `X-Ghost-Origin: probe`, so the agent recorded their turns
as the owner's and learned from them; two shell scripts sent no key at all. The rule now has one implementation,
`scripts/live_agent.py`, and two kinds of test here:

* each script's own request function is run against a small HTTP server on a free loopback port, and the headers
  that arrive are checked;
* every file in scripts/ is walked: a Python file with a chat route in its code takes its headers from the helper
  and builds none by hand; a shell file with a chat route is one of those run above.
"""
from __future__ import annotations

import ast
import asyncio
import http.server
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
KEY = "key-of-elena-7f3a"

#: a chat route of the agent, as it ends a URL in code
ROUTE = re.compile(r"(?:/api/chat|/v1/chat/completions|/chat)$")

#: files with a chat route in their code that do NOT post to a running agent's chat as test traffic, and why
NOT_A_LIVE_TURN = {
    "ablation_eval.py": "boots its own agents on a fresh home; the arms measure what a normal turn learns",
    "ablation_trackb.py": "the same booted agents (ablation_eval._boot)",
    "ablation_trackb2.py": "the same booted agents (ablation_eval._boot)",
    "conversation_notes_bench.py": "asks the model server to read invented conversations, not the agent",
    "frames_scorer.py": "asks the model server to grade an answer, not the agent",
    "decision_replay.py": "replays a recorded step on the model server; its agent call is the health gate",
}
#: files whose purpose is an OWNER turn: the key from the helper, no probe mark
OWNER_TURN = {
    "selfhood_functional_test.py": "checks the record an owner's turn leaves; a probe's turn leaves none",
    "claude_trainer.py": "its correction turn relabels the turn before; the agent takes no correction from a probe",
}
#: files whose chat request goes through another script's client
POSTS_THROUGH = {"model_bench.py": "model_scorecard.py"}
#: shell scripts with a chat route → the origin the agent must see. send_prompts_file.sh loads the owner's own
#: notes for the agent to remember, so its turns are the owner's: the key, no mark.
SHELL = {"run_eval_loop.sh": "probe", "send_prompts_file.sh": None}


def _load(name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(f"_5ao_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Agent:
    """Answers every POST as a finished chat turn and keeps the headers it was sent."""

    def __init__(self):
        seen = self.seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
                body = json.dumps({"id": "r1", "choices": [{"message": {"role": "assistant", "content": "1889"}}],
                                   "message": {"role": "assistant", "content": "1889"}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def chats(self):
        return [h for p, h in self.seen if ROUTE.search(p)]

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def agent(monkeypatch, tmp_path):
    monkeypatch.setenv("GHOST_API_KEY", KEY)
    monkeypatch.delenv("GHOST_KEY_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))            # no key file of the host is read
    for v in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(v, raising=False)
    a = _Agent()
    yield a
    a.close()


def _is_owner_with_key(agent):
    chats = agent.chats()
    assert chats, "no chat request reached the agent"
    for h in chats:
        assert "x-ghost-origin" not in h and not str(h.get("x-request-id", "")).startswith("probe-"), h
        assert h.get("x-ghost-key") == KEY, h


def _is_probe_with_key(agent):
    chats = agent.chats()
    assert chats, "no chat request reached the agent"
    for h in chats:
        assert h.get("x-ghost-origin") == "probe", h
        assert h.get("x-ghost-key") == KEY, h


# ── the helper ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_helper_sends_the_mark_and_finds_the_key(monkeypatch, tmp_path):
    L = _load("live_agent")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(L, "REPO", tmp_path / "repo")
    monkeypatch.delenv("GHOST_KEY_FILE", raising=False)
    monkeypatch.delenv("GHOST_API_KEY", raising=False)
    assert L.probe_headers() == {"X-Ghost-Origin": "probe"}                     # no key anywhere: the mark still
    (tmp_path / "Data" / "AI").mkdir(parents=True)
    (tmp_path / "Data" / "AI" / ".ghost_api_key").write_text("from-home\n")
    assert L.agent_key() == "from-home"
    (tmp_path / ".ghost_api_key").write_text("beside-repo\n")
    assert L.agent_key() == "beside-repo"
    monkeypatch.setenv("GHOST_API_KEY", " from-env ")
    assert L.agent_key() == "from-env"
    named = tmp_path / "named.key"
    named.write_text("from-named-file")
    monkeypatch.setenv("GHOST_KEY_FILE", str(named))
    assert L.agent_key() == "from-named-file"
    assert L.agent_key("given") == "given"
    assert L.probe_headers("given", {"Content-Type": "application/json"}) == {
        "Content-Type": "application/json", "X-Ghost-Key": "given", "X-Ghost-Origin": "probe"}
    assert L.probe_headers(keyed=False) == {"X-Ghost-Origin": "probe"}
    # nothing a caller passes can take the mark off
    assert L.probe_headers(extra={"X-Ghost-Origin": "owner"})["X-Ghost-Origin"] == "probe"
    assert L.owner_headers() == {"X-Ghost-Key": "from-named-file"}


# ── each script, run against an agent ──────────────────────────────────────────────────────────────────────────

def test_consciousness_probe(agent):
    import httpx
    M = _load("consciousness_probe")

    async def go():
        async with httpx.AsyncClient() as c:
            return await M._post_chat(c, agent.url, "", "m", [{"role": "user", "content": "hello"}])
    assert asyncio.run(go()) == "1889"
    _is_probe_with_key(agent)


def test_introspective_consistency(agent):
    import httpx
    M = _load("introspective_consistency")

    async def go():
        async with httpx.AsyncClient() as c:
            return await M._ask(c, agent.url, "", "m", "hello")
    asyncio.run(go())
    _is_probe_with_key(agent)


def test_eval_baseline(agent):
    M = _load("eval_baseline")
    run = M._http_runner_factory(agent.url, "", "m", timeout=20)
    asyncio.run(run(types.SimpleNamespace(prompt="hello", id="t1", name="t1"), None))
    _is_probe_with_key(agent)


def test_load_tokens(agent, monkeypatch, capsys):
    M = _load("load_tokens")
    monkeypatch.setenv("GHOST_URL", agent.url)
    monkeypatch.setenv("TARGET_TOKENS", "40")
    monkeypatch.setenv("STREAM", "0")
    monkeypatch.setattr(sys, "argv", ["load_tokens.py"])
    M.main()
    _is_probe_with_key(agent)


def test_gaia_eval(agent, monkeypatch, tmp_path, capsys):
    M = _load("gaia_eval")
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps({"task_id": "pilot-tower", "Level": 1, "Question": "What year?",
                                 "Final answer": "1889"}) + "\n")
    monkeypatch.setattr(sys, "argv", ["gaia_eval.py", "--ghost-url", agent.url, "--tasks-file", str(tasks),
                                      "--out-dir", str(tmp_path / "out"), "--task-timeout", "20"])
    M.main()
    _is_probe_with_key(agent)


def test_selfhood_functional_test(agent, monkeypatch, tmp_path):
    import httpx
    monkeypatch.setenv("GHOST_HOME", str(tmp_path / "home"))
    M = _load("selfhood_functional_test")
    monkeypatch.setattr(M, "AGENT_URL", agent.url + "/api/chat")

    async def go():
        async with httpx.AsyncClient(headers=M._api_headers()) as c:      # as its main() builds the client
            return await M.chat(c, "hello", timeout=20)
    assert asyncio.run(go()) == "1889"
    _is_owner_with_key(agent)


def test_claude_trainer(agent):
    pytest.importorskip("anthropic")
    pytest.importorskip("pydantic")
    M = _load("claude_trainer")
    g = M.Ghost(agent.url, "", "m", timeout=20)
    try:
        assert g.chat([{"role": "user", "content": "hello"}]) == "1889"
    finally:
        g.close()
    _is_owner_with_key(agent)


def test_the_already_marked_scripts_still_are(agent, monkeypatch):
    S = _load("model_scorecard")
    S.Env(url=agent.url).api("/v1/chat/completions", {"messages": []}, timeout=20)
    F = _load("functional_live_test")
    r = next(v for v in vars(F).values() if isinstance(v, type) and hasattr(v, "_req"))
    r = r.__new__(r)
    r.base, r.key = agent.url, KEY
    assert r._req("POST", "/api/chat", {"messages": []}, timeout=20)[0] == 200
    _is_probe_with_key(agent)
    del agent.seen[:]
    r._req("POST", "/api/chat", {"messages": []}, timeout=20, auth=False)     # its no-key check stays keyless
    (h,) = agent.chats()
    assert h.get("x-ghost-origin") == "probe" and "x-ghost-key" not in h


@pytest.mark.parametrize("name", sorted(SHELL))
def test_a_shell_script_sends_the_key_and_its_origin(agent, tmp_path, name):
    args = [str(SCRIPTS / name)]
    if name == "run_eval_loop.sh":
        args += ["--no-reset", "hello"]                   # no wipe, no restart: only the request
    else:
        prompts = tmp_path / "p.prompts"
        prompts.write_text("Elena's sister is called Markella\n")
        args.append(str(prompts))
    env = dict(os.environ, HOME=str(tmp_path), GHOST_URL=agent.url, GHOST_API_KEY=KEY)
    env.pop("GHOST_KEY_FILE", None)
    out = subprocess.run(["bash"] + args, env=env, capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert "HTTP 200" in out.stdout, out.stdout + out.stderr
    (h,) = agent.chats()
    assert h.get("x-ghost-key") == KEY
    assert h.get("x-ghost-origin") == SHELL[name]


# ── every file in scripts/ ─────────────────────────────────────────────────────────────────────────────────────

def _code_strings(tree):
    """(text, node) for each string in the code: docstrings are prose, not requests."""
    doc = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body:
            f = n.body[0]
            if isinstance(f, ast.Expr) and isinstance(f.value, ast.Constant) and isinstance(f.value.value, str):
                doc.add(id(f.value))
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc]


def _has_route(strings):
    return any(ROUTE.search(s.strip()) for s in strings)


def _facts(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    strings = _code_strings(tree)
    imported = {a.asname or a.name: n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                for a in n.names}
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    by_hand = sorted({s for s in strings if re.search(r"x-ghost-(?:key|origin)", s, re.I)})
    return types.SimpleNamespace(
        route=_has_route(strings), by_hand=by_hand,
        uses_helper=imported.get("probe_headers") == "live_agent" and "probe_headers" in called,
        owner_helper=imported.get("owner_headers") == "live_agent" and "owner_headers" in called,
        imports_from={m for m in imported.values() if m})


def test_the_walk_sees_a_hand_built_header_and_a_missing_helper(tmp_path):
    """The criterion itself, on the two shapes the defect had."""
    bad = tmp_path / "bad.py"
    bad.write_text('"""posts to /api/chat"""\nimport httpx\n'
                   'def go(url, key):\n    return httpx.post(f"{url}/api/chat", headers={"X-Ghost-Key": key})\n')
    f = _facts(bad)
    assert f.route and not f.uses_helper and f.by_hand == ["X-Ghost-Key"]
    good = tmp_path / "good.py"
    good.write_text('from live_agent import probe_headers\nimport httpx\n'
                    'def go(url):\n    return httpx.post(url + "/v1/chat/completions", headers=probe_headers())\n')
    f = _facts(good)
    assert f.route and f.uses_helper and not f.by_hand
    prose = tmp_path / "prose.py"
    prose.write_text('"""Talks about /api/chat only here."""\nX = "/api/chat/ack"\n')
    assert not _facts(prose).route


def test_every_python_script_with_a_chat_route_takes_its_headers_from_the_helper():
    facts = {p.name: _facts(p) for p in sorted(SCRIPTS.glob("*.py"))}
    with_route = {n for n, f in facts.items() if f.route}
    assert len(with_route) >= 12, with_route                    # the walk finds them at all
    stale = (set(NOT_A_LIVE_TURN) | set(POSTS_THROUGH) | set(OWNER_TURN)) - with_route
    assert not stale, f"listed as an exception but has no chat route any more: {sorted(stale)}"
    wrong = {}
    for name in sorted(with_route - set(NOT_A_LIVE_TURN)):
        f = facts[name]
        if name in POSTS_THROUGH:
            via = POSTS_THROUGH[name]
            if via[:-3] not in f.imports_from or not facts[via].uses_helper or f.by_hand:
                wrong[name] = f"does not post through {via}"
        elif name in OWNER_TURN:
            if not f.owner_helper or f.uses_helper or f.by_hand:
                wrong[name] = "an owner-turn script must take its headers from live_agent.owner_headers alone"
        elif not f.uses_helper:
            wrong[name] = "has a chat route but does not call live_agent.probe_headers"
        elif f.by_hand:
            wrong[name] = f"builds a header by hand: {f.by_hand}"
    assert not wrong, wrong
