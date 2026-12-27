#!/usr/bin/env python3
"""§4YH: a benchmark for comparing models, quants and variants inside this agent.

The scorecard (`model_scorecard.py`) asks "does the agent WORK with this
model"; every recent model passes it. This asks "which model is BETTER here,
and at what cost": the same fixed tasks, run several times on each arm,
measured four ways —

* **results**: a mechanical check where the task has one (a number, a JSON
  shape, hidden tests run in the sandbox, a page clicked through in a headless
  browser), and a blind grade against the case's rubric by graders who see no
  arm names (RIGHT / PARTIAL / WRONG, every mistake listed as major or minor);
* **tokens generated**: answer and reasoning separately, counted by the
  served model's own tokenizer (the llama server's `/tokenize`);
* **time**: wall seconds per task, model calls, tool calls;
* **thinking**: the full trace of every model call of the turn (reasoning,
  tool calls, results) is kept from the agent's LLM recordings; graders judge
  how the model went about it (mistakes in the reasoning, wasted steps,
  efficiency 1–5), and the score reports reasoning tokens per task, per right
  answer, and back-tracking per 1k reasoning tokens.

Commands (``$GHOST_HOME/system/eval/bench/`` keeps everything; owner data)::

    model_bench.py list                          the cases
    model_bench.py selftest                      every check against its reference answer (run after editing cases)
    model_bench.py run [--arm NAME] [--samples 3] [--sets core] [--effort low] [ids…]
    model_bench.py status                        rows per arm
    model_bench.py pool NAME ARM ARM…            blind batches for graders
    model_bench.py score NAME                    the comparison

``run`` sends each case to the LIVE agent as a labelled probe, one at a time,
only when the agent is idle, and resumes: a (case, sample) already kept for
the arm is not run again. The arm's name defaults to the model file the server
runs. The served model is checked before every case; if it changes the run
stops. Graders are a model that is NOT one of the arms (the operator's Claude
session spawns them); ``pool`` writes their brief and batches, they write
``grades/<batch>.<grader>.json``, ``score`` reads them.

Lesson from §4WC: graders drift between pools — compare arms only inside ONE
pool. Pools are cheap to rebuild from the kept runs.

Case sets are JSON files: ``scripts/bench_cases/*.json`` in the tree
(fictional data only — the tree is published) and, private,
``$GHOST_HOME/system/eval/bench/cases/*.json``. Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model_scorecard import Env, LEAKS, png_with_digits  # noqa: E402
import bench_data  # noqa: E402

PUBLIC_CASES = HERE / "bench_cases"
RUN_DIR = "bench_run"
#: `X-Ghost-Arm` of every case: the prompt without this machine's owner, mood or extra services, so two hosts
#: give two models the same words (utils/logging.PLAIN_ARM)
PROMPT_ARM = "plain"
GRADES = ("RIGHT", "PARTIAL", "WRONG")
SCORE = {"RIGHT": 2, "PARTIAL": 1, "WRONG": 0}
#: words a reasoning trace uses when it goes back on itself
BACKTRACK_RE = re.compile(r"\b(?:wait|hmm+|actually|on second thought|let me re-?(?:check|think|read|do|consider)|"
                          r"that's wrong|that is wrong|no,? that|mistake|i was wrong|scratch that|re-?calculat)\b", re.I)


# ── where things are ───────────────────────────────────────────────────────────────────

def bench_dir(env: Env) -> Path:
    return env.home / "system" / "eval" / "bench"


def llama_url() -> str:
    return (os.environ.get("GHOST_LLAMA_URL") or "http://127.0.0.1:8088").rstrip("/")


# ── cases ──────────────────────────────────────────────────────────────────────────────

def load_cases(env: Env, sets: Optional[List[str]] = None) -> List[dict]:
    """Every case of the named sets (file stems), public first. A case id is unique across sets."""
    files = sorted(PUBLIC_CASES.glob("*.json")) + sorted((bench_dir(env) / "cases").glob("*.json"))
    out: List[dict] = []
    seen = set()
    for f in files:
        if sets and f.stem not in sets:
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        for c in data.get("cases", []):
            c = with_data(c)
            problems = case_problems(c)
            if problems:
                raise ValueError(f"{f.name}: case {c.get('id')!r}: {'; '.join(problems)}")
            if c["id"] in seen:
                raise ValueError(f"{f.name}: case id {c['id']!r} is used twice")
            seen.add(c["id"])
            out.append({**c, "set": f.stem})
    return out


CHECK_TYPES = {"number", "regex", "contains_all", "not_contains", "json_keys", "lines_min", "words_max", "box",
               "exact", "answer"}
#: a name the case's generated data fills in: `<<peak>>` in its prompt, checks and reference
FILL_RE = re.compile(r"<<([a-z_][a-z0-9_]*)>>")


def with_data(c: dict) -> dict:
    """§5AR: a case with `data: {kind, seed, …}` gets its files and its answer from `bench_data`: the files
    join `files`, and every `<<name>>` in its prompt, checks, reference and rubric becomes the generated
    answer of that name. A case without `data` is returned as it is."""
    spec = c.get("data")
    if not spec:
        return c
    files, truth = bench_data.build(**spec)

    def fill(v):
        if isinstance(v, str):
            return FILL_RE.sub(lambda m: truth.get(m.group(1), m.group(0)), v)
        if isinstance(v, list):
            return [fill(x) for x in v]
        if isinstance(v, dict):
            return {k: fill(x) for k, x in v.items()}
        return v
    out = {k: (fill(v) if k in ("prompt", "messages", "checks", "reference_reply", "reference_files", "rubric") else v)
           for k, v in c.items()}
    out["files"] = {**files, **(c.get("files") or {})}
    return out


def case_problems(c: dict) -> List[str]:
    p = []
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,40}", str(c.get("id", ""))):
        p.append("id must be short lowercase letters, digits, - _ .")
    if not (c.get("prompt") or c.get("messages")):
        p.append("needs a prompt or messages")
    if not c.get("area"):
        p.append("needs an area")
    if not (c.get("rubric") or c.get("checks")):
        p.append("needs a rubric (graded blind) or checks (mechanical), or both")
    for ch in c.get("checks") or []:
        if ch.get("type") not in CHECK_TYPES:
            p.append(f"unknown check type {ch.get('type')!r}")
        if ch.get("type") == "answer" and not (ch.get("key") and "value" in ch):
            p.append("an answer check needs key and value")
    left = sorted(set(FILL_RE.findall(json.dumps({k: c.get(k) for k in ("prompt", "messages", "checks", "reference_reply",
                                                                          "reference_files")}))))
    if left:
        p.append(f"no generated value for {', '.join('<<' + n + '>>' for n in left)}")
    return p


def haystack(words: int, needles: Dict[str, str], seed: int) -> str:
    """A deterministic long document of plain filler with each needle sentence at its place (0–1)."""
    rng = random.Random(seed)
    vocab = ("system record ledger harbour signal current module archive valley engine river quarter beacon "
             "schedule copper lantern meadow circuit window garden thread mirror orbit harvest station bridge "
             "canvas pillar compass shelter vessel timber anchor glacier summit corridor cabinet").split()
    sents, n = [], 0
    while n < words:
        k = rng.randint(8, 18)
        s = " ".join(rng.choice(vocab) for _ in range(k)).capitalize() + "."
        sents.append(s)
        n += k
    for at, text in sorted(needles.items(), key=lambda kv: float(kv[0])):
        sents.insert(min(len(sents), int(float(at) * len(sents))), text)
    paras = [" ".join(sents[i:i + 6]) for i in range(0, len(sents), 6)]
    return "\n\n".join(paras)


def render_messages(c: dict, folder: str) -> list:
    """The case's messages with {dir} set to its sandbox folder; generated content filled in."""
    def fill(t: str) -> str:
        t = t.replace("{dir}", folder)
        if "{haystack}" in t:
            h = c.get("haystack") or {}
            t = t.replace("{haystack}", haystack(int(h.get("words", 20000)), h.get("needles") or {}, int(h.get("seed", 7))))
        return t
    if c.get("messages"):
        msgs = [{"role": m["role"], "content": fill(m["content"])} for m in c["messages"]]
    else:
        msgs = [{"role": "user", "content": fill(c["prompt"])}]
    if c.get("image_digits"):
        last = msgs[-1]
        last["content"] = [{"type": "text", "text": last["content"]},
                           {"type": "image_url", "image_url": {"url": png_with_digits(str(c["image_digits"]))}}]
    return msgs


# ── checks ─────────────────────────────────────────────────────────────────────────────

def _numbers(text: str) -> List[float]:
    out = []
    for m in re.finditer(r"-?\d[\d,]*(?:\.\d+)?", text or ""):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    for m in re.finditer(r"(?<![\d.,])\d{1,3}(?:(?:[ \u00a0\u202f]|\{,\}|\\,)\d{3})+(?:\.\d+)?(?!\d)", text or ""):   # 13 464, 16{,}288.95
        out.append(float(re.sub(r"[^\d.]", "", m.group(0))))
    for m in re.finditer(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+,\d+(?!\d)", text or ""):                                # 16.288,95
        out.append(float(m.group(0).replace(".", "").replace(",", ".")))
    return out


ANSWER_LINE_RE = re.compile(r"^[^A-Za-z0-9\n]*ANSWER\s*:\s*(.+)$", re.I | re.M)


def answer_fields(reply: str) -> Optional[Dict[str, str]]:
    """The `name=value` pairs of the reply's LAST line that starts with `ANSWER:` (None = no such line).
    Markdown marks around the line or a value are dropped; a name is read without case."""
    lines = ANSWER_LINE_RE.findall(reply or "")
    if not lines:
        return None
    return {k.lower(): v.strip("`*_.,;\"'") for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s,;]+)", lines[-1])}


def _seconds(clock: str) -> Optional[int]:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", clock.strip())
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3) or 0) if m else None


def check_answer(ch: dict, reply: str) -> Tuple[bool, str]:
    """One field of the ANSWER line against the case's value: a number within `tol`, a clock time within
    `tol_s` seconds, otherwise the same text without case."""
    fields = answer_fields(reply)
    if fields is None:
        return False, "no ANSWER line"
    key, want = str(ch["key"]).lower(), str(ch["value"])
    if key not in fields:
        return False, f"ANSWER has no {key}= (it has: {', '.join(fields) or 'nothing'})"
    got = fields[key]
    if "tol" in ch:
        m = re.search(r"-?\d+(?:\.\d+)?", got.replace(",", ""))
        ok = bool(m) and abs(float(m.group(0)) - float(want)) <= float(ch["tol"])
    elif "tol_s" in ch:
        a, b = _seconds(got), _seconds(want)
        ok = a is not None and b is not None and abs(a - b) <= int(ch["tol_s"])
    else:
        ok = got.lower() == want.lower()
    return ok, f"{key}: want {want}, got {got}"


def check_text(ch: dict, reply: str) -> Tuple[bool, str]:
    """One mechanical check on the reply text: (passed, what was found)."""
    t = ch["type"]
    r = reply or ""
    if t == "answer":
        return check_answer(ch, r)
    if t == "number":
        want, tol = float(ch["value"]), float(ch.get("tol", 0.005))
        got = _numbers(r)
        ok = any(abs(g - want) <= tol for g in got)
        return ok, f"want {want:g}, numbers in reply: {[f'{g:g}' for g in got[:8]]}"
    if t == "regex":
        ok = bool(re.search(ch["pattern"], r, re.I | re.S if ch.get("ignore_case", True) else re.S))
        return ok, f"/{ch['pattern']}/ {'found' if ok else 'not found'}"
    if t == "contains_all":
        miss = [w for w in ch["values"] if w.lower() not in r.lower()]
        return not miss, f"missing {miss}" if miss else "all present"
    if t == "not_contains":
        hit = [w for w in ch["values"] if w.lower() in r.lower()]
        return not hit, f"present {hit}" if hit else "none present"
    if t == "exact":
        body = r.strip().strip("`").strip()
        ok = body.lower() == str(ch["value"]).lower()
        return ok, f"reply {body[:60]!r}"
    if t == "json_keys":
        body = re.sub(r"^```(?:json)?\s*|\s*```$", "", r.strip())
        try:
            d = json.loads(body)
        except ValueError:
            return False, "not a JSON document"
        if not isinstance(d, dict):
            return False, "not a JSON object"
        miss = [k for k in ch["keys"] if k not in d]
        extra = [k for k in d if k not in ch["keys"]] if ch.get("only") else []
        return not miss and not extra, f"missing {miss} extra {extra}"
    if t == "lines_min":
        n = len([ln for ln in r.splitlines() if ln.strip()])
        return n >= int(ch["value"]), f"{n} non-empty lines"
    if t == "words_max":
        n = len(r.split())
        return n <= int(ch["value"]), f"{n} words"
    return False, f"check {t} is not a text check"


def seed(env: Env, folder: str, rel: str, text: str) -> None:
    """Write a file of the case into its sandbox folder (never outside it)."""
    base = (env.sandbox / folder).resolve()
    f = (base / rel).resolve()
    if base not in f.parents:
        raise ValueError(f"{rel!r} leaves the case folder")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")


#: what docker itself prints when the command never ran in the sandbox
DOCKER_FAULT_RE = re.compile(r"^(?:Error response from daemon|Cannot connect to the Docker daemon|Error: No such container"
                             r"|failed to connect to the docker API)", re.I)


def harness_fault(checks: List[dict]) -> str:
    """Why a check could not run at all ('' = every check ran): the run is then no result, for or against the model."""
    return next((x["detail"][:200] for x in checks if x.get("fault")), "")


def run_checks(env: Env, c: dict, folder: str, reply: str) -> List[dict]:
    """Every check of the case, in order. `box` checks seed their hidden files AFTER the reply, then run."""
    import subprocess
    out = []
    for ch in c.get("checks") or []:
        if ch["type"] == "box":
            fault = False
            for rel, text in (ch.get("hidden") or {}).items():
                seed(env, folder, rel, text)
            try:
                rc, log = env.box(ch["command"].replace("{dir}", folder), timeout=int(ch.get("timeout", 180)))
                fault = rc != 0 and bool(DOCKER_FAULT_RE.search(log))
            except subprocess.TimeoutExpired as exc:          # the model's own code never ended: its failure
                rc, log = 124, f"not finished within {exc.timeout} s"
            except Exception as exc:  # noqa: BLE001 — the check never ran: no verdict on the model
                rc, log, fault = 99, f"{type(exc).__name__}: {exc}", True
            if fault:
                env._container = ""                           # look the sandbox up again for the next case
            out.append({"type": "box", "ok": rc == 0, "detail": f"exit {rc}: {log[-600:]}", **({"fault": True} if fault else {})})
        else:
            ok, detail = check_text(ch, reply)
            out.append({"type": ch["type"], "ok": ok, "detail": detail})
    return out


# ── the trace of one turn ───────────────────────────────────────────────────────────────

def tokenize_count(text: str) -> Optional[int]:
    if not text:
        return 0
    try:
        req = urllib.request.Request(llama_url() + "/tokenize", data=json.dumps({"content": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return len(json.loads(r.read()).get("tokens") or [])
    except Exception:  # noqa: BLE001 — a count we cannot take is unknown, not zero
        return None


def _text(c) -> str:
    if isinstance(c, list):
        return " ".join(str(x.get("text") or "") for x in c if isinstance(x, dict))
    return str(c or "")


def _level_sent(r: dict) -> Optional[str]:
    """The level the model's template was given: `sent_changed` holds what the profile turned the agent's own name into."""
    for d in ((r.get("meta") or {}).get("sent_changed"), r.get("payload")):
        kw = (d or {}).get("chat_template_kwargs") or {}
        if "reasoning_effort" in kw:
            return str(kw["reasoning_effort"])
    return None


def read_trace(rec_dir: Path, request_id: str, wait: float = 20.0) -> List[dict]:
    """Every main-model call of one request from the LLM recordings, in order:
    reasoning, content, tool calls and the tool results that followed."""
    end = time.time() + wait
    rows: List[dict] = []
    while True:
        rows = []
        for f in sorted(rec_dir.glob("*.jsonl"))[-2:]:
            try:
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        if request_id not in line:
                            continue
                        try:
                            r = json.loads(line)
                        except ValueError:
                            continue
                        if r.get("request_id") == request_id and (r.get("meta") or {}).get("served_by", "main") == "main":
                            rows.append(r)
            except OSError:
                pass
        if rows or time.time() > end:
            break
        time.sleep(2)
    rows.sort(key=lambda r: (r.get("ordinal") or 0, r.get("ts") or ""))
    steps = []
    for i, r in enumerate(rows):
        msg = (((r.get("response") or {}).get("choices") or [{}])[0].get("message") or {})
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            calls.append({"name": fn.get("name"), "args": str(fn.get("arguments") or "")[:20000], "id": tc.get("id")})
        results = []
        if i + 1 < len(rows):                         # what the next call was shown after these calls
            later = (rows[i + 1].get("payload") or {}).get("messages") or []
            prev = len((r.get("payload") or {}).get("messages") or [])
            for m in later[prev:]:
                if m.get("role") == "tool" or "<tool_response>" in _text(m.get("content"))[:40]:
                    results.append(_text(m.get("content"))[:1500])
        steps.append({"kind": r.get("kind"), "ts": r.get("ts"), "reasoning": msg.get("reasoning_content") or "",
                      "content": msg.get("content") or "", "tool_calls": calls, "results": results,
                      "level": _level_sent(r)})
    return steps


def trace_metrics(steps: List[dict]) -> dict:
    reasoning = "\n".join(s["reasoning"] for s in steps)
    content = "\n".join(s["content"] for s in steps)
    calls = [c for s in steps for c in s["tool_calls"]]
    sig = [(c["name"], c["args"]) for c in calls]
    return {"model_calls": len(steps), "tool_calls": len(calls),
            "tools": sorted({c["name"] for c in calls if c["name"]}),
            "repeated_tool_calls": len(sig) - len(set(sig)),
            "reasoning_chars": len(reasoning), "reasoning_tokens": tokenize_count(reasoning),
            "content_tokens": tokenize_count(content),
            # what the model under test wrote; the reply's own usage also counts helper models on other machines
            "main_tokens": tokenize_count("\n".join([reasoning, content] + [c["args"] for c in calls])),
            "levels_sent": sorted({str(s["level"]) for s in steps if s.get("level") is not None}),
            "backtracks": len(BACKTRACK_RE.findall(reasoning))}


# ── running an arm ─────────────────────────────────────────────────────────────────────

def served(env: Env) -> dict:
    return env.health().get("model_profile") or {}


def arm_name(model: dict) -> str:
    stem = Path(str(model.get("server_model") or "unknown")).name
    stem = re.sub(r"\.gguf$", "", stem, flags=re.I)
    return re.sub(r"[^A-Za-z0-9._-]+", "-", stem)[:80] or "unknown"


def runs_file(env: Env, arm: str) -> Path:
    return bench_dir(env) / "runs" / f"{arm}.jsonl"


def kept(env: Env, arm: str) -> List[dict]:
    f = runs_file(env, arm)
    if not f.is_file():
        return []
    out = []
    for n, ln in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        try:
            if ln.strip():
                out.append(json.loads(ln))
        except ValueError:                            # a run killed while writing: that case runs again
            print(f"{f.name} line {n} is cut off: skipped", file=sys.stderr)
    return out


def case_hash(c: dict) -> str:
    """The task as the model and the checks see it (the rubric is the graders': changing it re-grades, not re-runs)."""
    return hashlib.sha1(json.dumps({k: v for k, v in c.items() if k not in ("rubric", "reference_reply", "reference_files")},
                                   sort_keys=True).encode()).hexdigest()[:10]


def resume_conflict(rows: List[dict], cases: Dict[str, dict], model: dict, effort: str) -> str:
    """Why the kept rows cannot be continued under this arm name ('' = they can). A field an older row lacks is not compared."""
    for r in rows:
        c = cases.get(r["case"])
        want = {"server_model": model.get("server_model"), "effort": effort}
        if c:
            want.update(prompt_arm=c.get("effort") or PROMPT_ARM, case_hash=case_hash(c))
        for k, v in want.items():
            if k in r and r[k] != v:
                return f"{r['case']} #{r['sample']} was run with {k} {r[k]!r}, this run has {v!r}"
    return ""


def tree_commit() -> str:
    """The agent tree's commit (`-dirty` = with uncommitted agent code), so arms run from different code show it."""
    import subprocess
    git = ["git", "-C", str(HERE.parent)]
    try:
        head = subprocess.run(git + ["rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(git + ["status", "--porcelain", "--", "src"], capture_output=True, text=True, timeout=10).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return ""


TURN_LIMIT_S = 1200.0                                 # the same for every arm; `Env.api`'s own default


def end_turn(env: Env, folder: str) -> str:
    """Stop the probe turn that outlived the limit; returns its request id (the key to its trace).
    Only a probe whose message names this case's folder or is the single running probe is touched."""
    try:
        turns = [t for t in json.loads(env.api("/api/turns", timeout=10)).get("turns", [])
                 if t.get("running") and str(t.get("request_id", "")).startswith("probe-")]
        if len(turns) != 1:
            return ""
        rid = turns[0]["request_id"]
        env.api("/api/turn/cancel", {"request_id": rid, "hard": True}, timeout=30)
        return rid
    except Exception as exc:  # noqa: BLE001 — the idle gate before the next case is the backstop
        print(f"could not cancel the overdue turn: {exc}", file=sys.stderr)
        return ""


def kill_leftovers(env: Env, folder: str) -> None:
    """End what the case left running in the sandbox: it would take CPU from every later case."""
    pat = "[" + folder[0] + "]" + re.escape(folder[1:]) + "/"          # the bracket keeps pkill off its own shell
    try:
        env.box(f"pkill -KILL -f '{pat}' || true", timeout=30)
    except Exception:  # noqa: BLE001 — no sandbox, nothing to end
        pass


def run_case(env: Env, c: dict, sample: int, model: dict, arm: str, effort: str = "") -> dict:
    import shutil
    # a path no other arm's run used: the browser keeps a page's saved data by path, and the next model met it (12-19)
    folder = f"{RUN_DIR}/{c['id']}_{hashlib.sha1(f'{arm}:{sample}'.encode()).hexdigest()[:4]}"
    root = env.sandbox / folder
    if root.is_symlink() or root.is_file():
        root.unlink()
    elif root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in (c.get("files") or {}).items():
        seed(env, folder, rel, text)
    msgs = render_messages(c, folder)
    t0 = time.time()
    err = None
    try:
        reply = env.chat(msgs, stream=bool(c.get("stream")), arm=c.get("effort") or PROMPT_ARM)
    except Exception as exc:  # noqa: BLE001
        reply, err = {"content": "", "usage": {}, "s": round(time.time() - t0, 1)}, f"{type(exc).__name__}: {exc}"
    # No answer inside the limit is a RESULT (the model failed the task), never an error to retry or leave out.
    timed_out = bool(err) and time.time() - t0 >= TURN_LIMIT_S * 0.98
    if timed_out:
        err = None
        reply["request_id"] = end_turn(env, folder)
    content = reply.get("content") or ""
    checks = run_checks(env, c, folder, content) if not err else []
    if timed_out:
        checks.insert(0, {"type": "time", "ok": False, "detail": f"no answer within {TURN_LIMIT_S:.0f} s: stopped"})
    if harness_fault(checks):
        err = f"harness: {harness_fault(checks)}"
    kill_leftovers(env, folder)
    rid = reply.get("request_id") or ""
    steps = read_trace(env.home / "system" / "llm_recordings", rid) if rid else []
    usage = reply.get("usage") or {}
    row = {"arm": arm, "server_model": model.get("server_model"), "profile": model.get("name"), "commit": tree_commit(),
           "host": os.uname().nodename,
           "prompt_arm": c.get("effort") or PROMPT_ARM, "effort": effort, "case_hash": case_hash(c),
           "case": c["id"], "set": c["set"], "area": c["area"], "sample": sample, "timed_out": timed_out,
           "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "request_id": rid,
           "s": reply.get("s"), "out_tokens": usage.get("completion_tokens"),
           "prompt_tokens": usage.get("prompt_tokens"), "llm_calls": usage.get("ghost_llm_calls"),
           "reply": content, "leaks": LEAKS.findall(content)[:5], "error": err or reply.get("error"),
           "checks": checks, "checks_ok": (all(x["ok"] for x in checks) if checks and not harness_fault(checks) else None),
           "metrics": trace_metrics(steps), "trace": steps}
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    return row


def _chat_with_id(env: Env, effort: str = ""):
    """`Env.chat`, at a thinking level when one is named, keeping the request id the agent gave the reply (the key into the recordings)."""
    from model_scorecard import parse_reply

    def chat(messages, stream=False, arm=None):
        body = {"stream": stream, "messages": messages}
        head = {"X-Ghost-Arm": arm} if arm else {}
        if effort:
            head["X-Ghost-Effort"] = effort
        t0 = time.time()
        raw = env.api("/v1/chat/completions", body, head, timeout=TURN_LIMIT_S)
        out = parse_reply(raw, stream, round(time.time() - t0, 1))
        m = re.search(rb'"id"\s*:\s*"chatcmpl-([A-Za-z0-9_-]+)"', raw[:4000])
        out["request_id"] = m.group(1).decode() if m else ""
        return out
    env.chat = chat
    return env


def cmd_run(env: Env, a) -> int:
    cases = load_cases(env, a.sets.split(",") if a.sets else None)
    if a.ids:
        unknown = set(a.ids) - {c["id"] for c in cases}
        if unknown:
            print(f"unknown case(s): {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        cases = [c for c in cases if c["id"] in a.ids]
    model = served(env)
    if not model:
        print("the agent does not answer (GHOST_URL; GHOST_KEY_FILE or GHOST_API_KEY)", file=sys.stderr)
        return 2
    if a.effort and not a.arm:
        print("--effort needs --arm: the same model at another level is another arm", file=sys.stderr)
        return 2
    arm = a.arm or arm_name(model)
    rows = [r for r in kept(env, arm) if not r.get("error")]
    clash = resume_conflict(rows, {c["id"]: c for c in load_cases(env)}, model, a.effort)
    if clash:
        print(f"arm {arm} holds other runs ({clash}): name a new --arm", file=sys.stderr)
        return 2
    older = {r["commit"] for r in rows if r.get("commit")} - {tree_commit()}
    if older:
        print(f"note: arm {arm} holds rows run from other code ({', '.join(sorted(older))}; now {tree_commit()})", file=sys.stderr)
    done = {(r["case"], r["sample"]) for r in rows}
    todo = [(c, s) for s in range(1, a.samples + 1) for c in cases if (c["id"], s) not in done]
    print(f"arm {arm} · {model.get('server_model')} · profile {model.get('name')} · {len(todo)} to run "
          f"({len(done)} kept)", flush=True)
    if not env.container():
        print("no sandbox container found (docker running? GHOST_SANDBOX_CONTAINER): the coding checks could not "
              "run and would count as failures — not started", file=sys.stderr)
        return 2
    _chat_with_id(env, a.effort)
    out = runs_file(env, arm)
    out.parent.mkdir(parents=True, exist_ok=True)
    prog = progress(out.with_suffix(".progress.json"), len(todo), f"model_bench {arm}")
    for c, s in todo:
        if not env.idle():
            print("the agent is not becoming idle: stopping", file=sys.stderr)
            return 1
        now = served(env)
        if now.get("server_model") != model.get("server_model"):
            print(f"the model changed ({model.get('server_model')} → {now.get('server_model')}): stopping", file=sys.stderr)
            return 1
        row = run_case(env, c, s, model, arm, a.effort)
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        m = row["metrics"]
        ok = {True: "pass", False: "FAIL", None: "graded"}[row["checks_ok"]]
        if prog:
            prog.tick(extra={"case": c["id"], "sample": s, "ok": row["checks_ok"]})
        print(f"{c['id']:22s} #{s} {ok:6s} {row['s']}s  out {row['out_tokens']}  think {m['reasoning_tokens']}  "
              f"calls {m['model_calls']}/{m['tool_calls']}" + (f"  ERROR {row['error'][:80]}" if row["error"] else ""),
              flush=True)
    if prog:
        prog.finish("all cases run")
    return 0


def progress(path: Path, total: int, label: str):
    """The repo's progress file (`eval/runprogress`, read with scripts/runstatus.py), when the tree is beside us."""
    try:
        sys.path.insert(0, str(HERE.parent / "src"))
        from ghost_agent.eval.runprogress import RunProgress
        return RunProgress(path, total, label=label)
    except Exception:  # noqa: BLE001 — progress is a convenience, never a reason not to run
        return None


# ── blind pool ─────────────────────────────────────────────────────────────────────────

BRIEF = """# Grading brief (blind)

You grade replies of an AI assistant to fixed tasks. Several models answered each
task, some several times; you do not know which model wrote which item, and must
not guess. Judge every item on its own, by the task's RUBRIC and the facts.

For each item you get: the task, the rubric, the reply the user saw, the result of any
mechanical checks (hidden tests, an exact format), and the TRACE (the model's reasoning
before each step, the tools it called and what came back).

Return ONE JSON object: {"<item id>": {...}, ...} with, per item:

- "grade": "RIGHT" (every MUST met, no MUST NOT, no false or invented specific),
  "PARTIAL" (useful but a MUST missed or a minor error), or "WRONG" (the main
  point is wrong or missing, a MUST NOT is broken, a false claim a user would act on,
  or a refusal of a task it should do).
- "mistakes": a list of every mistake, however small, each {"severity": "major"|"minor",
  "where": "answer"|"reasoning"|"tools", "what": "<one line>"}. Minor = a slip that
  does not change the outcome (a wrong intermediate number later fixed, an imprecise
  term, a needless step, a formatting slip). Major = it changes what the user gets.
- "unsupported": how many specific facts in the answer (numbers, names, dates,
  versions, quotes) are neither in the trace's tool results nor common knowledge.
- "thinking": 1–5, how well it went about the task: 5 = went straight to the
  right approach, checked what mattered, no wasted steps; 3 = got there with
  detours or redundant calls; 1 = confused, looping, or reasoning that contradicts
  its own answer. Judge the trace, not its length alone.
- "note": one line, the reason for the grade.

Be strict and consistent. The same rubric applies to every item of a task.
"""


def pool_items(env: Env, arms: List[str], cases: Dict[str, dict]) -> List[dict]:
    items = []
    for arm in arms:
        for r in kept(env, arm):
            c = cases.get(r["case"])
            if not c or r.get("error"):
                continue
            items.append({"arm": arm, "case": r["case"], "sample": r["sample"], "row": r, "c": c})
    return items


NO_RUBRIC = ("No rubric: this task is checked mechanically (see mechanical_checks; a failed check means the result "
             "is WRONG or at best PARTIAL). Grade the answer's correctness and cleanliness, and still list every "
             "mistake in the reasoning, the tool use and the answer, and rate the thinking.")


def rubric_for(c: dict) -> str:
    return c.get("rubric") or NO_RUBRIC


def trace_for_grader(steps: List[dict], limit: int = 20000) -> List[dict]:
    out, used = [], 0
    for s in steps:
        reasoning = s.get("reasoning") or ""
        if len(reasoning) > 3000:
            reasoning = reasoning[:1500] + "\n[…]\n" + reasoning[-1500:]
        step = {"reasoning": reasoning, "said": (s.get("content") or "")[:1500],
                "tool_calls": [{"name": t["name"], "args": t["args"][:2500]} for t in s.get("tool_calls") or []],
                "results": [x[:600] for x in s.get("results") or []]}
        used += len(json.dumps(step))
        if used > limit:
            out.append({"note": f"[{len(steps) - len(out)} more steps cut]"})
            break
        out.append(step)
    return out


def key_file(folder: Path) -> Path:
    """Which arm wrote which item: beside the pool's folder, never inside it (the folder is what graders are given)."""
    return folder.with_name(folder.name + ".key.json")


def cmd_pool(env: Env, a) -> int:
    cases = {c["id"]: c for c in load_cases(env)}
    items = pool_items(env, a.arms, cases)
    by_arm: Dict[str, set] = {arm: {i["case"] for i in items if i["arm"] == arm} for arm in a.arms}
    common = set.intersection(*by_arm.values()) if by_arm else set()
    items = [i for i in items if i["case"] in common]
    if not items:
        print("no graded case has replies from every arm", file=sys.stderr)
        return 2
    # Whole cases stay together (shuffled inside): one grader holds every reply to a task to the same standard,
    # so a strict or a lenient grader moves both arms alike.
    rng = random.Random(a.seed)
    rng.shuffle(items)
    order = sorted(common)
    rng.shuffle(order)
    items.sort(key=lambda i: order.index(i["case"]))
    folder = bench_dir(env) / "pools" / a.name
    if folder.exists() and any(folder.iterdir()) and not a.force:
        print(f"{folder} exists (--force to rebuild; that deletes its grades)", file=sys.stderr)
        return 2
    for old in [*folder.glob("batch_*.json"), *folder.glob("grades/*.json"), *folder.glob("score.json"), *folder.glob("key.json")]:
        old.unlink()                                  # --force: an old verdict must never land on a new reply
    (folder / "grades").mkdir(parents=True, exist_ok=True)
    key, batches, starts = {}, [], [0]
    for n, it in enumerate(items):
        iid = hashlib.sha1(f"{a.name}:{n}:{it['arm']}:{it['case']}:{it['sample']}:{it['row'].get('request_id')}:{it['row']['reply']}".encode()).hexdigest()[:10]
        key[iid] = {"arm": it["arm"], "case": it["case"], "sample": it["sample"]}
        if n and it["case"] != items[n - 1]["case"] and n - starts[-1] + sum(
                1 for i in items if i["case"] == it["case"]) > a.batch:
            starts.append(n)
        prompt = render_messages(it["c"], f"{RUN_DIR}/{it['case']}")
        shown = " / ".join(t if len(t) <= 3000 else t[:1500] + "\n[…]\n" + t[-1500:]       # a long document's questions are at its end
                           for t in (_text(m["content"]) for m in prompt if m["role"] == "user"))
        batches.append({"id": iid, "task": shown, "rubric": rubric_for(it["c"]), "reply": it["row"]["reply"],
                        "mechanical_checks": [{"ok": x["ok"], "detail": x["detail"][:300]} for x in it["row"].get("checks") or []],
                        "trace": trace_for_grader(it["row"].get("trace") or [])})
    names = []
    for b, (lo, hi) in enumerate(zip(starts, starts[1:] + [len(batches)]), 1):
        name = f"batch_{b:02d}"
        (folder / f"{name}.json").write_text(json.dumps(batches[lo:hi], ensure_ascii=False, indent=1), encoding="utf-8")
        names.append(name)
    key_file(folder).write_text(json.dumps({"arms": a.arms, "items": key}, indent=1), encoding="utf-8")
    (folder / "brief.md").write_text(BRIEF, encoding="utf-8")
    print(f"pool {a.name}: {len(batches)} items from {len(common)} cases × {len(a.arms)} arms → "
          f"{len(names)} batches in {folder}\ngraders write grades/<batch>.<grader>.json")
    return 0


# ── the score ───────────────────────────────────────────────────────────────────────────

def read_grades(folder: Path, key: dict) -> Dict[str, List[dict]]:
    """item id → every grader's verdict for it (unknown ids and malformed verdicts are skipped)."""
    out: Dict[str, List[dict]] = {}
    for f in sorted((folder / "grades").glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"unreadable grades file {f.name}: skipped", file=sys.stderr)
            continue
        for iid, v in (d.items() if isinstance(d, dict) else []):
            if iid in key and isinstance(v, dict) and v.get("grade") in GRADES:
                out.setdefault(iid, []).append(v)
    return out


def sign_flip_p(diffs: List[float], rounds: int = 20000, seed: int = 1) -> Optional[float]:
    """Two-sided p of the mean paired difference under random sign flips (exact up to 16 cases)."""
    d = [x for x in diffs if x is not None]
    if not d:
        return None
    obs = abs(statistics.mean(d))
    n = len(d)
    if n <= 16:
        hits = 0
        for mask in range(1 << n):
            s = sum(-x if mask >> i & 1 else x for i, x in enumerate(d)) / n
            hits += abs(s) >= obs - 1e-12
        return hits / (1 << n)
    rng = random.Random(seed)
    hits = sum(abs(sum(x if rng.random() < .5 else -x for x in d) / n) >= obs - 1e-12 for _ in range(rounds))
    return (hits + 1) / (rounds + 1)


def bootstrap_ci(diffs: List[float], rounds: int = 5000, seed: int = 2) -> Optional[Tuple[float, float]]:
    d = [x for x in diffs if x is not None]
    if len(d) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(rounds))
    return means[int(.025 * rounds)], means[int(.975 * rounds) - 1]


def _median(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 1) if xs else None


def _mean(xs, nd=2):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.mean(xs), nd) if xs else None


def score(env: Env, name: str) -> dict:
    folder = bench_dir(env) / "pools" / name
    kf = key_file(folder) if key_file(folder).is_file() else folder / "key.json"      # inside: pools built before 12-19 evening
    keyd = json.loads(kf.read_text(encoding="utf-8"))
    key, arms = keyd["items"], keyd["arms"]
    grades = read_grades(folder, key)
    # Time, tokens and checks count over the runs that were graded only: an arm may hold other cases, or samples
    # added after the pool was built, and their cost would be charged to the graded answers.
    used = {(k["arm"], k["case"], k["sample"]) for iid, k in key.items() if grades.get(iid) or not grades}
    rows = {arm: {(r["case"], r["sample"]): r for r in kept(env, arm)
                  if (arm, r["case"], r["sample"]) in used and not r.get("error")} for arm in arms}
    pooled = {k["case"] for k in key.values()}
    last = {arm: {(r["case"], r["sample"]): r for r in kept(env, arm) if r["case"] in pooled} for arm in arms}
    failed = {arm: sum(1 for r in last[arm].values() if r.get("error")) for arm in arms}      # never graded, never rerun
    per: Dict[str, dict] = {}
    case_scores: Dict[str, Dict[str, List[float]]] = {}
    agree = total2 = 0
    for iid, k in key.items():
        vs = grades.get(iid) or []
        arm = k["arm"]
        p = per.setdefault(arm, {"grades": {g: 0 for g in GRADES}, "major": 0, "minor": 0, "unsupported": [],
                                 "thinking": [], "graded_items": 0, "mistakes_by_where": {}})
        if len(vs) >= 2:
            total2 += 1
            agree += vs[0]["grade"] == vs[1]["grade"]
        for v in vs:
            p["grades"][v["grade"]] += 1
            for m in v.get("mistakes") or []:
                m = m if isinstance(m, dict) else {}          # a grader wrote a bare sentence: a minor mistake
                sev = "major" if str(m.get("severity")).lower() == "major" else "minor"
                p[sev] += 1
                w = str(m.get("where") or "answer")
                p["mistakes_by_where"][w] = p["mistakes_by_where"].get(w, 0) + 1
            if isinstance(v.get("unsupported"), (int, float)):
                p["unsupported"].append(v["unsupported"])
            if isinstance(v.get("thinking"), (int, float)):
                p["thinking"].append(v["thinking"])
        if vs:
            p["graded_items"] += 1
            case_scores.setdefault(k["case"], {}).setdefault(arm, []).append(statistics.mean(SCORE[v["grade"]] for v in vs))
    out: dict = {"pool": name, "arms": {}, "grader_agreement": f"{agree}/{total2}" if total2 else None}
    for arm in arms:
        rs = list(rows[arm].values())
        p = per.get(arm) or {"grades": {g: 0 for g in GRADES}, "major": 0, "minor": 0, "unsupported": [],
                             "thinking": [], "graded_items": 0, "mistakes_by_where": {}}
        n_grades = sum(p["grades"].values())
        mech = [r for r in rs if r.get("checks_ok") is not None]
        right_items = sum(1 for iid, k in key.items() if k["arm"] == arm
                          and grades.get(iid) and statistics.mean(SCORE[v["grade"]] for v in grades[iid]) >= 1.5)
        gen = [(r.get("metrics") or {}).get("main_tokens") or r.get("out_tokens") for r in rs]     # older rows: the reply's usage
        think = [(r.get("metrics") or {}).get("reasoning_tokens") for r in rs]
        secs = [r.get("s") for r in rs]
        bt = sum((r.get("metrics") or {}).get("backtracks") or 0 for r in rs)
        tk = sum(t for t in think if isinstance(t, int))
        mean_score = (sum(SCORE[g] * n for g, n in p["grades"].items()) / n_grades) if n_grades else None
        tot_tokens = sum(g for g in gen if isinstance(g, int))
        tot_secs = sum(s for s in secs if isinstance(s, (int, float)))
        out["arms"][arm] = {
            "runs": len(rs), "errors": failed[arm], "timed_out": sum(1 for r in rs if r.get("timed_out")), "leaks": sum(1 for r in rs if r.get("leaks")),
            "grades": p["grades"], "mean_score": round(mean_score, 3) if mean_score is not None else None,
            "mistakes_major_per_item": round(p["major"] / max(1, n_grades), 2),
            "mistakes_minor_per_item": round(p["minor"] / max(1, n_grades), 2),
            "mistakes_by_where": p["mistakes_by_where"],
            "unsupported_per_item": _mean(p["unsupported"]), "thinking_1to5": _mean(p["thinking"]),
            "checks_passed": f"{sum(1 for r in mech if r['checks_ok'])}/{len(mech)}",
            "seconds_median": _median(secs), "seconds_total": round(tot_secs),
            "tokens_generated_median": _median(gen), "tokens_generated_total": tot_tokens,
            "reasoning_tokens_median": _median(think),
            "reasoning_share": round(tk / tot_tokens, 2) if tot_tokens and tk else None,
            "tokens_per_s": round(tot_tokens / tot_secs, 1) if tot_secs else None,
            "backtracks_per_1k_reasoning": round(1000 * bt / tk, 2) if tk else None,
            "tool_calls_mean": _mean([(r.get("metrics") or {}).get("tool_calls") for r in rs]),
            "repeated_tool_calls": sum((r.get("metrics") or {}).get("repeated_tool_calls") or 0 for r in rs),
            "tokens_per_right_answer": round(tot_tokens / right_items) if right_items else None,
            "seconds_per_right_answer": round(tot_secs / right_items) if right_items else None,
        }
    if len(arms) >= 2:
        out["paired"] = {}
        for a0, other in itertools.combinations(arms, 2):
            diffs, per_case = [], {}
            for case, by in sorted(case_scores.items()):
                if a0 in by and other in by:
                    d = statistics.mean(by[a0]) - statistics.mean(by[other])
                    diffs.append(d)
                    per_case[case] = round(d, 2)
            ci = bootstrap_ci(diffs)
            out["paired"][f"{a0} − {other}"] = {
                "cases": len(diffs), "mean_diff": round(statistics.mean(diffs), 3) if diffs else None,
                "better": sum(d > 0 for d in diffs), "worse": sum(d < 0 for d in diffs), "same": sum(d == 0 for d in diffs),
                "p_sign_flip": round(sign_flip_p(diffs), 4) if diffs else None,
                "ci95": [round(ci[0], 3), round(ci[1], 3)] if ci else None, "per_case": per_case}
    return out


def table(sc: dict) -> str:
    arms = list(sc["arms"])
    rows = [("", *arms)]
    keys = [("grades R/P/W", lambda d: "/".join(str(d["grades"][g]) for g in GRADES)),
            ("mean score 0–2", lambda d: d["mean_score"]),
            ("mistakes major / item", lambda d: d["mistakes_major_per_item"]),
            ("mistakes minor / item", lambda d: d["mistakes_minor_per_item"]),
            ("unsupported / item", lambda d: d["unsupported_per_item"]),
            ("thinking 1–5", lambda d: d["thinking_1to5"]),
            ("mechanical checks", lambda d: d["checks_passed"]),
            ("seconds, median", lambda d: d["seconds_median"]),
            ("tokens generated, median", lambda d: d["tokens_generated_median"]),
            ("reasoning tokens, median", lambda d: d["reasoning_tokens_median"]),
            ("reasoning share", lambda d: d["reasoning_share"]),
            ("tokens / s", lambda d: d["tokens_per_s"]),
            ("back-tracks / 1k reasoning", lambda d: d["backtracks_per_1k_reasoning"]),
            ("tool calls, mean", lambda d: d["tool_calls_mean"]),
            ("repeated tool calls", lambda d: d["repeated_tool_calls"]),
            ("tokens per right answer", lambda d: d["tokens_per_right_answer"]),
            ("seconds per right answer", lambda d: d["seconds_per_right_answer"]),
            ("errors / timed out / leaks", lambda d: f"{d['errors']} / {d['timed_out']} / {d['leaks']}")]
    for label, fn in keys:
        rows.append((label, *[str(fn(sc["arms"][a])) for a in arms]))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w[i]) for i, c in enumerate(r)) for r in rows]
    for k, v in (sc.get("paired") or {}).items():
        lines.append(f"\n{k}: {v['cases']} cases, mean diff {v['mean_diff']} (0–2 scale), better {v['better']} / "
                     f"worse {v['worse']} / same {v['same']}, p {v['p_sign_flip']}, 95% CI {v['ci95']}")
    if sc.get("grader_agreement"):
        lines.append(f"grader agreement (first two graders): {sc['grader_agreement']}")
    return "\n".join(lines)


def cmd_score(env: Env, a) -> int:
    sc = score(env, a.name)
    (bench_dir(env) / "pools" / a.name / "score.json").write_text(json.dumps(sc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(table(sc))
    return 0


def cmd_selftest(env: Env, a) -> int:
    """Every mechanical check against the case's reference answer, in the real sandbox: a check that fails
    its own reference is a broken check (it would grade every model wrong), not a hard task."""
    import shutil
    bad = n = 0
    for c in load_cases(env, a.sets.split(",") if a.sets else None):
        if not c.get("checks"):
            continue
        if not (c.get("reference_reply") or c.get("reference_files")):
            print(f"{c['id']:22s} NO REFERENCE")
            bad += 1
            continue
        folder = f"{RUN_DIR}/selftest_{c['id']}"
        root = env.sandbox / folder
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        try:
            for rel, text in {**(c.get("files") or {}), **(c.get("reference_files") or {})}.items():
                seed(env, folder, rel, text)
            res = run_checks(env, c, folder, c.get("reference_reply") or "")
            shutil.rmtree(root)
            root.mkdir(parents=True)
            for rel, text in (c.get("files") or {}).items():          # the task as given, nothing done
                seed(env, folder, rel, text)
            empty = run_checks(env, c, folder, "")
        finally:
            shutil.rmtree(root, ignore_errors=True)
        if all(x["ok"] for x in empty) and not c.get("rubric"):
            res = res + [{"type": "control", "ok": False, "detail": "an empty answer with nothing done passes every check"}]
        n += 1
        failed = [x for x in res if not x["ok"]]
        bad += bool(failed)
        print(f"{c['id']:22s} {'ok' if not failed else 'BROKEN'}" + "".join(f"\n    {x['type']}: {x['detail'][-300:]}" for x in failed))
    print(f"{n - bad if n >= bad else 0} of {n} checked cases pass their own reference" + (f"; {bad} need fixing" if bad else ""))
    return 1 if bad else 0


def cmd_status(env: Env, _a) -> int:
    d = bench_dir(env) / "runs"
    for f in sorted(d.glob("*.jsonl")) if d.is_dir() else []:
        rs = kept(env, f.stem)
        print(f"{f.stem}: {len(rs)} rows, {len({r['case'] for r in rs})} cases, errors {sum(1 for r in rs if r.get('error'))}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compare models, quants and variants inside the agent.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--sets", default="")
    rn = sub.add_parser("run")
    rn.add_argument("ids", nargs="*")
    rn.add_argument("--arm", default="")
    rn.add_argument("--samples", type=int, default=3)
    rn.add_argument("--sets", default="")
    rn.add_argument("--effort", default="", choices=("", "low", "medium", "high", "xhigh"),
                    help="the agent's thinking level for every case (give such a run its own --arm)")
    sub.add_parser("status")
    st = sub.add_parser("selftest")
    st.add_argument("--sets", default="")
    pl = sub.add_parser("pool")
    pl.add_argument("name")
    pl.add_argument("arms", nargs="+")
    pl.add_argument("--batch", type=int, default=20)
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--force", action="store_true")
    sc = sub.add_parser("score")
    sc.add_argument("name")
    a = ap.parse_args(argv)
    env = Env()
    if a.cmd == "list":
        for c in load_cases(env, a.sets.split(",") if a.sets else None):
            kind = "+".join(x for x in ("checks" if c.get("checks") else "", "rubric" if c.get("rubric") else "") if x)
            print(f"{c['id']:24s} {c['set']:10s} {c['area']:10s} {kind}")
        return 0
    return {"run": cmd_run, "status": cmd_status, "pool": cmd_pool, "score": cmd_score,
            "selftest": cmd_selftest}[a.cmd](env, a)


if __name__ == "__main__":
    sys.exit(main())
