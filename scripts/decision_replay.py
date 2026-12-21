#!/usr/bin/env python3
"""§4XO (operator 12-13) — decision-point replay: does a WORDING steer the model?

Pins, mutants and review prove a model-facing sentence is present, never that it steers the model. This script
re-generates ONE recorded step of a real request on the live model, N times as recorded and N times with wording
swapped, and counts a decision in each arm.

Raw material: the LLM recordings (`GHOST_LLM_RECORD=1`, `$GHOST_HOME/system/llm_recordings/<day>.jsonl`, kept 7 days).

    # the steps of a request (index, kind, last message, what the model did)
    GHOST_HOME=~/Data/AI/Data python3 scripts/decision_replay.py --req 9a09de42 --list
    # step 2 as recorded vs with one sentence changed, 10 samples each; decision = an autoadvance call
    GHOST_HOME=~/Data/AI/Data python3 scripts/decision_replay.py --req 9a09de42 --step 2 -n 10 \\
        --swap "do them yourself one by one in this turn, or" "hand them to" \\
        --decide-tool manage_projects:action=autoadvance

Safety (live model, owner's machine): before EVERY call the agent's /api/health must show no foreground request
(it waits, and remembers that the owner was active); the main slot is saved first and restored at the end only if
no owner request was seen. Results (they hold real owner context) go to `$GHOST_HOME/system/decision_replays/`,
never the repo tree, which is published.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


# ------------------------------------------------------------------ records

def _home() -> Path:
    h = os.getenv("GHOST_HOME", "").strip()
    if not h:
        sys.exit("GHOST_HOME is not set — refusing to guess the data root.")
    return Path(h).expanduser()


def load_request(rec_dir: Path, req: str) -> List[dict]:
    """The recorded calls of request `req` (id or prefix), in call order (session, ordinal)."""
    out = []
    for f in sorted(Path(rec_dir).glob("*.jsonl")):
        with f.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if req not in line[:400] and f'"request_id": "{req}' not in line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if str(r.get("request_id") or "").startswith(req):
                    out.append(r)
    out.sort(key=lambda r: (str(r.get("ts") or ""), int(r.get("ordinal") or 0)))
    return out


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return str(content or "")


def response_parts(resp: Any) -> Tuple[str, str, List[Tuple[str, dict]]]:
    """(content, reasoning, [(tool name, args)]) of a chat-completion response or a reassembled stream record."""
    if not isinstance(resp, dict):
        return str(resp or ""), "", []
    msg = resp
    if resp.get("choices"):
        msg = (resp["choices"][0] or {}).get("message") or {}
    content = _text(msg.get("content"))
    reasoning = _text(msg.get("reasoning_content") or msg.get("reasoning"))
    calls = []
    tcs = msg.get("tool_calls") or []
    if isinstance(tcs, dict):
        tcs = list(tcs.values())
    for tc in tcs:
        fn = (tc or {}).get("function") or tc or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"_raw": args}
        calls.append((str(fn.get("name") or ""), args if isinstance(args, dict) else {}))
    return content, reasoning, calls


def describe(recs: List[dict]) -> List[str]:
    rows = []
    for i, r in enumerate(recs, 1):
        msgs = (r.get("payload") or {}).get("messages") or []
        last = msgs[-1] if msgs else {}
        prev = f"{last.get('role', '?')}: {' '.join(_text(last.get('content')).split())[:90]}"
        content, _, calls = response_parts(r.get("response"))
        did = ", ".join(f"{n}({a.get('action') or a.get('operation') or ''})" for n, a in calls) or \
            ("reply: " + " ".join(content.split())[:60])
        by = served_by(r) or "main?"
        if (r.get("meta") or {}).get("ended"):
            did = f"[{r['meta']['ended']}] " + did
        rows.append(f"{i:3d}  {r.get('kind', '')[:22]:22s} {by:7s} {len(msgs):3d} msgs  last {prev}\n       -> {did}")
    return rows


def served_by(rec: dict) -> str:
    """The model leg that answered a recorded call ("" = not stamped: records from before §4XO stamped streams)."""
    return str(((rec.get("meta") or {}).get("served_by")) or "")


def select_live_profile(llama: str) -> str:
    """§4XO run 8: choose the main profile from what the live server says it serves — the agent's boot does the same
    (`model_boot`: probe_server → choose_main → set_main). This process never booted, so `model_profile.main()` was
    the DEFAULT: the profile check compared against the wrong model (it refused a qwen4 step as "live is qwen38")
    and `shape_main` would have shaped every replay for that default. "" = the server named no model."""
    from ghost_agent.core import model_profile as mp
    try:
        mp.reload_if_changed()
    except Exception:  # noqa: BLE001
        pass
    seen = mp.probe_server(llama) or {}
    path = str(seen.get("model_path") or "")
    if not path:
        return ""
    profile, why, _sure = mp.choose_main("", path)
    mp.set_main(profile, why)
    return str(getattr(profile, "name", "") or "")


def replay_refusal(rec: dict, any_model: bool = False) -> str:
    """Why a recorded step cannot be replayed faithfully on the main model, or "". Review r1 M3: a worker/critic
    step replayed on main measures the wrong model; an elided image replays as a broken data URL."""
    by = served_by(rec)
    if by not in ("", "main", "vision") and not any_model:
        return (f"step was served by '{by}', not the main model — replaying it on main measures the wrong model "
                "(pass --any-model with --llama pointing at that node to override)")
    rec_prof = str((rec.get("meta") or {}).get("profile") or "")
    if rec_prof and not any_model:
        try:
            from ghost_agent.core.model_profile import main as _main_profile
            live = str(getattr(_main_profile(), "name", "") or "")
        except Exception:  # noqa: BLE001
            live = ""
        if live and live != rec_prof:
            return (f"step was recorded under model profile '{rec_prof}', the live one is '{live}' — a replay "
                    "measures a different model (pass --any-model to override)")
    if "<elided " in json.dumps((rec.get("payload") or {}).get("messages") or [])[:4_000_000]:
        return "step carries an image elided at recording time — it cannot be re-sent"
    return ""


# ------------------------------------------------------------------ arms

def apply_swaps(payload: dict, swaps: List[Tuple[str, str]]) -> Tuple[dict, Dict[str, int]]:
    """A copy of `payload` with every (old, new) replaced in every message's text (system, user, assistant, tool)
    and in the tool schemas —
    and the count of replacements per `old`. A swap that matches nothing is an error for the caller to raise:
    an arm identical to the control measures nothing."""
    p = copy.deepcopy(payload)
    hits = {old: 0 for old, _ in swaps}
    for m in p.get("messages") or []:
        c = m.get("content")
        for old, new in swaps:
            if isinstance(c, str):
                hits[old] += c.count(old)
                c = c.replace(old, new)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        hits[old] += part["text"].count(old)
                        part["text"] = part["text"].replace(old, new)
        if isinstance(c, str):
            m["content"] = c
    # review r1: the tool schemas' descriptions steer tool choice too — every string in them is swappable
    def _walk(node):
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        if isinstance(node, str):
            for old, new in swaps:
                if old in node:
                    hits[old] += node.count(old)
                    node = node.replace(old, new)
        return node
    if p.get("tools"):
        p["tools"] = _walk(p["tools"])
    return p, hits


def make_decider(tool: str = "", regex: str = "", preamble: bool = False) -> Callable[[Any], bool]:
    """The decision to count. `tool` = NAME or NAME:key=value (a call with that argument); NAME may list
    alternatives (`file_system|execute`) or be `*` (any tool call at all — "it did not stop to reply"); `regex` =
    searched in the reply, the reasoning and the tool arguments. Both given → either counts."""
    name, kv = (tool.split(":", 1) + [""])[:2] if tool else ("", "")
    k, v = (kv.split("=", 1) + [""])[:2] if kv else ("", "")
    names = {n.strip() for n in name.split("|") if n.strip()}
    rx = re.compile(regex, re.I | re.S) if regex else None

    def decide(resp: Any) -> bool:
        content, reasoning, calls = response_parts(resp)
        if preamble:
            return bool(calls) and len(content.strip()) >= 15
        if names and any(("*" in names or n in names) and (not k or str(a.get(k)) == v) for n, a in calls):
            return True
        if rx is not None:
            blob = "\n".join([content, reasoning] + [json.dumps(a) for _, a in calls])
            return bool(rx.search(blob))
        return False
    return decide


# ------------------------------------------------------------------ live calls

def _http(method: str, url: str, body: Optional[dict] = None, headers: Optional[dict] = None,
          timeout: float = 30.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


class Gate:
    """Waits while the owner has a request running; remembers whether one was seen."""

    def __init__(self, agent_url: str, key: str, poll: float = 5.0, health=None, sleep=time.sleep):
        self.agent_url, self.key, self.poll = agent_url, key, poll
        self.owner_seen = False
        self._health = health or (lambda: _http("GET", f"{self.agent_url}/api/health",
                                                headers={"X-Ghost-Key": self.key, "X-Ghost-Origin": "probe"}))
        self._sleep = sleep

    def wait(self) -> None:
        while True:
            try:
                busy = int(self._health().get("foreground_requests") or 0)
            except Exception:  # noqa: BLE001 — an agent that does not answer is not "idle"
                busy = 1
            if busy <= 0:
                return
            self.owner_seen = True
            self._sleep(self.poll)


def shaped(payload: dict) -> dict:
    """Review r1 M1: the payload AS THE AGENT SENDS IT — the recording holds it before the model profile rewrites
    effort words and thinking switches into the live model's own (`model_profile.shape_main`). Without this a
    Qwen4 'High' turn replays as 'medium', a word its template does not have."""
    from ghost_agent.core.model_profile import shape_main
    body = {k: v for k, v in payload.items() if k not in ("stream", "stream_options")}
    body = dict(shape_main(body, quiet=True))
    body["stream"] = False
    return body


def restore_allowed(gate: "Gate", slots) -> bool:
    """Review r1 M2: the restore is gated like every call — an owner request that arrived during the LAST sample
    (queued in llama) would otherwise be overwritten by the old state when the held restore runs after it."""
    gate.wait()
    if gate.owner_seen:
        return False
    try:
        rows = slots()
        rows = rows if isinstance(rows, list) else []
        return not any(bool((r or {}).get("is_processing")) for r in rows)
    except Exception:  # noqa: BLE001 — a slot state we cannot read is not "idle"
        return False


def sweep_slot_files(d: Path, keep_newer_than: float) -> List[str]:
    """Delete `replay-*.bin` slot saves older than `keep_newer_than` seconds (0 = all). Only this script's files."""
    gone = []
    now = time.time()
    for f in Path(d).glob("replay-*.bin"):
        try:
            if now - f.stat().st_mtime >= keep_newer_than:
                f.unlink()
                gone.append(f.name)
        except OSError:
            pass
    return gone


def generate(llama_url: str, payload: dict, timeout: float) -> dict:
    return _http("POST", f"{llama_url}/v1/chat/completions", shaped(payload), timeout=timeout)


def run_arms(arms: Dict[str, dict], n: int, decide, gate: Gate, gen) -> Dict[str, List[dict]]:
    """Interleaved samples (A1 B1 A2 B2 …) so drift in the server state hits both arms alike."""
    out: Dict[str, List[dict]] = {a: [] for a in arms}
    for i in range(n):
        for arm, payload in arms.items():
            gate.wait()
            t0 = time.time()
            try:
                resp = gen(payload)
                err = ""
            except Exception as e:  # noqa: BLE001
                resp, err = {}, f"{type(e).__name__}: {e}"
            content, reasoning, calls = response_parts(resp)
            fin = str(((resp.get("choices") or [{}])[0] or {}).get("finish_reason") or "") if isinstance(resp, dict) \
                else ""
            if not err and fin == "length":
                err = "cut at max_tokens (finish_reason=length) — not a decision either way"
            out[arm].append({"i": i, "decided": (not err) and decide(resp), "error": err,
                             "secs": round(time.time() - t0, 1), "tools": [n for n, _ in calls],
                             # §4XO run 8: the calls' arguments too — names alone could not tell "moved the camera
                             # and looked again" from "measured the same view"
                             "calls": [{"name": n, "args": json.dumps(a, ensure_ascii=False)[:600]} for n, a in calls],
                             # §4XO report replay: a 400-char reply hid a mention later in a long report
                             "reply": content[:8000], "reasoning": reasoning[-4000:]})
            print(f"  {arm} #{i + 1}: {'YES' if out[arm][-1]['decided'] else 'no '}"
                  f"  tools={out[arm][-1]['tools']}{'  ERR ' + err if err else ''}", flush=True)
    return out


def summary(results: Dict[str, List[dict]]) -> str:
    lines = []
    for arm, rows in results.items():
        ok = [r for r in rows if not r["error"]]
        yes = sum(1 for r in ok if r["decided"])
        lines.append(f"{arm:10s} {yes}/{len(ok)} decided" + (f"  ({len(rows) - len(ok)} errors)" if len(ok) < len(rows)
                                                             else ""))
    return "\n".join(lines)


# ------------------------------------------------------------------ main

def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--req", required=True, help="request id or prefix (the log's 8-hex id)")
    ap.add_argument("--list", action="store_true", help="list the request's recorded steps and exit")
    ap.add_argument("--step", type=int, help="1-based step from --list")
    ap.add_argument("-n", type=int, default=10, help="samples per arm")
    ap.add_argument("--swap", nargs=2, action="append", default=[], metavar=("OLD", "NEW"))
    ap.add_argument("--decide-tool", default="", help="NAME or NAME:key=value")
    ap.add_argument("--decide-re", default="", help="regex over reply + reasoning + tool args")
    ap.add_argument("--decide-preamble", action="store_true",
                    help="decision = the step made a tool call AND wrote 15+ chars of reply text beside it")
    ap.add_argument("--llama", default=os.getenv("GHOST_REPLAY_LLAMA", "http://127.0.0.1:8088"))
    ap.add_argument("--agent", default="http://127.0.0.1:8000")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--no-slot-save", action="store_true")
    ap.add_argument("--any-model", action="store_true", help="allow a step another model served (see --llama)")
    a = ap.parse_args(list(argv) if argv is not None else None)

    home = _home()
    recs = load_request(home / "system" / "llm_recordings", a.req)
    if not recs:
        sys.exit(f"no recorded calls for request {a.req} (is GHOST_LLM_RECORD=1 on the live agent?)")
    if a.list or not a.step:
        print("\n".join(describe(recs)))
        return 0
    if not (a.decide_tool or a.decide_re or a.decide_preamble):
        sys.exit("say what decision to count: --decide-tool and/or --decide-re, or --decide-preamble")
    if a.decide_preamble and (a.decide_tool or a.decide_re):
        sys.exit("--decide-preamble counts its own decision: give it without --decide-tool / --decide-re")
    live = select_live_profile(a.llama)
    if not live and not a.any_model:
        sys.exit(f"the server at {a.llama} did not say which model it serves — the replay could not be shaped for "
                 "it (pass --any-model to override)")
    print(f"live model profile: {live or '(unknown)'}")
    why = replay_refusal(recs[a.step - 1], a.any_model)
    if why:
        sys.exit(f"step {a.step}: {why}")
    base = recs[a.step - 1]["payload"]
    arms = {"recorded": base}
    if a.swap:
        swapped, hits = apply_swaps(base, [tuple(s) for s in a.swap])
        missing = [o for o, c in hits.items() if not c]
        if missing:
            sys.exit(f"swap text not found in step {a.step}: {missing!r}")
        arms["swapped"] = swapped
    decide = make_decider(a.decide_tool, a.decide_re, preamble=a.decide_preamble)
    key = (Path.home() / "Data" / "AI" / ".ghost_api_key").read_text().strip()
    gate = Gate(a.agent, key)

    slot_file = f"replay-{a.req}-{int(time.time())}.bin"
    saved = False
    sweep_slot_files(home / "system" / "head_saves", keep_newer_than=6 * 3600)
    if not a.no_slot_save:
        gate.wait()
        try:
            _http("POST", f"{a.llama}/slots/0?action=save", {"filename": slot_file}, timeout=120)
            saved = True
        except Exception as e:  # noqa: BLE001
            sys.exit(f"slot save failed ({e}) — not replaying: the owner's cached conversation could not be kept")
    try:
        results = run_arms(arms, a.n, decide, gate, lambda p: generate(a.llama, p, a.timeout))
    finally:
        if saved:
            if restore_allowed(gate, lambda: _http("GET", f"{a.llama}/slots", timeout=10)):
                try:
                    _http("POST", f"{a.llama}/slots/0?action=restore", {"filename": slot_file}, timeout=120)
                except Exception as e:  # noqa: BLE001
                    print(f"slot restore failed: {e}", file=sys.stderr)
            else:
                print("owner was active (or the slot is busy) — NOT restoring the slot: it would overwrite newer state")
        # review r1: a save that timed out on our side is still written by llama later — delete it either way,
        # and sweep earlier runs' leftovers (head-save pruning only knows `head-*`)
        sweep_slot_files(home / "system" / "head_saves", keep_newer_than=0)
    print("\n" + summary(results))
    out_dir = home / "system" / "decision_replays"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{a.req}-step{a.step}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"req": a.req, "step": a.step, "swaps": a.swap, "decide_tool": a.decide_tool,
                               "decide_re": a.decide_re, "decide_preamble": a.decide_preamble, "n": a.n, "results": results}, indent=1))
    print(f"samples: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
