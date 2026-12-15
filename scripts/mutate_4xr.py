#!/usr/bin/env python3
"""§4XR battery: thinking kept within a request, the failure note once, the last request's work.
Each mutant runs the pin file in a throwaway copy of src/ and tests/ — the real tree is never mutated.
    python3 scripts/mutate_4xr.py
"""
import os, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "/Users/vasilis/Data/AI/.agent.venv/bin/python"
SM, AG, CM = (f"src/ghost_agent/core/{n}.py" for n in ("step_memory", "agent", "context_manager"))
PINS = ["tests/test_4xr_step_memory.py"]
MUT = [
    ("CONTROL no-op", SM, "import os\n", "import os  # x\n"),
    ("CONTROL known-bad", SM, "    msg[THINK_ROW_KEY] = text\n", "    pass\n"),
    ("T1 on by default", SM, 'in ("1", "true", "yes", "on")', 'not in ("0",)'),
    ("T2 stall keeps thinking", SM, '    if not msg.get("tool_calls") and not (isinstance(content, str) and content.strip()):\n        return False\n', ""),
    ("T3 stale thinking kept", SM, "    msg.pop(THINK_ROW_KEY, None)\n", ""),
    ("T4 raw think tag", SM, '_THINK_TAG_RE.sub(lambda m: f"‹{m.group(1)}{m.group(2)}›", defuse_text(str(text), "assistant"))', 'defuse_text(str(text), "assistant")'),
    ("T5 raw specials", SM, 'defuse_text(str(text), "assistant")', 'str(text)'),
    ("T6 any role", SM, ' or row.get("role") != "assistant"', ""),
    ("T7 keep_last ignored", SM, "held[:-keep_last] if keep_last > 0 else held", "held"),
    ("T8 drop in place", SM, "[{k: v for k, v in m.items() if k != THINK_ROW_KEY} if i in gone else m for i, m in enumerate(messages)]", "[(m.pop(THINK_ROW_KEY, None), m)[1] if i in gone else m for i, m in enumerate(messages)]"),
    ("T9 not counted", AG, "            total += estimate_tokens(str(m[_step_memory.THINK_ROW_KEY]))\n", "            pass\n"),
    ("T10 never sent", AG, "_step_memory.with_thinking(_h_row, m)", "_h_row"),
    ("T11 outlives the request", AG, "                    _m.pop(_step_memory.THINK_ROW_KEY, None)", "                    pass"),
    ("T12 loop never notes", AG, "                _step_memory.note_step_thinking(msg, reasoning_content or msg.get(\"reasoning_content\"))\n", "                pass\n"),
    ("T13 prune skips it", AG, "        _lean = _step_memory.drop_thinking(messages)", "        _lean = messages"),
    ("T14 compressor skips it", CM, "lean = drop_thinking(messages, keep_last=3)", "lean = messages"),
    ("T15 ratio not recounted", CM, "                usage = self._estimate_tokens(messages)\n                ratio", "                ratio"),
    ("F1 always list", SM, "    return bool(_MISSING_FILE_RE.search(str(error_text or \"\")))", "    return True"),
    ("F2 never list", SM, "    return bool(_MISSING_FILE_RE.search(str(error_text or \"\")))", "    return False"),
    ("F3 loop ignores it", AG, "if _step_memory.needs_listing(failure_text):", "if True:"),
    ("F4 older batch counts", SM, '        if role == "assistant":\n            break\n', ""),
    ("F5 cut without a copy", SM, 'if role == "tool" and body in str(m.get("content") or ""):', 'if role == "tool":'),
    ("F6 last line lost", SM, '{lines[-1][:300]}', ''),
    ("W1 outside quoted", SM, "if not outside and body.strip() and _may_quote(r):", "if body.strip() and _may_quote(r):"),
    ("W1b anything quoted", SM, "if not outside and body.strip() and _may_quote(r):", "if not outside and body.strip():"),
    ("W1c args shown after outside", SM, "    if outside:\n", "    if False:\n"),
    ("W1d uploads quoted", SM, ' in _QUOTED_READS and not is_untrusted_source(name, args)', ' in _QUOTED_READS'),
    ("W1e networked run quoted", SM, 'return name == "execute" and not is_untrusted_source(name, args)', 'return name == "execute"'),
    ("W1f failure not said", SM, "'FAILED, ' if _failed(r) else ''", "''"),
    ("T16 client thinking accepted", AG, '"_foreign",\n                                   _step_memory.THINK_ROW_KEY):', '"_foreign"):'),
    ("T17 pressure counts thinking", AG, "_estimate_messages_tokens(_step_memory.drop_thinking(messages))", "_estimate_messages_tokens(messages)"),
    ("F7 file tool wording", SM, """|['\\"`][^'\\"`\\n]{1,200}['\\"`] not found\\b""", ""),
    ("W1g judged by words", SM, "    return bool(_action_failed(row", '    return "ERROR" in str(row.get("content")) or bool(_action_failed(row'),
    ("W1h body shown", SM, 'if k in _BODY_ARGS and isinstance(v, str) else v', 'if False else v'),
    ("W1i names quoted", SM, '"tail", "outline"})', '"tail", "outline", "list_files"})'),
    ("W2 keeps the oldest", SM, "for line in reversed(rows[-WORK_MAX_CALLS:]):", "for line in reversed(rows[:WORK_MAX_CALLS]):"),
    ("W3 unbounded", SM, "        if len(line) + 1 > room:\n            break\n", ""),
    ("W4 one for all sessions", SM, "    text, at = _LAST_WORK.get(sid) or (\"\", 0.0)", "    text, at = (list(_LAST_WORK.values()) or [(\"\", 0.0)])[-1]"),
    ("W5 never expires", SM, "if text and time.time() - at > WORK_TTL_S:", "if False:"),
    ("W6 store unbounded", SM, "    while len(_LAST_WORK) > LAST_WORK_SESSIONS:\n        _LAST_WORK.popitem(last=False)\n", ""),
    ("W7 not shown", AG, "_step_memory.recall_last_work(_sow_sid)", '""'),
    ("W8 not stored", AG, "                if _sow_sid and _sow_runs and not requester_is_member() and not reply_is_public():   # §4XR", "                if False:"),
    ("W9 taint ignored by the loop", AG, "outside=bool(_outside_seen(req_id) or _outside_seen(request_id_context.get()))", "outside=False"),
    ("W9b raw-data sentence gone", SM, "go back to the original files and check the column names first", "answer"),
    ("W10 stored for a member", AG, "if _sow_sid and _sow_runs and not requester_is_member() and not reply_is_public():   # §4XR", "if _sow_sid and _sow_runs and not reply_is_public():"),
    ("W11 stored in public", AG, "if _sow_sid and _sow_runs and not requester_is_member() and not reply_is_public():   # §4XR", "if _sow_sid and _sow_runs and not requester_is_member():"),
    ("W12 shown to a member", AG, "if _sow_sid and not requester_is_member() and not reply_is_public():   # §4XR", "if _sow_sid and not reply_is_public():"),
    ("W13 shown in public", AG, "if _sow_sid and not requester_is_member() and not reply_is_public():   # §4XR", "if _sow_sid and not requester_is_member():"),
]
from concurrent.futures import ThreadPoolExecutor

def run(m):
    lab, f, old, new = m
    s = open(os.path.join(ROOT, f), encoding="utf-8").read()
    if s.count(old) != 1:
        return lab, f"ANCHOR x{s.count(old)}", ""
    with tempfile.TemporaryDirectory(prefix="m4xr-") as d:
        for n in ("src", "tests", "interface", "pytest.ini"):
            p = os.path.join(ROOT, n)
            (shutil.copytree(p, os.path.join(d, n), ignore=shutil.ignore_patterns("__pycache__")) if os.path.isdir(p) else shutil.copy(p, d))
        open(os.path.join(d, f), "w", encoding="utf-8").write(s.replace(old, new))
        env = dict(os.environ, PYTHONPATH="src", GHOST_API_KEY="x", PYTHONDONTWRITEBYTECODE="1")
        if subprocess.run([PY, "-c", f"import ast;ast.parse(open('{f}').read())"], cwd=d).returncode:
            return lab, "SYNTAX", ""
        r = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *PINS], cwd=d, env=env, capture_output=True, text=True)
        return lab, {0: "SURVIVED", 1: "KILLED"}.get(r.returncode, f"HARNESS {r.returncode}"), r.stdout[-160:]

if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(run, MUT))
    for lab, st, tail in res:
        print(f"{st:10} {lab}" + (f"   {tail!r}" if st.startswith(("HARN",)) else ""))
    print("killed", sum(s == "KILLED" for _, s, _ in res), "of", len(res) - 1, "(no-op must survive)")
