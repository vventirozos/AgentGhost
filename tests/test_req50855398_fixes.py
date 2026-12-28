"""Fixes from request 50855398 (2026-08-01, "Mini AI v2", 1789s, aborted at
strike cap 6/6 with the promised Slack notification never sent).

The post-mortem split the blame: the model genuinely struggled (thinking
loops, double-escaped spec output, buggy backprop math), but four AGENT
defects turned a struggle into a failed request:

  F1  The inline `-c` auto-conversion ran scripts from shared /tmp — the
      script dir sits at sys.path[0] AHEAD of the PYTHONPATH=$PWD fix, so a
      stale /tmp/ai_model.py shadowed the project's file and killed the
      last two probes (strikes 5+6 → abort).
  F2  "notify me in slack when you're done" never fired: the finish-line
      guard stands down on forced finals, which is exactly when the turn
      ends without the model making the call.
  F3  data_generator.py was written DOUBLE-ESCAPED (one line of literal \\n
      sequences); the executor retried blind 3× and the interactive loop
      burned ~180s re-discovering the shape.
  F4  The System 3 crisis pivot ran with thinking enabled against its 120s
      wall — ReadTimeout at the exact moment it was needed.
  F5  "Mini AI v2/train.py" (project TITLE as directory) cost a strike and
      a turn — second request in a row.
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import pytest

from ghost_agent.core.coding_executor import build_coding_task
from ghost_agent.core.autonomous_activity import ActivityLog, SEVERITY_NOTIFY
from ghost_agent.tools.file_system import (
    _missing_file_message, _syntax_feedback,
)

_SRC = Path(__file__).resolve().parents[1] / "src" / "ghost_agent"

VALID_PROGRAM = (
    '"""demo module"""\n'
    "def add(a, b):\n"
    "    return a + b\n\n"
    "if __name__ == \"__main__\":\n"
    "    print(add(1, 2))\n"
)
# The incident shape: the same program as ONE line of literal escapes.
ESCAPED_PROGRAM = VALID_PROGRAM.replace("\\", "\\\\").replace(
    "\n", "\\n").replace('"', '\\"')


# ===================================================================== F2
# Promised-notification backstop: the agent keeps the promise itself.


def _ctx_with_log(tmp_path):
    return SimpleNamespace(
        activity_log=ActivityLog(tmp_path / "activity.jsonl"))


@pytest.fixture(autouse=True)
def _fresh_notify_budget(monkeypatch):
    import ghost_agent.tools.notify_tool as nt
    monkeypatch.setattr(nt, "_sent_timestamps", [])


def _read_records(tmp_path):
    p = tmp_path / "activity.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


# ===================================================================== F3
# Double-escaped content: bounded repair + named diagnosis.








class _SpecLLM:
    def __init__(self, *contents):
        self.contents = list(contents)

    async def chat_completion(self, payload, is_background=False, **_kw):
        c = self.contents.pop(0) if len(self.contents) > 1 else self.contents[0]
        return {"choices": [{"message": {"content": c}}]}


class _DiskRunner:
    def __init__(self, files=None):
        self.files = dict(files or {})
        self.calls = []

    async def __call__(self, name, args):
        self.calls.append((name, args))
        if name == "file_system":
            op = args.get("operation")
            p = args.get("path")
            if op == "read":
                if p in self.files:
                    return f"--- {p} CONTENTS ---\n{self.files[p]}"
                return f"Error: '{p}' does not exist in the sandbox."
            if op == "write":
                self.files[p] = args.get("content")
                return "SUCCESS: Wrote file."
        if name == "execute":
            return "--- EXECUTION RESULT ---\nEXIT CODE: 0\nOK"
        return ""




def test_syntax_feedback_names_double_escape(tmp_path):
    p = tmp_path / "data_generator.py"
    p.write_text(ESCAPED_PROGRAM, encoding="utf-8")
    diag = asyncio.run(_syntax_feedback(p, "data_generator.py"))
    assert "SYNTAX CHECK FAILED" in diag
    assert "DOUBLE-ESCAPED" in diag
    assert "REWRITE the entire file" in diag
    # a normally-broken file keeps the plain diagnostic
    p2 = tmp_path / "plain.py"
    p2.write_text("def f(:\n    pass\n", encoding="utf-8")
    diag2 = asyncio.run(_syntax_feedback(p2, "plain.py"))
    assert diag2 and "DOUBLE-ESCAPED" not in diag2


# ===================================================================== F4
# System 3 pivot must fit its own 120s wall (no-think + token caps).


def test_system3_is_a_steer_in_the_conversation_not_side_calls():
    """§4RI replaced the no-think/bounded generator+evaluator side calls
    (this test used to pin their recipe) with a steer in the conversation:
    the side calls displaced the KV slot on a long request (43fe95a2)."""
    src = (_SRC / "core" / "agent.py").read_text()
    assert "SYSTEM_3_GENERATION_PROMPT" not in src and "SYSTEM_3_EVALUATOR_PROMPT" not in src
    assert "def pivot_steer_message(" in src and "_recovery_episodes_hint(" not in src   # §4WN r8: cut


# ===================================================================== F5
# Title-as-directory misses name the exact correction.


def test_missing_file_hint_for_title_prefix(tmp_path):
    (tmp_path / "train.py").write_text("x = 1\n")
    msg = _missing_file_message("Mini AI v2/train.py", tmp_path)
    # §4LL: "you are ALREADY inside this project's workspace" only when a
    # project IS active — at the sandbox root it misled
    assert "ALREADY inside" not in msg
    assert "relative path 'train.py'" in msg
    proj = tmp_path / "projects" / "p1"
    proj.mkdir(parents=True)
    (proj / "train.py").write_text("x = 1\n")
    msg = _missing_file_message("Mini AI v2/train.py", proj)
    # §4QB r3: a title prefix is hedged (it may be another same-named file);
    # only the project's own id as a prefix is said confidently
    assert "if that is the one you mean" in msg and "relative path 'train.py'" in msg


def test_missing_file_hint_names_subdirectory_match(tmp_path):
    """The advice must point at the file's REAL location: recommending the
    bare basename when it lives in a subdirectory sends the model into
    another failing read (review finding)."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "train.py").write_text("x = 1\n")
    msg = _missing_file_message("Mini AI v2/train.py", tmp_path)
    assert "relative path 'src/train.py'" in msg


def test_missing_file_no_hint_when_basename_absent(tmp_path):
    (tmp_path / "other.py").write_text("x = 1\n")
    msg = _missing_file_message("Mini AI v2/train.py", tmp_path)
    assert "ALREADY inside" not in msg


def test_missing_file_no_hint_for_bare_path(tmp_path):
    (tmp_path / "train.py").write_text("x = 1\n")
    # bare filename that truly doesn't exist → no bogus hint
    msg = _missing_file_message("missing.py", tmp_path)
    assert "ALREADY inside" not in msg


# ===================================================================== F1
# (transport shape pinned in test_execute_path_and_exit1_heal.py) — here:
# the converted script's directory is per-script and empty by construction.


def test_inline_conversion_uses_fresh_directory():
    src = (_SRC / "tools" / "execute.py").read_text()
    assert 'f"/tmp/_ghost_inline_{uuid.uuid4().hex[:8]}"' in src
    assert '_path = f"{_dir}/inline.{_ext}"' in src
    assert 'f"mkdir -p {_dir} && "' in src
