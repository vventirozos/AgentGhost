"""Pending-action honesty guards + inline `-c` AST rescue (2026-07-14).

Follow-ups from the code-correction failure-chain session (journal
2026-07-14j). Two live losses this closes:

* A mid-repair turn finalized with "…That's what's causing the error. Let me
  fix it." — the turn ended, nothing ran, and the user believed the fix was
  applied. Likewise, `force_final_response` silently DROPPED pending
  `file_system` calls at the finish line (observed 2026-07-12, twice).
  New: `_ends_with_action_promise` backs a once-per-request act-or-admit
  steer, and `_dropped_mutation_note` appends a "NOT been applied" note when
  a mutating tool call is dropped at finalization.

(The second loss, a refused inline `-c` one-liner, ended with §5BB: a command runs as written.)
"""
import base64
import re
import shlex
from unittest.mock import MagicMock

import pytest

from ghost_agent.core.agent import (
    _dropped_mutation_note,
    _ends_with_action_promise,
)
from ghost_agent.tools.execute import tool_execute


# ---------------------------------------------------------------------------
# _ends_with_action_promise
# ---------------------------------------------------------------------------

def test_promise_detected_in_final_sentence():
    text = ("Found it. Line 79 has `====` — a leftover artifact. "
            "That's what's causing the error. Let me fix it.")
    assert _ends_with_action_promise(text) == "Let me fix it."


def test_promise_variants_detected():
    assert _ends_with_action_promise("Diagnosis done.\nI'll restart the service now.")
    assert _ends_with_action_promise("The bug is clear. I will patch app.js next.")
    assert _ends_with_action_promise("OK. I am going to rewrite that block.")


def test_let_me_know_is_not_a_promise():
    assert _ends_with_action_promise(
        "The fix is applied and verified. Let me know if anything else breaks.") == ""


def test_promise_mid_text_followed_by_result_is_fine():
    text = ("Let me fix it. I replaced the broken line and the test passes. "
            "Everything is green.")
    assert _ends_with_action_promise(text) == ""


def test_long_final_sentence_is_ignored():
    text = "Done. " + "I'll now describe the architecture " + "x" * 120 + "."
    assert _ends_with_action_promise(text) == ""


def test_empty_and_none_are_fine():
    assert _ends_with_action_promise("") == ""
    assert _ends_with_action_promise(None) == ""


# ---------------------------------------------------------------------------
# _dropped_mutation_note
# ---------------------------------------------------------------------------

def test_dropped_file_system_gets_note():
    """⚠ The wording CHANGED on 2026-09-14 (§4GN) and this pin moved with it.
    It used to assert "NOT been applied" — the note's old future-tense
    disclaimer ("any change described above as about to happen"). A reply
    then ended "The report is saved to /workspace/…md" (req da4c17ba), and a
    disclaimer about what was *about to* happen does not contradict a claim
    that it already did. The contract is now the past tense, which is the
    tense the false claims are written in."""
    note = _dropped_mutation_note(["file_system"])
    assert "file_system" in note
    assert "written, saved or created was actually written" in note, note
    assert "Ask me to continue" in note


def test_dropped_terminal_tool_stays_silent():
    assert _dropped_mutation_note(["self_play"]) == ""
    assert _dropped_mutation_note([]) == ""
    assert _dropped_mutation_note(None) == ""


def test_dropped_mixed_names_sorted_and_deduped():
    note = _dropped_mutation_note(["self_play", "execute", "file_system", "execute"])
    assert "execute, file_system" in note
    assert "self_play" not in note
