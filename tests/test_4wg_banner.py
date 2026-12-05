"""§4WG — the failure banner does not repeat a result's own first line (req 3af76bb9; live probe 2026-12-04:
a one-line refusal reached the model as its first 200 characters, then the same line whole)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from ghost_agent.core.agent import _with_failure_banner

REFUSAL = ("NOT started: this request's plan is plan-only (the PACING decision). Show the task list and stop; "
           "go_ahead=true lifts it only after a NEW message from the user (their 'proceed' / 'do all'). "
           "Nothing was run.")


def test_a_one_line_refusal_is_shown_once():
    out = _with_failure_banner(REFUSAL, REFUSAL)
    assert out == "[FAILURE BANNER]\n" + REFUSAL
    assert out.count("NOT started") == 1 and len(REFUSAL) > 200


def test_a_short_head_line_is_shown_once_and_the_rest_is_kept():
    res = "ERROR: task not found: 0123456789ab\nTry action=task_list for the ids."
    out = _with_failure_banner(res, "ERROR: task not found: 0123456789ab")
    assert out == "[FAILURE BANNER]\n" + res


def test_a_head_behind_blank_lines_or_indent_counts_as_the_head():
    res = "\n  ERROR: no such file\n"
    assert _with_failure_banner(res, "ERROR: no such file") == "[FAILURE BANNER]\n" + res


def test_an_error_line_further_down_keeps_its_label():
    res = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nTraceback (most recent call last):\nValueError: bad seed"
    out = _with_failure_banner(res, "Traceback (most recent call last):")
    assert out == "[FAILURE BANNER] Traceback (most recent call last):\n" + res


def test_a_long_label_from_further_down_is_cut_and_marked():
    line = "ERROR: " + "x" * 300
    res = "STATUS: BLOCKED\n" + line
    out = _with_failure_banner(res, line)
    assert out.split("\n", 1)[0] == "[FAILURE BANNER] " + line[:200] + "…" and out.endswith(res)


def test_a_label_that_only_begins_like_the_head_is_not_taken_for_it():
    res = "ERROR: build failed in step 2\nERROR: build"
    out = _with_failure_banner(res, "ERROR: build failed in step 3")
    assert out.startswith("[FAILURE BANNER] ERROR: build failed in step 3\n")


@pytest.mark.parametrize("res,line", [(REFUSAL, REFUSAL),
                                      ("STATUS: ERROR\nERROR: timeout", "ERROR: timeout")])
def test_every_reader_still_finds_the_result_under_the_mark(res, line):
    """The readers take the mark's line off (`split("\\n", 1)[1]`, the strikes and census heads)."""
    from ghost_agent.core.failure_census import _GUARD_HEAD
    from ghost_agent.distill.outcome_heuristics import _without_banner_lines
    out = _with_failure_banner(res, line)
    assert out.split("\n", 1)[1] == res
    assert _without_banner_lines(out) == res.strip()
    guard = "SYSTEM IDEMPOTENCY: this exact call already ran."
    assert _GUARD_HEAD.match(_with_failure_banner(guard, guard))


def test_a_label_that_is_a_prefix_of_a_different_head_keeps_its_place():
    """Review: "Error" is not the line "Errors found: 3"."""
    res = "Errors found: 3\n" + "." * 400 + "\n\tError"
    assert _with_failure_banner(res, "\tError").startswith("[FAILURE BANNER] \tError\n")
