"""Structural pins for the 2026-07-31 probe-log fixes that live INLINE in
the turn/finalize loops, where a full-harness behavioural test would cost
more than the invariant it protects. Each assert names the incident that
motivated it; a refactor that drops the condition regresses that incident.

(The behavioural halves of this fix cluster are covered elsewhere:
test_browser_target_closed_retry.py, test_dispatch_pipeline_extraction.py
(producer→consumer batch ordering), test_verifier_visual.py (evidence
provenance), test_vision_verify_ui.py.)
"""

import inspect

import ghost_agent.core.agent as agent_mod


def _source():
    return inspect.getsource(agent_mod)


def test_image_markdown_guard_whitelists_browser():
    """Probe req d02db9d6: the guard fired on a legitimate browser
    screenshot DOWNLOAD link because 'browser' was missing from the
    valid-image-tool whitelist, and the agent burned a turn arguing with
    the SYSTEM ALERT. A browser screenshot result IS an image source."""
    from ghost_agent.core import final_steers as FS        # §4XP P4: the guard moved to the module
    assert "browser" in FS.IMAGE_CAPABLE_TOOLS
    shot = FS.TurnFacts(clean_ui="Here: ![shot](/api/download/shot.png)", ui_content="Here: ![shot](/api/download/shot.png)",
                        request="screenshot example.com", turn=1, max_turns=40, is_final=False, forced=False,
                        stop=False, member=False, owner_request=True, public_reply=False, task_turn=False,
                        tool_rows_request=(), called_names_request=frozenset({"browser"}),
                        available_tools=("browser",), messages=(), sandbox_dir=None, suppress_meta=False)
    assert FS._steer_image_markdown(shot, FS.Latch()) is None


def test_turn_outcome_failed_requires_terminal_failure():
    """Probe req d02db9d6: the operator-facing Turn Outcome line said
    'failed · 0.86' off ONE recovered mid-turn strike while the answer
    was correct and both late verdicts CONFIRMED 100%. The failed state
    must require the strike ledger AND a terminal last_was_failure — the
    same rule the trajectory corpus uses — with recovered strikes
    surfaced via the suffix note instead.

    Extended 2026-07-31 (honest-failure rule): the line's priority must
    also mirror resolve_turn_outcome — a verifier PASS outranks a
    terminal execution failure, and the suffix must not claim a recovery
    that did not happen. The priority ladder itself now lives in the
    SHARED `_turn_outcome_label` helper (also used by the late-verdict
    correction) so the printed line and its correction cannot drift."""
    src = _source()
    assert "recovered {execution_failure_count} strike(s)" in src
    # Terminality is still coupled to the ledger… (whitespace-insensitive
    # since 2026-08-04: the assignment moved earlier in finalize so the
    # shape rule can read it, and pinning its exact continuation indent
    # made a reformat look like a behaviour change).
    # §4WX (2026-12-08): the coupling lives in ONE function, `_terminal_failure`, used by every booking
    # site — checked by behaviour, not by the text of an expression
    from ghost_agent.core.agent import _terminal_failure
    from ghost_agent.tools.outcome import ToolOutcome
    boom = [{"name": "execute", "content": ToolOutcome.failed("Error: exit 1", reason_code="tool_exception")}]
    assert _terminal_failure(1, True, boom, "It failed.", "") is True
    assert _terminal_failure(0, True, boom, "x", "") is False, "no strike on the ledger: not terminal"
    assert _terminal_failure(1, False, boom, "x", "") is False, "a recovered strike: not terminal"
    # …the finalize line resolves its state through the shared helper…
    assert "_state = self._turn_outcome_label(" in src
    # …and the truthful suffix survives.
    assert "tool failure(s), honestly reported" in src


def test_batch_order_producers_before_vision():
    """Probe req d02db9d6: a repaired merged tool_call batch ran browser
    and vision_analysis concurrently; vision probed the screenshot before
    it existed → spurious FATAL strike. The dispatch batch must hold the
    producer set and sequence vision behind it."""
    src = _source()
    # §4LM: every other tool in the batch is a producer (execute too)
    assert '_prod = {i for i, _ in exec_coros} - _cons' in src
