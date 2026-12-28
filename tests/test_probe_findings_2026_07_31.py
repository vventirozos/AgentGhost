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


async def test_batch_order_producers_before_vision():
    """Probe req d02db9d6: a repaired merged tool_call batch ran browser
    and vision_analysis concurrently; vision probed the screenshot before
    it existed → spurious FATAL strike. World where it fails: the picture is
    looked at while the call that makes it still runs (§5AU: written order)."""
    import asyncio
    from ghost_agent.core import agent as A
    for maker in (("browser", {"operation": "screenshot", "out_path": "a.png"}), ("execute", {"command": "python plot.py"})):
        made, seen = [], []

        async def make():
            await asyncio.sleep(0.02)
            made.append(1)

        async def look():
            seen.append(bool(made))
        batch = [(*maker, make()), ("vision_analysis", {"target": "a.png"}, look())]
        await A._run_in_written_order([(i, t, A._side_by_side(t, a), c) for i, (t, a, c) in enumerate(batch)], None)
        assert seen == [True], maker
