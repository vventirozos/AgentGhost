"""The verifier gate on the STREAMING path (wired 2026-07-18).

The gated verdict was historically invoked only from
``_finalize_and_return`` — the non-streaming finalization chain — so
every streamed answer shipped unverified, with no log line of any kind
(found when the operator asked why a project turn had no verdict: the
late recorder logs every outcome yet the log had none, and the USR2
task dump showed no verdict task alive). The streaming closure now
spawns the pure verdict computation post-drain and hands it to the late
handler, which books the outcome (§5AV removed the correction it queued for
the next reply).

These tests pin the source-level wiring: the stream gate block exists inside
the streaming region, uses the eager full-list captures and strips <think>
from the claim.
"""

import inspect
import re





# ---------- correction dedup (churn brake) ----------


# ---------- handler threads the flag ----------


# ---------- source-level wiring pins ----------


def _agent_source():
    import ghost_agent.core.agent as agent_mod
    return inspect.getsource(agent_mod)


def test_stream_gate_block_is_wired():
    src = _agent_source()
    assert "VERIFIER GATE (STREAM)" in src
    gate = _gate_block(src)
    # Late-only: spawns the pure computation, never the gated/inline form.
    assert "_compute_verifier_verdict(" in gate
    assert "_compute_verifier_verdict_gated" not in gate
    # Uses the eager captures, not the deleted outer variables.
    assert "tools_run_this_turn=stream_tools_snapshot" in gate
    assert "messages=stream_verify_messages" in gate
    # The substantive-tool probe still decides the LOG line; since §4FY a
    # toolless streamed turn is no longer skipped — it reaches the
    # mechanical (no-LLM) checks (tests/test_4fy_turn_state_check.py).
    assert "_find_substantive_tool_for_verifier" in gate


def test_stream_gate_captures_are_eager():
    """The fingerprint must be computed from the FULL live message list
    BEFORE the outer finally deletes it — messages[-10:] loses the first
    user message that fingerprints the conversation, and a mismatched
    fingerprint silently drops every queued correction."""
    src = _agent_source()
    assert "stream_verify_messages = list(messages)" in src
    # §4IY: the stream side takes the turn's STABLE fingerprint — computed
    # once from the un-pruned history at the top of the turn, the same value
    # the consume side keys the queued banner by (the pruned loop list gave a
    # different hash on long conversations).
    assert "stream_conv_fp = _stable_conv_fp" in src
    assert "_stable_conv_fp = self._conversation_fingerprint(messages)" in src
    # Captures happen at closure-creation time, i.e. before stream_wrapper.
    assert (src.index("_stable_conv_fp = self._conversation_fingerprint(messages)")
            < src.index("stream_conv_fp = _stable_conv_fp")
            < src.index("async def stream_wrapper"))


def test_stream_gate_strips_think_from_claim():
    src = _agent_source()
    gate = _gate_block(src)
    assert "<think>" in gate
    assert "final_ai_content=_sv_claim" in gate


def _gate_block(src: str) -> str:
    """The stream-gate source, sliced to the end of the BLOCK.

    ⚠ This was a magic `[:6000]` in three places while the assertions that
    read it live at offset ~6100 — so any edit inside the gate silently
    truncated the thing under test, and the pin was measuring its own slice.
    §4EP added ~120 characters and all three went red at once. One helper,
    bounded by the next section marker instead of a hand-picked length.
    """
    block = src.split("VERIFIER GATE (STREAM)")[1]
    end = re.search(r"# ─+ [A-Z]", block[500:])
    return block[:(end.start() + 500) if end else 12000]


def test_stream_gate_every_branch_is_loud():
    """The first live deploy was totally silent on streamed project turns
    and no debug channel is captured — a gate whose skip reasons are
    invisible cannot be distinguished from a gate that never ran. Every
    skip branch and the exception path must log at a visible level."""
    src = _agent_source()
    gate = _gate_block(src)
    assert gate.count("stream gate:") >= 4  # 3 skips + deferred + failed
    assert "stream gate spawn failed" in gate
    assert 'level="WARNING"' in gate
