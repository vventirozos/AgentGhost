"""One truncation policy + spill-to-file for execute output (#10).

The effective limit on what a command could inject into context was docker's
256 KB head+tail (execute.py's own 512 KB layer was dead code behind it), so a
noisy pip-install / test-run could dump ~70 K tokens that persist in history.
Now: one shared `truncate_head_tail` helper, and the execute tool opts into
SPILL mode — small returned view + the full output written to a workspace
run-log the model can read with file_system.
"""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ghost_agent.utils.text_truncate import truncate_head_tail
from ghost_agent.sandbox.docker import RUN_OUTPUT_SAVE_CHARS, RUN_OUTPUT_VIEW_CHARS, DockerSandbox


# ------------------------------------------------------ shared helper


def test_truncate_returns_unchanged_when_within_budget():
    text, trunc, dropped = truncate_head_tail("short", 1000)
    assert text == "short" and trunc is False and dropped == 0


def test_truncate_keeps_head_and_tail():
    body = "H" * 100 + "M" * 1000 + "T" * 100
    out, trunc, dropped = truncate_head_tail(body, 200, label="run output")
    assert trunc is True
    assert out.startswith("H")
    assert out.rstrip().endswith("T")
    assert "truncated" in out and "run output" in out
    assert dropped == len(body) - 200


def test_truncate_tail_weighted_by_default():
    body = "x" * 10000
    out, _t, _d = truncate_head_tail(body, 1000, head_frac=0.25)
    # 25% head (250) + 75% tail (750) + marker.
    head_part = out.split("[...")[0]
    assert len(head_part) <= 300


# ------------------------------------------------------ docker spill mode


def _sandbox(tmp_path):
    sb = DockerSandbox.__new__(DockerSandbox)
    sb.host_workspace = tmp_path
    sb.container = MagicMock()
    sb._last_ready_ok = 0.0
    sb._READY_TTL_S = 8.0
    return sb


def test_execute_spills_large_output_and_returns_pointer(tmp_path):
    sb = _sandbox(tmp_path)
    big = ("line of noisy build output\n" * 5000)  # ~135 KB
    sb.container.exec_run.return_value = MagicMock(
        output=big.encode(), exit_code=0)

    import unittest.mock as mock
    with mock.patch.object(sb, "ensure_running"):
        out, code = sb.execute("noisy", spill_large_output=True)

    assert code == 0
    # Returned view is small and points at the spill file.
    assert len(out) < RUN_OUTPUT_VIEW_CHARS + 1024      # the view, its marker and the pointer
    assert ".ghost_runs/run_" in out
    assert "saved to" in out
    # The spill file exists and holds the FULL output.
    runs = list((tmp_path / ".ghost_runs").glob("run_*.log"))
    assert len(runs) == 1
    assert runs[0].read_text().count("noisy build output") == 5000


def test_execute_small_output_not_spilled(tmp_path):
    sb = _sandbox(tmp_path)
    sb.container.exec_run.return_value = MagicMock(output=b"tiny result", exit_code=0)
    import unittest.mock as mock
    with mock.patch.object(sb, "ensure_running"):
        out, code = sb.execute("echo hi", spill_large_output=True)
    assert out == "tiny result"
    assert not (tmp_path / ".ghost_runs").exists()


def test_default_mode_uses_legacy_cap_no_spill(tmp_path):
    """Non-execute callers (rg/find/browser) keep the 256 KB head+tail and do
    NOT spill."""
    sb = _sandbox(tmp_path)
    big = ("x" * (300 * 1024))
    sb.container.exec_run.return_value = MagicMock(output=big.encode(), exit_code=0)
    import unittest.mock as mock
    with mock.patch.object(sb, "ensure_running"):
        out, code = sb.execute("rg pattern")  # no spill flag
    assert "truncated" in out
    assert ".ghost_runs" not in out
    assert not (tmp_path / ".ghost_runs").exists()


def test_execute_py_dead_512kb_layer_removed():
    """execute.py must no longer carry its own truncation layer — it delegates
    to the sandbox (spill mode)."""
    src = Path("src/ghost_agent/tools/execute.py").read_text()
    assert "512 * 1024" not in src
    assert "truncated by execute.py" not in src
    assert "spill_large_output=True" in src


# ---------------------------------------- the 64 KB view and what reads it (§4ZZ)


def _run(tmp_path, text):
    import unittest.mock as mock
    sb = _sandbox(tmp_path)
    sb.container.exec_run.return_value = MagicMock(output=text.encode(), exit_code=0)
    with mock.patch.object(sb, "ensure_running"):
        return sb.execute("table", spill_large_output=True)[0]


def test_a_run_shown_whole_is_also_saved_once_it_is_long(tmp_path):
    """Thinning the conversation later keeps a few lines of a long result: the pointer is its last line."""
    text = "".join(f"row {i:05d} value\n" for i in range(2500))      # ~42 KB
    assert RUN_OUTPUT_SAVE_CHARS < len(text) < RUN_OUTPUT_VIEW_CHARS
    out = _run(tmp_path, text)
    assert out.startswith(text) and "truncated" not in out
    last = out.splitlines()[-1]
    assert last.startswith("[Shown whole above; a copy (") and ".ghost_runs/run_" in last
    saved = list((tmp_path / ".ghost_runs").glob("run_*.log"))
    assert len(saved) == 1 and saved[0].read_text() == text


def test_a_short_run_comes_back_as_it_was_and_is_not_saved(tmp_path):
    text = "x" * RUN_OUTPUT_SAVE_CHARS
    assert _run(tmp_path, text) == text
    assert not (tmp_path / ".ghost_runs").exists()


@pytest.mark.parametrize("pos", [0.1, 0.5, 0.95])
def test_the_verifier_finds_a_fact_anywhere_in_a_full_view(tmp_path, pos):
    """The sources for a claim are chosen by what they share with it. Only the first 24,000 characters were read, so
    a fact from the middle of a 64 KB table did not bring the table to the judge."""
    from ghost_agent.core import agent as A
    fact = "13:07:00 bulk_update orders_archive holder=reporting blocked=8431"
    rows = [f"12:{i // 10 % 60:02d}:{i % 10 * 6:02d} calls={100 + i % 7} idle={i % 5} " + "pad" * 18 for i in range(2000)]
    rows[int(pos * 700)] = fact
    shown = _run(tmp_path, "\n".join(rows[:800]))
    assert len(shown) > 50_000 and fact in shown
    head = "--- EXECUTION RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\n"
    turn = [{"name": "execute", "content": head + shown}] + [
        {"name": "execute", "content": head + f"file{i} header columns step{i} " + f"w{i} " * 200} for i in range(8)]
    budget, items = A._evidence_budget_for(turn)
    got = A._collect_verifier_evidence(turn, budget=budget, max_items=items, claim_text=
                                       "At 13:07:00 a bulk_update on orders_archive by reporting blocked 8431 sessions.")
    assert "8431" in got


def test_redacting_one_unbroken_line_of_a_full_view_is_quick():
    import time
    from ghost_agent.distill.redact import redact_text
    blob = "0123456789abcdef" * (RUN_OUTPUT_VIEW_CHARS // 16)
    t0 = time.monotonic()
    assert redact_text(blob) == blob
    assert time.monotonic() - t0 < 2.0
    assert redact_text("write to jo.doe@example.org now") == "write to <REDACTED_EMAIL> now"
