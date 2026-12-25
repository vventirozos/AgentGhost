"""§4XC (2026-12-09) — the sandbox/egress boundary review, reader D: what SHIPS in the shell-guard area.

Operator 12-09: the shell guards ship as the SHIPPED guards + the D1 fix (every guard reads the command the model
SENT, never the inline-code base64 rewrite) + outcome-label fixes. The stricter parser tried in rounds 0-1 was
dropped (its fixes reopened shipped refusals); tests/test_4xc_shell_regression_bar.py pins the shipped verdicts.
"""

import ast
import asyncio
import sys
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from ghost_agent.tools import execute as E


def _sm(out="ok", code=0):
    sm = MagicMock()
    sm.execute = MagicMock(return_value=(out, code))
    sm.supports_job_promotion = False
    sm.host_workspace = None
    return sm


def _run(**kw):
    return asyncio.run(E.tool_execute(**kw))


# ── D1 CRIT: guards read the command the MODEL sent, not the inline-code rewrite ─────────────────────────────
@pytest.mark.parametrize("cmd", [
    "python3 -c \"import shutil; shutil.rmtree('/workspace/projects')\"",
    "bash -c 'cd /workspace; rm -rf projects; echo cleaned'",
    "python3 -c 'import yt_dlp; yt_dlp.YoutubeDL().download([\"https://youtu.be/x\"])'",
    "bash -c 'python3 -m http.server 8000 &'",
])
def test_d1_inline_code_reaches_the_guards_as_sent(tmp_path, cmd):
    sm = _sm()
    res = _run(command=cmd, sandbox_dir=tmp_path, sandbox_manager=sm, container_workdir="/workspace")
    assert not sm.execute.called, res
    assert "EXIT CODE: 0" not in str(res)


#: every guard tool_execute consults before (or instead of) running the command
_GUARDS = {"validate_shell", "_released_shell_block", "_youtube_download_block", "_daemonized_server_block",
           "_foreground_server_block", "_keep_versions_before_run", "_bg_detached", "_rerun_unsafe"}


def _guard_calls():
    src = Path(E.__file__).read_text()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.AsyncFunctionDef) and n.name == "tool_execute")
    calls = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            args = list(n.args) + [k.value for k in n.keywords]
            if name == "to_thread" and args and isinstance(args[0], ast.Name):     # asyncio.to_thread(guard, …)
                name, args = args[0].id, args[1:]
            if name in _GUARDS:
                calls.append((name, n.lineno, {a.id for a in args if isinstance(a, ast.Name)}))
    return fn, calls


def test_d1_enumeration_every_guard_takes_the_sent_command():
    fn, calls = _guard_calls()
    assert {c[0] for c in calls} == _GUARDS, "a guard was renamed/removed: update _GUARDS"
    bad = [(n, ln) for n, ln, names in calls if "command" in names or "cmd_str" in names]
    assert not bad, f"guards reached with the rewritten command: {bad}"
    assert all("_sent" in names for _n, _ln, names in calls)
    # `_sent` is bound before anything rebinds `command` (the inline rewrite)
    binds = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)]
    sent_at = min(n.lineno for n in binds if any(isinstance(t, ast.Name) and t.id == "_sent" for t in n.targets))
    # (the parameter healing `command = command or kwargs.get("cmd")` names the same text and comes first)
    cmd_rebinds = [n.lineno for n in binds if any(isinstance(t, ast.Name) and t.id == "command" for t in n.targets)
                   and not isinstance(n.value, ast.BoolOp)]
    assert cmd_rebinds and sent_at < min(cmd_rebinds)


# ── outcome labels ───────────────────────────────────────────────────────────────────────────────────────────
def test_grep_no_match_does_not_hide_the_failed_build(tmp_path, monkeypatch):
    async def _fails(*_a, **_k):
        return [(2, [2], "python3 build.py > log 2>&1")]
    monkeypatch.setattr(E, "_run_failures", _fails)
    res = _run(command="python3 build.py > log 2>&1; grep -n WARNING log", sandbox_dir=tmp_path,
               sandbox_manager=_sm("", 1))
    assert "EXIT CODE: 2" in str(res) and "python3 build.py" in str(res)


def test_plain_grep_no_match_still_reads_as_no_match(tmp_path, monkeypatch):
    async def _none(*_a, **_k):
        return []
    monkeypatch.setattr(E, "_run_failures", _none)
    res = _run(command="grep -n WARNING log", sandbox_dir=tmp_path, sandbox_manager=_sm("", 1))
    assert "EXIT CODE: 2" not in str(res)


def test_an_early_143_is_not_the_budget(tmp_path):
    res = str(_run(command="python3 worker.py", sandbox_dir=tmp_path, sandbox_manager=_sm("Terminated", 143)))
    assert "SIGTERM" in res and "timed out" not in res


def test_a_143_the_command_signalled_itself(tmp_path):
    res = str(_run(command="python3 job.py & P=$!; sleep 1; kill $P; wait $P", sandbox_dir=tmp_path,
                   sandbox_manager=_sm("", 143)))
    assert "signalled itself" in res and "timed out" not in res


def test_an_early_137_with_a_kill_in_the_command_names_both_causes_and_keeps_the_memory_advice(tmp_path):
    """`pkill -f old; python3 train.py` exiting 137 early is EITHER that kill or the OOM killer — the label says
    both, and the memory advice stays (a plain early 137 is the OOM rule's)."""
    res = str(_run(command="pkill -f old_server; python3 train.py", sandbox_dir=tmp_path,
                   sandbox_manager=_sm("Killed", 137)))
    assert "a kill this command sent itself, or out of memory" in res
    assert "PEAK MEMORY" in res and "timed out" not in res


@pytest.mark.parametrize("kb", [30, 90])
def test_pipestatus_survives_the_spill_pointer(tmp_path, kb):
    """The line is written by the sandbox itself here: 30 KB is shown whole and saved as a copy, 90 KB is cut."""
    from unittest.mock import MagicMock, patch
    from ghost_agent.sandbox.docker import DockerSandbox
    sb = DockerSandbox.__new__(DockerSandbox)
    sb.host_workspace, sb.container, sb._last_ready_ok, sb._READY_TTL_S = tmp_path, MagicMock(), 0.0, 8.0
    printed = "a line\n" * (kb * 1024 // 7) + "\n" + E._PIPESTATUS_MARK + "0 1\n"
    sb.container.exec_run.return_value = MagicMock(output=printed.encode(), exit_code=0)
    with patch.object(sb, "ensure_running"):
        shown, _code = sb.execute("x | grep y", spill_large_output=True)
    out, codes = E._take_pipestatus_only(shown)
    assert codes == [0, 1] and "KB) saved to '.ghost_runs/run_" in out and E._PIPESTATUS_MARK not in out



# ── reader C M2: the execute path never reads a huge file whole ──────────────────────────────────────────────
def test_existing_script_too_large_is_refused_without_reading_it(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "_READ_CAP", 1024)
    big = tmp_path / "big.py"
    big.write_text("x = 1\n" * 1000)
    sm = _sm()
    res = str(_run(filename="big.py", sandbox_dir=tmp_path, sandbox_manager=sm))
    assert "too large" in res and not sm.execute.called


def test_read_capped_reads_at_most_the_cap(tmp_path):
    f = tmp_path / "f.txt"
    f.write_bytes(b"a" * 5000)
    assert E._read_capped(f, 4096) is None
    assert E._read_capped(f, 5000) == "a" * 5000



# MINORs — labels
def test_r1_a_kill_word_in_a_name_is_not_an_own_kill():
    assert not E._sends_own_kill("python3 kill-switch.py")
    assert not E._sends_own_kill("cat kill_list.txt")
    assert E._sends_own_kill("srv & sleep 1; kill $!; wait $!")
    assert E._sends_own_kill("pkill -f old_server; python3 train.py")

