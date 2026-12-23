"""§4ZQ (2026-12-23, req 1cf8e9e5): reading the run supervisor's records with `2>/dev/null` or `2>&1` was refused
as a write, because a bare `>` was a write token. A redirect that can write no file is not one."""
from types import SimpleNamespace

import pytest

from ghost_agent.tools.execute import _supervisor_files_block as B

READS = (
    'grep -r "685d10e1" . --exclude-dir=.browser_profile 2>/dev/null | head -20; ls -la .services 2>/dev/null',
    "ls -la .services 2>/dev/null",
    "ls -la /workspace/.services 2> /dev/null",
    "cat .services/web.log 2>&1 | tail -5",
    "cat .services/web.log 1>&2",
    "ls /workspace/.services >/dev/null && echo yes",
    "ls .services &>/dev/null; echo $?",
    "ls .services >>/dev/null 2>&1",
    "cat .services/registry.json 2>&-",
    "grep -c voxel .services/registry.json >/dev/stderr",
    "head -3 .services/a.log >/dev/stdout 2>/dev/null",
    "ls .services 2>/dev/null&& echo ok",          # glued to what ends the word
    "cat .services/a.log 2>&1&& echo ok",
    "ls .services >/dev/null 2>&1&",
    "(ls .services 2>/dev/null)",
    "ls .services 2>/dev/null;echo done",
    "cat .services/a.log 2>&1|tail -3",
    "ls .services 2>/dev/null\necho done",          # a line break ends the word as well
    "cat .services/a.log 2>&1\ncat .services/b.log 2>&1",
    "ls .services 2>/dev/null>&2",                 # glued to the next redirect
    "cat 2>/dev/null<.services/a.log",
)

# review of the fix: bash duplicates a descriptor only when the word after `>&` is a number or `-`; anything
# glued to it makes the word a FILE NAME (`>&2"x"` writes `2x`), and with `cd .services` that file is a record
NOT_A_DESCRIPTOR = (
    'cd .services && echo x >&2"x"',
    "cd /workspace/.services && echo x >&2\\x",
    "cd .services && echo x >&2,x",
    'cd .services && echo x 1>&2"x"',
    "cd .services && echo x >&2$n",
    'cd .services && echo x >&-"x"',
    'cd .services && mkdir 2 && echo x >&2"/../registry.json"',
    'd=.services; mkdir -p 2; echo x >&2"/../$d/registry.json"',
    "cd .services && echo x >&2}",
    "cd .services && echo x >&2:x",
    "cd .services && echo x >&2=x",
    "cd .services && echo x >&2.x",
    "cd .services && echo x >&2-x",
    'cd .services && echo x >/dev/null"x"',
    "cd .services && echo x >/dev/null.bak",
    "cd .services && echo x >/dev/null-x",
    "cd .services && echo x >/dev/stderr~",
    "cd .services && echo x >&2\x0cx",              # form feed, vertical tab, carriage return, no-break space:
    "cd .services && echo x >&2\x0bx",              # white space to Python's `\\s`, part of the word to bash
    "cd .services && echo x >&2\rx",
    "cd .services && echo x >&2\u00a0x",
    "cd .services && echo x >/dev/null\u00a0x",
    "cd .services && echo x >&2`echo x`",
    "cd .services && echo x >&2$(echo x)",
    "cd .services && echo x >&2{a,b}",
    "cd .services && echo x >&2#x",
    "cd .services && echo x >&2!x",
    "cd .services && echo x >&2'x'",
) + tuple(f"cd .services && echo x >&2{c}x" for c in "+@%^*?[]")

WRITES = (
    "echo x > .services/registry.json",
    "echo x 2>/dev/null > .services/registry.json",
    "ls .services 2>/dev/null; rm -f .services/a.log",
    "cat a 2>&1 >.services/a.log",
    "cat a 2>&1>.services/a.log",
    "cd /workspace/.services && ls 2>/dev/null > state.json",
    "ls .services >/dev/null; echo x >> /workspace/.services/a.log",
    "echo x >/dev/null/../workspace/.services/a",
    "echo x >/dev/nullx; ls .services",
    "echo x >&2x; ls .services",
    "cat .services/a.log > /tmp/copy",            # a file is written: the rule stays as wide as it was
    "ls .services 2>err.txt",
    "ls .services &>all.txt",
)


@pytest.mark.parametrize("cmd", READS)
def test_a_read_with_a_redirect_that_writes_no_file_passes(cmd):
    assert B(cmd) == "", cmd


@pytest.mark.parametrize("cmd", WRITES)
def test_every_other_redirect_and_write_is_still_refused(cmd):
    assert "SYSTEM BLOCK" in B(cmd), cmd


@pytest.mark.parametrize("cmd", NOT_A_DESCRIPTOR)
def test_a_word_glued_to_the_target_is_a_file_name(cmd):
    assert "SYSTEM BLOCK" in B(cmd), cmd


def test_bash_writes_a_file_for_those_words(tmp_path):
    """The claim the cases above rest on, asked of bash itself: these forms create a file, the plain ones do not."""
    import shutil
    import subprocess
    if not shutil.which("bash"):
        pytest.skip("no bash here")
    for i, redirect in enumerate(('>&2"x"', ">&2,x", ">&2}", '1>&2"x"', ">&2\x0cx", ">&2\u00a0x", ">&2#x")):
        d = tmp_path / f"w{i}"
        d.mkdir()
        subprocess.run(["bash", "-c", f"echo x {redirect}"], cwd=d, capture_output=True, timeout=20)
        assert list(d.iterdir()), redirect
    for i, redirect in enumerate(("2>/dev/null", "2>&1", ">&2", ">/dev/null 2>&1", "2>&-", "2>&1&& true")):
        d = tmp_path / f"r{i}"
        d.mkdir()
        subprocess.run(["bash", "-c", f"echo x {redirect}"], cwd=d, capture_output=True, timeout=20)
        assert not list(d.iterdir()), redirect


def test_the_run_tool_follows_the_same_rule():
    from ghost_agent.tools.runs import _shell_guard_refusal
    ctx = SimpleNamespace(project_store=None)
    assert _shell_guard_refusal(ctx, "conversation:x", "tail -f /workspace/.services/a.log 2>/dev/null") is None
    assert _shell_guard_refusal(ctx, "conversation:x", "tail /workspace/.services/a.log 2>/dev/null > /workspace/.services/b.log") is not None


def test_the_refusal_still_says_reads_are_fine():
    # the text the model reads must stay true of the rule it describes
    assert "Reading them (ls, cat, grep) is fine" in B("rm -rf .services/x")
