"""§5BB: running commands. A command runs exactly as written, its exit code is the true one, nothing that may have had
effects runs twice, and the guards read a command by its own programs.

The commands run in the host's own bash through a small stand-in for the sandbox (`Box`: /workspace is a folder of
tmp_path; no Docker, no network). What differs in the sandbox's bash 5.2 is fed as the records it writes."""
import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ghost_agent.tools import execute as E
from ghost_agent.tools.execute import tool_execute
from ghost_agent.tools.shell_analysis import _shell_segments, _written_paths, split_redirects

pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="no bash here")
PID = "aaaaaaaaaaaa"
RELEASED = "bbbbbbbbbbbb"


class Box:
    """The sandbox manager: runs what the tool sends with /workspace mapped to a folder."""
    tor_proxy = None
    supports_job_promotion = False
    container = None

    def __init__(self, root: Path):
        self.host_workspace = root
        self.calls = []

    def execute(self, cmd, timeout=600, workdir=None, **_kw):
        self.calls.append((cmd, workdir))
        ws = str(self.host_workspace)
        env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}")
        env.pop("GHOST_API_KEY", None)
        p = subprocess.run(["sh", "-c", cmd.replace("/workspace", ws)], env=env, timeout=60, stdin=subprocess.DEVNULL,
                           cwd=(workdir or "/workspace").replace("/workspace", ws),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = p.stdout.decode("utf-8", "replace").replace(ws, "/workspace")
        code = p.returncode if p.returncode >= 0 else 128 - p.returncode
        if not out.strip() and code:
            out = f"[SYSTEM ERROR]: Process failed (Exit {code}) with no output."
        return out, code


@pytest.fixture
def box(tmp_path):
    root = tmp_path / "ws"
    (root / "projects" / PID).mkdir(parents=True)
    return Box(root)


def run(box, project=False, **kw):
    sd = box.host_workspace / "projects" / PID if project else box.host_workspace
    if project:
        kw.setdefault("container_workdir", f"/workspace/projects/{PID}")
    return str(asyncio.run(tool_execute(sandbox_dir=sd, sandbox_manager=box, **kw)))


def code_of(res: str) -> int:
    return int(res.split("EXIT CODE: ", 1)[1].split()[0])


# ── 1 + 7: a command runs exactly as written ─────────────────────────────────────────────────────────────────────

AS_WRITTEN = [
    # (command, what bash prints)
    ('bash -c "for i in 1 2 3; do echo n=\\$i; done; pwd; echo done"', "n=1\nn=2\nn=3\n"),
    ("export NAME=Elena; python3 -c \"import sys; a=1; b=2; print('hello $NAME')\"", "hello Elena"),
    ("N=3; python3 -c \"import sys; a=1; b=2; print($N*2)\"", "6"),
    ("python3 -c \"from datetime import datetime; print(datetime(2026, 1, 2).year)\"", "2026"),
    ("python3 -c \"from pprint import pprint; a=1; b=2; pprint([a, b])\"", "[1, 2]"),
    ("python3 -c \"import sys; a=1; b=2; print(a); print(b)\" | head -1", "1"),
    ("python3 -c \"import sys; a=1; b=2; print(a+b)\" && echo 'ok'", "3\nok"),
    ("python3 -c \"import sys; a=1; b=2; print(sys.argv[1])\" Kos", "Kos"),
    ("python3 -c 'print(\"" + "x" * 400 + "\")'", "x" * 400),
    ("python3 -c 'print(1' || python3 -c 'print(2)'", "2"),
]


@pytest.mark.parametrize("cmd,expect", AS_WRITTEN)
def test_an_inline_program_runs_as_written(box, cmd, expect):
    """Fails where a `-c` body of some length or shape is refused, or rewritten into a file whose quoting is not
    bash's (`$NAME` stayed `$NAME`, `n=$i` three times)."""
    res = run(box, command=cmd)
    assert expect in res and "SYSTEM BLOCK" not in res
    assert len(box.calls) == 1 and "base64" not in box.calls[0][0]


def test_an_inline_import_of_a_tool_fails_with_one_true_line(box, tmp_path):
    """Fails where the import is refused before it runs, or its ImportError says nothing of the tool."""
    mem = tmp_path / "mem"
    (mem / "acquired_skills").mkdir(parents=True)
    (mem / "acquired_skills" / "tide_table.py").write_text("def tide_table(): pass\n")
    res = run(box, command='python3 -c "from tide_table import tide_table; tide_table()"', memory_dir=mem)
    assert "No module named 'tide_table'" in res and "`tide_table` is one of your tools" in res
    other = run(box, command='python3 -c "import no_such_module_here"', memory_dir=mem)
    assert "No module named" in other and "one of your tools" not in other


# ── 2 + 3 + silent repair: the code that is saved is the code that was sent ──────────────────────────────────────

def test_a_change_of_white_space_is_a_change(box):
    """Fails where `[ "$X"="4" ]` and `[ "$X" = "4" ]` are "the same code": the old file ran."""
    wrong = 'X=3\nif [ "$X"="4" ]; then echo four; else echo other; fi\n'
    assert "four" in run(box, filename="t.sh", content=wrong)
    res = run(box, filename="t.sh", content=wrong.replace('"$X"="4"', '"$X" = "4"'))
    assert "other" in res and "four" not in res.split("STDOUT/STDERR:")[1]
    assert '"$X" = "4"' in (box.host_workspace / "t.sh").read_text()


def test_a_script_that_writes_a_fence_is_saved_whole(box):
    """Fails where the body of the inner fence replaces the script (only `echo run me` ran)."""
    script = "cat > README.md <<'EOF'\n# Kos\n```bash\necho run me\n```\nEOF\nmkdir -p src\necho built\n"
    res = run(box, filename="setup.sh", content=script)
    assert "built" in res
    assert "```bash" in (box.host_workspace / "README.md").read_text() and (box.host_workspace / "src").is_dir()


def test_a_wholly_fenced_script_is_unwrapped(box):
    """Fails where the fence around the whole script reaches the file."""
    res = run(box, filename="a.sh", content="```bash\necho fenced\n```")
    assert code_of(res) == 0 and "fenced" in res
    assert "```" not in (box.host_workspace / "a.sh").read_text()


def test_two_fenced_blocks_are_not_one():
    """Fails where the first fence and the last one are taken for a pair and the text between runs as code."""
    from ghost_agent.utils.sanitizer import extract_code_from_markdown
    for lang in ("bash", ""):
        two = f"```{lang}\necho a\n```\nthen\n```{lang}\necho b\n```"
        assert extract_code_from_markdown(two, "t.sh") == two


def test_a_repair_of_the_code_is_told(box):
    """Fails where an unmatched `)` leaves the saved file without a word to the model."""
    res = run(box, filename="r.py", content="print('a'))\nprint('b')\n")
    saved = (box.host_workspace / "r.py").read_text()
    if saved.strip() == "print('a'))\nprint('b')":
        pytest.skip("this one is not repaired")
    assert "was repaired before it ran" in res and "- print('a'))".replace("- ", "-") in res
    assert "was repaired" not in run(box, filename="ok.py", content="print('a')\n")


@pytest.mark.parametrize("sent", ["```python\nprint('a')\n```", "<![CDATA[print('a')]]>", "print('a')\x1b\n"])
def test_an_unwrapped_code_is_not_called_broken(sent):
    """Fails where valid code in a fence, an envelope or with a raw ESC is said not to parse."""
    from ghost_agent.utils.sanitizer import sanitize_code
    note = E._repair_note(sent, sanitize_code(sent, "a.py")[0], "a.py")
    assert "did not parse" not in note and (not note or "was cleaned before it ran" in note)
    assert "was cleaned" in E._repair_note("print('a')\x1b\n", "print('a')", "a.py")


@pytest.mark.parametrize("lead", ["Here is the code:", "Here's the code:"])
def test_prose_with_a_code_block_is_not_a_shell_script(box, lead):
    """Fails where the prose is saved and run line by line as commands."""
    res = run(box, filename="t.sh", content=f"{lead}\n```bash\necho ran > ran.txt\n```\n")
    assert "NOT saved or run" in res and not box.calls
    assert not (box.host_workspace / "t.sh").exists()


@pytest.mark.parametrize("script", ["cat <<'EOF' > R.md\nHere's it:\n```\nx\n```\nEOF\necho built\n",
                                    "T='a\n```\nb\n```'\necho built\n", "# it's a note\necho built # ``` x\n"])
def test_a_script_with_a_quoted_fence_runs(box, script):
    """Fails where any fence line in the text refuses the script."""
    assert "built" in run(box, filename="t.sh", content=script)


# ── 4: only a script that never started runs again ───────────────────────────────────────────────────────────────

def test_a_failed_make_is_not_run_again(box):
    """Fails where any "No such file" of a build reads as a wrong folder: the real error was replaced."""
    d = box.host_workspace / "projects" / PID
    (d / "build.sh").write_text("echo run >> runs.txt\necho \"main.c:1: fatal error: foo.h: No such file or directory\"\nexit 2\n")
    res = run(box, project=True, command="bash build.sh")
    assert len(box.calls) == 1 and "foo.h" in res and code_of(res) == 2
    assert (d / "runs.txt").read_text() == "run\n"


@pytest.mark.parametrize("out", ["order.py: customer not found", "error TS2304: Cannot find name 'Usr'.",
                                 "FileNotFoundError: [Errno 2] No such file or directory: 'data.csv'"])
def test_a_program_that_ran_is_never_run_twice(box, out):
    """Fails where the payment script books its entry a second time."""
    d = box.host_workspace / "projects" / PID
    (d / "pay.py").write_text(f"open('ledger', 'a').write('x')\nprint({out!r})\nraise SystemExit(1)\n")
    res = run(box, project=True, command=f"cd /workspace/projects/{PID} && python3 pay.py")
    assert (d / "ledger").read_text() == "x" and out in res and code_of(res) == 1


def test_a_script_of_the_root_runs_there_and_the_first_words_are_kept(box):
    """Fails where the retry is gone, or replaces what the first attempt said."""
    (box.host_workspace / "chart.py").write_text("print('drawn')\n")
    res = run(box, project=True, command="python3 chart.py")
    assert code_of(res) == 0 and "drawn" in res
    assert "can't open file" in res and "sandbox ROOT" in res and len(box.calls) == 2


def test_a_script_that_is_not_at_the_retry_place_runs_once(box):
    """Fails where `cd src && python3 game.py` is run again from the root and dies on `cd: src`: that text replaced
    the true error and said the script was not in the project, while game.py stands at the project's own top."""
    d = box.host_workspace / "projects" / PID
    (d / "src").mkdir()
    (d / "game.py").write_text("print('game')\n")
    res = run(box, project=True, command="cd src && python3 game.py")
    assert len(box.calls) == 1 and "can't open file" in res and "ran again" not in res
    # the folder is there, the script is not
    (box.host_workspace / "src").mkdir()
    run(box, project=True, command="cd src && python3 game.py")
    assert len(box.calls) == 2
    # the script would be found, but the folder entered before it is not there
    (d / "lib").mkdir()
    (box.host_workspace / "root.py").write_text("print('root')\n")
    res = run(box, project=True, command="cd lib && python3 ../root.py")
    assert len(box.calls) == 3 and "can't open file" in res


HEALS = ["sed -n 1,5p /workspace/game.py", "wc -l /workspace/game.py", "cd /workspace && cat game.py", "ls /workspace/src",
         "python3 -m pytest -q /workspace/tests/test_g.py", "python3 -m pytest -q /workspace/tests/test_g.py::test_a", "python3 -m py_compile /workspace/game.py"]


@pytest.mark.parametrize("cmd", HEALS)
def test_a_command_that_only_looked_finds_the_projects_file(box, cmd):
    """Fails where a `/workspace/…` path that file_system accepts for a project file is an error for `sed` or `wc`."""
    d = box.host_workspace / "projects" / PID
    (d / "src").mkdir()
    (d / "tests").mkdir()
    (d / "game.py").write_text("print('game')\n")
    (d / "tests" / "test_g.py").write_text("def test_a():\n    pass\n")
    res = run(box, project=True, command=cmd)
    assert code_of(res) == 0 and len(box.calls) == 2
    assert "ran again from /workspace/projects/" in res and "The first attempt" in res


@pytest.mark.parametrize("cmd", [
    "cat /workspace/game.py > /workspace/o.txt", "rm /workspace/game.py", "sed -i s/a/b/ /workspace/game.py",
    "sed 's/a/b/w out.txt' /workspace/game.py", "cp /workspace/game.py /workspace/b.py",
    "cat /workspace/nowhere.py", "cat /workspace/game.py /workspace/root.py", "touch x; cat /workspace/game.py",
    "python3 -m pytest -q /workspace/tests/nowhere.py",
])
def test_no_second_run_without_evidence(box, cmd):
    """Fails where a command that writes, or whose file the other folder does not hold, runs twice."""
    (box.host_workspace / "projects" / PID / "game.py").write_text("print('game')\n")
    (box.host_workspace / "root.py").write_text("print('root')\n")
    run(box, project=True, command=cmd)
    assert len(box.calls) == 1


@pytest.mark.parametrize("cmd", [
    "ls | grep main.py", "ls -la | grep -q main.py && echo yes", "grep main.py README.md", "cat README.md | grep main.py",
    "test -f main.py && echo yes", "[ -f main.py ]", "[[ -f main.py ]]", "cat main.py 2>/dev/null",
    "cat README.md main.py", "ls xmain.py; test -f main.py", "cat conf.json; ls | grep main.py",
])
def test_a_true_no_is_not_answered_from_another_folder(box, cmd):
    """Fails where the root's main.py or README.md answers a question about the project, which has none / another."""
    (box.host_workspace / "projects" / PID / "README.md").write_text("project\n")
    (box.host_workspace / "README.md").write_text("root: run main.py\n")
    (box.host_workspace / "main.py").write_text("print('root')\n")
    (box.host_workspace / "conf.json").write_text("{}\n")
    res = run(box, project=True, command=cmd)
    assert len(box.calls) == 1 and "ran again" not in res and "root: run" not in res


@pytest.mark.parametrize("word,out,said", [
    ("main.py", "cat: main.py: No such file or directory", True),
    ("main.py", "head: cannot open 'main.py' for reading: No such file or directory", True),
    ("src/main.py", "ERROR: file or directory not found: src/main.py", True),
    ("main.py", "cat: main.py.bak: No such file or directory", False),
    ("main.py", "cat: src/main.py: No such file or directory", False),
    ("main.py", "main.py: 3\ncat: other.txt: No such file or directory", False),
    ("main.py", "", False),
])
def test_what_says_that_a_file_is_missing(word, out, said):
    """Fails where the message about another file counts, or a name and a message on two different lines."""
    assert E._said_missing(word, out) is said


def test_a_test_run_with_a_failing_test_is_not_repeated(box):
    """Fails where the missing path of ANOTHER program's message sends a test run that did run round again."""
    d = box.host_workspace / "projects" / PID
    (d / "test_g.py").write_text("def test_a():\n    open('runs', 'a').write('x')\n    assert 0, 'No such file or directory'\n")
    (box.host_workspace / "test_g.py").write_text("def test_a():\n    pass\n")
    run(box, project=True, command="python3 -m pytest -q test_g.py")
    assert len(box.calls) == 1 and (d / "runs").read_text() == "x"
    # another word of the command names something only the root holds: the tests ran all the same
    (d / "test_g.py").write_text("def test_a():\n    open('runs', 'a').write('y')\n    assert 0\n")
    (box.host_workspace / "old").mkdir()
    run(box, project=True, command="python3 -m pytest -q test_g.py --ignore old")
    assert len(box.calls) == 2 and (d / "runs").read_text() == "xy"


def test_a_search_that_finds_nothing_at_the_second_place(box):
    """Fails where the note about the second run counts as the search's output: `no match` became a failure."""
    (box.host_workspace / "projects" / PID / "notes.txt").write_text("Kos\n")
    for cmd in ("grep zzz /workspace/notes.txt", "grep -c zzz /workspace/notes.txt"):
        res = run(box, project=True, command=cmd)
        assert code_of(res) == 0 and "no matches" in res and "ran again" in res


def test_nothing_with_an_effect_before_the_missing_script_is_repeated(box):
    """Fails where `echo x >> log; python3 missing.py` is run again whole."""
    (box.host_workspace / "late.py").write_text("print('late')\n")
    res = run(box, project=True, command="echo x >> log.txt; python3 late.py")
    assert len(box.calls) == 1 and "can't open file" in res
    assert (box.host_workspace / "projects" / PID / "log.txt").read_text() == "x\n"
    assert not (box.host_workspace / "log.txt").exists()


@pytest.mark.parametrize("cmd,out,again", [
    ("bash run.sh", "bash: run.sh: No such file or directory", True),
    ("sh run.sh", "sh: 0: cannot open run.sh: No such file", True),                  # dash
    ("./run.sh", "bash: line 1: ./run.sh: No such file or directory", True),
    ("bash run.sh", "run.sh: line 3: data.txt: No such file or directory", False),    # it ran
    ("python3 a.py", "python3: can't open file '/workspace/projects/p/a.py': [Errno 2] No such file or directory", True),
    ("python3 a.py", "python3: can't open file '/workspace/projects/p/a.py': [Errno 13] Permission denied", False),
    ("python3 a.py", "python3: can't open file 'other.py': [Errno 2] No such file or directory", False),
    ("curl -X POST https://example.org/pay; python3 a.py", "python3: can't open file 'a.py': [Errno 2] No such file", False),
    ("python3 -m app", "No module named app", False),
])
def test_what_proves_that_nothing_started(cmd, out, again):
    """Fails where another program's message counts as the interpreter's own, or an effect before it is ignored."""
    assert bool(E._never_started(cmd, out)) is again


# ── 5: "no matches" only when the search ran ─────────────────────────────────────────────────────────────────────

def test_a_failed_build_before_grep_is_a_failure(box):
    """Fails where `build && grep` with a failed build reads "no matches", exit 0."""
    (box.host_workspace / "build.py").write_text("print('broken')\nraise SystemExit(1)\n")
    res = run(box, command="python3 build.py > t.log 2>&1 && grep passed t.log")
    assert code_of(res) == 1 and "no matches" not in res
    res = run(box, command="test -f config.yml && grep port config.yml")
    assert code_of(res) == 1 and "no matches" not in res


@pytest.mark.parametrize("cmd", ["grep zzz a.txt", "cd /workspace && grep zzz a.txt", "true && grep zzz a.txt",
                                 "echo hi > b.txt; grep zzz a.txt", "cat a.txt | grep zzz", "grep -c zzz a.txt",
                                 "bash -c 'grep zzz a.txt'"])
def test_a_search_that_ran_and_found_nothing(box, cmd):
    """Fails where the honest empty search counts as a failure again."""
    (box.host_workspace / "a.txt").write_text("abc\n")
    res = run(box, command=cmd)
    assert code_of(res) == 0 and "no matches" in res


def test_unknown_is_not_no_matches():
    """Fails where a status with no record (the command reads statuses itself) is guessed."""
    assert E._search_found_nothing("make && grep x f", 1, None, []) == ""
    assert E._search_found_nothing("make && grep x f", 1, None, [(1, [1], "grep x f")]) == "grep"
    assert E._search_found_nothing("make && grep x f", 1, None, [(1, [1], "make")]) == ""


# ── 6: one quote-aware reader of redirections ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cmd,names", [
    ('echo x > "app.py"', ["app.py"]), ("echo x >'my notes.txt'", ["my notes.txt"]),
    ("echo x > my\\ notes.txt", ["my notes.txt"]), ("echo x >| a.py", ["a.py"]), ("make &> out.log", ["out.log"]),
    ("make 2> err.log", ["err.log"]), ("make >& out.log", ["out.log"]), ("echo x > $'a b.txt'", ["a b.txt"]),
    ('cat > "app.py" <<EOF\nx > y\nEOF', ["app.py"]), ("cat <<EOF > a.txt\nq\nEOF", ["a.txt"]),
    ("echo x | tee \"a b.txt\"", ["a b.txt"]), ("echo x > $OUT", ["$OUT"]),
    ("grep '>' f", []), ("make 2>&1", []), ("make > /dev/null", []), ("echo x > /dev/../workspace/a", ["/dev/../workspace/a"]), ("echo \"a > b\"", []),
    ("[[ a > b ]]", []), ("echo $((3 > 2))", []), ("sort < in.txt", []),
    ("git checkout -- app.py", ["app.py"]), ("git restore app.py", ["app.py"]),
    ("bash -c 'python3 gen.py' > a.txt", ["a.txt"]), ("eval 'echo x' > a.txt", ["a.txt"]),
    ('F=a.txt; echo x > "$F"', ["a.txt"]), ("export F=a.txt; echo x > ${F}", ["a.txt"]),
    ("for f in a.txt b.txt; do echo x > $f; done", ["a.txt", "b.txt"]), ("for f in $(ls); do echo x > $f; done", ["$f"]),
    ("F=a.txt; F=$(date); echo x > $F", ["<unknown>"]), ("F='$HOME'; echo '$F' > b", ["b"]),
    ("echo x > \\\n a.txt", ["a.txt"]), ("echo 'x \\\n > b' > a.txt", ["a.txt"]), ("cat <> a.txt", ["a.txt"]),
    ("[[ a > b ]] > a.txt", ["a.txt"]), ("if [[ a > b ]]; then echo; fi", []), ("[[ -f x ]] && echo x > a.txt", ["a.txt"]),
])
def test_the_files_a_command_writes(cmd, names):
    """Fails where the quotes are blanked before the target is read, or a quoted `>` names a file."""
    got = [t for h, a, r, _x in _shell_segments(cmd) for t in _written_paths(h, a, r)]
    assert [t for t in got if t != "."] == names


@pytest.mark.parametrize("cmd", ['echo x > "notes.txt"', "echo x >| 'notes.txt'", "cat > \"notes.txt\" <<EOF\nx\nEOF",
                                 "echo x | tee \"notes.txt\"", "git checkout -- notes.txt", "git restore notes.txt"])
def test_the_earlier_version_is_kept(box, monkeypatch, cmd):
    """Fails where a quoted target (or a git restore) loses the owner's text."""
    from ghost_agent.tools import file_versions as FV
    kept = []
    monkeypatch.setattr(FV, "keep_previous", lambda paths, root: (kept.extend(paths) or list(paths), []))
    (box.host_workspace / "notes.txt").write_text("Elena's list\n")
    assert E._keep_versions_before_run(cmd, box.host_workspace, "/workspace") == 1
    assert Path(kept[0]).name == "notes.txt"


def test_a_copy_into_a_folder_keeps_the_file_it_replaces(box, monkeypatch):
    """Fails where `cp new/app.py src/` is read as writing the folder `src/` only."""
    from ghost_agent.tools import file_versions as FV
    kept = []
    monkeypatch.setattr(FV, "keep_previous", lambda paths, root: (kept.extend(paths) or list(paths), []))
    (box.host_workspace / "src").mkdir()
    (box.host_workspace / "src" / "app.py").write_text("old\n")
    E._keep_versions_before_run("cp new/app.py src/", box.host_workspace, "/workspace")
    assert [Path(p).relative_to(box.host_workspace).as_posix() for p in kept] == ["src/app.py"]


class _Store:
    def list_projects(self, *_a, **_k):
        return [{"id": RELEASED, "status": "RELEASED", "title": "Kos"}]

    def get_project(self, pid):
        return {"id": pid, "status": "RELEASED", "title": "Kos"} if pid == RELEASED else None


@pytest.mark.parametrize("cmd", ["bash -c 'echo x' > {}/a", "eval 'echo x' > {}/a", 'P={}; echo x > "$P/a"',
                                 "for d in {}; do echo x > $d/a; done", "echo x > \\\n{}/a", "[[ -f a ]] > {}/a"])
def test_no_form_of_a_target_passes_the_released_wall(cmd):
    """Fails where a nested shell's own redirect, a known variable or a continued line hides the project's file."""
    from ghost_agent.tools.shell_analysis import _released_written_ids
    assert _released_written_ids(cmd.format(f"projects/{RELEASED}"), {RELEASED}, "/workspace") == {RELEASED}


@pytest.mark.parametrize("target", [f"projects/{RELEASED}/app.py", f'"projects/{RELEASED}/app.py"',
                                    f"'projects/{RELEASED}/app.py'", f"$'projects/{RELEASED}/app.py'"])
def test_a_quoted_target_does_not_pass_the_released_wall(target):
    """Fails where the wall sees only an unquoted target."""
    from ghost_agent.tools.shell_analysis import _released_written_ids
    assert _released_written_ids(f"echo x > {target}", {RELEASED}, "/workspace") == {RELEASED}


def test_white_space_that_bash_keeps_in_a_word():
    """Fails where a no-break space ends the word (`>&2\\u00a0x` writes the file `2\\u00a0x`)."""
    assert split_redirects("echo x >&2\u00a0x")[1] == ["2\u00a0x"]


# ── exit codes ───────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cmd,code", [
    ("yes | head -1 > /dev/null", 0),
    ("yes | sh -c 'read x; exit 0'", 0),
    ("yes | python3 -c 'print(input())'", 0),
    ("yes | python3 -c 'raise SystemExit(3)'", 3),
    ("python3 app/t.py | tee l.txt; echo x", 4),
    ("(cd app && python3 t.py); echo x", 4),
    ("python3 ok.py; (cd app && python3 t.py); echo x", 4),
    ("(cd app && python3 t.py) || echo x", 0),
    ("python3 app/t.py & wait $!; echo x", 4),
    ("python3 app/t.py & P=$!; wait $P; echo x", 4),
    ("python3 ok.py & wait $!; echo x", 0),
])
def test_the_exit_code_is_the_programs_own(box, cmd, code):
    """Fails where a reader that has enough makes the run 141, or a failure in `( … )` / behind `wait $!` is lost."""
    app = box.host_workspace / "app"
    app.mkdir()
    (app / "t.py").write_text("raise SystemExit(4)\n")
    (box.host_workspace / "ok.py").write_text("print('fine')\n")
    res = run(box, command=cmd)
    assert code_of(res) == code, res


def test_the_subshells_echo_under_bash_5_is_not_blamed_on_the_program_before():
    """Fails where bash 5's second record of a failed `( … )`, which carries the name of the command BEFORE it,
    says that `python3 ok.py` failed."""
    cmd = "python3 ok.py; (cd app && python3 t.py); echo x"
    fails = [(4, [4], E._SubshellText("python3 t.py")), (4, [4], "python3 ok.py")]
    code, text = E._list_failure(cmd, fails)
    assert (code, str(text)) == (4, "python3 t.py") and not getattr(text, "others", 0)


# ── notes that must be true ──────────────────────────────────────────────────────────────────────────────────────

def test_a_kill_that_found_its_process_is_not_told_it_killed_nothing():
    """Fails where `pkill -f worker` that ended its own process gets the note, or a `grep pkill` does."""
    assert E._host_process_note("pkill -f worker", 0, []) == ""
    assert E._host_process_note("grep pkill n.txt", 1, []) == ""
    assert E._host_process_note("pkill -f app.py", 1, []) == E._HOST_PROCESS_NOTE
    assert E._host_process_note("pkill -f app.py; python3 x.py", 0, [(1, [1], "pkill -f app.py")])
    assert E._host_process_note("pkill -f app.py || true", 0, [])           # not known


@pytest.mark.parametrize("cmd,noted", [
    ("(sleep 0.1; echo a) & (echo b) & wait", False), ("sleep 0.1 & wait $!", False),
    ("sleep 0.1 & echo b", True), ("wait; sleep 0.1 & echo b", True), ("(sleep 0.1 & wait) & echo b", True),
])
def test_the_background_note_is_for_what_is_not_waited_for(cmd, noted):
    """Fails where `a & b & wait` prints both and is told their output is not in the result."""
    assert E._bg_detached(cmd) is noted


# ── guards read a command by its own programs ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cmd", [
    'grep "remove" /workspace/.services/web.log', "tail -5 /workspace/.services/web.log > /tmp/w.txt",
    "cp /workspace/.services/web.log .", "cat .services/web.log | sort > sorted.txt",
])
def test_reads_of_the_run_records_pass(cmd):
    """Fails where a word such as `remove`, `>` or `cp` anywhere makes a read a write."""
    assert E._supervisor_files_block(cmd, "/workspace") == ""


@pytest.mark.parametrize("cmd", [
    "cp /dev/null /workspace/.services/web.log", "cd .services && rm x", "rm -rf .services/*mc-*",
    "for f in .services/a .services/b; do rm $f; done", "find .services -name '*mc*' | xargs rm",
    "for f in .services/a .services/b; do echo x > $f; done",
    'D=.services; echo x > "$D/registry.json"', "python3 -c \"import shutil; shutil.rmtree('/workspace/.services')\"",
    "ls .services | xargs rm", "mv .services/a.log /tmp/", "echo x > \".services/web.log\"",
])
def test_writes_into_the_run_records_are_refused(cmd):
    """Fails where the narrower guard lets a real write through."""
    assert "SYSTEM BLOCK" in E._supervisor_files_block(cmd, "/workspace")


@pytest.mark.parametrize("cmd,refused", [
    ("rm -rf ~/../workspace/.services", True), ("rm -rf $HOME/../workspace/.services", True),
    ("echo x > $HOME/../workspace/.services/a", True), ("for f in .services/a b; do rm $f; done", True),
    ("for f in a b; do rm $f; done; cat .services/web.log", False), ("rm -rf ~/.services", False),
    ("bash -c 'echo x' > .services/web.log", True), ("if cd .services; then rm web.log; fi", True),
    ("python3 -c \"from pathlib import Path; (Path('.services')/'a').open('w')\"", True),
    ("python3 -c \"from pathlib import Path; print((Path('.services')/'a').open('r').read())\"", False),
])
def test_more_ways_into_the_run_records(cmd, refused):
    assert bool(E._supervisor_files_block(cmd, "/workspace")) is refused


# ── time: whatever a program prints or the model sends is read in time that grows with its length ─────────────────

UNITS = [':0', '"k":0,', '0 ', '0', ' ', '  \n', "'", '"', '\\', '`', '```\n', '```bash\n', '(', '$(', '{a,b}', 'a=', '/', './',
         'x', '& ', ';', '|', '> ', '<<A\n', '\\\n', '-c "', 'if ', 'curl ', 'python3 ', 'f(){ ', 'Error: ', 'File ', '#']
F1 = [(1, [1], "python3 x.py")]
READERS = {
    "output": (1_000_000, {
        "zero": lambda o: E._only_zero_counts(o + "0"), "take": E._take_status, "started": lambda o: E._never_started("python3 a.py", o),
        "looked": lambda o: E._only_looked("python3 -m pytest /workspace/a.py", o), "pipe": lambda o: E._normalise_exit("python3 a.py | head", 1, o, F1),
        "db": E._no_db_server_note, "tool": lambda o: E._tool_as_module_note(o, None), "first": lambda o: E._first_attempt(o, "x"),
    }),
    "command": (60_000, {
        "bash_c": E._bash_c, "server": E._foreground_server_block, "daemon": E._daemonized_server_block,
        "youtube": lambda c: E._youtube_download_block(c + " yt-dlp"), "port": lambda c: E._command_probes_agent_port(c + " localhost:8000"),
        "supervisor": lambda c: E._supervisor_files_block(c + " .services", "/workspace"), "segments": _shell_segments,
        "list": lambda c: E._list_failure(c, F1 * 10), "job": lambda c: E._awaited_job(c, "wait $!"),
        "search": lambda c: E._search_found_nothing(c + "; grep x f", 1, None, F1 * 5), "kill": lambda c: E._host_process_note(c + "; pkill x", 0, F1),
        "prose": lambda c: E._prose_around_a_fence("a\n```\n" + c), "cd": E._leading_cd_base, "ends": E._ends_its_background, "plain": E._plain,
    }),
    "code": (30_000, {
        "py": lambda c: _sanitize(c, "a.py"), "sh": lambda c: _sanitize("```bash\n" + c + "\n```", "a.sh"),
        "fence": lambda c: _sanitize("```" + c, "a.sh"), "note": lambda c: E._repair_note(c, c[1:] + "b", "a.py"),
    }),
}


def _sanitize(text, name):
    from ghost_agent.utils.sanitizer import sanitize_code
    return sanitize_code(text, name)


@pytest.mark.parametrize("kind,name", [(k, n) for k, (_size, fs) in READERS.items() for n in fs])
def test_no_text_makes_a_reader_slow(kind, name):
    """Fails where a pattern's work doubles per repetition (28 `"k":0` on one line of JSON held the event loop for
    11 s) or grows with the square of the length."""
    import signal
    import time
    size, readers = READERS[kind]

    def _late(*_a):
        raise TimeoutError
    # processor time, not the clock: eight test workers beside each other made an ordinary reader "late"
    old = signal.signal(signal.SIGVTALRM, _late)
    try:
        for unit in UNITS:
            for text in (unit * (size // len(unit)), "x" + unit * (size // len(unit)) + "!"):
                signal.setitimer(signal.ITIMER_VIRTUAL, 4)
                t = time.process_time()
                try:
                    readers[name](text)
                except TimeoutError:
                    pytest.fail(f"{name}: over 4 s on {size} characters of {unit!r}")
                finally:
                    signal.setitimer(signal.ITIMER_VIRTUAL, 0)
                assert time.process_time() - t < 3, (name, unit)
    finally:
        signal.signal(signal.SIGVTALRM, old)


@pytest.mark.parametrize("out,zero", [("0", True), ("a.py:0\nb.py:0", True), ("a.py:0\nb.py:2", False), ("10", False),
                                      ('{"k":0, "m":1}', False), ("", False), ("x 0", False)])
def test_what_a_count_of_nothing_looks_like(out, zero):
    assert E._only_zero_counts(out) is zero


def test_a_json_of_zeros_is_an_ordinary_output(box):
    """The world of the review: a program prints many `"k":0`."""
    (box.host_workspace / "a.py").write_text("print('{' + ', '.join(['\"k\":0'] * 400) + '}')\nraise SystemExit(1)\n")
    res = run(box, command="python3 a.py")
    assert code_of(res) == 1 and '"k":0' in res


@pytest.mark.parametrize("cmd,refused", [
    ("pip uninstall -y yt-dlp", False), ("grep yt-dlp requirements.txt", False), ("pip show yt-dlp", False),
    ("python3 dl.py  # uses yt_dlp", False), ("echo 'yt-dlp' >> requirements.txt", False),
    ("yt-dlp https://youtu.be/x", True), ("pip install yt-dlp", True), ("python3 -m yt_dlp URL", True),
    ("pip install 'yt-dlp[default]==2026.1'", True), ("bash -c 'yt-dlp URL'", True),
    ("if yt-dlp URL; then echo ok; fi", True), ("while ! yt-dlp URL; do sleep 5; done", True),
    ("until yt-dlp URL; do sleep 1; done", True), ("cat l | parallel -j 2 yt-dlp", True),
    ("find . -name '*.url' -exec yt-dlp {} \\;", True), ("find . -name yt-dlp", False),
    ("pip install git+https://github.com/yt-dlp/yt-dlp.git@master", True), ("pip install git+https://example.org/kos", False),
])
def test_the_youtube_guard(cmd, refused):
    assert bool(E._youtube_download_block(cmd)) is refused


@pytest.mark.parametrize("cmd,refused", [
    ('grep -rn "localhost:8000" src/ | grep requests', False), ("sed -i s/localhost:8000/example.org/ curl.sh", False),
    ("curl -s http://localhost:8000/api/health", True), ("until curl -s localhost:8000; do sleep 1; done", True),
    ("U=http://localhost:8000; curl $U/x", True),
    ("echo localhost:8000 | xargs curl", True), ("find . -exec curl localhost:8000 \\;", True),
    ("ls | xargs curl", False), ("find . -name 'localhost:8000'", False),
    ("python3 -c \"import requests; requests.get('http://localhost:8000')\"", True),
])
def test_the_agent_port_guard(cmd, refused):
    assert E._command_probes_agent_port(cmd) is refused


@pytest.mark.parametrize("cmd,refused", [
    ("jupyter lab build", False), ("jupyter lab build & wait", False),
    ("pg_dump --port 5432 kos > a.sql & pg_dump --port 5432 rho > b.sql & wait", False),
    ("grep -rn server.py src/ & wait", False),
    ("jupyter lab --port 8888 &", True), ("python3 server.py &>/dev/null & sleep 2; curl -s localhost:8102", True),
    ("f(){ python3 -m http.server 8102; }; f & sleep 1; echo up", True),
])
def test_the_server_guards(cmd, refused):
    """Fails where a client's `--port` or the name of a subcommand reads as a server left running."""
    assert bool(E._daemonized_server_block(cmd) or E._foreground_server_block(cmd)) is refused


@pytest.mark.parametrize("code,ran", [
    ("import sys, types\nsys.modules['app'] = types.ModuleType('app')\n# pip install browser\nprint('went')", True),
    ("try:\n    from app.users import update_profile\nexcept ImportError:\n    print('went')", True),
    ("import browser\nprint('went')", False),
])
def test_the_import_guard_reads_code(box, code, ran):
    """Fails where a comment, or a function of the model's own package with a tool's name, is refused."""
    assert ("went" in run(box, filename="g.py", content=code).split("STDOUT/STDERR:")[-1]) is ran


def test_a_module_of_that_name_beside_the_script_is_the_scripts_own(box):
    """Fails where the project's own browser.py cannot be imported."""
    (box.host_workspace / "browser.py").write_text("X = 'mine'\n")
    assert "mine" in run(box, filename="g.py", content="import browser\nprint(browser.X)")


# ── the supervised run ───────────────────────────────────────────────────────────────────────────────────────────

_ENV_SHIM = """#!/usr/bin/perl
if (@ARGV && $ARGV[0] =~ /^--default-signal=/) { shift; $SIG{INT} = 'DEFAULT'; $SIG{QUIT} = 'DEFAULT'; exec @ARGV or exit 127; }
exec '/usr/bin/env', @ARGV or exit 127;
"""


@pytest.mark.skipif(not shutil.which("perl"), reason="no perl for the stand-in of coreutils' env")
def test_a_supervised_program_gets_its_ctrl_c(tmp_path):
    """Fails where the runner's `… &` leaves SIGINT ignored in every program of the run."""
    from types import SimpleNamespace
    from ghost_agent.sandbox.jobs import SandboxJobSupervisor
    ws = tmp_path / "ws"
    ws.mkdir()
    (tmp_path / "bin").mkdir()
    shim = tmp_path / "bin" / "env"
    shim.write_text(_ENV_SHIM)
    shim.chmod(0o755)
    (ws / "c.py").write_text("import os, signal, time\ntry:\n    os.kill(os.getpid(), signal.SIGINT)\n    time.sleep(1)\n"
                             "    print('not interrupted')\nexcept KeyboardInterrupt:\n    print('interrupted')\n")
    sup = SandboxJobSupervisor(SimpleNamespace(host_workspace=ws))
    sup._write_script("job-0000000a", f"{sys.executable} {ws}/c.py > {ws}/out.txt", 60)
    script = sup._paths("job-0000000a")["script"]
    script.write_text(script.read_text().replace("/workspace", str(ws)))
    env = dict(os.environ, PATH=f"{tmp_path}/bin:{os.environ.get('PATH', '')}")
    subprocess.run(["sh", "-c", f"sh {script} & wait"], env=env, timeout=30, stdin=subprocess.DEVNULL)
    assert (ws / "out.txt").read_text() == "interrupted\n"


# ── the log classes ──────────────────────────────────────────────────────────────────────────────────────────────

def test_a_broken_sandbox_is_not_the_programs_failure():
    """Fails where "[SANDBOX INFRA ERROR …" counts as a red test of the model's program."""
    from ghost_agent.core.agent import _program_failed_on_its_own
    body = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n"
    assert _program_failed_on_its_own("execute", 1, body + "AssertionError", False)
    assert not _program_failed_on_its_own("execute", 1, body + "[SANDBOX INFRA ERROR] no container", False)
