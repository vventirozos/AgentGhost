"""§4YM: the agent runs on Python 3.13 (was 3.10). What changed silently between the two, pinned on both."""
import ast
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ghost_agent.tools import file_system as fs
from ghost_agent.utils import host_paths as hp
from ghost_agent.utils.pysyntax import SANDBOX_PYTHON, parse_python
from ghost_agent.utils.sanitizer import sanitize_code

ROOT = Path(__file__).resolve().parents[1]


def _value_enums():
    """Every str/int enum class of the agent, found by reading the source, so a new one is covered too."""
    for f in sorted((ROOT / "src" / "ghost_agent").rglob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ClassDef):
                bases = {ast.unparse(b).split(".")[-1] for b in n.bases}
                if "Enum" in bases and bases & {"str", "int"}:
                    yield ".".join(f.relative_to(ROOT / "src").with_suffix("").parts), n.name


@pytest.mark.parametrize("module,name", sorted(_value_enums()))
def test_a_status_prints_its_value_in_text(module, name):
    cls = getattr(importlib.import_module(module), name)
    for m in cls:
        assert f"{m}" == "{}".format(m) == str(m.value)
        assert f"{m:>30}" == f"{m.value:>30}"


def test_the_enum_scan_finds_the_known_ones():
    assert {n for _, n in _value_enums()} >= {"OutcomeStatus", "FailureClass", "TaskStatus", "VerifyVerdict", "ProjectStatus"}


def test_a_link_loop_is_an_error_and_normal_paths_resolve(tmp_path):
    os.symlink("loop", tmp_path / "loop")
    os.symlink("b", tmp_path / "a")
    os.symlink("a", tmp_path / "b")
    for p in ("loop", "loop/x.txt", "a", "b/deep/er"):
        with pytest.raises(RuntimeError, match="[Ll]oop"):
            hp.resolve_path(tmp_path / p)
        assert hp.within_sandbox(tmp_path / p, tmp_path) is False
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_text("x")
    os.symlink("d", tmp_path / "link")
    os.symlink("gone", tmp_path / "dangling")
    for p in ("link/f", "missing/x", "dangling", "d/f/under-a-file", "d/../link/new", "."):
        assert hp.resolve_path(tmp_path / p) == (tmp_path / p).resolve()


async def test_file_tools_refuse_a_link_loop(tmp_path):
    os.symlink("loop", tmp_path / "loop")
    with pytest.raises(RuntimeError):
        fs._get_safe_path(tmp_path, "loop")
    res = await fs.tool_file_system(operation="write", path="loop/x.txt", content="hi", sandbox_dir=tmp_path)
    assert "SUCCESS" not in str(res)
    assert os.readlink(tmp_path / "loop") == "loop"


def test_no_file_gives_a_backslash_warning():
    """3.12+ prints a SyntaxWarning for "\\d" in a plain string; a later Python makes it an error."""
    code = ("import sys, warnings\nwarnings.simplefilter('error')\nbad = []\n"
            "for f in sys.stdin.read().split('\\n'):\n"
            "    try:\n        with open(f, encoding='utf-8') as h: compile(h.read(), f, 'exec')\n"
            "    except (SyntaxError, SyntaxWarning, DeprecationWarning) as e: bad.append(f'{f}: {e}')\n"
            "print('\\n'.join(bad))")
    files = [str(f) for d in ("src", "interface", "scripts", "tests", "bin") for f in (ROOT / d).rglob("*.py")
             if "node_modules" not in f.parts]
    r = subprocess.run([sys.executable, "-c", code], input="\n".join(files), capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "", (r.stdout + r.stderr)[-2000:]


# ── code the model writes is read by the SANDBOX's Python ────────────────

#: what 3.12+ reads and 3.11 did not; the sandbox runs 3.13 since §5AB, so none of it may be refused
NEW_SYNTAX = [
    'x = f"{d["a"]}"\n', "x = f'{d['a']}'\n", 'x = f"{\'\\n\'.join(a)}"\n', 'x = f"{(a # c\n)}"\n', 'x = f"{(a,\n b)}"\n',
    'x = f"{a \\\n + b}"\n', 'x = f"{f"{a}"}"\n', 'x = f"""{"""a"""}"""\n', "type X = int\n", "def f[T](a: T): pass\n", "class A[T]: pass\n", 'x = f"""{(a # c\n)}"""\n',
    'x = f"{*a}"\n', 'x = f"{a!r }"\n', 'x = f"{a:{b:{c}}}"\n',
]
OLD_SYNTAX = [
    "x = f\"{d['a']}\"\n", 'x = f"a\\n{b}\\t{{}}"\n', 'x = f"{a!r:>10}" + f\'{b:{w}}\'\n', 'x = f"""{(a,\n b)} "q" {d["k"]}"""\n',
    "x = f\"{f'{a}'}\"\n", 'x = rf"\\d{a}"\n', "match a:\n    case 1: pass\n", "x = '\\d'\n", "é = f\"é{é}\"\n", 'x = f"{a != b} {a!r} {a!s:>{w}} {(*a, 1)} {a=}"\n',
]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="this host's own parser cannot read it")
@pytest.mark.parametrize("src", NEW_SYNTAX)
def test_syntax_the_sandbox_reads_since_313_is_fine(src):
    assert parse_python(src) is not None
    assert fs._syntax_regression("x = 1\n", src, "a.py") == ""
    code, err = sanitize_code(src, "a.py")
    assert not err and code.strip() == src.strip()


def test_the_parser_is_held_to_the_sandboxs_version(monkeypatch):
    """A host newer than the sandbox must not wave through what the sandbox cannot start."""
    from ghost_agent.utils import pysyntax
    monkeypatch.setattr(pysyntax, "SANDBOX_PYTHON", (3, 9))
    with pytest.raises(SyntaxError):
        parse_python("match a:\n    case 1: pass\n")


@pytest.mark.parametrize("src", OLD_SYNTAX)
def test_syntax_the_sandbox_reads_is_fine(src, recwarn):
    assert parse_python(src) is not None
    assert fs._syntax_regression("x = 1\n", src, "a.py") == ""


def test_the_sandbox_version_is_the_one_in_the_image():
    tree = ast.parse((ROOT / "src" / "ghost_agent" / "sandbox" / "docker.py").read_text())
    images = [n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
              and ast.unparse(n.targets[0]) == "self.image" and isinstance(n.value, ast.Constant)]
    with open(ROOT / "sandbox" / "Dockerfile") as f:
        images += [ln.split()[1] for ln in f if ln.startswith("FROM ")]
    assert len(images) >= 2
    for i in images:
        assert i.startswith("python:%d.%d-" % SANDBOX_PYTHON), i


@pytest.mark.parametrize("ch", ["\x0c", "\x0b", "\x1c", "\x85", "\u2028", "\u2029"])
def test_an_odd_line_character_does_not_make_good_code_bad(ch):
    """`str.splitlines` splits there and the tokenizer does not: every place after it was read one line off."""
    src = f'S = "{ch}"\nprint("rows:", S)\nprint("a", "b")\nprint(f"{{S if S else 1}}")\n'
    assert parse_python(src) is not None
    kept = src.replace(ch, "") if ch < " " else src            # (control characters are always taken out)
    code, err = sanitize_code(src, "a.py")
    assert not err and code.strip() == kept.strip()
    assert fs._syntax_regression("x = 1\n", src, "a.py") == ""


def test_a_page_break_above_a_function_is_fine():
    src = 'import os\n\x0c\ndef f(total):\n    print("rows:", total)\n    print(f"sum: {total + 1}")\n'
    assert fs._syntax_regression("x = 1\n", src, "a.py") == "" and not sanitize_code(src, "a.py")[1]


def test_a_very_long_expression_is_not_an_error():
    src = "x = " + " + ".join(['"a"'] * 12000) + "\n"
    code, err = sanitize_code(src, "a.py")
    assert not err and code.strip() == src.strip()
    from ghost_agent.tools.outline import outline_python
    assert outline_python("y = 1\n" + src) != [] or sys.version_info < (3, 12)


def test_code_for_the_sandbox_is_never_judged_by_the_hosts_parser():
    for f in ("utils/sanitizer.py", "tools/execute.py", "workspace/reactions.py"):
        tree = ast.parse((ROOT / "src" / "ghost_agent" / f).read_text())
        assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "ast.parse"], f


def test_an_unclosed_f_string_is_still_repaired():
    code, err = sanitize_code('b = 1\nx = f"a {b}\n', "a.py")
    assert not err and code.splitlines()[1] == 'x = f"a {b}"'


def test_the_models_backslashes_do_not_reach_the_agents_error_log():
    r = subprocess.run([sys.executable, "-c", "import sys; from ghost_agent.utils.sanitizer import sanitize_code\n"
                        "print(sanitize_code(sys.stdin.read(), 'a.py'))"], capture_output=True, text=True,
                       input="import re\nx = re.compile('\\d+')\n",
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "GHOST_API_KEY": "x"})
    assert "d+" in r.stdout
    assert r.returncode == 0 and "SyntaxWarning" not in r.stderr, r.stderr


# ── the rest of the review ───────────────────────────────────────────────

def test_a_loop_behind_a_missing_part_is_still_a_loop(tmp_path):
    os.symlink("l", tmp_path / "l")
    (tmp_path / "f").write_text("x")
    for p in ("miss/../l", "f/../l"):
        with pytest.raises(RuntimeError):
            hp.resolve_path(tmp_path / p)
        assert hp.within_sandbox(tmp_path / p, tmp_path) is False


async def test_a_task_turn_leaves_the_callers_context_alone(monkeypatch):
    """3.12+ `wait_for` runs a bare coroutine in the caller's task: what the turn set stayed set for the caller."""
    import contextvars
    from types import SimpleNamespace
    from ghost_agent.core import agent as agent_mod, coding_loop as cl
    var = contextvars.ContextVar("owner", default="unset")

    class FakeAgent:
        def __init__(self, iso):
            self.available_tools, self.disabled_tools = {}, set()

        async def handle_chat(self, body, **kw):
            var.set("the leaf")
            return "ok", None, None
    monkeypatch.setattr(agent_mod, "GhostAgent", FakeAgent)
    base = SimpleNamespace(sandbox_dir="/tmp/sb", current_project_id=None, memory_system=object(), graph_memory=None,
                           scratchpad=None, workspace_model=object(), journal=object(), llm_client=object(),
                           args=SimpleNamespace(perfect_it=True, smart_memory=0.5, native_tools=False))
    var.set("the owner")
    assert await cl.run_leaf_turn(base, leaf_id="t", prompt="p", is_background=False, leaf_end=False) == "ok"
    assert var.get() == "the owner"


def test_only_day_files_are_pruned(tmp_path):
    import datetime
    from ghost_agent.core.llm_recording import prune_recordings
    for n in ("20200101.jsonl", "2020-W01-1.jsonl", "2020-01-01.jsonl"):
        (tmp_path / n).write_text("{}\n")
    prune_recordings(tmp_path, today=datetime.date(2026, 12, 20))
    assert sorted(f.name for f in tmp_path.iterdir()) == ["2020-W01-1.jsonl", "20200101.jsonl"]


def test_liveness_ignores_a_comprehensions_own_variables():
    sys.path.insert(0, str(ROOT / "scripts"))
    from liveness_4b import definitely_bound, liveness

    def sample(rows, k):
        a = [i + j for i, j in rows]
        for k in a:
            rows = [k for k in rows if k]
        return a, k
    _b, order, _s, live_in, _o = liveness(sample.__code__)
    assert live_in[order[0]] == {"rows", "k"}
    assert not {"i", "j"} & definitely_bound(sample.__code__, order[-1])
