"""§5BB — reading, finding and fetching files.

`search` and `find` run their real command lines with this machine's `rg` and `find` (`/workspace` mapped to a
temporary folder), so a wrong expression fails here and not only in the container.
"""
import asyncio
import os
import random
import re
import shlex
import shutil
import stat
import subprocess
import threading
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.tools import file_system as FS
from ghost_agent.tools import outline as OL
from ghost_agent.tools.tool_failure import result_is_failure
from ghost_agent.utils import host_paths as HP
from ghost_agent.utils import text_lines as TL

needs_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep is not installed")


class Sandbox:
    """The container's `execute`, on this machine."""

    def __init__(self, root, force=None):
        self.root, self.cmds, self.force = str(root), [], force

    def execute(self, cmd, timeout=600, **_k):
        self.cmds.append(cmd)
        if self.force is not None:
            return self.force(cmd)
        argv = [a.replace("/workspace", self.root) for a in shlex.split(cmd)]
        if argv[0] == "rg" and argv.count("-e") > 1:
            # ripgrep 13, the container's, joins its expressions with a bare `|` (this machine's may wrap each)
            at = [i for i, a in enumerate(argv) if a == "-e"]
            joined = "|".join(argv[i + 1] for i in at)
            argv = argv[:at[0]] + ["-e", joined] + argv[at[-1] + 2:]
        r = subprocess.run(argv, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30,
                           check=False)
        out = r.stdout.decode("utf-8", "replace").replace(self.root, "/workspace")
        if not out.strip() and r.returncode:
            out = f"[SYSTEM ERROR]: Process failed (Exit {r.returncode}) with no output."
        return out, r.returncode


def call(root, op, *, scope=None, sm="real", ctx=1_000_000, **kw):
    root = Path(os.path.realpath(root))
    sm = Sandbox(root) if sm == "real" else sm
    return str(asyncio.run(FS.tool_file_system(operation=op, sandbox_dir=scope or root, sandbox_manager=sm,
                                               max_context=ctx, **kw)))


def put(root, name, data):
    p = Path(root) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else data.encode())
    return p


# ── search ───────────────────────────────────────────────────────────────────────────────────────────────────────

CODE = 'def f(x):\n    return total(items[0])\n\nprint(f(3))\ncost = "$5"\nx = a + b\nif a || b: pass\nv = f3\n'


@needs_rg
@pytest.mark.parametrize("pattern,line", [
    ("f(3)", 4), ("items[0]", 2), ("a + b", 6), ("$5", 5), ("f(x)", 1), ("print(", 4), ("a || b", 7),
    ("total(items[0])", 2)])
def test_code_typed_as_the_pattern_is_found(tmp_path, pattern, line):
    """Fails where a valid regular expression that means something else is answered with "NOT FOUND"."""
    put(tmp_path, "m.py", CODE)
    out = call(tmp_path, "search", pattern=pattern)
    assert f"m.py:{line}:" in out, out


@needs_rg
def test_which_reading_matched_is_said_only_when_it_matters(tmp_path):
    """Fails where the plain-text reading is silent, or where an ordinary hit pays for a note."""
    put(tmp_path, "m.py", CODE)
    assert "matched as plain text" in call(tmp_path, "search", pattern="items[0]")
    out = call(tmp_path, "search", pattern="a || b")
    assert "m.py:3:" not in out and "every line" in out
    for p in ("total", r"def \w+", "f.x"):
        assert "[" not in call(tmp_path, "search", pattern=p).replace("items[0]", ""), p
    put(tmp_path, "v.txt", "a.b\n")
    assert "plain text" not in call(tmp_path, "search", pattern="a.b")


@needs_rg
def test_a_regex_that_hits_elsewhere_does_not_hide_the_exact_text(tmp_path):
    """Fails where `f(3)` shows `f3` and nothing of the line that holds `f(3)`."""
    put(tmp_path, "m.py", CODE)
    out = call(tmp_path, "search", pattern="f(3)")
    assert "m.py:4:" in out and "m.py:8:" in out


@needs_rg
def test_quotes_belong_to_the_pattern(tmp_path):
    """Fails where `"name"` also shows `name`, and `"` shows every line."""
    put(tmp_path, "q.js", 'a = "x";\nb = 1;\nname\n"name": 2\n')
    assert call(tmp_path, "search", path="q.js", pattern='"name"').splitlines() == ['4:"name": 2']
    assert "2:" not in call(tmp_path, "search", path="q.js", pattern='"')
    out = call(tmp_path, "search", path="q.js", pattern="'b = 1'")
    assert "2:b = 1;" in out and "without them" in out


def found(root, pattern, **kw):
    """The lines a search shows, as ``name:number``."""
    return sorted(set(re.findall(r"(?m)^/workspace/(.+?:\d+):", call(root, "search", pattern=pattern, **kw))))


@needs_rg
@pytest.mark.parametrize("pattern,want", [
    ("apt-get install \\", ["D:2"]), ("&& \\", ["D:1"]), ("\\", ["D:1", "D:2", "D:3"]), ("a\\\\b", []),
    ("(?i)RUN X\\(1\\)", ["D:4"]), ("[&", ["D:5"]),
    ("done\\n", ["D:3"]), ('print("done\\n")', ["D:3"])])
def test_one_reading_does_not_change_the_other(tmp_path, pattern, want):
    """Fails where the two readings are joined with a bare `|` and what one leaves open reaches the other: a pattern
    that ends in a backslash was NOT FOUND."""
    put(tmp_path, "D", 'RUN u && \\\n  apt-get install \\\nprint("done\\n")\nrun x(1)\nv[&1]\n')
    assert found(tmp_path, pattern) == want


@needs_rg
def test_flags_in_the_pattern_stay_with_the_expression(tmp_path):
    """Fails where `(?i)` also makes the exact text ignore case, or an expression is searched as text only."""
    put(tmp_path, "a", "(?i)f(1)\n(?I)F(1)\nF1\n")
    assert found(tmp_path, "(?i)f(1)") == ["a:1", "a:3"]


@needs_rg
def test_a_typed_line_break_is_one_in_the_text_and_in_the_source(tmp_path):
    """Fails where `\\n` is answered with ripgrep's "enable multiline", or finds only one of the two."""
    put(tmp_path, "s.py", 'p("a\\nb")\n')
    put(tmp_path, "t.txt", "a\nb\n")
    put(tmp_path, "w.txt", "a\r\nb\r\n")
    assert found(tmp_path, "a\\nb") == ["s.py:1", "t.txt:1", "t.txt:2", "w.txt:1", "w.txt:2"]
    assert found(tmp_path, "a\\x0ab") == ["t.txt:1", "t.txt:2"]
    assert found(tmp_path, "[ab]\\nb$") == ["t.txt:1", "t.txt:2", "w.txt:1", "w.txt:2"]
    assert found(tmp_path, "[\\n]b") == ["t.txt:1", "t.txt:2", "w.txt:1", "w.txt:2"]


@needs_rg
def test_windows_line_ends(tmp_path):
    """Fails where `$` or a pattern of two lines misses a CRLF file whose lines `read` shows just so."""
    put(tmp_path, "w.py", "def f():\r\n    return 1\r\n")
    put(tmp_path, "u.py", "def f():\n    return 1")
    for p in ("def f():\n    return 1", "def f():\r\n    return 1", "def f():\n    return 1\n", "f\\(\\):\n +return 1$"):
        assert found(tmp_path, p) == ["u.py:1", "u.py:2", "w.py:1", "w.py:2"], p
    assert found(tmp_path, "return 1$") == ["u.py:2", "w.py:2"]


TABLE = "| Name | Age |\n|---|---|\n| Elena | 30 |\nother foo\n\nac\n"


@needs_rg
@pytest.mark.parametrize("pattern,want", [
    ("| Name |", [1]), ("|---|---|", [2]), ("|", [1, 2, 3]), ("foo|", []), ("(|q)", []), ("a*|b", []), ("a || b", [])])
def test_an_alternative_that_is_empty_is_text(tmp_path, pattern, want):
    """Fails where a row of a table returns every line of every file."""
    put(tmp_path, "t.md", TABLE)
    out = call(tmp_path, "search", pattern=pattern)
    assert found(tmp_path, pattern) == [f"t.md:{n}" for n in want] and "matches every line" in out


@needs_rg
@pytest.mark.parametrize("pattern,want", [
    ("(a||b)c", [6]), ("[||]", [1, 2, 3]), (r"a\|\|c|foo", [4]), ("^$|foo", [4, 5]), ("Name|foo", [1, 4]),
    (".*", [1, 2, 3, 4, 5, 6]), ("^", [1, 2, 3, 4, 5, 6])])
def test_an_expression_that_does_not_match_everything_is_one(tmp_path, pattern, want):
    """Fails where the characters `||` alone decide, and `(a||b)c` is refused."""
    put(tmp_path, "t.md", TABLE)
    assert found(tmp_path, pattern) == [f"t.md:{n}" for n in want]
    assert "matches every line" not in call(tmp_path, "search", pattern=pattern)


@needs_rg
def test_a_plain_word_or_two_cost_one_command(tmp_path):
    """Fails where the question "does it match everything" is asked for every search."""
    put(tmp_path, "a.txt", "import x\n")
    for p in ("import", "import|class"):
        sm = Sandbox(os.path.realpath(tmp_path))
        call(tmp_path, "search", pattern=p, sm=sm)
        assert len(sm.cmds) == 1, sm.cmds


@needs_rg
def test_text_that_is_not_utf8_is_found_in_a_folder(tmp_path):
    """Fails where `Müller` in a spreadsheet export is NOT FOUND, or where UTF-8 text read wrongly is a hit."""
    put(tmp_path, "d/k.csv", "Müller;40\n".encode("cp1252"))
    put(tmp_path, "d/g.csv", "Κως\n".encode("cp1253"))
    put(tmp_path, "d/w.csv", ("a;" * 300 + "Jürgen" + ";b" * 300 + "\n").encode("cp1252"))
    put(tmp_path, "d/u.csv", "café\n" + "é" * 400 + "\n")
    out = call(tmp_path, "search", pattern="Müller")
    assert "/workspace/d/k.csv:1:Müller;40" in out and "windows-1252" in out
    assert "Müller;40" in call(tmp_path, "search", pattern="Müller", path="d/k.csv")
    assert found(tmp_path, "Κως") == ["d/g.csv:1"]
    assert "Jürgen;b" in call(tmp_path, "search", pattern="Jürgen")
    out = call(tmp_path, "search", pattern="©")               # `é` in UTF-8 is `Ã©` in windows-1252
    assert "No matches" in out and "UTF-8 and windows-1252 text only" in out


@needs_rg
def test_the_match_in_a_long_line_is_shown(tmp_path):
    """Fails where the answer is `[Omitted long matching line]`."""
    put(tmp_path, "m.js", "é" * 3000 + "f(3)" + "x" * 3000 + "f(3)" + "y" * 900 + "\nf(3) short\n")
    for kw in ({}, {"path": "m.js"}):
        out = call(tmp_path, "search", pattern="f(3)", **kw)
        assert "Omitted" not in out and "éf(3)x" in out and "xf(3)y" in out and "2:f(3) short" in out, out
        assert len(out) < 1200
    put(tmp_path, "n.js", ("k=1;" + "z" * 400) * 9 + "\n")
    out = call(tmp_path, "search", pattern="k=[0-9]", path="n.js")
    assert out.count("k=1;") == 3 and "[6 more places in this long line]" in out


def test_a_kill_before_the_time_is_up_is_not_a_timeout(tmp_path, monkeypatch):
    """Fails where a search that was killed for memory after 0.1 s "was stopped after 20 seconds"."""
    clock = [0.0]
    monkeypatch.setattr(FS.time, "monotonic", lambda: clock[0])

    def dies(code, after, out="", only=None):
        def run(cmd):
            clock[0] += after
            return out, code
        return Sandbox(tmp_path, force=run)
    for op in ("search", "find"):
        early = call(tmp_path, op, pattern="q", sm=dies(137, 0.1))
        assert "killed after 0.1 seconds" in early and "memory" in early and result_is_failure(early)
        late = call(tmp_path, op, pattern="q", sm=dies(137, 25))
        assert "stopped after" in late and "memory" not in late
        gone = call(tmp_path, op, pattern="q", sm=dies(137, 0.1, "[SANDBOX INFRA ERROR] the container stopped"))
        assert "container stopped" in gone and "memory" not in gone


@needs_rg
def test_a_huge_file_is_named_and_not_loaded(tmp_path, monkeypatch):
    """Fails where the look at binary files holds a disk image in memory, or leaves it out in silence."""
    monkeypatch.setattr(FS, "_WIDE_MAX", "1M")
    put(tmp_path, "disk.img", b"\0" * 600 + b"q" * (2 << 20) + b"needle")
    put(tmp_path, "s.bin", b"\0" * 600 + b"other")
    out = call(tmp_path, "search", pattern="needle")
    assert "NOT FOUND" in out and "disk.img" in out and "over 1MB" in out and "s.bin" not in out
    assert "over 1MB" not in call(tmp_path, "search", pattern="other")


@pytest.mark.parametrize("kw,want", [
    (dict(pattern="[id].tsx"), ["ap/[id].tsx", "ap/i.tsx"]), (dict(pattern="[slug]/*.tsx"), ["ap/[slug]/page.tsx"]),
    (dict(pattern="/workspace/ap/[slug]/page.tsx"), ["ap/[slug]/page.tsx"]),
    (dict(pattern="a{1,2}.txt"), ["a1.txt", "a{1,2}.txt"]), (dict(pattern="[slug]/[0-9].{ts,js}"), ["ap/[slug]/7.ts"]),
    (dict(pattern="**/[slug]/**"), ["ap/[slug]/7.ts", "ap/[slug]/page.tsx"])])
def test_brackets_and_braces_can_be_the_name(tmp_path, kw, want):
    """Fails where `[slug]` (a folder of Next.js) is only a set of letters."""
    for n in ("ap/[slug]/page.tsx", "ap/[slug]/7.ts", "ap/[id].tsx", "ap/i.tsx", "ap/x.tsx", "a{1,2}.txt", "a1.txt"):
        put(tmp_path, n, "x")
    out = call(tmp_path, "find", **kw)
    assert sorted(x[len("/workspace/"):] for x in out.split("\n") if x.startswith("/")) == want, out


def test_a_section_without_text_is_not_read(tmp_path):
    """Fails where a section shown as "[… bytes of binary data, no text]" counts as read."""
    p = put(tmp_path, "b.txt", b"text line\n" * 1000 + bytes(range(256)) * 80 + b"\0" * 30000)
    FS._READ.clear()
    for page in range(3, 7):
        assert "no text]" in call(tmp_path, "read_chunked", path="b.txt", page=page, chunk_size=10000)
    assert FS.read_coverage(p.resolve()) == 0
    call(tmp_path, "read_chunked", path="b.txt", page=1, chunk_size=10000)
    assert FS.read_coverage(p.resolve()) > 0


@pytest.mark.parametrize("enc", ["utf-16", "utf-16-be"])
def test_one_answer_for_a_utf16_file(tmp_path, enc):
    """Fails where UTF-8 is written into it, or where it is "binary" though every read shows its text."""
    data = (b"\xfe\xff" if enc == "utf-16-be" else b"") + "Κως ΑΒΓ\nδύο\n".encode(enc)
    p = put(tmp_path, "u.txt", data)
    outs = {o.split(" (This call's")[0] for o in (
        call(tmp_path, "append", path="u.txt", content="x\n"),
        call(tmp_path, "replace", path="u.txt", content="δύο", replace_with="x"),
        call(tmp_path, "edit", path="u.txt", old_string="δύο", new_string="x"))}
    assert len(outs) == 1 and p.read_bytes() == data, outs
    out = outs.pop()
    assert "UTF-16" in out and "binary" not in out and result_is_failure(out)
    subprocess.run(["sh", "-c", out.split("`")[1].replace("/tmp/u8", str(tmp_path / "u8"))], cwd=tmp_path,
                   check=True, timeout=10)
    assert p.read_text(encoding="utf-8") == "Κως ΑΒΓ\nδύο\n"


@needs_rg
def test_an_empty_answer_names_the_files_it_left_out(tmp_path):
    """Fails where "NOT FOUND … did not fail" covers a git-ignored file or one with a NUL byte."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    put(tmp_path, ".gitignore", "data/\n")
    put(tmp_path, "data/x.csv", "needle_a\n")
    put(tmp_path, "nul.txt", b"line\n" * 5 + b"\0\nneedle_n\n")
    out = call(tmp_path, "search", pattern="needle_a")
    assert "No matches found" not in out and "/workspace/data/x.csv" in out
    assert "/workspace/nul.txt" in call(tmp_path, "search", pattern="needle_n")
    assert "7:needle_n" in call(tmp_path, "search", path="nul.txt", pattern="needle_n")
    gone = call(tmp_path, "search", pattern="needle_z")
    assert gone.startswith("Report: No matches found") and gone.endswith("did not fail.)")


@needs_rg
def test_a_pdf_is_not_reported_as_searched(tmp_path):
    """Fails where a PDF that holds the word answers "NOT FOUND"."""
    put(tmp_path, "r.pdf", b"%PDF-1.7\n\x00\x01")
    out = call(tmp_path, "search", path="r.pdf", pattern="Elena")
    assert "NOT searched" in out and "read_chunked" in out


@needs_rg
def test_an_accent_cannot_match_in_a_file_that_is_not_utf8(tmp_path):
    put(tmp_path, "l.csv", "Müller;40\n".encode("cp1252"))
    assert "is not UTF-8" in call(tmp_path, "search", path="l.csv", pattern="Müller")
    assert "UTF-8" not in call(tmp_path, "search", path="l.csv", pattern="Miller")


@needs_rg
def test_a_pattern_over_two_lines(tmp_path):
    """Fails where a line break in the pattern is a failed search."""
    put(tmp_path, "m.py", CODE)
    assert "m.py:4:" in call(tmp_path, "search", pattern='print(f(3))\ncost')


@pytest.mark.parametrize("op,line", [("search", "/workspace/a.txt:1:needle\n"), ("find", "/workspace/a.txt\n")])
def test_a_stopped_command_is_not_a_complete_answer(tmp_path, op, line):
    """Fails where exit 124 returns the partial hits as all of them, or nothing as "not found"."""
    out = call(tmp_path, op, pattern="needle", sm=Sandbox(tmp_path, lambda c: (line, 124)))
    assert line.strip() in out and "INCOMPLETE" in out
    empty = "[SYSTEM ERROR]: Process failed (Exit 124) with no output."
    out = call(tmp_path, op, pattern="needle", sm=Sandbox(tmp_path, lambda c: (empty, 124)))
    assert out.startswith("Error:") and "NOT known" in out


@pytest.mark.parametrize("op", ["search", "find"])
def test_no_sandbox_and_a_broken_one_are_failures_in_words(tmp_path, op):
    """Fails where the answer is "'NoneType' object has no attribute 'execute'", or a fault reads as a result."""
    out = call(tmp_path, op, pattern="x", sm=None)
    assert out.startswith("Error:") and "NoneType" not in out
    out = call(tmp_path, op, pattern="x", sm=Sandbox(tmp_path, lambda c: ("[SANDBOX INFRA ERROR] daemon gone", 1)))
    assert result_is_failure(out) and "daemon gone" in out


# ── find ─────────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def tree(tmp_path):
    for n in (".github/workflows/ci.yml", ".env", "node_modules/lib/index.js", "src/a.ts", "src/deep/b.ts",
              "src/deep/c.tsx", "top.ts", "app/src/z.ts", ".git/config", "a[1].txt", "new\nline.md"):
        put(tmp_path, n, "x\n")
    return tmp_path


def names(out):
    return {x.replace("/workspace/", "") for x in out.splitlines() if x.startswith("/workspace/")}


@pytest.mark.parametrize("kw,want", [
    ({"path": ".github", "pattern": "*.yml"}, {".github/workflows/ci.yml"}),
    ({"pattern": ".env"}, {".env"}),
    ({"path": "node_modules/lib", "pattern": "*.js"}, {"node_modules/lib/index.js"}),
    ({"pattern": "src/*.ts"}, {"src/a.ts"}),
    ({"path": "src/*.ts"}, {"src/a.ts"}),
    ({"pattern": "deep/*.ts"}, {"src/deep/b.ts"}),
    ({"pattern": "**/*.ts"}, {"top.ts", "src/a.ts", "src/deep/b.ts", "app/src/z.ts"}),
    ({"pattern": "src/**/*.ts"}, {"src/a.ts", "src/deep/b.ts"}),
    ({"pattern": "/workspace/src/*.ts"}, {"src/a.ts"}),
    ({"pattern": "*.{ts,tsx}", "path": "src/deep"}, {"src/deep/b.ts", "src/deep/c.tsx"}),
    ({"pattern": ".github/**/*.yml"}, {".github/workflows/ci.yml"}),
    ({"pattern": "node_modules/**/*.js"}, {"node_modules/lib/index.js"}),
    ({"pattern": "*.ts", "path": "src/a.ts"}, {"src/a.ts"}),
    ({"pattern": "src/"}, {"src/a.ts", "src/deep/b.ts", "src/deep/c.tsx"}),
    ({"pattern": "[st]*/?.ts"}, {"src/a.ts"}),
])
def test_find_finds_what_is_there(tree, kw, want):
    """Fails where a hidden folder that was named, a dot pattern or a pattern with a folder finds nothing."""
    out = call(tree, "find", **kw)
    assert names(out) == want, out


def test_find_says_what_it_left_out(tree):
    """Fails where `*.js` in a project with node_modules, or a hidden-only hit, reads as the whole truth; and where
    a complete answer carries a note."""
    put(tree, "main.js", "x")
    out = call(tree, "find", pattern="*.js")
    assert names(out) == {"main.js"} and "node_modules was not looked into" in out
    out = call(tree, "find", pattern="*.yml")
    assert ".github/workflows/ci.yml" in out and "leaves out" in out
    assert "[" not in call(tree, "find", path="src", pattern="*.ts")
    assert "leaves out" not in call(tree, "find", pattern=".env")
    assert call(tree, "find", pattern="*.zig") == "Report: No files found matching that pattern."
    assert "new\nline.md" in call(tree, "find", pattern="*.md")


def test_find_on_a_missing_folder_is_a_failure(tree):
    """Fails where find's own "No such file or directory" is the answer."""
    assert result_is_failure(call(tree, "find", path="nope", pattern="*.ts"))


def test_find_counts_past_the_hundred_it_shows(tmp_path):
    for i in range(130):
        put(tmp_path, f"f{i:03d}.txt", "")
    out = call(tmp_path, "find", pattern="*.txt")
    assert len(names(out)) == 100 and "130 match" in out


# ── lines ────────────────────────────────────────────────────────────────────────────────────────────────────────

@needs_rg
def test_one_rule_for_what_a_line_is(tmp_path):
    """Fails where search says line 3 and a read of line 3 shows the progress bar."""
    bar = b"".join(b"Downloading %3d%%\r" % i for i in range(101))
    put(tmp_path, "p.log", bar + b"\nstep\x0cone\xe2\x80\xa8two\r\nTraceback here\n")
    assert call(tmp_path, "search", path="p.log", pattern="Traceback").startswith("3:")
    assert "3\tTraceback here" in call(tmp_path, "read", path="p.log", start_line=3, end_line=3)
    assert call(tmp_path, "inspect", path="p.log", lines=3).split("\n")[2] == "Traceback here"
    assert "only 3 lines" in call(tmp_path, "read", path="p.log", start_line=9)
    put(tmp_path, "m.py", b"a = '''x\ry'''\n\x0c\ndef later():\n    pass\n")
    put(tmp_path, "m.js", b"// 1%\r2%\r\x0c\nfunction later() {\n}\n")
    assert re.search(r"(?m)^ +3 +function", call(tmp_path, "outline", path="m.py"))
    assert re.search(r"(?m)^ +2 +function", call(tmp_path, "outline", path="m.js"))
    out = call(tmp_path, "symbols", name="later")
    assert "m.py:3" in out and "m.js:2" in out


def test_split_lines_and_the_reader_agree(tmp_path):
    """Fails where the streamed reader loses or invents a line at a block border."""
    rnd = random.Random(5)
    for _ in range(300):
        text = "".join(rnd.choice(["a", "bb", "\n", "\r", "\r\n", "é", "\x0c"]) for _ in range(rnd.randrange(30)))
        p = put(tmp_path, "t", text)
        want = TL.split_lines(p.read_bytes().decode())
        with open(p, "rb") as f:
            src = TL.LineSource(f)
            src._fill = lambda n=0, fill=src._fill: fill(3)          # blocks of 3 bytes
            first = rnd.randrange(1, len(want) + 3)
            got, _cut = FS._take_lines(src, first, 10 ** 6, 10 ** 6)
            assert got == want[first - 1:] and (got or src.lines_seen == len(want)), (text, first)


def test_an_ordinary_range_has_no_extra_line(tmp_path):
    """Fails where a range that ends with the file names a next line that does not exist."""
    put(tmp_path, "l.txt", "".join(f"row {i}\n" for i in range(1, 2001)))
    assert call(tmp_path, "read", path="l.txt", start_line=1).endswith("2000\trow 2000")
    assert call(tmp_path, "read", path="l.txt", start_line=5, end_line=6) == (
        "--- l.txt (lines 5-6) ---\n5\trow 5\n6\trow 6")
    put(tmp_path, "l.txt", "x\n" * 2001)
    assert "start_line=2001 for more" in call(tmp_path, "read", path="l.txt", start_line=1)


# ── memory ───────────────────────────────────────────────────────────────────────────────────────────────────────

def peak(fn):
    tracemalloc.start()
    try:
        out = fn()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("kw", [
    {"op": "read", "start_line": 1, "end_line": 1}, {"op": "read", "start_line": 1},
    {"op": "inspect", "lines": 1}, {"op": "inspect", "lines": 10 ** 6},
    {"op": "read_chunked", "page": 3}])
def test_no_read_holds_a_long_line(tmp_path, kw):
    """Fails where one 200 MB line comes into memory, or into the answer, whole."""
    p = put(tmp_path, "one.json", b'{"a":[' + b"1234567," * 2000)       # (the head is text)
    with open(p, "ab") as f:
        f.truncate(200 * 1024 * 1024)
    out, mem = peak(lambda: call(tmp_path, kw["op"], path="one.json", **{k: v for k, v in kw.items() if k != "op"}))
    assert mem < 12 * 1024 * 1024 and len(out) < 200_000 and "binary, so no text" not in out
    assert "start_line=2" not in out


def test_many_lines_are_capped_with_the_next_one_named(tmp_path):
    put(tmp_path, "big.log", "a line of the log\n" * 50_000)
    out = call(tmp_path, "inspect", path="big.log", lines=1_000_000)
    n = int(re.search(r"after line (\d+)", out).group(1))
    assert len(out) < 100_000 and f"start_line={n + 1}" in out


def test_the_true_length_of_a_cut_line(tmp_path):
    put(tmp_path, "w.txt", "é" * 100_000 + "\nlast\n")
    out = call(tmp_path, "read", path="w.txt", start_line=1)
    assert "200,001 bytes" in out and "start_line=2 for more" in out and "\ufffd" not in out


def test_long_runs_of_nul_are_counted_not_sent(tmp_path):
    """Fails where a sparse log fills the context with NUL characters."""
    p = put(tmp_path, "s.txt", b"hello world\n" * 1000)
    with open(p, "ab") as f:
        f.truncate(3_000_000)
    assert "\x00" not in call(tmp_path, "read", path="s.txt", start_line=1000, end_line=1002)
    out = call(tmp_path, "read", path="s.txt", start_line=1001)
    assert "NUL bytes]" in out and "2,988,000 bytes" in out and "\x00" not in out
    assert "NUL bytes, no text" in call(tmp_path, "read_chunked", path="s.txt", page=20)


def test_the_file_work_is_not_on_the_event_loop(tmp_path, monkeypatch):
    """Fails where a read, a binary check, a coverage count or the look for a missing name blocks the loop."""
    put(tmp_path, "a.txt", "x\n" * 10)
    put(tmp_path, "a.py", "def f():\n    pass\n")
    loop_thread, on_loop = threading.get_ident(), []
    from ghost_agent.utils import host_paths
    for mod, name in ((FS, "_read_head"), (FS, "_open_pinned"), (FS, "_missing_file_message"),
                      (FS, "_line_ranges_coverage"), (FS, "_mark_read"), (host_paths, "read_capped"),
                      (host_paths, "read_agent_path")):
        def spy(*a, _f=getattr(mod, name), _n=name, **k):
            if threading.get_ident() == loop_thread:
                on_loop.append(_n)
            return _f(*a, **k)
        monkeypatch.setattr(mod, name, spy)
    for op, kw in (("read", {}), ("read", {"start_line": 2}), ("read_chunked", {}), ("inspect", {}), ("outline", {}),
                   ("search", {"pattern": "x"})):
        call(tmp_path, op, path="a.txt", sm=Sandbox(tmp_path, lambda c: ("1:x\n", 0)), **kw)
        call(tmp_path, op, path="sub/none.txt", sm=Sandbox(tmp_path, lambda c: ("", 1)), **kw)
    assert on_loop == []


# ── encodings, binaries ──────────────────────────────────────────────────────────────────────────────────────────

def test_bytes_that_are_not_utf8_are_shown_as_such(tmp_path):
    """Fails where a Windows-1252 file comes back as `Mller;40` and "the whole file"."""
    put(tmp_path, "l.csv", "name;amount\nMüller;40\nJosé;50€\n".encode("cp1252"))
    out = call(tmp_path, "read_chunked", path="l.csv")
    assert "M\ufffdller;40" in out and "Jos\ufffd;50\ufffd" in out


@pytest.mark.parametrize("enc", ["utf-8", "utf-16", "cp1252"])
def test_sections_put_together_are_the_file(tmp_path, enc):
    """Fails where a section border drops or damages a character."""
    text = "".join(f"{i} Müller€ {'' if enc == 'cp1252' else '😀 '}" for i in range(600))
    raw = put(tmp_path, "t.txt", text.encode(enc)).read_bytes()
    n, got, step = 1, "", 1001 - 200
    for page in range(1, 60):
        out = call(tmp_path, "read_chunked", path="t.txt", page=page, chunk_size=1001)
        n = int(re.search(r"of (\d+)\]", out).group(1))
        body = out.split("] ---\n\n", 1)[1].rsplit("\n\n--- [", 1)[0]
        assert enc == "cp1252" or "\ufffd" not in body
        at = 0 if page == 1 else got.rfind(body[:60])
        if enc != "cp1252":
            assert at >= 0, page
            got = got[:at] + body
        else:
            assert body == raw[(page - 1) * step:(page - 1) * step + 1001].decode("utf-8", "replace")
        if page == n:
            break
    assert n > 5 and (enc == "cp1252" or got == text)


@pytest.mark.parametrize("data", [b"PK\x03\x04" + bytes(range(256)) * 20, b"SQLite format 3\x00" + b"\x01\x02" * 900,
                                  b"\xff\xfe" + b"\x00\x00" * 200, b"\xff\xfea\x00\x00\xdc" * 9])
def test_every_read_refuses_a_binary(tmp_path, data):
    """Fails where a zip comes back page by page as text."""
    put(tmp_path, "b.dat", data)
    for op in ("read", "read_chunked", "outline"):
        assert result_is_failure(call(tmp_path, op, path="b.dat")), op
    assert "binary" in call(tmp_path, "inspect", path="b.dat")


@needs_rg
def test_utf16_and_coloured_logs_are_text(tmp_path):
    """Fails where a UTF-16 export or a log with colours is "a binary file, use vision_analysis"."""
    put(tmp_path, "u.py", "# Elena pays 40\ndef kos():\n    pass\n".encode("utf-16"))
    for op, kw in (("read", {}), ("read", {"start_line": 1}), ("read_chunked", {}), ("inspect", {})):
        assert "Elena pays 40" in call(tmp_path, op, path="u.py", **kw), op
    assert "kos" in call(tmp_path, "outline", path="u.py")
    assert "1:" in call(tmp_path, "search", path="u.py", pattern="Elena")
    put(tmp_path, "c.log", "\x1b[32m.\x1b[0m" * 300 + "\nPASS\n")
    assert "PASS" in call(tmp_path, "read", path="c.log")


def test_inspect_keeps_indentation_and_names_an_empty_file(tmp_path):
    put(tmp_path, "a.py", "class A:\n    def f(self):\n        return 1\n")
    assert call(tmp_path, "inspect", path="a.py") == "class A:\n    def f(self):\n        return 1"
    put(tmp_path, "e.txt", "")
    assert "empty" in call(tmp_path, "inspect", path="e.txt")


def test_inspect_is_charged_to_the_read_budget(tmp_path):
    put(tmp_path, "a.txt", "0123456789\n" * 100)
    budget = FS.ReadBudget(10_000)
    call(tmp_path, "inspect", path="a.txt", lines=50, read_budget=budget)
    assert budget.spent >= 500


# ── sections and PDFs ────────────────────────────────────────────────────────────────────────────────────────────

def test_the_last_section_does_not_claim_the_others_were_read(tmp_path):
    put(tmp_path, "l.txt", "row\n" * 5000)
    out = call(tmp_path, "read_chunked", path="l.txt", page=2, chunk_size=12000)
    assert "LAST section" in out and "whole" not in out


def test_only_the_section_that_was_served_counts_as_read(tmp_path):
    """Fails where a file of one section, asked for as page 9 and served whole, counts as not read."""
    from ghost_agent.utils.logging import request_id_context
    p = put(Path(os.path.realpath(tmp_path)), "l.txt", "row\n" * 50)
    tok = request_id_context.set("req-5bb-sec")
    try:
        call(tmp_path, "read_chunked", path="l.txt", page=9)
        assert FS.read_coverage(p) == 1.0
    finally:
        request_id_context.reset(tok)


def test_pdfs_say_what_they_are(tmp_path):
    """Fails where a scan is a blank page, a locked PDF is the text "document closed or encrypted", and a page cut at
    the largest chunk advises a larger one."""
    pymupdf = pytest.importorskip("pymupdf")

    def pdf(name, text, **k):
        d = pymupdf.open()
        page = d.new_page(width=600, height=8000)
        for i, line in enumerate(text.splitlines()):
            page.insert_text((10, 10 + i * 8), line, fontsize=4)
        d.save(str(tmp_path / name), **k)
        d.close()
    pdf("scan.pdf", "")
    assert "extract_text_pdf" in call(tmp_path, "read_chunked", path="scan.pdf")
    pdf("lock.pdf", "secret", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    out = call(tmp_path, "read_chunked", path="lock.pdf")
    assert result_is_failure(out) and "password" in out
    pdf("dense.pdf", ("x" * 150 + "\n") * 700)
    assert "raise chunk_size" in call(tmp_path, "read_chunked", path="dense.pdf", chunk_size=2000, ctx=8192)
    out = call(tmp_path, "read_chunked", path="dense.pdf", chunk_size=10 ** 6, ctx=8192)
    assert "raise chunk_size" not in out and "pdftotext -f 1 -l 1 '/workspace/dense.pdf'" in out
    pdf("plain.pdf", "Elena pays 40")
    shutil.copy(tmp_path / "plain.pdf", tmp_path / "noext")
    assert "Elena pays 40" in call(tmp_path, "read_chunked", path="noext")


# ── the listing ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_listing_names_what_it_leaves_out(tmp_path):
    """Fails where an empty folder, a link to a folder or node_modules is missing without a word."""
    put(tmp_path, "src/a.py", "x = 1\n")
    plain = call(tmp_path, "list_files")
    assert "Not listed" not in plain
    put(tmp_path, "node_modules/x/i.js", "")
    (tmp_path / "blank").mkdir()
    os.symlink("src", tmp_path / "rel")
    os.symlink("/workspace/src", tmp_path / "abs")
    put(tmp_path, "dots/.x", "")
    out = call(tmp_path, "list_files").split("[Not listed")[1]
    for what in ("node_modules/", "empty folders: blank/", "links to folders: abs, rel", "only hidden files: dots/"):
        assert what in out, out
    assert "hidden: dots/.x" in call(tmp_path, "list_files", path="dots")


# ── names, links, places ─────────────────────────────────────────────────────────────────────────────────────────

def test_a_link_made_in_the_container_opens(tmp_path):
    """Fails where `ln -s /workspace/x` made by a command is "outside sandbox" for every read."""
    put(tmp_path, "d/a b.txt", "Elena\n")
    os.symlink("/workspace/d/a b.txt", tmp_path / "file")
    os.symlink("/workspace/d", tmp_path / "dir")
    os.symlink("/workspace/dir/../file", tmp_path / "chain")
    for name in ("file", "dir/a b.txt", "chain"):
        for op in ("read", "read_chunked", "inspect"):
            assert "Elena" in call(tmp_path, op, path=name), (op, name)


@pytest.mark.parametrize("target", ["/etc/hosts", "/workspace/../etc/hosts", "/workspace/../../etc/hosts",
                                    "/workspacex/a", "../secret.txt", "/workspace/up/secret.txt"])
def test_a_link_out_of_the_sandbox_stays_shut(tmp_path, target):
    box = tmp_path / "box"
    box.mkdir()
    put(tmp_path, "secret.txt", "SECRET\n")
    os.symlink("..", box / "up")
    os.symlink(target, box / "ln")
    out = call(box, "read", path="ln")
    assert out.startswith("Security Error") and "SECRET" not in out


def test_the_link_walk_agrees_with_the_real_one(tmp_path):
    """The container's reading of links, against `realpath` on the same tree with its absolute links re-rooted.
    Fails where a chain, a loop or a `..` after a link ends elsewhere (inside or out)."""
    rnd, base = random.Random(7), Path(os.path.realpath(tmp_path))
    names_ = ["a", "b", "c", "d"]
    seen = {"in": 0, "out": 0, "loop": 0}
    for t in range(60):
        ours, real = base / f"o{t}" / "box", base / f"r{t}" / "box"
        ours.mkdir(parents=True), real.mkdir(parents=True)
        for _ in range(9):
            rel = "/".join(rnd.choice(names_) for _ in range(rnd.randint(1, 2)))
            kind = rnd.random()
            tail = "/".join(rnd.choice(names_ + ["..", "."]) for _ in range(rnd.randint(1, 3)))
            at = Path(os.path.realpath((real / rel).parent))
            if not at.is_relative_to(real):
                continue                 # nothing is made beside the box: the container has no such place
            for root in (ours, real):
                p = root / at.relative_to(real) / rel.rsplit("/", 1)[-1]      # (this machine cannot walk `ours`)
                try:
                    if kind < 0.35:
                        p.mkdir()
                    elif kind < 0.45:
                        p.write_text("x")
                    elif kind < 0.75:
                        os.symlink(("/workspace/" if root is ours else f"{root}/") + tail, p)
                    else:
                        os.symlink(tail, p)
                except OSError:
                    pass
        for _ in range(60):
            rel = "/".join(rnd.choice(names_ + [".."]) for _ in range(rnd.randint(1, 5)))
            try:
                want = HP.resolve_path(real / rel)
            except RuntimeError:
                want = None
            try:
                got = HP.resolve_in_sandbox(ours / rel, ours)
            except RuntimeError:
                got = None
            if want is None or got is None:
                assert got is want, (t, rel, got, want)
                seen["loop"] += 1
                continue
            inside = want == real or real in want.parents
            assert (got == ours or ours in got.parents) == inside == HP.within_sandbox(got, ours), (t, rel, got, want)
            if inside:
                assert got.relative_to(ours) == want.relative_to(real), (t, rel)
            seen["in" if inside else "out"] += 1
    assert min(seen.values()) > 50, seen


@pytest.mark.parametrize("op", ["read", "read_chunked", "inspect", "outline", "list_files", "search", "find"])
def test_a_link_to_itself_is_an_answer(tmp_path, op):
    """Fails where a loop raises out of the tool (`outline` did)."""
    os.symlink("l2", tmp_path / "l1")
    os.symlink("l1", tmp_path / "l2")
    out = call(tmp_path, op, path="l1", pattern="x")
    assert result_is_failure(out) and "leads back to itself" in out and str(tmp_path) not in out


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_an_error_does_not_carry_the_path_of_this_machine(tmp_path):
    p = put(tmp_path, "shut/a.txt", "x")
    p.parent.chmod(0)
    try:
        for op in ("read", "read_chunked", "inspect", "search"):
            out = call(tmp_path, op, path="shut/a.txt", pattern="x")
            assert result_is_failure(out) and str(tmp_path) not in out, out
    finally:
        p.parent.chmod(0o755)


def test_a_name_with_an_outer_space_opens(tmp_path):
    """Fails where the listing shows ` lead.txt` and every call on it answers "does not exist"."""
    put(tmp_path, " lead.txt", "lead\n")
    put(tmp_path, "trail.txt ", "trail\n")
    put(tmp_path, "plain.txt", "plain\n")
    assert "lead" in call(tmp_path, "read", path=" lead.txt").split("\n", 1)[1]
    assert "trail" in call(tmp_path, "read", path="trail.txt ").split("\n", 1)[1]
    assert "plain" in call(tmp_path, "read", path=" plain.txt ").split("\n", 1)[1]
    assert call(tmp_path, "read", path=" ../x ").startswith("Security Error")


def test_a_home_path_is_named_as_one(tmp_path, monkeypatch):
    """Fails where `~/x.txt` is "does not exist here, CREATE it", and where the sandbox spelled as this machine does
    is "on the user's own computer"."""
    monkeypatch.setenv("HOME", "/nowhere/home")
    for op in ("read", "search", "find"):
        out = call(tmp_path, op, path="~/x.txt", pattern="x")
        assert "home folder" in out and "CREATE" not in out and "nowhere" not in out, out
    out = FS.outside_workspace_message(f"{tmp_path}/gone.txt", tmp_path)
    assert out == ""


def test_the_root_copy_is_served_with_its_note(tmp_path):
    """Fails where `outline` does not find a file the other reads serve, and `read_chunked` does not say whose it is."""
    scope = Path(os.path.realpath(tmp_path)) / "projects" / "0123456789ab"
    scope.mkdir(parents=True)
    put(tmp_path, "clone/r.py", "def a():\n    return 1\n")
    for op in ("read_chunked", "inspect", "outline"):
        out = call(tmp_path, op, scope=scope, path="clone/r.py")
        assert "/workspace/clone/r.py" in out and "NOTE" in out and "a()" in out, op


def test_a_missing_name_does_not_walk_a_huge_tree(tmp_path, monkeypatch):
    """Fails where 30,000 folders without a file are all listed, and where "EMPTY" is said of a tree not seen."""
    monkeypatch.setattr(FS, "_HINT_SCAN_MAX", 40)
    for i in range(12):
        for j in range(12):
            (tmp_path / f"d{i}" / f"e{j}").mkdir(parents=True)
    from ghost_agent.utils import host_paths
    walked = []
    real = host_paths.walk_in_sandbox

    def spy(*a, **k):
        for x in real(*a, **k):
            walked.append(x[0])
            yield x
    monkeypatch.setattr(host_paths, "walk_in_sandbox", spy)
    out = FS._missing_file_message("nope.txt", tmp_path)
    assert "EMPTY" not in out and len(walked) < 60


def test_symbols_name_what_was_not_looked_into(tmp_path, monkeypatch):
    """Fails where a definition in dist/, or past the first 2 MB of a file, is "not found in this project"."""
    put(tmp_path, "dist/x.js", "function hidden() {\n}\n")
    monkeypatch.setattr(OL, "INDEX_FILE_CAP", 100)
    put(tmp_path, "big.py", "x = 1\n" * 40 + "def late():\n    pass\n")
    out = call(tmp_path, "symbols", name="late")
    assert "dist/" in out and "big.py" in out
    put(tmp_path, "s.py", "def here():\n    pass\n")
    assert "Not looked into" not in call(tmp_path, "symbols", name="here")


# ── downloads ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_download_is_readable_by_others(tmp_path):
    """Fails where a downloaded page has mode 0600 and a server in the container cannot serve it."""
    async def body():
        yield b"<h1>Kos</h1>"
    root = Path(os.path.realpath(tmp_path))
    asyncio.run(FS._save_download_stream(root / "p.html", body(), root=root))
    assert stat.S_IMODE((root / "p.html").stat().st_mode) == 0o644


def test_no_carriage_return_sticks_to_a_name_or_a_line():
    """Fails where ripgrep 13 with --crlf answers "o.txt\\r": the model copies a name that does not exist."""
    box = SimpleNamespace(execute=lambda cmd, timeout=0: ("/workspace/o.txt\r\n/workspace/a.py:1:x\r\n", 0))
    assert FS._timed_run(box, "rg", 5) == ("/workspace/o.txt\n/workspace/a.py:1:x\n", 0, "")
