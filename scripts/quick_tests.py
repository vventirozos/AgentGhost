#!/usr/bin/env python3
"""The everyday test run: the test files that run what you changed, within a time limit.

    python scripts/quick_tests.py                  # changes since origin/main, committed or not
    python scripts/quick_tests.py --since HEAD~3   # another starting point
    python scripts/quick_tests.py --minutes 5      # more time (default 2)
    python scripts/quick_tests.py --list           # only say what it would run

It does not replace the full run before a deploy (`scripts/run_suite.py`): it says which related files it left out, and
the lint gate does not run.

How it picks. Every run of `run_suite.py` notes which functions each test file ran (`tests/suite_map_plugin.py`, kept in
``.suite_map.json.gz``, not in git). A change is read from the syntax tree, so a comment or a docstring is no change. For
a changed function: the test files that ran it. For a changed constant, import or class field: the test files that ran a
function which names it. For any other file (a page script, a document): the test files that name it. Rarely used code
counts more: a test file that is one of three to run a function comes before one of six hundred that pass through
`handle_chat`; among equals, the one that spends most of itself in the changed file comes first. Changed test files
always run, on top of the time limit."""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import re
import signal
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_suite  # noqa: E402

ROOT = run_suite.ROOT
CODE = ("src/", "interface/", "scripts/")
#: a change here can touch every test: only the full run answers
EVERYTHING = {"tests/conftest.py", "pytest.ini", "tests/helpers.py"}
WORKERS = 8


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def changed_files(since: str) -> list:
    new = git("ls-files", "--others", "--exclude-standard").splitlines()
    return sorted(set(git("diff", "--name-only", "--no-renames", since).splitlines()) | set(new))


def text_at(ref: str, path: str) -> str:
    done = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True)
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else ""


def text_now(path: str) -> str:
    p = ROOT / path
    return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""


def _bare(node) -> str:
    """The statement as code only: docstrings out, positions out."""
    for n in ast.walk(node):
        body = getattr(n, "body", None)
        if (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant)):
            n.body = body[1:] or [ast.Pass()]
    return ast.dump(node)


def _bound(node) -> list:
    """The names a statement outside functions binds (every branch of an ``if`` / ``try``)."""
    names = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.add(n.id)
        elif isinstance(n, ast.alias):
            names.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
    return sorted(names)


def parts(source: str) -> tuple:
    """({function: code}, {name bound outside functions: code}) of a Python file."""
    functions, names = defaultdict(str), defaultdict(str)

    def walk(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions[prefix + node.name] += _bare(node)
            elif isinstance(node, ast.ClassDef):
                names[node.name] += "".join(ast.dump(x) for x in node.bases + node.keywords + node.decorator_list)
                walk(node.body, f"{prefix}{node.name}.")
            else:
                code = _bare(node)
                for name in _bound(node) or [""]:
                    names[name] += code
    walk(ast.parse(source).body, "")
    return functions, names


def changed_parts(old: str, new: str) -> tuple:
    """(changed functions, changed names) between two versions of a file; None when one of them does not parse."""
    try:
        (f0, n0), (f1, n1) = parts(old), parts(new)
    except SyntaxError:
        return None
    diff = lambda a, b: {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}      # noqa: E731
    return diff(f0, f1), diff(n0, n1) - {""}


def functions_naming(names: set, path: str) -> set:
    """Functions whose code names one of ``names``, bound in ``path``: there, and in files that mention that module."""
    out = set()
    if not names:
        return out
    for top in CODE:
        for p in (ROOT / top).rglob("*.py"):
            source = p.read_text(encoding="utf-8", errors="replace")
            if not any(n in source for n in names) or (p != ROOT / path and Path(path).stem not in source):
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            rel = p.relative_to(ROOT).as_posix()

            def walk(body, prefix):
                for node in body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if any((isinstance(n, ast.Name) and n.id in names) or (isinstance(n, ast.Attribute) and n.attr in names)
                               or (isinstance(n, ast.alias) and n.name in names) for n in ast.walk(node)):
                            out.add(f"{rel}::{prefix}{node.name}")
                    elif isinstance(node, ast.ClassDef):
                        walk(node.body, f"{prefix}{node.name}.")
            walk(tree.body, "")
    return out


def score(files: list, since: str, ran: dict, texts: dict) -> tuple:
    """({test file: weight}, [reasons the full run is needed]). ``ran``: test file -> functions; ``texts``: -> source."""
    users = defaultdict(set)
    for t, functions in ran.items():
        for f in functions:
            users[f].add(t)
    weight, full = defaultdict(float), []

    def named(word, w, among=None):
        word = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)")
        hit = [t for t in (texts if among is None else among) if word.search(texts[t])]
        for t in hit:
            weight[t] += w / len(hit)

    for path in files:
        name = Path(path).name
        if path in EVERYTHING:
            full.append(f"{path} is shared by every test")
        if path in texts:                                       # a test file itself
            weight[path] += 1000
        elif path.startswith("tests/"):
            named(Path(path).stem, 5)
        elif path.endswith(".py") and path.startswith(CODE):
            got = changed_parts(text_at(since, path), text_now(path))
            if got is None:
                full.append(f"{path} does not parse")
                continue
            functions, names = got
            if not text_at(since, path):
                names = set()                                   # a new file: who uses it has changed too, or runs its functions
            inside = {t: sum(f.startswith(path + "::") for f in r) for t, r in ran.items()}
            about = [t for t in texts if inside.get(t) or Path(path).stem in texts[t]]
            for f in {f"{path}::{x}" for x in functions}:
                for t in users[f]:
                    weight[t] += (1 + 20 * inside[t] / len(ran[t])) / len(users[f])
                short = f.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
                if not (short.startswith("__") and short.endswith("__")):
                    named(short, 1, about)                      # a test that names the function is about it
            for f in functions_naming(names, path):
                for t in users[f]:
                    weight[t] += .5 / len(users[f])
            for n in (x for x in names if len(x) > 3):
                named(n, .5, about)
        else:
            named(name, 1)
            folder = Path(path).parent.name
            if path.startswith("interface/static/") and folder != "static":
                named(folder, 1)                                # the dashboard's tests open the page, not its scripts by name
    return dict(weight), full


def pick(weight: dict, times: dict, minutes: float) -> tuple:
    """(files to run, files left out), the heaviest first, while the workers' time lasts. A changed test file always runs."""
    room, run, out = minutes * 60 * WORKERS * .7, [], []        # .7: collection, and workers that wait for the last file
    for t in sorted(weight, key=lambda t: (-weight[t], times.get(t, 0), t)):
        cost = 0 if weight[t] >= 1000 else times.get(t, 5.0)
        if cost <= room:
            run.append(t)
            room -= cost
        else:
            out.append(t)
    return run, out


def run_tests(cmd: list, limit: float) -> int:
    """Its exit code; past ``limit`` seconds the run and its workers are stopped, and that is a failure (a change can make a test loop)."""
    env = dict(os.environ, PYTEST_ADDOPTS=(os.environ.get("PYTEST_ADDOPTS", "") + " -o faulthandler_timeout=60").strip())
    child = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True)      # its own group: the workers go with it
    try:
        return child.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        print(f"\nSTOPPED after {limit / 60:.1f} min: a test hangs. The stack above (\"Timeout\") shows where.")
        return 1
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass                                                # nothing of it is left
        child.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the tests of what you changed.")
    ap.add_argument("--since", default="", help="git revision to compare with (default: where this branch left origin/main)")
    ap.add_argument("--minutes", type=float, default=2.0, help="time to fill with related tests (default 2)")
    ap.add_argument("--list", action="store_true", help="say what would run, run nothing")
    a = ap.parse_args()
    since = git("rev-parse", "--verify", a.since + "^{commit}").strip() if a.since else git("merge-base", "HEAD", "origin/main").strip()
    files = changed_files(since)
    if not files:
        print(f"nothing changed since {since[:8]}: nothing to test (--since <revision> looks further back)")
        return 0
    try:
        ran = json.loads(gzip.decompress(run_suite._kept_file(run_suite.MAP).read_bytes()))
        ran = {t: [ran["functions"][i] for i in ids] for t, ids in ran["tests"].items()}
    except (OSError, ValueError, KeyError):
        ran = {}
        print("no record of what each test runs yet: picking by name only. One full run (scripts/run_suite.py) makes it.")
    try:
        times = json.loads(run_suite._times_file().read_text())
    except (OSError, ValueError):
        times = {}
    texts = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8", errors="replace")
             for p in (ROOT / "tests").glob("test_*.py")}
    weight, full = score(files, since, {t: f for t, f in ran.items() if t in texts}, texts)
    run, out = pick(weight, times, a.minutes)
    print(f"{len(files)} changed file(s) since {since[:8]}; {len(weight)} related test file(s), {len(run)} fit in {a.minutes:g} min")
    for t in run[:15] if not a.list else run:
        print(f"  {times.get(t, 0):6.1f} s  {t}")
    if len(run) > 15 and not a.list:
        print(f"  … and {len(run) - 15} more (--list shows all)")
    sys.stdout.flush()                                          # before the tests' own output, also into a file
    rc = 0
    if run and not a.list:
        slowest = max(times.get(t, 5.0) for t in run)           # an edited slow file runs on top of the limit
        rc = run_tests([sys.executable, str(ROOT / "scripts" / "run_suite.py"), "-n", str(min(WORKERS, len(run))), "--top", "5", *run],
                       limit=a.minutes * 60 * 2 + 60 + slowest * 1.5)
    if out:
        print(f"LEFT OUT for time: {len(out)} related file(s), about {sum(times.get(t, 5.0) for t in out) / WORKERS / 60:.0f} min more "
              f"(--minutes N), first: {', '.join(Path(t).name for t in out[:4])}")
    for why in full:
        print(f"NEEDS THE FULL RUN: {why}")
    if not run:
        print("no test file is related to this change")
    return rc


if __name__ == "__main__":
    sys.exit(main())
