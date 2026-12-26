#!/usr/bin/env python3
"""Find paths under one person's home folder in the tree (§5AL).

    python scripts/check_home_paths.py        # lists them, exit 1 when there are any

The tree is published and runs on other people's hosts, so a path that starts with a real home folder is right on
one computer only. Code takes such a path from `~`, from its own place in the checkout, or from a setting. Examples
in comments, docs and test data use one of the made-up names in PLACEHOLDERS: a new name is either a real one or
belongs in that list. tests/test_5al_no_home_paths.py runs this over the tree.
"""
import plistlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: made-up users for examples and test data (never a real account)
PLACEHOLDERS = frozenset({"x", "u", "v", "me", "user", "someone", "alice", "elena", "Data", "Shared"})
#: /Users/<name>, /home/<name>, also written with JSON's `\\/` or Windows' backslash
HOME_PATH = re.compile(r"(?:/|\\/|\\)(?:Users|home)(?:/|\\/|\\)([A-Za-z0-9_][A-Za-z0-9_.-]*)")
#: the form a path takes in some tools' folder names: -Users-<name>-Data-...
DASHED = re.compile(r"-Users-([A-Za-z0-9_]+)-")
FOLDERS = ("src", "interface", "scripts", "tests", "bin", "docs", "sandbox")


def files(root=ROOT):
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, timeout=60)
        names = [n for n in out.stdout.decode("utf-8", "replace").split("\0") if n] if out.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        names = []
    if names:
        return [root / n for n in names]
    # A copy of the tree without its git folder: walk it. Hidden files (a worktree's `.git` names its home, a
    # private `.env`) and build folders are not part of the published tree.
    def published(p):
        rel = p.relative_to(root).parts
        return p.is_file() and not any(part.startswith(".") or part in ("build", "__pycache__", "node_modules")
                                       for part in rel)
    found = [p for d in FOLDERS if (root / d).is_dir() for p in (root / d).rglob("*") if published(p)]
    return found + [p for p in root.iterdir() if published(p)]


def hits(text):
    found = set()
    for m in HOME_PATH.finditer(text):
        name = m.group(1).rstrip(".-")              # "/Users/elena." ends a sentence
        if name and name not in PLACEHOLDERS:
            found.add(m.group(0)[:m.start(1) - m.start(0)] + name)
    found.update(m.group(0) for m in DASHED.finditer(text) if m.group(1) not in PLACEHOLDERS)
    return sorted(found)



def scan(root=ROOT):
    """Every finding as "<file>: <path>", for the text files of the tree at `root`."""
    bad = []
    for path in files(root):
        if "__pycache__" in path.parts or not path.is_file() or path.stat().st_size > 20_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue                       # a picture, a model file
        bad.extend(f"{path.relative_to(root)}: {hit}" for hit in hits(text))
    return bad


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def launchd_templates(root=ROOT):
    """(problems, templates): launchd expands neither `~` nor $HOME, so a launchd file in the tree cannot derive a
    path. It must carry __HOME__ and __USER__ for the install line to fill in. Read as launchd reads it (the
    values, not the text), so a comment cannot satisfy this."""
    problems, templates = [], 0
    for path in sorted((root / "interface").rglob("*.plist")):
        try:
            job = plistlib.loads(path.read_bytes())
        except Exception as e:                                   # noqa: BLE001 — any unreadable file is a finding
            problems.append(f"{path.relative_to(root)}: not a property list ({type(e).__name__})")
            continue
        values = list(_strings(job))
        problems += [f"{path.relative_to(root)}: {v}" for v in values if v.startswith(("/Users/", "/home/"))]
        if isinstance(job, dict) and "UserName" in job and job["UserName"] != "__USER__":
            problems.append(f"{path.relative_to(root)}: UserName {job['UserName']}")
        templates += any(v.startswith("__HOME__") for v in values)
    return problems, templates


if __name__ == "__main__":
    found = scan() + launchd_templates()[0]
    print("\n".join(found) if found else "no path under a real home folder")
    sys.exit(1 if found else 0)
