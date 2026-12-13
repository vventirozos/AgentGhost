"""§4XO (repeat run, req d5e1ad51) — a run whose argument the script does not know.

The owner turn ran `python3 tests/check_page.py http://localhost:8100`. The script reads ``sys.argv[1]`` as a
suite name (``all``, ``sky``, ``terrain`` …) and fell back to ``noise`` for any other word, so 4 noise checks ran;
exit 0, and the reply said "just ran it … all suites pass". The thinking called the output "odd" and had nothing
to act on. This module gives it the fact, in the run's own result: the script compares its first argument with
these names, and the one given is none of them — the run took its fallback.

Read-only and advisory: a script it cannot read or parse, or one that does not read a name from ``sys.argv[1]``,
notes nothing.
"""
from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import List, Optional

_PY_RE = re.compile(r"^(?:.*/)?python(?:\d+(?:\.\d+)*)?$")
_SEG_SPLIT_RE = re.compile(r"\|\||&&|[;|\n]")
#: `feature = sys.argv[1]`, `feature = (sys.argv[1] if len(sys.argv) > 1 else "noise")`
_ARGV1_RE = re.compile(r"^[ \t]*(\w+)\s*=\s*\(?\s*sys\.argv\[1\]", re.M)
_MAX_SCRIPT = 400_000


def _names(src: str, var: str) -> List[str]:
    v = re.escape(var)
    out: List[str] = []
    for m in re.finditer(rf"\b{v}\s*==\s*['\"]([^'\"\n]{{1,40}})['\"]|['\"]([^'\"\n]{{1,40}})['\"]\s*==\s*{v}\b", src):
        out.append(m.group(1) or m.group(2))
    for m in re.finditer(rf"\b{v}\s+in\s*[(\[{{]([^)\]}}]{{0,400}})[)\]}}]", src):
        out += re.findall(r"['\"]([^'\"\n]{1,40})['\"]", m.group(1))
    return list(dict.fromkeys(out))


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _host_path(word: str, cwd: Path, ws: Path) -> Optional[Path]:
    w = word.strip("'\"")
    if w == "/workspace" or w.startswith("/workspace/"):
        p = ws / w[len("/workspace/"):] if w != "/workspace" else ws
    elif w.startswith(("/", "~", "$")):
        return None
    else:
        p = cwd / w
    p = Path(os.path.normpath(str(p)))      # `..` folded lexically; links are refused by the pinned read
    return p if _inside(p, ws) else None


def unknown_suite_note(command: str, run_root, ws_root) -> str:
    """The `[RUN NOTE]` for each `python <script.py> <arg>` in ``command`` whose script compares its
    ``sys.argv[1]`` with at least two names and was given none of them ("" otherwise)."""
    if not command or not run_root or not ws_root:
        return ""
    ws, cwd = Path(ws_root), Path(run_root)
    notes: List[str] = []
    for seg in _SEG_SPLIT_RE.split(str(command)):
        try:
            words = shlex.split(seg)
        except ValueError:
            continue
        while words and re.match(r"^[A-Za-z_]\w*=", words[0]):
            words = words[1:]                                  # FOO=1 python3 …
        if words and words[0] in ("timeout",):
            words = [w for w in words[1:] if not re.match(r"^-|^\d+[smh]?$", w)] if len(words) > 1 else []
        if not words:
            continue
        if words[0] == "cd" and len(words) == 2:
            nxt = _host_path(words[1], cwd, ws)
            if nxt is None:
                break                                         # a folder it cannot follow: nothing after it is read
            cwd = nxt
            continue
        if not _PY_RE.match(words[0]):
            continue
        # review r1: a redirection (`2>&1`, `> log`, `>log`) is no argument of the script
        rest, skip = [], False
        for w in words[1:]:
            if skip:
                skip = False
                continue
            if re.match(r"^(?:\d*[<>]|&>)", w):
                skip = bool(re.fullmatch(r"\d*[<>]{1,2}|&>>?", w))   # a bare `>` takes the next word as its file
                continue
            rest.append(w)
        while rest and rest[0].startswith("-") and rest[0] not in ("-c", "-m"):
            rest = rest[1:]
        if len(rest) < 2 or not rest[0].endswith(".py") or rest[1].startswith(("-", "$", "`")) or "*" in rest[1]:
            continue                                          # review r1: a variable's value is not known here
        script = _host_path(rest[0], cwd, ws)
        if script is None:
            continue
        try:                                # §4XC: through the pinned walk from the workspace root (no link out)
            from ..utils.host_paths import read_in_sandbox
            src = read_in_sandbox(ws, script, _MAX_SCRIPT).decode("utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        m = _ARGV1_RE.search(src)
        if not m:
            continue
        names = _names(src, m.group(1))
        # review r1: a script that takes a PATH or URL compares it with "-" or "/" — it is a suite script only when
        # it compares its argument with at least 3 plain words
        if sum(1 for n in names if re.fullmatch(r"[A-Za-z][\w-]*", n)) < 3:
            continue
        # the default the argv line names (`… else "noise"`) is accepted too, but never counts as a suite
        _end = src.find("\n", m.end())
        _line = src[m.start():_end if _end >= 0 else len(src)]
        accepted = names + re.findall(r"['\"]([^'\"\n]{1,40})['\"]", _line)
        arg = rest[1]
        folded = ".lower()" in _line or ".casefold()" in _line           # review r1: exact unless the script folds
        if arg in accepted or (folded and arg.lower() in {n.lower() for n in accepted}):
            continue
        shown = ", ".join(names[:12]) + (" …" if len(names) > 12 else "")
        notes.append(f"[RUN NOTE] {rest[0]} reads its first argument as one of: {shown} — {arg!r} is none of "
                     f"them, so this run took the script's fallback, not a suite you named. Its output covers only "
                     f"what it printed: run it again with the right name before saying what passed.")
    return "\n".join(dict.fromkeys(notes))
