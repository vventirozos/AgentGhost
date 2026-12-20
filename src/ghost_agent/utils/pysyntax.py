"""Parse Python the way the SANDBOX will read it (§4YM).

Code the model writes runs in the sandbox image, Python 3.11; the agent itself runs on a newer one. A plain
``ast.parse`` here accepts what 3.12 added (``type X = int``, ``f"{d["a"]}"``, a backslash inside the braces of an
f-string), so a file that cannot start in the sandbox passed every check before the run. ``parse_python`` raises
SyntaxError for those too. On an agent older than 3.12 it is ``ast.parse``.
"""
from __future__ import annotations

import ast
import io
import sys
import tokenize

#: sandbox/Dockerfile and sandbox/docker.py (`python:3.11-slim-bookworm`); a test keeps the three in step.
SANDBOX_PYTHON = (3, 11)


def parse_python(source, *, too_deep_is_fine: bool = True) -> ast.AST:
    """``ast.parse`` by the sandbox's rules; raises what ``ast.parse`` raises. (The older ``feature_version`` also
    keeps 3.12's SyntaxWarning for "\\d" in a plain string out of the agent's error log.)"""
    if sys.version_info < (3, 12):
        return ast.parse(source)
    try:
        tree = ast.parse(source, feature_version=SANDBOX_PYTHON)
    except RecursionError:
        # 3.13 gives up on an expression of some 10,000 terms that older ones read: no verdict is not a refusal.
        # (An outline needs the tree itself, so it asks for the error.)
        if not too_deep_is_fine:
            raise
        return ast.Module(body=[], type_ignores=[])
    if isinstance(source, str) and "{" in source:
        fields = [n for n in ast.walk(tree) if isinstance(n, ast.FormattedValue)]
        for n in fields:
            if isinstance(n.value, ast.Starred):
                raise _refused("a bare * inside {…}", n.lineno, n.col_offset)
            for inner in getattr(n.format_spec, "values", ()):
                if any(isinstance(x, ast.FormattedValue) for x in getattr(getattr(inner, "format_spec", None), "values", ())):
                    raise _refused("{…} nested more than two deep", n.lineno, n.col_offset)
        if fields:
            _old_fstring_rules(source)
    return tree


def _refused(why, row, col, line=""):
    return SyntaxError(f"f-string: {why} (allowed from Python 3.12; the sandbox runs "
                       f"{SANDBOX_PYTHON[0]}.{SANDBOX_PYTHON[1]})", ("<unknown>", row, col + 1, line))


def _old_fstring_rules(text: str) -> None:
    """Before 3.12 an f-string was ONE string token, its braces read afterwards: inside them no quote of the
    string's own kind, no backslash, no comment, and no new line unless it is triple-quoted."""
    # the lines `tokenize` counts; `splitlines` also splits at a form feed, U+2028, … and every place after is wrong
    lines = io.StringIO(text).readlines()

    def _fail(why, tok):
        row, col = tok.start
        raise _refused(why, row, col, lines[row - 1] if row <= len(lines) else "")

    def _gap(a, b):
        """The text between two tokens (a line continuation is no token)."""
        if a == b:
            return ""
        if a[0] == b[0]:
            return lines[a[0] - 1][a[1]:b[1]]
        return "".join([lines[a[0] - 1][a[1]:], *lines[a[0]:b[0] - 1], lines[b[0] - 1][:b[1]]])

    stack = []                                  # the closing quote of every open f-string, outermost first
    prev = (1, 0)
    bang = 0                                    # 1 after `!`, 2 after its letter: no space may follow either
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.FSTRING_END:
                stack.pop()
                outer = stack
            elif tok.type == tokenize.FSTRING_MIDDLE:
                outer = stack[:-1]              # the top string's own text: anything goes, as before
            else:
                outer = stack
            if outer:
                piece = tok.string + ("" if tok.type == tokenize.FSTRING_MIDDLE else _gap(prev, tok.start))
                if bang and tok.start != prev:
                    _fail("a space in the !r / !s / !a part", tok)
                bang = 1 if tok.type == tokenize.OP and tok.string == "!" else 2 if bang == 1 else 0
                if tok.type == tokenize.COMMENT:
                    _fail("a comment inside {…}", tok)
                if "\\" in piece:
                    _fail("a backslash inside {…}; put that value in a variable first", tok)
                for q in outer:
                    if q in piece:
                        _fail(f"the string's own quote {q} inside {{…}}; use the other kind there", tok)
                    if len(q) == 1 and ("\n" in piece or tok.type in (tokenize.NL, tokenize.NEWLINE)):
                        _fail("a line break inside {…}", tok)
            if tok.type == tokenize.FSTRING_START:
                stack.append(tok.string.lstrip("rRbBfFuU"))
            prev = tok.end
    except (tokenize.TokenError, IndentationError):
        return                                  # ast read it; a tokenizer quirk is no verdict
