"""§5BB, writing and editing files: the bytes that were matched are the bytes that change, text is never dropped
without a word, a version keeps the mode, a deleted folder comes back, an append is in place, one rule for a write
without its text. Every test names the world in which it fails."""
import asyncio
import itertools
import json
import os
import random
import re
import stat

import pytest

import ghost_agent.tools.file_system as FS
import ghost_agent.tools.file_versions as FV
from ghost_agent.core.write_continuation import clean_round
from ghost_agent.utils.logging import request_id_context

_REQ = itertools.count()


@pytest.fixture
def box(tmp_path):
    root = tmp_path / "sandbox"
    root.mkdir()
    before = request_id_context.get()
    _next_request()
    yield root
    request_id_context.set(before)          # the files run after this one have no request of ours


def _next_request():
    request_id_context.set(f"5bbc{next(_REQ)}")


def _do(root, op, **kw):
    return asyncio.run(FS.tool_file_system(operation=op, sandbox_dir=root, **kw))


def _block(old, new):
    return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE"


def _mode(p):
    return stat.S_IMODE(p.stat().st_mode)


# ── major 1: one of several places ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,old,new", [
    ("[web]\ntimeout = 3\n\n[db]\ntimeout = 3\n", "timeout = 3", "timeout = 30"),
    ("def a():\n    return x\n\n\ndef b():\n    return x\n", "    return x", "    return x + 1"),
    ("a\n}\n}\n}\n", "}\n}", "}\n]"),                          # the two places overlap: count() says one
])
def test_an_edit_with_two_places_is_refused(box, text, old, new):
    """Fails where a longer value on the same line counts as "added after the end" and the last match is taken."""
    p = box / "f.txt"
    p.write_text(text)
    r = _do(box, "edit", path="f.txt", old_string=old, new_string=new)
    assert not str(r).startswith("SUCCESS") and "occurs 2 times" in str(r)
    assert p.read_text() == text


def test_text_added_after_the_end_still_picks_the_last_place(box):
    """Fails where the case the exception was made for (§4NZ: a new block after the file's last line) is refused."""
    p = box / "f.js"
    p.write_text("function a() {\n}\nfunction b() {\n}\n")
    r = _do(box, "edit", path="f.js", old_string="}\n", new_string="}\nfunction c() {\n}\n")
    assert str(r).startswith("SUCCESS")
    assert p.read_text() == "function a() {\n}\nfunction b() {\n}\nfunction c() {\n}\n"


# ── major 2 + minors 1-3: the matched bytes are the changed bytes ─────────────────────────────────────────

@pytest.mark.parametrize("form", ["two", "block"])
def test_a_fuzzy_match_changes_the_place_it_found(box, form):
    """Fails where the matched text is looked up again and an earlier line that merely holds it is changed."""
    p = box / "f.txt"
    p.write_text("if debug: total = compute_sum(values)\nx\ntotal = compute_sum(values)\n")
    old, new = "total = compute_sum(value)", "total = 0"
    kw = {"content": old, "replace_with": new} if form == "two" else {"content": _block(old, new)}
    assert str(_do(box, "replace", path="f.txt", **kw)).startswith("SUCCESS")
    assert p.read_text() == "if debug: total = compute_sum(values)\nx\ntotal = 0\n"


def test_an_anchor_match_changes_the_place_it_found():
    """Fails where the anchor rung reports a wrong offset for its block."""
    head = "# def area(w, h):\n"
    text = head + "def area(w, h):\n    a = w\n    b = h\n    log(a, b)\n    return a * b\n\nz = 1\n"
    hit = FS._anchor_block_match(text, "def area(w, h):\n    q = 1\n    zz = 2\n    yy = 3\n    return a * b\n")
    assert hit is not None
    matched, info = hit
    assert text[info["start"]:info["start"] + len(matched)] == matched and info["start"] == len(head)


@pytest.mark.parametrize("form", ["two", "block"])
def test_a_flexible_match_is_of_whole_words(box, form):
    """Fails where `timeout = 30` is found inside `connect_timeout  = 30`."""
    p = box / "f.ini"
    p.write_text("connect_timeout  = 30\n")
    kw = ({"content": "timeout = 30", "replace_with": "timeout = 5"} if form == "two"
          else {"content": _block("timeout = 30", "timeout = 5")})
    r = _do(box, "replace", path="f.ini", **kw)
    assert not str(r).startswith("SUCCESS")
    assert p.read_text() == "connect_timeout  = 30\n"


def test_a_tab_of_the_new_text_stays_a_tab(box):
    """Fails where the re-indentation of a flexible match writes one space for every further tab."""
    p = box / "m.go"
    p.write_text("func a() {\n\tif x  {\n\t\tb()\n\t}\n}\n")
    r = _do(box, "replace", path="m.go", content="if x {\n\tb()\n}", replace_with="if y {\n\tfor {\n\t\tc()\n\t}\n}")
    assert str(r).startswith("SUCCESS")
    assert p.read_bytes() == b"func a() {\n\tif y {\n\t\tfor {\n\t\t\tc()\n\t\t}\n\t}\n}\n"


@pytest.mark.parametrize("op", ["edit", "replace", "block"])
def test_new_lines_get_the_ending_of_the_place(box, op):
    """Fails where the block form, or an edit of a last line without a newline, puts bare LF lines in a CRLF file."""
    p = box / "f.txt"
    p.write_bytes(b"one\r\ntwo\r\nthree")
    kw = {"edit": dict(old_string="three", new_string="three\nfour"),
          "replace": dict(content="three", replace_with="three\nfour"),
          "block": dict(content=_block("three", "three\nfour"))}[op]
    r = _do(box, "edit" if op == "edit" else "replace", path="f.txt", **kw)
    assert str(r).startswith("SUCCESS")
    assert p.read_bytes() == b"one\r\ntwo\r\nthree\r\nfour"


def test_the_ending_is_that_of_the_place_not_of_the_file(box):
    """Fails where a file with both endings gives every new line the ending of its first line."""
    p = box / "f.txt"
    p.write_bytes(b"c1\r\ncrlf 2\r\nlast 1\nlast 2\n")
    _do(box, "replace", path="f.txt", content=_block("last 1", "last 1\nadded"))
    _do(box, "edit", path="f.txt", old_string="crlf 2", new_string="crlf 2\nmore")
    assert p.read_bytes() == b"c1\r\ncrlf 2\r\nmore\r\nlast 1\nadded\nlast 2\n"


def test_a_block_with_two_overlapping_places_is_refused(box):
    """Fails where `}` + `}` in three closing lines counts as one place and the first is changed."""
    p = box / "f.txt"
    p.write_text("a\n}\n}\n}\n")
    r = _do(box, "replace", path="f.txt", content=_block("}\n}", "}\n]"))
    assert not str(r).startswith("SUCCESS") and p.read_text() == "a\n}\n}\n}\n"


def test_a_fuzzy_match_typed_at_another_depth_keeps_the_depth_of_the_file(box):
    """Fails where the new text lands at the indentation the model happened to type."""
    p = box / "a.txt"
    p.write_text("top:\n        total_amount = compute_the_sum(values)\n        done\n")
    r = _do(box, "replace", path="a.txt", content="total_amount = compute_the_sum(value)",
            replace_with="if values:\n    total_amount = 0")
    assert "Fuzzy" in str(r)
    assert p.read_text() == "top:\n        if values:\n            total_amount = 0\n        done\n"


_LINES = ["a = 1", "x = a", "foo(bar)", "if x:", "    foo(bar)", "\tfoo(bar)", "    return x", "}", "{", "", "  ",
          "data = 1", "The end.", "naïve é", "b\udcff", "a  =  1", "function go() {", "timeout_one = 30 # seconds",
          "timeout_two = 30 # seconds", "one two three four five", "one two three four six"]


def _a_file(rnd):
    nl = rnd.choice(["\n", "\r\n", "mix"])
    text = "".join(rnd.choice(_LINES) + (rnd.choice(["\n", "\r\n"]) if nl == "mix" else nl)
                   for _ in range(rnd.randint(1, 14)))
    text = text.rstrip("\r\n") if rnd.random() < .3 else text
    return "\ufeff" + text if rnd.random() < .1 else text


def _an_old(rnd, seen):
    if rnd.random() < .6:
        ls = seen.splitlines(True) or [""]
        i = rnd.randrange(len(ls))
        old = "".join(ls[i:i + rnd.randint(1, 3)])
        old = old.rstrip("\n") if rnd.random() < .5 else old
    else:
        i = rnd.randrange(len(seen) + 1)
        old = seen[i:i + rnd.choice([1, 3, 8, 20, 40])]
    if rnd.random() < .2:
        old = " ".join(old.split())
    if rnd.random() < .15 and old:
        q = rnd.randrange(len(old))
        old = old[:q] + rnd.choice("xyz ") + old[q + 1:]
    return old


def _overlapping(text, needle):
    return [i for i in range(len(text) - len(needle) + 1) if text.startswith(needle, i)] if needle else []


def fuzz_round(rnd, root):
    """One random file, one random call, compared with the plain reference. → the op's outcome, for the counts."""
    raw = _a_file(rnd)
    seen = raw.replace("\r\n", "\n")
    old = _an_old(rnd, seen)
    op = rnd.choice(["edit", "all", "two", "block"])
    new = rnd.choice(["NEW", "NEW", "NEW\nN2", "    NEW\n      N2\n"])
    p = root / "f.txt"
    p.write_bytes(raw.encode("utf-8", "surrogateescape"))
    if op in ("edit", "all"):
        kw = dict(old_string=old, new_string=new, replace_all=op == "all")
    else:
        kw = dict(content=old, replace_with=new) if op == "two" else dict(content=_block(old, new))
    r = str(asyncio.run(FS.tool_file_system(operation="edit" if op in ("edit", "all") else "replace",
                                            sandbox_dir=root, path="f.txt", **kw)))
    out = p.read_bytes().decode("utf-8", "surrogateescape")
    case = (op, raw, old, new, out, r[:200])
    if not r.startswith("SUCCESS"):
        assert out == raw, case
        if old.strip() and op != "all":
            assert len(_overlapping(seen, old)) != 1 or "already holds" in r or "too short" in r, case      # one place, and refused
        return op, "refused"
    at = _overlapping(seen, old)
    # the bytes outside the changed place(s), whatever their endings, are those of the file
    if at and (op in ("all", "two") or len(at) == 1):
        spans = [(m.start(), m.end()) for m in re.finditer(re.escape(old), seen)]
        parts, prev = [], 0
        for s, e in spans:
            parts.append(seen[prev:s])
            prev = e
        parts.append(seen[prev:])
        assert out.replace("\r\n", "\n") == new.join(parts), case
        if len(spans) == 1:
            rawl = raw.split("\n")
            lead, tail = seen[:spans[0][0]].count("\n"), seen[spans[0][1]:].count("\n")
            outl = out.split("\n")
            assert outl[:lead] == rawl[:lead], case
            assert tail == 0 or outl[-tail:] == rawl[-tail:], case
        kind = "exact"
    else:
        assert op in ("two", "block") and not at, case            # `edit` has no tolerant rung
        i = out.index("NEW")
        more = re.match(r"\r?\n\s*N2", out[i + 3:])
        before, after = out[:i], out[i + 3 + (more.end() if more else 0):]
        lead = before.rstrip(" \t")
        assert raw.startswith(lead), case
        # the end of the changed region: what follows in the result is a tail of the file
        tail = after.lstrip("\r\n")
        assert raw.endswith(tail) and len(lead) + len(tail) <= len(raw), case
        gone = raw[len(lead):len(raw) - len(tail)]
        assert gone.strip(), case
        want, have = "".join(old.split()), "".join(gone.split())
        if "lexible" in r:
            assert want in have, case
            kind = "flexible"
        else:
            import difflib
            assert difflib.SequenceMatcher(None, want, have).quick_ratio() > .7, case
            kind = "tolerant"
    if "\r\n" in raw and raw.count("\n") == raw.count("\r\n"):
        assert out.count("\n") == out.count("\r\n"), case
    if "\r" not in raw:
        assert "\r" not in out, case
    return op, kind


def test_every_rung_against_a_plain_reference(box, monkeypatch):
    """Fails where a rung, in any mix of line endings, changes another place, a second place or an untouched byte.
    (The same rounds with other seeds: `fuzz_round`.)"""
    monkeypatch.setattr(FV, "keep_previous", lambda *a, **k: ([], []))
    monkeypatch.setattr(FS, "record_edit", lambda **k: None)
    monkeypatch.setattr(FS, "pretty_log", lambda *a, **k: None)
    seen = {}
    for k in range(700):
        got = fuzz_round(random.Random(k), box)
        seen[got] = seen.get(got, 0) + 1
    for op in ("edit", "all", "two", "block"):
        assert seen.get((op, "exact"), 0) >= 20, seen              # the fuzz reaches what it is for
    for op in ("two", "block"):
        assert seen.get((op, "flexible"), 0) >= 3 and seen.get((op, "tolerant"), 0) >= 1, seen


def test_a_big_replace_sees_a_line_a_program_wrote_meanwhile(box, monkeypatch):
    """Fails where a file over 1 MB takes a path of its own that only looks at the inode."""
    p = box / "big.txt"
    p.write_text("needle\n" + "x" * 80 + "\n" + ("y" * 99 + "\n") * 12000)
    real = FS._LfView.splice

    def _late(self, spans):
        with open(p, "a") as f:
            f.write("a line of a program\n")
        return real(self, spans)
    monkeypatch.setattr(FS._LfView, "splice", _late)
    r = _do(box, "replace", path="big.txt", content="needle", replace_with="thread")
    assert not str(r).startswith("SUCCESS")
    assert p.read_text().endswith("a line of a program\n") and p.read_text().startswith("needle\n")


@pytest.mark.parametrize("odd", ["10%\r50%\r100%", "page\x0cbreak", "a\u2028b"])
def test_line_numbers_are_those_of_search(box, odd):
    """Fails where a bare CR, a form feed or U+2028 counts as a line: a refusal, or an anchor match, then names
    another line than search and the ranged read do."""
    body = (odd + "\n") * 3 + "def area(w, h):\n    side = w\n    log(w, h)\n    return w * h\n"
    p = box / "a.txt"
    p.write_bytes(body.encode())
    miss = str(_do(box, "edit", path="a.txt", old_string="def area(w, h):\n    nothing\n", new_string="x"))
    assert re.search(r">>>\s+4: def area", miss), miss
    moved = str(_do(box, "edit", path="a.txt", old_string="  side = w\n  log(w, h)\n", new_string="x"))
    assert "different indentation" in moved and re.search(r">>>\s+5:", moved), moved
    near = str(_do(box, "edit", path="a.txt", old_string="xx log area return side", new_string="x"))
    assert re.search(r"\s7:     return w \* h", near), near
    r = str(_do(box, "replace", path="a.txt", content="def area(w, h):\n    q = 1\n    zzz = 2\n    return w * h",
                replace_with="def area(w, h):\n    return h * w"))
    assert "lines 4–7" in r, r
    assert p.read_bytes() == ((odd + "\n") * 3 + "def area(w, h):\n    return h * w\n").encode()


# ── major 3: fences ───────────────────────────────────────────────────────────────────────────────────────

_PAGE = "<p>before</p>\n<pre>\n```js\nrun();\n```\n</pre>\n<p>rest</p>"
_YAML = "a: |\n  ```\n  one\n  ```\nb: |\n  ```\n  two\n  ```"


def test_text_that_holds_fences_is_written_whole(box):
    """Fails where the first fenced snippet of a text is taken for the whole of it."""
    (box / "p.html").write_text("<body>\nOLD\n</body>\n")
    assert str(_do(box, "replace", path="p.html", content="OLD", replace_with=_PAGE)).startswith("SUCCESS")
    assert (box / "p.html").read_text() == f"<body>\n{_PAGE}\n</body>\n"
    _do(box, "write", path="c.yaml", content=_YAML)
    assert (box / "c.yaml").read_text().strip() == _YAML
    two = "```py\na = 1\n```\n\n```py\nb = 2\n```"
    _do(box, "write", path="d.yaml", content=two)
    assert (box / "d.yaml").read_text().strip() == two


def test_one_fence_around_the_whole_text_is_left_out_and_said(box):
    """Fails where the wrapper goes into the file, or goes without a word."""
    r = _do(box, "write", path="a.py", content="```python\nx = 1\n```")
    assert (box / "a.py").read_text().strip() == "x = 1" and "fence" in str(r)
    r = _do(box, "replace", path="a.py", content="```python\nx = 1\n```", replace_with="```python\nx = 2\n```")
    assert str(r).startswith("SUCCESS") and "fence" in str(r)
    assert (box / "a.py").read_text().strip() == "x = 2"


def test_a_fence_that_is_the_files_own_text_stays(box):
    """Fails where a fence that stands in the file is taken for the model's wrapper, and its lines stay behind."""
    p = box / "a.yaml"
    p.write_text("a: |\n```sh\nls\n```\nb: 1\n")
    r = _do(box, "replace", path="a.yaml", content="```sh\nls\n```", replace_with="```sh\npwd\n```")
    assert str(r).startswith("SUCCESS") and p.read_text() == "a: |\n```sh\npwd\n```\nb: 1\n"
    _do(box, "replace", path="a.yaml", content="```sh\npwd\n```", replace_with="  pwd")
    assert p.read_text() == "a: |\n  pwd\nb: 1\n"


@pytest.mark.parametrize("text,body", [
    ("```\nx\n```", "x\n"),
    ("````md\n```js\na\n```\n````", "```js\na\n```\n"),
    ("```md\n```js\na\n```\n```", "```js\na\n```\n"),
    ("```\na\n```\nb\n```\nc\n```", None),
    ("say:\n```\na\n```", None),
    ("```js run(); ```", None),
    ("```\n```", None),
])
def test_what_is_one_fenced_block(text, body):
    """Fails where text around, between or after fences is taken for a wrapper."""
    assert FS._fence_body(text) == body


def test_a_continuation_round_with_its_own_sample_keeps_it():
    """Fails where a later part of a file loses the opening and the closing fence of two different samples."""
    part = "```js\na();\n```\ntext\n```js\nb();\n```\n"
    assert "```js\na();\n```\ntext\n```js\nb();\n```" in clean_round(part)[0]


# ── major 4 + minor 7: versions ───────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", [0o755, 0o644, 0o600, 0o640])
def test_a_restored_file_has_its_mode(box, mode):
    """Fails where the stored copy is 0600 and so is what comes back."""
    p = box / "run.sh"
    p.write_text("#!/bin/sh\necho hi\n")
    p.chmod(mode)
    _do(box, "delete", path="run.sh")
    assert not p.exists()
    r = _do(box, "restore", path="run.sh")
    assert str(r).startswith("SUCCESS") and _mode(p) == mode and p.read_text() == "#!/bin/sh\necho hi\n"


def _own_chmod(p, box, mode):
    """`chmod` in a command of this request: the change is the request's own."""
    p.chmod(mode)
    FV.note_own_write(p, box, request_id_context.get())


@pytest.mark.parametrize("first,then,back", [(0o644, 0o755, 0o755), (0o600, 0o755, 0o700), (0o644, 0o600, 0o644),
                                             (0o600, 0o644, 0o600)])
def test_a_script_made_executable_after_its_version_was_kept_starts_again(box, first, then, back):
    """Fails where a restore brings back the text of before the `chmod +x` of the same request (live check, 12-29:
    "Permission denied"), or where it makes a private file readable for others."""
    p = box / "run.sh"
    p.write_text("#!/bin/sh\necho hi\n")
    p.chmod(first)
    FV.keep_previous([p], box)                     # the look before `chmod +x run.sh && ./run.sh`
    _own_chmod(p, box, then)
    _do(box, "write", path="run.sh", content="#!/bin/sh\necho bye\n")
    _do(box, "restore", path="run.sh")
    assert p.read_text() == "#!/bin/sh\necho hi\n" and _mode(p) == back


def test_the_execute_bit_of_another_text_is_not_carried(box):
    """Fails where a version gets the bits of a text it does not hold."""
    p = box / "notes"
    p.write_text("owner\n")
    p.chmod(0o644)
    _do(box, "write", path="notes", content="#!/bin/sh\n")
    _own_chmod(p, box, 0o755)
    _do(box, "write", path="notes", content="#!/bin/sh\nls\n")
    _do(box, "restore", path="notes")
    assert p.read_text() == "owner\n" and _mode(p) == 0o644


@pytest.mark.parametrize("text,mode", [("#!/bin/sh\n", 0o755), ("a: 1\n", 0o644)])
def test_a_version_from_before_modes_says_what_it_got(box, text, mode):
    """Fails where a version without a recorded mode comes back 0600, or its mode is a guess nobody is told."""
    p = box / "old"
    p.write_text(text)
    kept, _ = FV.keep_previous([p], box)
    os.chmod(FV.version_path(kept[0], box), 0o600)
    p.unlink()
    r = str(_do(box, "restore", path="old"))
    assert _mode(p) == mode and "did not record" in r


def test_a_short_write_does_not_cut_a_version(box, monkeypatch):
    """Fails where one `os.write` is taken for all its bytes."""
    p = box / "a.txt"
    p.write_bytes(b"k" * 3000)
    real = os.write
    monkeypatch.setattr(os, "write", lambda fd, b: real(fd, bytes(b)[:1000]))
    _do(box, "delete", path="a.txt")
    _do(box, "restore", path="a.txt")
    monkeypatch.undo()
    assert p.read_bytes() == b"k" * 3000


# ── major 5: folders ──────────────────────────────────────────────────────────────────────────────────────

def _docs(box):
    d = box / "docs"
    (d / "sub").mkdir(parents=True)
    for i in range(7):
        (d / f"n{i}.md").write_text(f"note {i}\n")
    (d / "sub" / "deep.txt").write_text("deep\n")
    (d / "sub" / "empty.txt").write_text("")
    return d


def _tree(d):
    return {p.relative_to(d).as_posix(): p.read_text() for p in d.rglob("*") if p.is_file()}


def test_a_deleted_folder_is_listed_and_comes_back(box):
    """Fails where `versions docs` says that nothing is kept, or the folder comes back without some files."""
    d = _docs(box)
    before = _tree(d)
    r = str(_do(box, "delete", path="docs"))
    assert "docs" in r and not d.exists()
    _next_request()
    listed = str(_do(box, "versions", path="docs"))
    assert "docs/n0.md" in listed and "docs/sub/deep.txt" in listed and "restore" in listed
    assert str(_do(box, "restore", path="docs")).startswith("SUCCESS")
    assert _tree(d) == before


def test_a_folder_restore_keeps_what_it_replaces(box):
    """Fails where a file written after the delete is overwritten and gone, or replaced without a word."""
    d = _docs(box)
    _do(box, "delete", path="docs")
    _next_request()
    _do(box, "write", path="docs/n0.md", content="newer text\n")
    _do(box, "write", path="docs/other.md", content="not in the delete\n")
    _next_request()
    r = str(_do(box, "restore", path="docs"))
    # without a stamp only what is missing comes back, and what was left is named
    assert (d / "n0.md").read_text() == "newer text\n" and (d / "n1.md").exists() and "docs/n0.md" in r
    _next_request()
    r = str(_do(box, "restore", path="docs", version=FV.folder_deletes(d, box)[-1]))
    assert (d / "n0.md").read_text() == "note 0\n" and "replaced" in r
    assert (d / "other.md").read_text() == "not in the delete\n"
    texts = [FV.version_path(v, box).read_text() for v in FV.list_versions(d / "n0.md", box)]
    assert "newer text\n" in texts


def test_a_folder_restore_takes_the_latest_delete(box):
    """Fails where files of an earlier delete come back too, or the older delete cannot be named."""
    d = _docs(box)
    _do(box, "delete", path="docs")
    _next_request()
    d.mkdir()
    (d / "only.md").write_text("second\n")
    _do(box, "delete", path="docs")
    _next_request()
    stamps = FV.folder_deletes(d, box)
    assert len(stamps) == 2
    _do(box, "restore", path="docs")
    assert _tree(d) == {"only.md": "second\n"}
    _next_request()
    _do(box, "restore", path="docs", version=stamps[0])
    assert (d / "n3.md").read_text() == "note 3\n"


def test_a_folder_deleted_before_this_was_recorded(box):
    """Fails where versions without a record of the delete are not found, or an existing file is touched."""
    d = _docs(box)
    _do(box, "delete", path="docs")
    store = FV.version_path(f"docs/n1.md@{FV.list_versions(d / 'n1.md', box)[0].rsplit('@', 1)[1]}", box).parent
    for m in store.glob(".ghost_folder@*"):
        m.unlink()
    _next_request()
    d.mkdir()
    (d / "n0.md").write_text("stands\n")
    assert str(_do(box, "restore", path="docs")).startswith("SUCCESS")
    assert (d / "n0.md").read_text() == "stands\n" and (d / "n1.md").read_text() == "note 1\n"


def test_a_file_changed_before_the_delete_of_its_folder_comes_back_too(box):
    """Fails where a file whose version this request had kept already is missing in what the delete took."""
    d = _docs(box)
    _do(box, "edit", path="docs/n0.md", old_string="note 0", new_string="other")
    _do(box, "delete", path="docs")
    _next_request()
    _do(box, "restore", path="docs")
    assert (d / "n0.md").read_text() == "other\n"            # as it was when the folder was deleted


def test_a_file_put_back_before_the_delete_is_in_the_record(box):
    """Fails where a file that holds its kept content again when the folder goes is missing in what the delete took."""
    d = _docs(box)
    _do(box, "edit", path="docs/n0.md", old_string="note 0", new_string="other")
    _do(box, "restore", path="docs/n0.md")
    _do(box, "delete", path="docs")
    _next_request()
    _do(box, "restore", path="docs")
    assert (d / "n0.md").read_text() == "note 0\n"


def test_the_record_of_a_delete_cannot_name_a_file_elsewhere(box):
    """Fails where a changed record makes `restore docs` write outside the folder."""
    d = _docs(box)
    (box / "main.txt").write_text("main\n")
    _do(box, "delete", path="main.txt")
    _do(box, "delete", path="docs")
    main = FV.list_versions(box / "main.txt", box)[0]
    store = FV.version_path(FV.list_versions(d / "n1.md", box)[0], box).parent
    mark = next(store.glob(".ghost_folder@*"))
    mark.write_text(json.dumps({"files": [main, "docs/../" + main], "empty": [["evil.txt", 420], ["docs/../e", 420]],
                                "not_kept": []}))
    _next_request()
    _do(box, "restore", path="docs")
    assert not (box / "main.txt").exists() and not (box / "evil.txt").exists() and not (box / "e").exists()


# ── minors 5, 6, 11: append and read-only ─────────────────────────────────────────────────────────────────

def test_an_append_is_in_place(box):
    """Fails where the file is replaced: a program that holds it open writes on into the removed one."""
    p = box / "app.log"
    p.write_text("one\n")
    with open(p, "a") as held:
        assert str(_do(box, "write", path="app.log", content="two\n", append=True)).startswith("SUCCESS")
        held.write("three\n")
    assert p.read_text() == "one\ntwo\nthree\n"
    assert FV.list_versions(p, box)                              # and the text before it is kept


def test_a_line_written_during_the_append_stays(box, monkeypatch):
    """Fails where the append writes back the old text it had read."""
    p = box / "app.log"
    p.write_text("one\n")
    real = FS._keep_edit_version

    def _late(*a, **k):
        with open(p, "a") as f:
            f.write("meanwhile\n")
        return real(*a, **k)
    monkeypatch.setattr(FS, "_keep_edit_version", _late)
    _do(box, "write", path="app.log", content="two\n", append=True)
    assert p.read_text() == "one\nmeanwhile\ntwo\n"


def test_a_cut_append_is_not_done(box, monkeypatch):
    """Fails where a full disk leaves half a part in the file, or the part is reported as added."""
    p = box / "a.txt"
    p.write_text("one\n")
    real, calls = os.write, []

    def _full(fd, b):
        if os.fstat(fd).st_ino != p.stat().st_ino:
            return real(fd, b)
        calls.append(1)
        if len(calls) > 1:
            raise OSError(28, "No space left on device")
        return real(fd, bytes(b)[:3])
    monkeypatch.setattr(os, "write", _full)
    r = str(_do(box, "write", path="a.txt", content="two two two\n", append=True))
    monkeypatch.undo()
    assert not r.startswith("SUCCESS") and "nothing was added" in r
    assert p.read_text() == "one\n"


def test_a_short_write_of_an_append_goes_on(box, monkeypatch):
    """Fails where the rest of a short write is not written."""
    p = box / "a.txt"
    p.write_text("one\n")
    real = os.write
    monkeypatch.setattr(os, "write", lambda fd, b: real(fd, bytes(b)[:4]))
    r = _do(box, "write", path="a.txt", content="two two two\n", append=True)
    monkeypatch.undo()
    assert str(r).startswith("SUCCESS") and p.read_text() == "one\ntwo two two\n"


@pytest.mark.parametrize("data", [b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "text é\n".encode("utf-16"),
                                  "慡慢慣".encode("utf-16")])
def test_no_text_at_the_end_of_a_binary_file(box, data):
    """Fails where UTF-8 text is added to a picture or to UTF-16 text."""
    p = box / "x.dat"
    p.write_bytes(data)
    r = str(_do(box, "write", path="x.dat", content="more\n", append=True))
    assert not r.startswith("SUCCESS") and p.read_bytes() == data


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes everywhere")
@pytest.mark.parametrize("append", [False, True])
def test_a_read_only_file_is_respected(box, append):
    """Fails where write or append replaces a 0444 file that `edit` refuses."""
    p = box / "ro.txt"
    p.write_text("keep\n")
    p.chmod(0o444)
    r = str(_do(box, "write", path="ro.txt", content="other\n", append=append))
    assert "read-only" in r and "chmod u+w" in r and "/workspace/ro.txt" in r
    assert p.read_text() == "keep\n" and _mode(p) == 0o444


# ── minor 8: a write without its text ─────────────────────────────────────────────────────────────────────

def test_an_empty_new_file_on_purpose(box):
    """Fails where content='' for a new file is refused, or its emptiness is not told."""
    r = str(_do(box, "write", path="notes.txt", content=""))
    assert (box / "notes.txt").read_bytes() == b"" and "EMPTY" in r


@pytest.mark.parametrize("content", ["", " \n", None])
def test_a_file_with_text_is_not_emptied(box, content):
    """Fails where a write that lost its text empties the file, or the refusal names no way that works."""
    p = box / "log.txt"
    p.write_text("a line\n")
    r = str(_do(box, "write", path="log.txt", content=content))
    assert p.read_text() == "a line\n" and not r.startswith("SUCCESS")
    if content is not None:
        assert ": > /workspace/log.txt" in r


@pytest.mark.parametrize("args,lost", [
    ({"path": "a.txt"}, True),
    ({"path": "a.txt", "content": None}, True),
    ({"path": "a.txt", "content": "None"}, True),
    ({"path": "a.txt", "content": ""}, False),
    ({"path": "a.html", "content": "", "more_parts": True}, True),
    ({"path": "a.html", "content": "", "more_parts": True, "append": True}, False),
    ({"path": "p/__init__.py"}, False),
    ({"path": ".gitignore"}, False),
    ({"path": ".keep"}, False),
    ({"path": "a.json", "content": []}, False),
    ({"path": "a.txt", "data": "x"}, False),
])
def test_the_one_rule_for_a_lost_text(args, lost):
    """Fails where the turn loop and the tool judge the same call differently."""
    assert FS.write_text_lost(args) is lost


def test_the_second_refusal_names_another_way():
    """Fails where the model is told the same sentence again."""
    one, two = FS.empty_write_message("a b.txt"), FS.empty_write_message("a b.txt", miss=2)
    assert "cat >" not in one and "cat > 'a b.txt' <<'EOF'" in two and "2 in a row" in two


# ── minors 9, 10: the syntax check ────────────────────────────────────────────────────────────────────────

def _node():
    import shutil
    if not shutil.which("node"):
        pytest.skip("no node here")


def test_a_js_refusal_names_the_error_not_a_temp_file(box):
    """Fails where the refusal shows the path of the checker's temp file and no reason."""
    _node()
    (box / "a.js").write_text("const a = 1;\nconst b = 2;\n")
    r = str(_do(box, "edit", path="a.js", old_string="const b = 2;", new_string="const b = (2;"))
    assert "SyntaxError" in r and "line 2" in r and "/tmp" not in r and "/var/" not in r
    assert (box / "a.js").read_text() == "const a = 1;\nconst b = 2;\n"


def test_the_first_jsx_of_a_file_is_written(box):
    """Fails where a checker that does not know JSX refuses it."""
    _node()
    (box / "App.js").write_text("function App() {\n  return null;\n}\n")
    r = str(_do(box, "edit", path="App.js", old_string="return null;", new_string="return <div>hi</div>;"))
    assert r.startswith("SUCCESS") and "JSX" in r and "<div>hi</div>" in (box / "App.js").read_text()


def test_the_first_comment_of_tsconfig_is_written(box):
    """Fails where strict JSON judges a file whose reader takes comments; a real mistake is still refused."""
    p = box / "tsconfig.json"
    p.write_text('{\n  "strict": true\n}\n')
    r = str(_do(box, "edit", path="tsconfig.json", old_string='  "strict"', new_string='  // on purpose\n  "strict"'))
    assert r.startswith("SUCCESS") and "comments" in r
    bad = str(_do(box, "edit", path="tsconfig.json", old_string="true", new_string="tru"))
    p2 = box / "b.json"
    p2.write_text('{"a": 1}\n')
    bad2 = str(_do(box, "edit", path="b.json", old_string="1", new_string="1,"))
    assert not bad2.startswith("SUCCESS") and p2.read_text() == '{"a": 1}\n'
    assert not bad.startswith("SUCCESS") and '"strict": true\n' in p.read_text()


# ── minor 12 ──────────────────────────────────────────────────────────────────────────────────────────────

def test_a_move_into_itself_leaves_nothing_behind(box):
    """Fails where the target's folders are made before the move is refused."""
    (box / "d1").mkdir()
    (box / "d1" / "a.txt").write_text("a\n")
    r = str(_do(box, "move", path="d1", destination="d1/sub/x"))
    assert "itself" in r and not (box / "d1" / "sub").exists() and (box / "d1" / "a.txt").exists()


def test_an_addition_after_the_end_begins_on_its_own_line(box):
    """Fails where a longer value on the same line is called "text after the file's last lines", in the edit or in
    the refusal's advice."""
    adds = FS._adds_after_end
    twice = "[web]\ntimeout = 3\n\n[db]\ntimeout = 3\n"
    assert not adds(twice, "timeout = 3", "timeout = 30")
    assert adds(twice, "timeout = 3", "timeout = 3\nretries = 2")
    assert adds("a\nThe end.\nb\nThe end.\n", "The end.\n", "The end.\nChapter 2\n")
    assert not adds(twice + "x = 1\n", "timeout = 3", "timeout = 3\nretries = 2")
    (box / "f.ini").write_text(twice)
    r = str(_do(box, "edit", path="f.ini", old_string="timeout = 3", new_string="timeout = 30"))
    assert "occurs 2 times" in r and "append" not in r


# ── a delete keeps what it deletes ────────────────────────────────────────────────────────────────────────

def _shell_rm(box, name):
    from ghost_agent.tools import execute as ex
    import shutil
    ex._keep_versions_before_run(f"rm -rf {name}", box, "/workspace")
    p = box / name
    shutil.rmtree(p) if p.is_dir() else p.unlink()


@pytest.mark.parametrize("how", ["delete", "rm"])
@pytest.mark.parametrize("what", ["docs", "docs/n0.md"])
def test_a_restore_after_a_delete_brings_back_what_was_deleted(box, how, what):
    """Fails where a file this request had changed comes back as it was before the request, and the change is kept
    nowhere; the text from before the request stays a version too."""
    d = _docs(box)
    _do(box, "edit", path="docs/n0.md", old_string="note 0", new_string="hours of work")
    _do(box, "delete", path=what) if how == "delete" else _shell_rm(box, what)
    r = str(_do(box, "restore", path=what))
    assert r.startswith("SUCCESS") and (d / "n0.md").read_text() == "hours of work\n"
    texts = [FV.version_path(v, box).read_text() for v in FV.list_versions(d / "n0.md", box)]
    assert texts == ["note 0\n", "hours of work\n"]
    if what != "docs":
        before = FV.list_versions(d / "n0.md", box)[0].rsplit("@", 1)[1]
        assert before in r and "as it was when it was deleted" in r


def test_a_file_that_stands_again_is_restored_as_before_the_request(box):
    """Fails where the kept state at a delete hides the owner's text once the file is written again (§5AT), or a
    loop of deletes and writes fills the file's versions."""
    p = box / "a.txt"
    p.write_text("Elena's text\n")
    for i in range(5):
        _do(box, "write", path="a.txt", content=f"draft {i}\n")
        _do(box, "delete", path="a.txt")
    _do(box, "write", path="a.txt", content="last\n")
    vs = FV.list_versions(p, box)
    assert [FV.version_path(v, box).read_text() for v in vs] == ["Elena's text\n", "draft 4\n"]
    assert "as it was when it was deleted" in str(_do(box, "versions", path="a.txt"))
    _do(box, "restore", path="a.txt")
    assert p.read_text() == "Elena's text\n"


def test_versions_at_a_delete_have_their_own_places(box, monkeypatch):
    """Fails where they push the contents from before a request out of the file's five places."""
    monkeypatch.setattr(FV, "MIN_AGE_BEFORE_PRUNE_S", 0)
    p = box / "a.txt"
    for i in range(7):
        _next_request()
        p.write_text(f"before {i}\n")
        _do(box, "write", path="a.txt", content=f"mine {i}\n")
        _do(box, "delete", path="a.txt")
    texts = [FV.version_path(v, box).read_text() for v in FV.list_versions(p, box)]
    assert texts == [f"{w} {i}\n" for i in range(2, 7) for w in ("before", "mine")]


def test_a_spent_budget_still_records_what_is_kept(box, monkeypatch):
    """Fails where a changed file that no longer fits the call's budget is missing in the record of the delete."""
    d = _docs(box)
    _do(box, "edit", path="docs/n0.md", old_string="note 0", new_string="other")
    monkeypatch.setattr(FV, "MAX_FILES_PER_CALL", 0)
    _do(box, "delete", path="docs")
    _do(box, "restore", path="docs")
    assert (d / "n0.md").read_text() == "note 0\n"


def test_a_change_that_cannot_be_kept_at_the_delete_is_told(box, monkeypatch):
    """Fails where the delete promises everything and the restore silently brings an older text."""
    d = _docs(box)
    _do(box, "edit", path="docs/n0.md", old_string="note 0", new_string="x" * 300)
    monkeypatch.setattr(FV, "MAX_FILE_BYTES", 100)
    r = str(_do(box, "delete", path="docs"))
    assert "docs/n0.md" in r and "as it was before this request" in r
    r = str(_do(box, "restore", path="docs"))
    assert (d / "n0.md").read_text() == "note 0\n" and "as it was before this request" in r


def test_a_folder_restore_names_what_it_did_not_bring_back(box):
    """Fails where `build/` and version control data are missing without a word, or empty folders are."""
    d = _docs(box)
    for n in ("build", ".git", "empty/deep"):
        (d / n).mkdir(parents=True)
    (d / "build" / "plan.md").write_text("by hand\n")
    (d / ".git" / "HEAD").write_text("x\n")
    _do(box, "delete", path="docs")
    _next_request()
    r = str(_do(box, "restore", path="docs"))
    assert "docs/build/" in r and "docs/.git/" in r and "docs/empty/deep/" in r
    assert (d / "empty" / "deep").is_dir() and not (d / "build").exists()


def test_files_deleted_one_by_one_come_back_with_their_folder(box):
    """Fails where a folder that was never deleted as a whole names files that are there, or a stamp it has not."""
    d = _docs(box)
    _do(box, "write", path="docs/n0.md", content="newer\n")
    _do(box, "delete", path="docs/n1.md")
    r = str(_do(box, "restore", path="docs"))
    assert (d / "n1.md").exists() and (d / "n0.md").read_text() == "newer\n"
    assert "docs/n1.md" in r and "n0.md" not in r and "None" not in r


# ── the rest of the second reading ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,text,noted", [
    ("a.html", "Here is the page:\n```html\n<p>hi</p>\n```", True),
    ("a.html", '```html title="a.html"\n<p>hi</p>\n```', True),
    ("a.sql", "```sql\nselect 1;\n```", True),
    ("a.md", "```bash\nls\n```\n", False),
    ("a.txt", "```\nls\n```\n", False),
    ("README", "```\nls\n```\n", False),
    ("b.html", "<pre>\n```\nls\n```\n</pre>\n", False),
])
def test_a_fence_that_stays_at_an_end_of_the_file_is_told(box, name, text, noted):
    """Fails where a fence line opens or ends a page and nobody says so, or a Markdown file is nagged about its own."""
    r = str(_do(box, "write", path=name, content=text))
    assert (box / name).read_text() == text and ("code fence line" in r) is noted


def test_a_replace_that_leaves_a_fence_at_the_end_is_told(box):
    """Fails where only `write` tells it, or a fence the file already had is told again."""
    p = box / "t.sql"
    p.write_text("select 1;\n")
    r = str(_do(box, "replace", path="t.sql", content="select 1;", replace_with="So:\n```sql\nselect 2;\n```"))
    assert "code fence line" in r
    assert "code fence line" not in str(_do(box, "edit", path="t.sql", old_string="select 2;", new_string="select 3;"))


@pytest.mark.parametrize("path,text,want", [
    ("a.html", "```html\n<pre>\n```\ncode\n```\n</pre>\n```", "<pre>\n```\ncode\n```\n</pre>\n"),
    ("a.md", "```html\nx\n```\ntext\n```\ncode\n```", "```html\nx\n```\ntext\n```\ncode\n```"),
    ("a.yaml", "```js\na();\n```\ntext\n```js\nb();\n```\n", "```js\na();\n```\ntext\n```js\nb();\n```\n"),
    ("a.html", "```html\n<p>x</p>\n```\n<<<END OF FILE>>>", "<p>x</p>\n"),
])
def test_the_fence_round_a_continuation(path, text, want):
    """Fails where the wrapper of a round lands in the middle of the file, or a Markdown file loses its own fences."""
    from ghost_agent.core.write_continuation import END_MARKER
    got, done = clean_round(text.replace("<<<END OF FILE>>>", END_MARKER), path)
    assert got == want and done is ("<<<END" in text)


@pytest.mark.parametrize("name,ok", [("tsconfig.build.json", True), (".vscode/settings.json", True),
                                     ("package.json", False), ("composer.json", False), ("data.json", False)])
def test_only_files_that_take_comments_are_excused(box, name, ok):
    """Fails where a comment is let into package.json, which npm then cannot read."""
    p = box / name
    p.parent.mkdir(exist_ok=True)
    p.write_text('{\n  "a": 1\n}\n')
    r = str(_do(box, "edit", path=name, old_string='  "a"', new_string='  // why\n  "a"'))
    assert r.startswith("SUCCESS") is ok and ("// why" in p.read_text()) is ok


@pytest.mark.parametrize("text,excused", [
    ("let b = <T>2;\n", False),
    ("<div>\n  <p>hi</p>\n</div>\n", False),
    ("foo({{a:1}});\n", False),
    ("<p>a = <b>x</b></p>\n", False),
    ("const a = () => <Card title=\"x\" onClick={() => go()} />;\n", True),
    ("function A() {\n  return (\n    <><b>x</b></>\n  );\n}\n", True),
    ("const d = {{ data|tojson }};\n", True),
    ("const u = {{ url_for('a:b', x=1) }};\n", True),
])
def test_broken_script_is_not_excused_as_a_dialect(box, text, excused):
    """Fails where a type assertion, pasted markup or a brace too many "looks like JSX / a template"."""
    _node()
    r = str(_do(box, "write", path="a.js", content=text))
    assert ("That is right only if it is" in r) is excused, r
    assert ("SYNTAX CHECK FAILED" in r) is (not excused), r
    if excused:
        assert "does not parse" in r


def test_an_empty_file_is_made_once(box):
    """Fails where content='' for the same file is a SUCCESS again and again, and no strike ends the loop."""
    assert str(_do(box, "write", path="n.txt", content="")).startswith("SUCCESS")
    again = _do(box, "write", path="n.txt", content="")
    assert again.is_rejection and "nothing was changed" in str(again) and "cat > /workspace/n.txt" in str(again)
    assert str(_do(box, "write", path="n.txt", content="text\n")).startswith("SUCCESS")
    _do(box, "write", path="pkg/__init__.py", content="")
    assert not _do(box, "write", path="pkg/__init__.py", content="").is_rejection


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes everywhere")
@pytest.mark.parametrize("op", ["edit", "replace", "block"])
def test_an_edit_of_a_read_only_file_says_what_write_says(box, op):
    """Fails where the refusal shows the path on the host and no way that works."""
    p = box / "ro.txt"
    p.write_text("keep this\n")
    p.chmod(0o444)
    kw = {"edit": dict(old_string="keep this", new_string="x"), "replace": dict(content="keep this", replace_with="x"),
          "block": dict(content=_block("keep this", "x"))}[op]
    r = str(_do(box, "edit" if op == "edit" else "replace", path="ro.txt", **kw))
    assert "read-only" in r and "chmod u+w /workspace/ro.txt" in r and str(box) not in r
    assert p.read_text() == "keep this\n"


def test_a_file_named_twice_by_one_delete_comes_back_as_it_was(box):
    """Fails where `rm -f d/*.txt; rm -rf d` makes the folder's record name the text from before the request, and
    the restore says that the newer one was not kept."""
    d = box / "d"
    d.mkdir()
    (d / "b.txt").write_text("owner\n")
    _do(box, "write", path="d/b.txt", content="request\n")
    kept, skipped = FV.keep_previous([d / "b.txt", d], box, removes=True)
    assert len(kept) == 1 and not skipped
    (d / "b.txt").unlink()
    d.rmdir()
    r = str(_do(box, "restore", path="d"))
    assert (d / "b.txt").read_text() == "request\n" and "NOT restored" not in r


def test_after_delete_restore_and_write_the_owners_text_is_what_restore_finds(box):
    """Fails where the write after a restore keeps the request's own text as a new version from before it."""
    p = box / "a.txt"
    p.write_text("owner\n")
    _do(box, "write", path="a.txt", content="one\n")
    _do(box, "delete", path="a.txt")
    _do(box, "restore", path="a.txt")
    assert p.read_text() == "one\n"
    _do(box, "write", path="a.txt", content="two\n")
    _do(box, "restore", path="a.txt")
    assert p.read_text() == "owner\n"
