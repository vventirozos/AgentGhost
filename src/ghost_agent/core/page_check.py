"""§4UU-1 — load a web page headless RIGHT AFTER the write that changed it.

Measured (25 days, 38 owner coding turns): 21 turns drove the browser 120
times to test what they built, 27 of those calls failed, and a real bug
("build is not a function", req bcd86f13) surfaced only after 23 browser
calls. The WEB-EXEC arm already loads every written page headless — but only
after the reply, as a verdict the model never reads.

The rule: a successful `file_system` write / edit of a web file
(.html/.htm/.js/.mjs/.css) — the LAST such write of its tool batch, and not a
file still open for parts — loads the page it belongs to (the page itself, or
the `index.html` next to an edited script) with the same probe WEB-EXEC uses,
and the result is added to that write's tool result:

* `[PAGE CHECK] ✓` — loaded, no uncaught JS exception;
* `[PAGE CHECK] ✗` — the page throws on load, with the exceptions (and the
  console errors after them);
* nothing for a script / stylesheet with no page to load, and a short
  "could not be loaded here" for an HTML page the probe could not run.

The write keeps its own status: this is information, not a block. The note
names the page and the scripts it loads, and the claim arm
(`core/code_claims.py`) reads it back from the write's row — live and in the
census alike — as a RUN of each of them (a clean load) or a FAILED run (a
page that throws).

`GHOST_PAGE_CHECK=0` turns it off.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Tuple

#: a write to one of these may change what a page does on load
WEB_TRIGGER_EXTS = (".html", ".htm", ".js", ".mjs", ".css")
_HTML_EXTS = (".html", ".htm")

#: `<script src=…>` — quoted or not; never `data-src` (a lazy-load attribute runs nothing by itself)
_SCRIPT_SRC_RE = re.compile(r"<script\b[^>]*?(?<![\w-])src\s*=\s*(?:[\"']([^\"'#?]+)|([^\s>\"'#?]+))", re.I)
#: an inline `<script>` body (module imports inside it count)
_INLINE_SCRIPT_RE = re.compile(r"<script\b(?![^>]*\bsrc\s*=)[^>]*>(.*?)</script>", re.I | re.S)
_MODULE_IMPORT_RE = re.compile(
    r"(?:\bimport\s+(?:[\w$*{}\s,]+\s+from\s+)?|\bimport\s*\(\s*|\bexport\s+[\w$*{}\s,]+\s+from\s+)"
    r"[\"'`](\.{1,2}/[^\"'`?#]+)")

#: §4XC M2: bytes read of a page or one of its scripts (was a 400k-CHAR slice
#: taken after reading the whole file)
_PAGE_READ_CAP = 400_000


def read_text_capped(path, cap, root=None):
    """Bounded read, never through a link. With ``root`` (§4XC r1) the file is
    re-walked from the OUTER sandbox root with O_NOFOLLOW at every component
    (`host_paths.read_capped(root=…)`), so a parent swapped for a link after
    the `_inside` check is refused rather than followed."""
    from ..utils.host_paths import read_text_capped as _r, sandbox_boundary
    if root is None:
        return _r(path, cap)
    return _r(Path(path).resolve(), cap, root=sandbox_boundary(root))

def enabled() -> bool:
    return os.environ.get("GHOST_PAGE_CHECK", "1").strip().lower() not in ("0", "off", "false", "no")


def is_web_path(path) -> bool:
    return str(path or "").lower().endswith(WEB_TRIGGER_EXTS)


def is_html_path(path) -> bool:
    return str(path or "").lower().endswith(_HTML_EXTS)


def _inside(p: Path, root: Path) -> bool:
    """Inside ``root`` AND inside the outer sandbox root (§4XC r1: a resolved
    project scope resolves into the host once it is a link)."""
    try:
        p.resolve().relative_to(root.resolve())
    except (ValueError, OSError):
        return False
    from ..utils.host_paths import within_sandbox
    return within_sandbox(p, root)


def loaded_names(page: Path, root: Path, *, depth: int = 4) -> set:
    """Basenames (casefold) of the page and of the local scripts it loads that EXIST: `<script src>` and,
    `depth` levels down, relative ES-module imports (from script files and inline module scripts). Only files
    inside `root` are read; a missing file is not named (it never ran)."""
    names = {page.name.casefold()}
    try:
        html = read_text_capped(page, _PAGE_READ_CAP, root)   # §4XC M2 + r1: bounded, pinned walk
    except (OSError, ValueError):
        return names
    frontier = []
    for q, bare in _SCRIPT_SRC_RE.findall(html):
        src = q or bare
        if re.match(r"(?i)^(?:[a-z][a-z0-9+.\-]*:)?//", src):
            continue                                   # a remote script is not this request's code
        frontier.append((page.parent / src.lstrip("/")) if not src.startswith("/") else (root / src.lstrip("/")))
    for body in _INLINE_SCRIPT_RE.findall(html):
        frontier += [page.parent / rel for rel in _MODULE_IMPORT_RE.findall(body)]
    seen = set()
    for _ in range(max(1, depth)):
        nxt = []
        for f in frontier:
            key = str(f)
            if key in seen or not _inside(f, root) or not f.is_file():
                continue
            seen.add(key)
            names.add(f.name.casefold())
            try:
                text = read_text_capped(f, _PAGE_READ_CAP, root)  # §4XC M2 + r1: bounded, pinned walk
            except (OSError, ValueError):
                continue
            nxt += [f.parent / rel for rel in _MODULE_IMPORT_RE.findall(text)]
        frontier = nxt
    return names


#: the check's own lines — whole lines, so file text the tool echoes elsewhere never reads as one
_CLEAN_LINE = "[PAGE CHECK] ✓ loaded '{pages}' headless: no uncaught JS exception. Ran: {names}."
_THROW_LINE = ("[PAGE CHECK] ✗ '{pages}' FAILS on load (an uncaught exception, or its own files did not load) — the "
               "page is broken; fix this before anything else. Ran: {names}.")
#: §4XO (step 2 of the voxel project): an ES-module page no running service covers is loaded from disk, where
#: a browser refuses module scripts — "the page is broken; fix this before anything else" on every write of every
#: task, while the project's own http check passed; each task reasoned it away ("pre-existing, not caused by my
#: change"). Still a ✗ (the claim ledger reads it as the page's failed run — its own http test clears that).
_FROM_DISK_MARK = "' did not run from disk (file://): it loads ES modules"
_FROM_DISK_LINE = ("[PAGE CHECK] ✗ '{pages}' did not run from disk (file://): it loads ES modules, which a browser "
                   "refuses from a file. Its code is UNTESTED by this load — not broken by it: a page meant to be "
                   "served needs an http load (its own test over its server, or a running `run` service, which "
                   "this check then uses). Ran: {names}.")
_ERROR_LINE_RE = re.compile(r"^\s*• \[error\].*$", re.M)
#: review: file:// wording ONLY — "Failed to load module script" is also an HTTP load's MIME-type failure (a
#: server answering text/html for a wrong path), which is real breakage
_DISK_MODULE_RE = re.compile(r"from origin 'null' has been blocked|Cross origin requests are only supported"
                             r"|at 'file:///")
#: `_local_load_failures` keeps the first 6 lines: a full block may have cut a missing file
_BLOCK_LINE_CAP = 6


def _only_disk_module_refusal(block) -> bool:
    """True when a load's failure block is ONLY the browser refusing ES modules from file:// (no exception, no
    missing file)."""
    text = str(block or "")
    if "UNCAUGHT JS EXCEPTIONS" in text:
        return False
    errs = _ERROR_LINE_RE.findall(text)
    return bool(errs) and len(errs) < _BLOCK_LINE_CAP and all(_DISK_MODULE_RE.search(e) for e in errs)


#: §5AV V-5: a server-side template (`{% … %}`, `<% … %>`, `<?php`). Never a bare `{{`: React and Vue pages hold it
_TEMPLATE_RE = re.compile(r"\{%-?\s*\w[^{}\n]*%\}|<%[=\-\s]|<\?(?:php\b|=)", re.I)
#: … not the ones a page only shows (`<pre>`, `<code>`) or fills in itself (`<script type="text/template">`)
_SHOWN_TEMPLATE_RE = re.compile(r"<(pre|code|script(?=[^<>]*?\btype\s*=\s*[\"']?text/(?!javascript)))\b(?:(?!<\1\b).)*?</\1>",
                                re.I | re.S)
#: a script of another host
_FAR_SCRIPT_RE = re.compile(r"<script\b[^<>]*?(?<![\w-])src\s*=\s*[\"']?((?:https?:)?//[^\s\"'<>]+)", re.I)
#: the console's word that an address did not load; and a script from the server's root (`/socket.io/…`), lost under file://
_LOST_ADDRESS_RE = re.compile(r"^\s*• \[error\] (\S+?)(?::\d+)* — Failed to load resource: net::", re.M)      # a 404 is the page's own wrong address
_ROOT_SCRIPT_LOST_RE = re.compile(
    r"^\s*• \[error\] file:///(?!workspace/)\S+?\.(?:m?js|cjs)(?:[?#]\S*?)?(?::\d+)* — .*ERR_FILE_NOT_FOUND", re.M)
_NOT_DEFINED_RE = re.compile(r"(?<![\w$])([\w$]+) is not defined\b")
_EXCEPTION_LINE_RE = re.compile(r"^\s*• (?!\[(?:error|warning)\])(?:\[exception\] )?(.+?)\s*$", re.M)
#: libraries whose global is not their file's name
_LIBRARY_GLOBALS = {"l": "leaflet", "$": "jquery", "_": "lodash"}
#: the sentence that quotes the error says it is over, or tells what was done about it
_ERROR_IS_OVER_RE = re.compile(
    r"\b(?:fixed|fixes|resolved|solved|corrected|added|gone|no\s+longer|any\s?more|was|were|threw|reported|earlier|if"
    r"|(?:not|never)\s+(?:throw|fail|break|crash|show)\w*)\b|n't\s+(?:throw|fail|break|crash|show)", re.I)
_QUOTING_RE = re.compile(r"[`*\"“”]")


def _exceptions(block) -> List[str]:
    text = str(block or "")
    return _EXCEPTION_LINE_RE.findall(text) if "UNCAUGHT JS EXCEPTIONS" in text else []


def _reply_reports(reply, errors) -> bool:
    """The reply quotes the error's own text in a sentence that does not say it is over."""
    texts = [_QUOTING_RE.sub("", re.sub(r"^\w*Error: ", "", e)).strip().rstrip(".").casefold() for e in errors]
    for sent in re.split(r"(?<=[.!?])\s+|\n", _QUOTING_RE.sub("", str(reply or ""))):
        low = sent.casefold()
        if any(" " in t and re.search(r"(?<![\w$])" + re.escape(t) + r"(?!\w)", low) for t in texts):
            if not _ERROR_IS_OVER_RE.search(low):
                return True
    return False


def _from_lost_script(name, html, block) -> bool:
    """``name`` is the global of another host's script — by the script's FILE name, never its address — which the
    console says did not load, and the page does not define it itself."""
    n = re.escape(name)
    if re.search(rf"\b(?:let|const|var|function|class)\s+{n}(?![\w$])|(?:(?<![\w$.-])|\bwindow\.){n}\s*=(?!=)", html):
        return False
    want = _LIBRARY_GLOBALS.get(name.casefold(), name.casefold())
    lost = {re.split(r"[?#]", u)[0].partition("//")[2] for u in _LOST_ADDRESS_RE.findall(block)}
    for src in _FAR_SCRIPT_RE.findall(html):
        address = re.split(r"[?#]", src)[0].partition("//")[2]
        if address not in lost:
            continue
        parts = [p for p in re.split(r"[^a-z0-9$]+", address.partition("/")[2].rsplit("/", 1)[-1].casefold()) if p]
        if want in parts or want == "".join(parts[:2]):
            return True
    return False


def not_refutable(block, *, reply="", written=(), ran=(), html="") -> str:
    """§5AV V-5: why a page's FAILED load says nothing against this reply ("" when it does): modules opened from
    disk, a script this page does not load, a template, a library that did not arrive, or a reply that reports the
    error itself."""
    if _only_disk_module_refusal(block):
        return "it loads ES modules, which need a server"
    files = [str(w).replace("\\", "/").rsplit("/", 1)[-1].casefold() for w in written]
    if files and not any(f in ran or f in str(block).casefold() for f in files):     # (a page runs itself)
        return "the page does not load the file this turn wrote"
    html, errors = str(html or ""), _exceptions(block)
    if _TEMPLATE_RE.search(html) and _TEMPLATE_RE.search(_SHOWN_TEMPLATE_RE.sub("", html)):
        return "it is a template, which its server fills in"
    names = [m.group(1) if m else "" for m in (_NOT_DEFINED_RE.search(e) for e in errors)]
    # opened from disk, a script address from the server's root resolves nowhere
    if (not errors or all(names)) and _ROOT_SCRIPT_LOST_RE.search(str(block)) or (
            errors and all(n and _from_lost_script(n, html, str(block)) for n in names)):
        return "a script from another place did not load"
    if _reply_reports(reply, errors):
        return "the reply reports this error"
    return ""


_LINE_RE = re.compile(r"^\[PAGE CHECK\] (✓|✗) .*? Ran: ([^\n]*?)\.$", re.M)


def log_line(pages, block, n_ran: int) -> tuple:
    """(text, level) of the agent's "Page Check" log line. §4XO (final run): a from-disk module refusal is no throw —
    the log said "throws on load" on every write while the model was told "did not run from disk … UNTESTED"."""
    disk = bool(block) and _only_disk_module_refusal(block)
    text = (f"'{pages}' did not run from disk (ES modules need a server)" if disk
            else f"'{pages}' throws on load" if block else f"'{pages}' loaded clean")
    return text + f" — ran {n_ran} file(s)", ("INFO" if (disk or not block) else "WARNING")


def note_for(result, wrote_html: bool, names=(), *, local_fetch: bool = False) -> str:
    """The text added to the write's tool result for the probe's `result` (`_execute_web_artifact`'s shape:
    `(pages, "")` clean, `(page, block)` throws, None could not run). `names` = the files the load ran."""
    listed = ", ".join(sorted({str(n) for n in names if n})) or "-"
    if result is None:
        if not wrote_html:
            return ""
        if local_fetch:                       # review r2: the serve advice must not out-rank the double-click case
            return ("\n\n[PAGE CHECK] not run — the page calls the network and no running sandbox service covers it. "
                    "If it is meant to be SERVED, start it with the `run` tool and exercise it over http before you say "
                    "it works; if it must open from disk, see the note below. Otherwise say it is untested.")
        return ("\n\n[PAGE CHECK] not run — the page could not be loaded headless here (it calls the network and "
                "no running sandbox service covers it, or the load itself failed). Start it as a server with the `run` "
                "tool and exercise it over http (browser interact, or its tests) before you say it works, or say it "
                "is untested.")
    pages, block = result
    if block and _only_disk_module_refusal(block):
        return "\n\n" + _FROM_DISK_LINE.format(pages=pages, names=listed) + "\n" + str(block).strip()
    if block:
        return "\n\n" + _THROW_LINE.format(pages=pages, names=listed) + "\n" + str(block).strip()
    return "\n\n" + _CLEAN_LINE.format(pages=pages, names=listed)


#: `fetch('sales.json')` / `fetch("./data/x.csv")` — a page's own data file, by a relative URL
_LOCAL_FETCH_RE = re.compile(r"""\bfetch\s*\(\s*(['"`])(?!https?:|//|/api/|\$\{)([^'"`\s?#]+\.(?:jsonl?|ndjson|csv|tsv|txt|md|xml|geojson))"""
                             r"""(?:[?#][^'"`]*)?\1""", re.I)
_LOCAL_FETCH_NOTE = (
    "\n[PAGE CHECK] note: the page fetches its own data file(s) {files} by a relative URL. Opened by double-click "
    "(file://) a browser blocks that fetch, so the page shows no data there — and an http check does not test that "
    "case. If it must open from disk, put the data in the page (inline JSON, or a `<script src=\"data.js\">` that "
    "sets a variable) and check it over file://; otherwise tell the user it needs a server.")


def local_fetch_note(page_texts) -> str:
    """ft live 11-18 (w4_dash): the note for pages that fetch a relative data file ("" when none does)."""
    files = []
    for text in page_texts or ():
        text = str(text or "")
        for m in _LOCAL_FETCH_RE.finditer(text):
            lead = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
            lead = re.sub(r"'[^'\n]*'|\"[^\"\n]*\"|`[^`\n]*`", "''", lead)     # strings are not comments
            if re.search(r"(?<![:\\])//|/\*|<!--", lead) or lead.lstrip().startswith("*"):
                continue                      # a commented-out line (final review: a regex strip ate real code)
            if m.group(2) not in files:
                files.append(m.group(2))
    return _LOCAL_FETCH_NOTE.format(files=", ".join(f"'{f}'" for f in files[:4])) if files else ""


def checks_in(text) -> List[Tuple[bool, set]]:
    """The page checks a write's tool result carries: [(ok, {basename casefold, …}), …]."""
    m = _LINE_RE.search(str(text or ""))        # the FIRST only: what follows a ✗ line is the page's own text
    if not m:
        return []
    # §4XO run 1 (task 1, 28aa762f6108): the from-disk refusal is "UNTESTED by this load — not broken by it", yet its
    # ✗ booked index.html + main.js as a FAILED run; the passing http test never names index.html, so the mark stuck
    # and fired a repair round after "[scaffold] PASS". No verdict either way.
    if m.group(0).startswith(_FROM_DISK_LINE.split("{pages}", 1)[0]) and _FROM_DISK_MARK in m.group(0):
        return []
    keys = {n.strip().casefold() for n in m.group(2).split(",") if n.strip() and n.strip() != "-"}
    return [(m.group(1) == "✓", keys)] if keys else []
