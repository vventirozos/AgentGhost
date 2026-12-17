"""§4XU-b — what a finished step's calls returned, as a few short rows for the dashboard's tiles.

The turn loop hands ``ProgressNarrator.after_batch`` each call's arguments and full result; this module reads a
result (text written for the model) into ``{"tool", "kind", "rows"}``:

  kind "list"     rows = [[title, subtitle], …]            search hits, memories, a page
  kind "code"     rows = [["cmd"|"out"|"add"|"del"|"err", line], …]
  kind "picture"  path = "/api/download/…"                  the page fetches it with its own key

Rules: only a client that asked gets them (``X-Ghost-Results: 1``: the owner's dashboard); they are never logged
and never kept in the turn record; every text is redacted BEFORE it is cut (a cut token escapes the patterns); an
input is bounded before any pattern runs; a result no reader knows gives no preview — the step keeps its sentence.
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import unquote, urlsplit

PREVIEWS_PER_STEP = 3
ROWS = 5
TEXT_CHARS = 110
#: how much of a result is read at all (the event loop runs this)
READ_CHARS = 16_000
CHUNK_CHARS = 1_500
#: a step's previews stop here: the redactor is slow on some hostile text, and a page or a program can print it
BUDGET_S = 0.04
CALLS_TRIED = 8

_PAGES_RE = re.compile(r"(?m)^READ FROM PAGES \(")           # tools/search.WEB_READ_HEAD: a page's own headings follow
#: a result's heading opens the list or follows the closing `[Source: …]` line of the one before
_HIT_RE = re.compile(r"(?m)^### (\d+)\. (.+)$")
_HIT_LINK_RE = re.compile(r"(?m)^\[(?:Source|Onion): (\S+?)\]?(?:\s|$)")
_SOURCE_RE = re.compile(r"(?m)^### SOURCE: (\S+)\n(.*)$")
_EXIT_RE = re.compile(r"(?m)^EXIT CODE: (\d+)(.*)$")
_OUTPUT_HEAD = "STDOUT/STDERR:\n"
#: a line a tool adds for the model, not something the program printed
_FOR_MODEL_RE = re.compile(r"^\s*(?:\[(?:NOTE|SYSTEM|Note|HINT|⚠)|⚠|SYSTEM\b|NOTE:|HINT:|---\s)")
#: the TOOL's own line for its picture, never a link found in a page's text
_DRAWN_RE = re.compile(r"(?mi)^!\[generated image\]\((/api/download/[^\s()]+\.(?:png|jpe?g|webp|gif))\)")
_SHOT_RE = re.compile(r"(?mi)^DOWNLOAD: (/api/download/[^\s()]+\.(?:png|jpe?g|webp|gif))$")
#: files whose content is a secret whatever its shape
_SECRET_NAME_RE = re.compile(
    r"(?i)(?<!process)(?<!meta)\.env(?![\w(])(?!\.\w+\s*[)=;,])|(?:^|[\s/])secrets?/|"
    # a data file, or a bare name, that says it: "token.txt", "aws_credentials"; not "tokenizer.py"
    r"(?:secret|credential|password|passwd|passphrase|api[-_ ]?key|token|cookie)s?\.(?:txt|json|ya?ml|ini|cfg|conf|toml|csv|sqlite|db)\b|"
    r"(?:^|/|\w[-_.])(?:secret|credential|password|passwd|api[-_]?key|token)s?(?=$|[\s'\"])|"
    r"(?:^|[\s/])id_(?:rsa|dsa|ecdsa|ed25519)\b|\.(?:netrc|pgpass|npmrc|pypirc|htpasswd|my\.cnf|kube|ssh|gnupg|aws)\b|"
    r"\.(?:pem|key|p12|pfx|jks|keystore|kdbx|ppk|asc|gpg|ovpn)\b(?!\()")
_SECRET_TEXT = ("PRIVATE KEY",)
#: the blocks tools/execute.py appends for the model; they always come after the output
_ADVICE_RE = re.compile(r"(?m)^(?:--- 💡 (?:DIAGNOSTIC HINT|SANDBOX |NO DATABASE SERVER)|⚠ ANONYMITY)")
#: the end of a cut text that may be half a token
_CUT_TOKEN_RE = re.compile(r"[A-Za-z0-9_+/=.~:@%-]+\Z")
#: recall marks a row the owner wants shown only on request (tools/memory.py)
_ON_REQUEST = "on-request owner value"


def _redact(text: str) -> str:
    from .progress import _redact as redact
    return redact(text)


def _line(text: Any, n: int = TEXT_CHARS) -> str:
    """One redacted line of at most ``n`` characters."""
    s = str(text or "")
    if any(k in s for k in _SECRET_TEXT):
        return ""
    if len(s) > 4 * n:                             # whole words only: a cut token passes the patterns
        s = _CUT_TOKEN_RE.sub("", s[: 4 * n])
    s = " ".join(_redact(s).split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _site(url: str) -> str:
    """The host of an address: never its path or query (a link can carry a token)."""
    try:
        host = (urlsplit(str(url or "").strip()).hostname or "").removeprefix("www.")
    except ValueError:
        return ""
    if host.endswith(".onion") and len(host) > 24:
        host = host[:8] + "…" + host[-10:]
    return host[:60]


def _lines(text: str, mark: str, n: int, *, last: bool = False) -> List[List[str]]:
    """``n`` non-empty lines of ``text`` (its first, or its last), indentation kept."""
    text = str(text or "")
    if any(s in text for s in _SECRET_TEXT):
        return []
    if len(text) > CHUNK_CHARS:                    # whole lines only: half a token would pass the patterns
        if last:
            tail = text[-CHUNK_CHARS:].partition("\n")[2]
            text = tail if tail.strip() else _CUT_TOKEN_RE.sub("", text.rstrip().rpartition("\n")[2][:CHUNK_CHARS])
        else:
            head = text[:CHUNK_CHARS].rpartition("\n")[0]
            text = head if head.strip() else _CUT_TOKEN_RE.sub("", text[:CHUNK_CHARS])
    rows = [ln.rstrip().expandtabs(4) for ln in _redact(text).splitlines() if ln.strip()]
    rows = rows[-n:] if last else rows[:n]
    return [[mark, ln if len(ln) <= TEXT_CHARS else ln[: TEXT_CHARS - 1] + "…"] for ln in rows]


def _list(rows: List[List[str]]) -> Optional[Dict[str, Any]]:
    rows = [r for r in rows if r[0]][:ROWS]
    return {"kind": "list", "rows": rows} if rows else None


def _code(rows: List[List[str]]) -> Optional[Dict[str, Any]]:
    return {"kind": "code", "rows": rows} if rows else None


# ── one reader per kind of result ────────────────────────────────────────────

def _search(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    cut = _PAGES_RE.search(res)
    listing = res[: cut.start()] if cut else res
    hits = list(_HIT_RE.finditer(listing))
    # a snippet can carry a heading of its own: numbers out of order mean one did, and which is not knowable here
    if [int(m.group(1)) for m in hits] != list(range(1, len(hits) + 1)):
        return None
    rows = []
    for i, m in enumerate(hits[:ROWS]):
        block = listing[m.end(): hits[i + 1].start() if i + 1 < len(hits) else len(listing)]
        links = _HIT_LINK_RE.findall(block)          # the tool's own line is the last one
        if not links:                                # every hit has one: a planted heading took it
            return None
        rows.append([_line(m.group(2), 80), _site(links[-1])])
    return _list(rows)


def _research(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    rows, seen = [], set()
    for m in _SOURCE_RE.finditer(res):
        site = _site(m.group(1))
        if site and site not in seen:
            seen.add(site)
            rows.append([site, "Could not be read" if m.group(2).startswith("Error") else ""])
    return _list(rows)


def _execute(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    code = _EXIT_RE.search(res)
    if not code:
        return None
    cmd = str(args.get("command") or args.get("filename") or "").strip()
    rows = _lines("$ " + cmd, "cmd", 1) if cmd else []
    if code.group(1) == "0" and "(" in code.group(2):      # promoted: the text is instructions for the model
        return _code(rows + [["out", "Still running in the background"]])
    failed = code.group(1) != "0"
    _, _, out = res.partition(_OUTPUT_HEAD)
    advice = _ADVICE_RE.search(out)
    if advice:
        out = out[: advice.start()]
    if not _SECRET_NAME_RE.search(cmd):
        out = "\n".join(ln for ln in out.splitlines() if not _FOR_MODEL_RE.match(ln))
        rows += _lines(out, "err" if failed else "out", ROWS, last=True)
    if failed:
        rows.append(["err", f"exit code {code.group(1)}"])
    return _code(rows)


def _changed(old: str, new: str) -> tuple:
    """Both texts without the lines they share at the start and at the end."""
    a, b = old.splitlines(), new.splitlines()
    i, n = 0, min(len(a), len(b))
    while i < n and a[i] == b[i]:
        i += 1
    k = 0
    while k < n - i and a[-1 - k] == b[-1 - k]:
        k += 1
    return "\n".join(a[i: len(a) - k]), "\n".join(b[i: len(b) - k])


def _files(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    op = str(args.get("operation") or args.get("action") or "").strip().lower()
    path = str(args.get("path") or args.get("filename") or "")
    if _SECRET_NAME_RE.search(path):
        return None
    head = [["cmd", _line(path)]] if path else []
    if op in ("replace", "edit"):
        old, new = str(args.get("old_string") or ""), str(args.get("new_string") or "")
        if any(k in old or k in new for k in _SECRET_TEXT):      # before the shared BEGIN/END lines go
            return None
        old, new = _changed(old, new)
        body = _lines(old, "del", 3) + _lines(new, "add", 3)
    elif op == "write":
        body = _lines(args.get("content"), "add", ROWS)
    elif op in ("read", "read_chunked", "search", "find", "list_files", "outline"):
        first, _, rest = res.partition("\n")
        text = rest if first.startswith("---") or op == "list_files" else res
        body = _lines("\n".join(
            ln for ln in text.splitlines()
            if not _FOR_MODEL_RE.match(ln) and not (op != "read" and _SECRET_NAME_RE.search(ln.partition(":")[0]))), "out", ROWS)
    else:
        return None
    return _code(head + body) if body else None


def _browser(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    first, _, rest = res.partition("\n")                   # "--- BROWSER … ---", then the tool's own lines
    head = (first + "\n" + rest).partition("\n--- ")[0] if not first.startswith("--- ") else rest.partition("\n--- ")[0]
    if str(args.get("operation") or "").strip().lower() == "screenshot":
        pic = _picture(_SHOT_RE.search(head))
        if pic:
            return pic
    title = re.search(r"(?m)^(?:FINAL_)?TITLE: (.+)$", head)
    url = re.search(r"(?m)^(?:FINAL_)?URL: (\S+)", head)
    site = _site(url.group(1)) if url else ""
    name = _line(title.group(1), 80) if title and title.group(1).strip() != "None" else ""
    return _list([[name or site, site if name else ""]])


def _picture(m: Any) -> Optional[Dict[str, Any]]:
    if not m or ".." in unquote(m.group(1)).split("/"):
        return None
    return {"kind": "picture", "path": m.group(1)}


def _drawn(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    return _picture(_DRAWN_RE.search(res))


def _documents(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    parts = re.split(r"(?m)^--- \[\d+\] \([^\n]*\) ---\n", res)[1: ROWS + 1]
    return _list([[_line(p), _line(args.get("filename"), 50)] for p in parts])


def _recall(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    rows = []
    for block in re.split(r"(?m)^(?=SOURCE: )", res)[1:]:
        if len(rows) >= ROWS:
            break
        m = re.search(r"(?m)^CONTENT: (.+)$", block)
        if m and _ON_REQUEST not in block:
            rows.append([_line(m.group(1)), ""])
    return _list(rows)


def _words(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    text = "\n".join(ln for ln in res.splitlines() if not _FOR_MODEL_RE.match(ln))
    return _list([[_line(text, 220), ""]])


_READERS: Dict[str, Callable[[Dict[str, Any], str], Optional[Dict[str, Any]]]] = {
    "web_search": _search, "darkweb_search": _search,
    "deep_research": _research, "darkweb_research": _research,
    "execute": _execute, "file_system": _files, "browser": _browser,
    "image_generation": _drawn, "vision_analysis": _words,
    "knowledge_base": _documents, "recall": _recall,
}


def _why(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    """A call whose own status says failed (`how`, from `progress._how`) shows why, and nothing that reads as done (a failed write is not "+ the text")."""
    what = args.get("path") or args.get("filename") or args.get("query") or args.get("url") or ""
    what = _site(what) if "://" in str(what) else _line(what)
    why = next((ln for ln in res.splitlines()
                if ln.strip() and not _FOR_MODEL_RE.match(ln) and not ln.startswith(("[", "OP: ")) and ln != "STATUS: ERROR"), "")
    return _code(([["cmd", what]] if what else []) + [["err", _line(why) or "It failed"]])


def _readable(res: str, read: Any) -> str:
    """At most about ``READ_CHARS`` of a result, cut where no token and no row is split."""
    if len(res) <= READ_CHARS:
        return res
    if read is _execute:                            # a long output ends in what matters
        return (res[: READ_CHARS // 2].rpartition("\n")[0] + "\n" + res[-READ_CHARS // 2:].partition("\n")[2])
    res = res[:READ_CHARS].rpartition("\n")[0]
    # a memory's "on request only" note follows its text: a row cut before its end is not shown
    return res.rpartition("\nSOURCE: ")[0] if read is _recall else res


def previews(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The previews of a step's calls (``{"tool", "args", "result", "how"}``, as ``after_batch`` builds them),
    the first ``PREVIEWS_PER_STEP`` that have one. A refused call ran nothing: none. Never raises."""
    out: List[Dict[str, Any]] = []
    until = time.perf_counter() + BUDGET_S
    for c in list(calls or [])[:CALLS_TRIED]:
        if len(out) >= PREVIEWS_PER_STEP or time.perf_counter() > until:
            break
        try:
            key = str(c.get("tool") or "")
            read = _READERS.get(key.split(".", 1)[0])
            how = c.get("how")
            if read is None or how == "refused":
                continue
            if how == "failed" and read is not _execute:
                read = _why
            args = c.get("args")
            p = read(args if isinstance(args, dict) else {}, _readable(str(c.get("result") or ""), read))
            if p:
                out.append({"tool": key, **p})
        except Exception:  # noqa: BLE001 — a preview never breaks a step
            continue
    return out
