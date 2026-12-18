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
HARD_STOP = 5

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
# §4XY: a name may hold spaces and brackets; the line is the tool's own, so it is read to its end
_DRAWN_RE = re.compile(r"(?mi)^!\[generated image\]\((/api/download/[^\n]+?\.(?:png|jpe?g|webp|gif))\)[ \t]*$")
#: tools/chart.py: the tool's OWN line (the one right under its instruction), never a line that file text could pose as
_CHART_RE = re.compile(r"where the chart belongs:\n\n!\[[^\]\n]*\]\((/api/download/(?:projects/[^/\n]+/)?"
                       r"chart_[a-z0-9_]+\.chart\.png)\)[ \t]*\n")
_SHOT_RE = re.compile(r"(?mi)^DOWNLOAD: (/api/download/[^\n]+?\.(?:png|jpe?g|webp|gif))[ \t]*$")
_PDF_RE = re.compile(r"(?m)^\[📄 (.+) \(PDF\)\]\(/api/download/[^\n]+\)")
_PDF_SIZE_RE = re.compile(r"PDF report generated \((\d+) page\(s\)")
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


#: an argument longer than this is not searched for a secret's name (the event loop runs the search:
#: 5 MB took half a second); its output is then not shown at all
NAME_CHARS = 200_000
#: §4XY r2 — a tile does not try to mask the values in settings or credentials: three rounds of patterns missed in
#: both directions. Text that LOOKS like either is not shown at all (`HIDDEN`), and some harmless settings with it.
HIDDEN = "Hidden: it looks like settings or credentials"
#: names whose value is a secret whatever it looks like …
#: (the short ones only as a word of their own: `bypass`, `author`; the long ones inside a name too: `PGPASSWORD`)
_LOOSE_KEY = (r"(?:(?<![A-Za-z])(?:pass(?:code|wd)?|pw|pwd|psk|auth(?:n|z|orization|entication)?|bearer)|passw(?:or)?d|"
              r"passphrase|secret[-_ ]?keys?|secrets?|tokens?|api[-_ ]?keys?|access[-_ ]?keys?|private[-_ ]?keys?|credentials?)")
#: … and names that are everyday words too: only a value shaped like a key counts (`key: 9f8a7b6c5d4e3f2a`, not `key: theme`)
_STRICT_KEY = r"(?:key|sid|session(?:[-_ ]?id)?|cookies?|salt|signature|pin|csrf)"
_KEYLIKE = re.compile(r"(?=\S*\d)[A-Za-z0-9+/=_.:%-]{8,}[\"',;]?$|\d{4,8}[\"',;]?$")
#: a value that is code, not a literal: a call, a dotted name, a variable, a flag word, a placeholder
_CODE_VALUE = re.compile(r"(?i)(?:[A-Za-z_][\w.]*\(|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\s*[,;)]?$|\$\{?\w+\}?[\"']?$|"
                         r"(?:true|false|none|null|yes|no|on|off|enabled|disabled|required|optional)\b[\"',;]?$|<[\w -]+>$)")
_NUMBER = re.compile(r"\d[\d,._]*[\"',;)\]}]*$")
#: an address is not a key (`Session: https://…` in a commit trailer); a link that carries one meets `_SIGNED_URL`
_ADDRESS = re.compile(r"(?i)(?:https?|wss?|ftp|file|ssh|git)://")
#: `name = value`, `name: value`, `"name": value`, `<name>value`: the name's LAST word is the key (`token_type` is not one)
_ASSIGNED = re.compile(r"(?i)(?:(?P<loose>" + _LOOSE_KEY + r")|(?<![A-Za-z])(?P<strict>" + _STRICT_KEY + r"))\d{0,3}[\"']?\s*(?:[=:](?![=:/])|>)[ \t]*(?P<v>[^\n]*)")
_HEADER = re.compile(r"(?im)^[<>*\s]{0,4}(?:set-cookie|cookie|(?:proxy-)?authorization|x-[\w-]{0,30}(?:key|token|auth|session|csrf|secret)[\w-]{0,20})\s*[:=]\s*(?!\d+\s*$)\S")
_KEY_DATA = re.compile(r"(?im)(?<![\w-])[\w-]{0,40}?(?:key|token|secret|cert\w{0,12})-data\s*:\s*\S")      # kubeconfig
_ENV_LINE = re.compile(r"(?m)^(?:export\s+|declare -x\s+)?[A-Z][A-Z0-9_]{2,}=\S")
_KEY_BODY = re.compile(r"(?m)^[A-Za-z0-9+/]{60,}={0,2}$")
_HASHED = re.compile(r"\$(?:1|2[abxy]?|5|6|y|apr1|sha1|argon2\w*|pbkdf2[\w-]*|scrypt)\$[^\s:]{8,}|\{S?SHA\d*\}[A-Za-z0-9+/=]{20,}|SCRAM-SHA-\d+\$\d+:")
_BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}|\bya29\.[\w-]{20,}|\beyJ[\w-]{10,}\.[\w-]{10,}\.")
_SIGNED_URL = re.compile(r"(?i)[?&](?:x-amz-signature|sig|signature|token|key|access_token|api_key)=[^&\s]{8,}")


def _sensitive(text: str, prose: bool = False) -> bool:
    """Does this read as settings or credentials? Asked of every text before a row of it is shown. ``prose`` (a
    title, a memory: one line of words) skips the name-and-value rules, which a sentence with a colon would meet."""
    return _late() or reads_sensitive(text, prose)


def reads_sensitive(text: str, prose: bool = False) -> bool:
    """``_sensitive`` without the step's time budget: the rules alone (§4YD: a line of the model's thinking is
    asked outside ``previews``, where the budget of the last step's previews is long spent)."""
    if any(k in text for k in _SECRET_TEXT) or _HEADER.search(text) or _HASHED.search(text) or _BEARER.search(text) \
            or _SIGNED_URL.search(text) or _KEY_DATA.search(text):
        return True
    if prose:
        return False
    if len(_ENV_LINE.findall(text)) >= 3 or len(_KEY_BODY.findall(text)) >= 2:
        return True
    for m in _ASSIGNED.finditer(text):
        value = m.group("v").strip().lstrip("\"'")
        if m.group("strict"):
            if _KEYLIKE.match(value) and not _ADDRESS.match(value):
                return True
            continue
        word = m.group("loose").lower()
        at = m.start("loose")
        if text.startswith("PASS:", at) and (at == 0 or text[at - 1].isspace()):     # a test runner's line; not `DB_PASS:`
            continue
        if not value:                                        # nothing after it: the value is on the next lines
            return True
        if _CODE_VALUE.match(value) or value.lower().rstrip("\"',;") == word:     # `token = token`
            continue
        if _NUMBER.match(value.split()[0]) and not word.startswith(("pass", "pw", "psk")):    # `max_tokens=128000`
            continue
        return True
    return False


#: a password on a command line: the row keeps the command and loses the value
_EXTRA = (
    (re.compile(r"(?i)(\s--?(?:password|passwd|pass|token|secret|api-?key|user|passin|passout)(?:=|\s+))(?!\d{1,5}\b)(?:\"[^\"\n]*\"|'[^'\n]*'|\S{4,})"), r"\1[redacted]"),
    (re.compile(r"(?i)(\bsshpass\s+-p\s*)(?:\"[^\"\n]*\"|'[^'\n]*'|\S+)"), r"\1[redacted]"),
    (re.compile(r"(?i)(\b(?:mysql\w{0,12}|mariadb\w{0,12})\b[^\n|;&]{0,300}?\s-p)(?=\S)(?:\"[^\"\n]*\"|'[^'\n]*'|\S+)"), r"\1[redacted]"),
    (re.compile(r"(?i)(\b(?:docker|podman|helm|skopeo|buildah)\s+login\b[^\n|;&]{0,300}?\s(?:-p|--password)[=\s]\s*)(?:\"[^\"\n]*\"|'[^'\n]*'|\S+)"), r"\1[redacted]"),
    (re.compile(r"(?i)(\b(?:redis-cli|ldap\w{3,12})\b[^\n|;&]{0,300}?\s(?:-a|-w|--pass)\s+)(?:\"[^\"\n]*\"|'[^'\n]*'|\S+)"), r"\1[redacted]"),
    (re.compile(r"(?i)(\b(?:zip|unzip|openssl)\b[^\n|;&]{0,300}?\s(?:-P|-k)\s+)(?:\"[^\"\n]*\"|'[^'\n]*'|\S+)"), r"\1[redacted]"),
    (re.compile(r"(?i)(\b7z\w?\b[^\n|;&]{0,300}?\s-p)(?=\S)\S+"), r"\1[redacted]"),
    (re.compile(r"(?i)(\bhtpasswd\s+-[a-z]{0,8}b[a-z]{0,8}\s+\S+\s+\S+\s+)(?:\"[^\"\n]*\"|'[^'\n]*'|\S+)"), r"\1[redacted]"),
    (re.compile(r"(?i)(\becho\s+)(?:\"[^\"\n]*\"|'[^'\n]*'|\S+)(\s*\|\s*sudo\s+(?:-\w+\s+){0,6}-\w*S)"), r"\1[redacted]\2"),
    (re.compile(r"(?i)((?:\s|^)(?:-u|--user)[\s=]+[^\s:]{1,80}:)\S+"), r"\1[redacted]"),
    (re.compile(r"(://[^\s/:@]{1,80}:)[^\s/@]+@"), r"\1[redacted]@"),
    # one long encoded run is key material far more often than something to read
    (re.compile(r"[A-Za-z0-9+/_-]{120,}={0,2}"), "[long encoded value]"),
)
_until = 0.0                                       # the running step's deadline (one event loop: no two at once)


def _late() -> bool:
    """Inside one call the stop comes later than between calls (`HARD_STOP` × the budget): a busy machine makes an
    ordinary result slow too, and that one must still be shown; only hostile text reaches this."""
    return bool(_until) and time.perf_counter() > _until + (HARD_STOP - 1) * BUDGET_S


def _redact(text: str) -> str:
    from .progress import _redact as redact
    if _late():                                    # the budget is checked inside a call too: one hostile call cannot spend it all
        return ""
    text = redact(text)
    for pat, to in _EXTRA:
        text = pat.sub(to, text)
    return text


def _named_secret(text: str) -> bool:
    """A path or command that names a secret file, or one too long to search."""
    text = str(text or "")
    return len(text) > NAME_CHARS or bool(_SECRET_NAME_RE.search(text))


def _line(text: Any, n: int = TEXT_CHARS) -> str:
    """One redacted line of at most ``n`` characters; none of a text that reads as a credential."""
    s = str(text or "")
    if _sensitive(s[:READ_CHARS], prose=True):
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


def _asked(text: str) -> bool:
    """`_sensitive` of a whole text, not of the rows shown: a value can stand on the line after its name."""
    return _sensitive(text if len(text) <= 2 * READ_CHARS else text[:READ_CHARS] + "\n" + text[-READ_CHARS:])


def _lines(text: str, mark: str, n: int, *, last: bool = False, own: str = "") -> List[List[str]]:
    """``n`` non-empty lines of ``text`` (its first, or its last), indentation kept. ``own`` is a tool's own
    wording that would read as a credential (`OWN_LOGIN`): it is not what the question is asked of."""
    text = str(text or "")
    if any(s in text for s in _SECRET_TEXT):
        return []
    if _asked(text.replace(own, "") if own else text):
        return [[mark, HIDDEN]]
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


def _cmd(text: str, prompt: str = "$ ") -> List[List[str]]:
    """The row for what was run: one line; a command that carries a credential keeps only its first word."""
    text = next((ln for ln in str(text or "")[:CHUNK_CHARS].splitlines() if ln.strip()), "")   # its first line, as before
    text = " ".join(text.split())
    if not text:
        return []
    shown = _redact(text)
    if not shown:
        return []
    if _sensitive(shown.replace("[redacted]", "x()")):
        first = shown.split(" ", 1)[0]
        shown = "…" if "=" in first or ":" in first else first + " …"      # `PGPASSWORD=… psql`: not even the first word
    shown = prompt + shown
    return [["cmd", shown if len(shown) <= TEXT_CHARS else shown[: TEXT_CHARS - 1] + "…"]]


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
    cmd = str(args.get("command") or args.get("filename") or "").strip()
    rows = _cmd(cmd)
    if not code:
        return None
    if code.group(1) == "0" and "(" in code.group(2):      # promoted: the text is instructions for the model
        return _code(rows + [["out", "Still running in the background"]])
    failed = code.group(1) != "0"
    _, _, out = res.partition(_OUTPUT_HEAD)
    advice = _ADVICE_RE.search(out)
    if advice:
        out = out[: advice.start()]
    if _named_secret(cmd):
        rows.append(["out", HIDDEN])
    else:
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
    if _named_secret(path):
        return None
    head = [["cmd", _line(path)]] if path else []
    if op in ("replace", "edit"):
        # `content` / `replace_with` is the older spelling of the same call, still documented
        old = str(args.get("old_string") or (args.get("content") if "replace_with" in args else "") or "")
        new = str(args.get("new_string") or args.get("replace_with") or "")
        if any(k in old or k in new for k in _SECRET_TEXT):      # before the shared BEGIN/END lines go
            return None
        # asked BEFORE the shared lines go: the name of a changed value can stand on a line that did not change
        if _asked(old) or _asked(new):
            body = [["add", HIDDEN]]
        else:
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
    if not m or ".." in unquote(m.group(1)).split("/") or any(x in m.group(1) for x in ("](", "\\", "?", "#")):
        return None
    return {"kind": "picture", "path": m.group(1)}


def _drawn(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    return _picture(_DRAWN_RE.search(res))


def _chart(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    return _picture(_CHART_RE.search(res))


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


def _report(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    m = _PDF_RE.search(res)
    if not m:
        return None
    pages = _PDF_SIZE_RE.search(res)
    n = int(pages.group(1)) if pages else 0
    return _list([[_line(m.group(1), 80), "PDF" + (f", {n} page{'' if n == 1 else 's'}" if n else "")]])


#: actions of run / jobs / lab whose result ends in what a program printed; the others start with their answer
_TAIL_ACTIONS = frozenset({"logs", "exec", "collect"})
#: the tools' own lines around what the program printed (tools/runs.py, tools/labs.py, tools/delegate.py)
_SCAFFOLD_RE = re.compile(r"^(?:\[(?:run|lab|job|sandbox job)[^\]\n]*\]\s*$|\[full output:[^\n]*$|"
                          r"\[[\w.-]+/[\w.-]+ (?:exit=|TIMED OUT)[^\]\n]*\](?:\s*\([^\n]*\))?\s*$|"
                          r"EXIT CODE: (?:-?\d+|none)|STD(?:OUT|ERR)(?:/STDERR)?:\s*$|Collected \d+ finished job|"
                          r"Still running: this is not a result|\(a sandbox command that outran|Use (?:run|jobs|lab|execute)\()")
#: the lines that say WHAT ran: a collected job's command is only here, never in the call's arguments
_LABEL_RE = re.compile(r"(?m)^(?:---\s.*\s---|\[(?:run|lab|job)[^\]\n]*\])\s*$")
#: a collected sandbox job's own command line: the tool writes it under the job's head (tools/delegate.py)
_JOB_CMD_RE = re.compile(r"(?m)^(\[sandbox job [^\n]*\]\n)\$ ([^\n]*)$")
#: how `run`, `jobs` and `lab` say a program's exit. Only the tools' own lines count, never one the program printed:
#: each collected sandbox job's head, else the first `EXIT CODE:` line (it stands before the output), else the head
_JOB_EXIT_RE = re.compile(r"(?m)^\[sandbox job [^\n]*? EXIT CODE: (-?\d+)\]\s*$")
_LINE_EXIT_RE = re.compile(r"(?m)^EXIT CODE: (-?\d+)")
_HEAD_EXIT_RE = re.compile(r"\[(?:run \S+ \w+|[\w.-]+/[\w.-]+) exit=(-?\d+)")
#: tools/labs.tcp_example says how to log in to a kept database lab: the tool's own words, and its password is fixed
OWN_LOGIN = "`PGPASSWORD=lab psql "
#: runs whose start command named a secret file: a later `collect`/`logs` carries the name only (kept per process)
_secret_runs: Dict[str, bool] = {}
SECRET_RUNS_KEPT = 200


def _program_exit(res: str) -> Optional[str]:
    """The exit code a program result reports: the first that is not 0, else "0"; None when it reports none."""
    codes = _JOB_EXIT_RE.findall(res)
    if codes:
        return next((c for c in codes if c != "0"), "0")
    m = _LINE_EXIT_RE.search(res) or _HEAD_EXIT_RE.match(res)
    return m.group(1) if m else None


def _program(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    """`run`, `jobs`, `lab`: what was asked, then the answer's first lines (or a log's last ones)."""
    act = str(args.get("action") or args.get("operation") or "").strip().lower()
    what = str(args.get("command") or args.get("cmd") or args.get("name") or args.get("job_id") or args.get("lab_id") or "").strip()
    name = str(args.get("name") or "").strip()
    rows = _cmd(" ".join(x for x in (act, what) if x), "")
    ran = "\n".join(m.group(2) for m in _JOB_CMD_RE.finditer(res[:READ_CHARS]))
    labels = "\n".join(_LABEL_RE.findall(res[:READ_CHARS]))
    secret = _named_secret(what) or _named_secret(labels) or _named_secret(ran)
    if act == "start" and name and args.get("command"):
        _secret_runs.pop(name, None)
        if secret:
            while len(_secret_runs) >= SECRET_RUNS_KEPT:
                _secret_runs.pop(next(iter(_secret_runs)))
            _secret_runs[name] = True
    if secret or (act in _TAIL_ACTIONS and _secret_runs.get(name)):
        return _code(rows + [["out", HIDDEN]]) if rows else None
    code = _program_exit(res)
    failed = code is not None and code != "0"
    text = _JOB_CMD_RE.sub(r"\1", res)
    advice = _ADVICE_RE.search(text)               # before the `--- ` lines go: the advice starts with one
    if advice:
        text = text[: advice.start()]
    text = "\n".join(ln for ln in text.splitlines() if not _FOR_MODEL_RE.match(ln) and not _SCAFFOLD_RE.match(ln))
    body = _lines(text, "err" if failed else "out", ROWS, last=failed or act in _TAIL_ACTIONS, own=OWN_LOGIN)
    if failed:
        body.append(["err", f"exit code {code}"])
    if not body and act == "start" and rows and res.startswith("[run "):      # a job says nothing at its start
        body = [["out", "Started in the background"]]
    return _code(rows + body) if body else None


def _words(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    text = "\n".join(ln for ln in res.splitlines() if not _FOR_MODEL_RE.match(ln))
    return _list([[_line(text, 220), ""]])


_READERS: Dict[str, Callable[[Dict[str, Any], str], Optional[Dict[str, Any]]]] = {
    "web_search": _search, "darkweb_search": _search,
    "deep_research": _research, "darkweb_research": _research,
    "execute": _execute, "file_system": _files, "browser": _browser,
    "image_generation": _drawn, "vision_analysis": _words,
    "knowledge_base": _documents, "recall": _recall,
    "report_pdf": _report, "chart": _chart, "run": _program, "jobs": _program, "lab": _program,
}


def _why(args: Dict[str, Any], res: str) -> Optional[Dict[str, Any]]:
    """A call whose own status says failed (`how`, from `progress._how`) shows why, and nothing that reads as done (a failed write is not "+ the text")."""
    ran = str(args.get("command") or args.get("cmd") or "")
    what = args.get("path") or args.get("filename") or args.get("query") or args.get("url")
    if what:
        what = _site(what) if "://" in str(what) else _line(what)      # an address shows its host only
    elif ran:
        what = (_cmd(ran) or [["", ""]])[0][1]
    why = next((ln for ln in res.splitlines()
                if ln.strip() and not _FOR_MODEL_RE.match(ln) and not ln.startswith(("[", "OP: ")) and ln != "STATUS: ERROR"), "")
    return _code(([["cmd", what]] if what else []) + [["err", _line(why) or "It failed"]])


def _readable(res: str, read: Any) -> str:
    """At most about ``READ_CHARS`` of a result, cut where no token and no row is split."""
    if len(res) <= READ_CHARS:
        return res
    if read in (_execute, _program):                # a long output ends in what matters
        return (res[: READ_CHARS // 2].rpartition("\n")[0] + "\n" + res[-READ_CHARS // 2:].partition("\n")[2])
    res = res[:READ_CHARS].rpartition("\n")[0]
    # a memory's "on request only" note follows its text: a row cut before its end is not shown
    return res.rpartition("\nSOURCE: ")[0] if read is _recall else res


def previews(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The previews of a step's calls (``{"tool", "args", "result", "how"}``, as ``after_batch`` builds them),
    the first ``PREVIEWS_PER_STEP`` that have one. A refused call ran nothing: none. Never raises."""
    global _until
    out: List[Dict[str, Any]] = []
    try:
        calls = list(calls or [])[:CALLS_TRIED]
    except TypeError:
        return out
    _redact("x = 1")                               # the redactor's first import and compile are not this step's time
    _until = until = time.perf_counter() + BUDGET_S
    try:
        for c in calls:
            if len(out) >= PREVIEWS_PER_STEP or time.perf_counter() > until:
                break
            try:
                key = str(c.get("tool") or "")
                read = _READERS.get(key.split(".", 1)[0])
                how = c.get("how")
                if read is None or how == "refused":
                    continue
                res = _readable(str(c.get("result") or ""), read)
                # a failed call shows why; a command that failed keeps its output, unless a guard
                # answered before anything ran (no EXIT CODE line: §4XY)
                if how == "failed" and (read not in (_execute, _program)
                                        or (_program_exit(res) if read is _program else _EXIT_RE.search(res)) is None):
                    read = _why
                args = c.get("args")
                p = read(args if isinstance(args, dict) else {}, res)
                if p:
                    out.append({"tool": key, **p})
            except Exception:  # noqa: BLE001 — a preview never breaks a step
                continue
    finally:
        _until = 0.0
    return out
