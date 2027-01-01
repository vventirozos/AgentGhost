"""Self-knowledge (§4WU): what the agent is made of, and what changed in it.

Until §4WU the agent had no source of its own internals: nothing in its
prompt or tools described its architecture, its code or its history, and
``project_advancer._generate_self_analysis`` asked the model to answer "from
your actual architecture" with nothing given. This module gives it three
READ-ONLY views, shown to the owner only through ``introspect`` (actions
``manual``, ``code`` and ``changes``; a channel member is refused by the
tool's member block, a public surface by its private-action table):

* **the deploy manifest** — at every boot, the sha256 of each
  ``src/ghost_agent/**/*.py``. Their combined hash is the code VERSION. A
  boot whose version differs from the last recorded one appends one row to
  ``deploys.jsonl``: when, the parent version, the files added / removed /
  modified, and the changelog entries that arrived with it. The tree has no
  git, so these rows ARE the code's history from §4WU on.
* **the snapshot** — a copy of the source as it was when this process
  booted, under ``$GHOST_HOME/system/self/snapshots/<content>/``. The tool
  reads the snapshot, never the live tree: the tree can be mid-edit, and it
  describes the next deploy, not the running one.
* **the changelog** — ``CHANGELOG.md`` at the repo root: dated entries in
  plain language, written at each deploy (NOT the project journal, which is
  the operator's working ledger). Copied into the snapshot.
* **the web pages** (§5AD) — ``interface/static`` is served from the tree the
  moment it changes, without a restart. Their hashes are kept in
  ``current.json``; ``changes`` compares the live files with them and adds the
  changelog entries written since the start, so an update of the pages alone
  is known at once. The next boot gives it a row of its own.
* **the manual** — built when the snapshot is made, from the feature pages
  (``docs/features/*.html``: title, subtitle, What it does / How it works /
  Where it runs / Limits) and the first docstring line of every module.

Everything here is written for the agent's own use; nothing in it reaches
the published tree (the store lives under ``$GHOST_HOME``).
"""

from __future__ import annotations

import ast
import datetime
import difflib
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import uuid
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("GhostAgent")

#: the store, under $GHOST_HOME/system/
STORE_DIRNAME = "self"
CURRENT_FILE = "current.json"
DEPLOYS_FILE = "deploys.jsonl"
SNAPSHOTS_DIRNAME = "snapshots"
MANUAL_FILE = "manual.json"
CHANGELOG_NAME = "CHANGELOG.md"
#: the package inside the repo (and inside a snapshot)
CODE_REL = Path("src") / "ghost_agent"
FEATURES_REL = Path("docs") / "features"
#: what the web server hands out straight from the tree: live as soon as it is written
PAGES_REL = Path("interface") / "static"
#: switch: GHOST_SELF_KNOWLEDGE=0 records no deploy and makes no snapshot
ENV = "GHOST_SELF_KNOWLEDGE"
#: the feature-page sections the manual keeps, in this order
FEATURE_SECTIONS = (("what", "What it does"), ("how", "How it works"),
                    ("where", "Where it runs"), ("limits", "Limits and switches"))

# ── output bounds (model-facing) ─────────────────────────────────────────
SEARCH_DEFAULT_LIMIT = 30
SEARCH_MAX_LIMIT = 80
SEARCH_MAX_QUERY = 200
SEARCH_LINE_CHARS = 200
#: files listed by name only, past the shown hits
SEARCH_MORE_FILES = 12
READ_DEFAULT_LINES = 150
READ_MAX_LINES = 300
READ_LINE_CHARS = 300
READ_MAX_CHARS = 16000
MANUAL_SECTION_MAX_CHARS = 12000
CHANGES_DEFAULT_LIMIT = 10
CHANGES_MAX_LIMIT = 40
CHANGES_MAX_HOURS = 24.0 * 366
#: changes_text's whole answer, and one entry's body in it (review r2: 40 huge bodies gave 19.7 M characters)
CHANGES_MAX_CHARS = 16000
CHANGES_BODY_MAX_CHARS = 2000
#: of that, what the titles of the entries that do not fit in full may take (§5BJ), and one title
CHANGES_TITLES_MAX_CHARS = 5000
CHANGES_TITLE_MAX_CHARS = 120
#: an argument echoed back to the model (a path, a section, a query, an hours value)
ECHO_MAX_CHARS = 200


def _clip(value, n: int = ECHO_MAX_CHARS) -> str:
    t = str(value if value is not None else "")
    return t if len(t) <= n else t[:n] + "…"
#: files named per deploy row before "+N more"
CHANGES_FILES_SHOWN = 10
#: the manual overview handed to the self-analysis prompt
PROMPT_MANUAL_MAX_CHARS = 6000

_CHANGELOG_HEAD_RE = re.compile(r"^## (\d{4}-\d{2}-\d{2}) — (.+?)\s*$")
_STAMP_FMT = "%Y-%m-%d %H:%M"

_lock = threading.Lock()


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def store_dir(system_dir) -> Path:
    return Path(system_dir) / STORE_DIRNAME


def system_dir_from_memory_dir(memory_dir) -> Optional[Path]:
    """$GHOST_HOME/system from the context's ``memory_dir`` ($GHOST_HOME/system/memory)."""
    if not isinstance(memory_dir, (str, Path)) or not str(memory_dir):
        return None
    return Path(memory_dir).parent


# ── hashing the tree ─────────────────────────────────────────────────────

def _code_files(root: Path) -> List[Path]:
    """Every regular ``.py`` file under ``root/src/ghost_agent``, sorted;
    symlinks and ``__pycache__`` are skipped."""
    base = Path(root) / CODE_REL
    out: List[Path] = []
    if not base.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__"
                             and not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if name.endswith(".py") and not p.is_symlink() and p.is_file():
                out.append(p)
    return out


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_code_tree(root) -> Dict[str, bytes]:
    """{path relative to src/ghost_agent (posix): bytes} — read ONCE, so the
    hashes and the snapshot are the same bytes (review r1: an edit between a
    hash pass and a copy pass gave a snapshot that was not its version)."""
    base = Path(root) / CODE_REL
    return {p.relative_to(base).as_posix(): p.read_bytes() for p in _code_files(Path(root))}


def hash_code(root) -> Dict[str, str]:
    """{path relative to src/ghost_agent (posix): sha256} for the code."""
    return {rel: _sha(data) for rel, data in read_code_tree(root).items()}


def version_of(files: Dict[str, str]) -> str:
    """The code version: 12 hex of a hash over the sorted (path, sha) pairs."""
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(rel.encode("utf-8") + b"\0" + files[rel].encode("ascii") + b"\n")
    return h.hexdigest()[:12]


def _feature_pages(root: Path) -> List[Path]:
    d = Path(root) / FEATURES_REL
    if not d.is_dir():
        return []
    return sorted(p for p in d.glob("*.html") if p.is_file() and not p.is_symlink())


def hash_pages(root) -> Dict[str, str]:
    """{path relative to interface/static (posix): sha256} for the web pages' files; hidden files and
    symlinks are skipped. Empty when the tree has none; OSError when a part cannot be read (never a
    folder of deleted files)."""
    base = Path(root) / PAGES_REL
    out: Dict[str, str] = {}
    if not base.is_dir():
        return out

    def _stop(e):
        raise e
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False, onerror=_stop):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".")
                             and not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if not name.startswith(".") and not p.is_symlink() and p.is_file():
                out[p.relative_to(base).as_posix()] = _sha(p.read_bytes())
    return out


def _strs(value) -> List[str]:
    """The strings of a stored list; anything else a damaged record holds is not one."""
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _stored_pages(cur: dict) -> Optional[Dict[str, str]]:
    """The page hashes a record holds, or None (an older or damaged one: nothing to compare with)."""
    had = cur.get("pages")
    return had if isinstance(had, dict) else None


def _server_version(root) -> str:
    """The web server's own code (``interface/*.py``): unlike the pages it does wait for a restart."""
    d = Path(root) / PAGES_REL.parent
    return version_of({p.name: _sha(p.read_bytes()) for p in sorted(d.glob("*.py"))
                       if p.is_file() and not p.is_symlink()})


def _written_at(path: Path) -> float:
    """When a file came to be as it is. The later of its two times: ``cp -p`` and ``rsync -a`` keep the old
    modification time, the change time is the copy's own."""
    st = path.stat()
    return max(st.st_mtime, st.st_ctime)


def _pages_at(root, changed: List[str], since, now: datetime.datetime) -> datetime.datetime:
    """When the changed pages went live: the newest write among them (for a removed file, of the nearest folder
    still there), after ``since`` (the start that still had the old ones) and never past ``now``."""
    base, newest = Path(root) / PAGES_REL, None
    for rel in changed:
        p = base / rel
        while p != base and not p.exists():
            p = p.parent
        try:
            t = _written_at(p)
        except OSError:
            continue
        newest = t if newest is None else max(newest, t)
    at = datetime.datetime.fromtimestamp(newest, tz=now.tzinfo) if newest is not None else now
    low = _parse_iso(since)
    if low is not None and at <= low:
        at = low.astimezone(now.tzinfo) + datetime.timedelta(seconds=1)      # after that start's own line
    return min(at, now)


def _content_of(version: str, changelog: bytes, pages: List[Tuple[str, bytes]]) -> str:
    """The snapshot's key: the code version plus everything else it carries."""
    h = hashlib.sha256(version.encode("ascii") + b"\0" + changelog)
    for name, data in pages:
        h.update(b"\0" + name.encode("utf-8") + b"\0" + data)
    return h.hexdigest()[:12]


# ── the changelog ────────────────────────────────────────────────────────

def parse_changelog(text) -> List[dict]:
    """Entries of CHANGELOG.md, in file order (newest first by convention):
    ``## YYYY-MM-DD — Title`` then the body up to the next ``## `` line.
    Each: {id, date, title, body}. A heading that does not parse is not an
    entry (its lines join no body), and a top-level ``# `` heading ends the
    entry before it. The id is ``date — title``; when a heading repeats, the
    OLDEST (lowest in the file) keeps the plain id and newer ones get `` #2``,
    `` #3``… counted from the bottom, skipping any id already taken (r3: a
    real "Fix (2)" title collided with the numbered duplicate). Deleting an
    older duplicate renumbers the newer ones — a documented limit (review r2:
    counted from the top, a new entry written above took an old one's id).
    Retitling an entry makes it a new id (it then arrives with the next
    deploy) — a documented limit."""
    entries: List[dict] = []
    cur: Optional[dict] = None
    for line in str(text or "").splitlines():
        if line.startswith("## ") or line.startswith("# "):
            m = _CHANGELOG_HEAD_RE.match(line)
            if cur is not None:
                cur["body"] = cur["body"].strip()
                entries.append(cur)
            cur = None
            if m:
                cur = {"id": f"{m.group(1)} — {m.group(2)}", "date": m.group(1),
                       "title": m.group(2), "body": ""}
            continue
        if cur is not None:
            cur["body"] += line + "\n"
    if cur is not None:
        cur["body"] = cur["body"].strip()
        entries.append(cur)
    used: set = set()
    for e in reversed(entries):
        base, n = e["id"], 1
        while e["id"] in used:
            n += 1
            e["id"] = f"{base} #{n}"
        used.add(e["id"])
    return entries


# ── the manual ───────────────────────────────────────────────────────────

class _Text(HTMLParser):
    """HTML → plain text with list items as ``- `` lines; script/style dropped."""

    _BLOCK = {"p", "div", "section", "table", "tr", "ol", "ul", "pre", "h1", "h2", "h3", "h4", "br"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: List[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "li":
            self.out.append("\n- ")
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag in self._BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in self._BLOCK or tag == "li":
            self.out.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)

    def text(self) -> str:
        raw = "".join(self.out)
        lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in raw.split("\n")]
        out: List[str] = []
        for ln in lines:
            if ln or (out and out[-1]):
                out.append(ln)
        return "\n".join(out).strip()


def _html_text(fragment: str) -> str:
    p = _Text()
    try:
        p.feed(fragment)
        p.close()
    except Exception:  # noqa: BLE001 — a malformed page gives what it gave
        pass
    return p.text()


def parse_feature_page(slug: str, page: str) -> dict:
    """One feature page → {slug, title, subtitle, sections{id: text}}.
    A section runs from its ``<h2 id=…>`` to the next ``<h2``."""
    def _first(rx):
        m = re.search(rx, page, re.S | re.I)
        return _html_text(m.group(1)) if m else ""
    title = _first(r"<h1[^>]*>(.*?)</h1>") or slug
    subtitle = _first(r'<p class="subtitle"[^>]*>(.*?)</p>')
    heads = [(m.start(), m.group(1)) for m in re.finditer(r'<h2[^>]*\bid="([^"]+)"[^>]*>', page, re.I)]
    sections: Dict[str, str] = {}
    for i, (pos, sid) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(page)
        frag = page[pos:end]
        main_end = frag.find("</main>")
        if main_end >= 0:
            frag = frag[:main_end]
        body = re.sub(r"^<h2[^>]*>.*?</h2>", "", frag, count=1, flags=re.S | re.I)
        if sid in dict(FEATURE_SECTIONS):
            sections[sid] = _html_text(body)
    return {"slug": slug, "title": title, "subtitle": subtitle, "sections": sections}


def _module_summary(source: str) -> str:
    """The first sentence-ish line of a module docstring, ≤ 160 chars."""
    try:
        doc = ast.get_docstring(ast.parse(source)) or ""
    except (SyntaxError, ValueError):
        return ""
    first = ""
    for para in doc.split("\n\n"):
        first = " ".join(para.split())
        if first:
            break
    return first if len(first) <= 160 else first[:157].rstrip() + "…"


def build_manual(code_root: Path, pages: List[Tuple[str, bytes]], version: str) -> dict:
    """The manual's data: features from the docs, packages from the code."""
    features = []
    for name, data in pages:
        slug = name[:-5] if name.endswith(".html") else name
        features.append(parse_feature_page(slug, data.decode("utf-8", "replace")))
    packages: Dict[str, List[dict]] = {}
    base = Path(code_root)
    for p in sorted(base.rglob("*.py")):
        rel = p.relative_to(base).as_posix()
        pkg = rel.split("/", 1)[0] if "/" in rel else "(top level)"
        mod = rel[:-3]
        try:
            summary = _module_summary(p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            summary = ""
        packages.setdefault(pkg, []).append({"module": mod, "summary": summary})
    return {"version": version, "features": features, "packages": packages}


# ── recording a deploy (boot) ────────────────────────────────────────────

#: this process's boot: a reader serves only the record THIS start made (review r1: a failed or switched-off
#: record left the previous start's snapshot served as "running since …")
BOOT_ID = uuid.uuid4().hex
LOCK_FILE = ".lock"
#: a build dir younger than this may belong to a process still building (another one's lock was lost)
_BUILD_DIR_GRACE_S = 600.0


def _now() -> datetime.datetime:
    return datetime.datetime.now().astimezone()


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, indent=1))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_deploys(system_dir) -> List[dict]:
    """The deploy rows, oldest first; a line that does not parse is skipped."""
    path = store_dir(system_dir) / DEPLOYS_FILE
    rows: List[dict] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("version"):
                    rows.append(row)
    except OSError:
        return []
    return rows


def _append_row(path: Path, row: dict) -> None:
    """Append one JSON line; a torn last line (no newline) is closed first, so
    the new row never merges into it (review r1: it did, and was lost)."""
    lead = ""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            if fh.tell():
                fh.seek(-1, os.SEEK_END)
                lead = "" if fh.read(1) == b"\n" else "\n"
    except OSError:
        pass
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(lead + json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())     # before current.json names this version (review r2: a power loss kept that, lost this)


class _StoreLock:
    """An exclusive ``flock`` on ``store/.lock`` for one whole record: two
    processes booting at once (a launchd respawn) neither duplicate a row nor
    prune the other's build (review r1)."""

    def __init__(self, store: Path):
        self.path = store / LOCK_FILE
        self.fh = None

    def __enter__(self):
        import fcntl
        self.fh = open(self.path, "a")
        fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl
        try:
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        finally:
            self.fh.close()


def _build_snapshot(store: Path, content: str, version: str, code: Dict[str, bytes],
                    changelog: bytes, pages: List[Tuple[str, bytes]]) -> Path:
    """Write the code bytes + changelog into snapshots/<content>/ and build
    the manual there. Built in a temp dir and renamed into place, so a reader
    sees a whole snapshot or none; a snapshot found without its manual (cut
    short) is replaced."""
    snaps = store / SNAPSHOTS_DIRNAME
    snaps.mkdir(parents=True, exist_ok=True)
    final = snaps / content
    if (final / MANUAL_FILE).is_file():
        return final
    tmp = snaps / f".build-{content}-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    dst_base = tmp / CODE_REL
    for rel, data in code.items():
        dst = dst_base / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / CHANGELOG_NAME).write_bytes(changelog)
    _write_json_atomic(tmp / MANUAL_FILE, build_manual(dst_base, pages, version))
    if final.is_dir() and not final.is_symlink():
        shutil.rmtree(final)
    elif final.exists() or final.is_symlink():
        final.unlink()              # incomplete (no manual): never left to block the rename for ever
    os.rename(tmp, final)
    return final


def _prune_snapshots(store: Path, keep: List[str], now_ts: Optional[float] = None) -> int:
    """Delete every snapshot not in ``keep``, and build dirs left by dead
    builds (a young one of another process is spared)."""
    import time as _time
    now_ts = _time.time() if now_ts is None else now_ts
    snaps = store / SNAPSHOTS_DIRNAME
    n = 0
    try:
        children = list(snaps.iterdir())
    except OSError:
        return 0
    for d in children:
        if d.name in keep or not d.is_dir() or d.is_symlink():
            continue
        if d.name.startswith(".build-"):
            try:
                if now_ts - d.stat().st_mtime < _BUILD_DIR_GRACE_S:
                    continue
            except OSError:
                continue
        # renamed out of the way FIRST: a kill mid-delete leaves a `.trash-*` dir the next prune removes, never
        # a half-deleted snapshot under its own name (r5)
        trash = d if d.name.startswith((".build-", ".trash-")) else d.with_name(f".trash-{d.name}-{os.getpid()}")
        try:
            if trash != d:
                os.rename(d, trash)
        except OSError:
            continue
        shutil.rmtree(trash, ignore_errors=True)
        n += 1
    return n


def _diff(prev_files: Dict[str, str], files: Dict[str, str]) -> Tuple[List[str], List[str], List[str]]:
    added = sorted(set(files) - set(prev_files))
    removed = sorted(set(prev_files) - set(files))
    modified = sorted(k for k in files if k in prev_files and prev_files[k] != files[k])
    return added, removed, modified


def record_deploy(system_dir, repo_root, now: Optional[datetime.datetime] = None) -> dict:
    """Read the tree once, refresh the snapshot, and append a deploy row when
    the code version differs from the LAST ROW's. Returns a summary for the
    boot log line: {version, parent, first, changed, restarted, added,
    removed, modified, pages, notes, snapshot}. Web pages changed since the last
    start are named in that row (``pages``), or, when the code is the same, get
    a row of their own dated by the files. Raises on a store it cannot write
    (the caller logs it)."""
    now = now or _now()
    root = Path(repo_root)
    store = store_dir(system_dir)
    store.mkdir(parents=True, exist_ok=True)
    with _lock, _StoreLock(store):
        for stale in store.glob(f".{CURRENT_FILE}.*.tmp"):     # a writer killed mid-write (we hold the lock)
            try:
                stale.unlink()
            except OSError:
                pass
        code = read_code_tree(root)
        if not code:
            raise FileNotFoundError(f"no code under {root / CODE_REL}")
        files = {rel: _sha(data) for rel, data in code.items()}
        version = version_of(files)
        try:
            changelog = (root / CHANGELOG_NAME).read_bytes()
        except OSError:
            changelog = b""
        pages = [(p.name, p.read_bytes()) for p in _feature_pages(root)]
        content = _content_of(version, changelog, pages)
        prev = _read_json(store / CURRENT_FILE)
        prev = prev if isinstance(prev, dict) else {}
        snap_dir = _build_snapshot(store, content, version, code, changelog, pages)
        del snap_dir

        ids = [e["id"] for e in parse_changelog(changelog.decode("utf-8", "replace"))]
        rows = read_deploys(system_dir)
        last = rows[-1]["version"] if rows else None
        # review r4: NO recovery of a "lost" row from current.json. The row is synced BEFORE current.json is
        # written, so a crash between the two leaves the row on disk and current.json naming the start before
        # it; a recovery keyed on "current.json's version is not the last row's" read that as a lost row and
        # invented a rollback (r3's fix, r4's MAJOR). Only a power loss that reorders the two writes loses a
        # row: the next deploy then says its files are unknown and carries that start's notes (a stated limit).
        prev_files = prev.get("files") if isinstance(prev.get("files"), dict) else {}
        # the file list the last row describes: current.json's, when it is that version's
        known_files = prev_files if (prev_files and prev.get("version") == (last or prev.get("version"))) else {}
        summary = {"version": version, "parent": last, "first": False, "changed": False,
                   "restarted": False, "added": [], "removed": [], "modified": [],
                   "notes": [], "pages": [], "snapshot": content}
        prev_web = _stored_pages(prev)
        web_changed: List[str] = []
        unread = False
        try:
            web, server = hash_pages(root), _server_version(root)
        except OSError as e:                  # a page never costs the record of the code: compare at the next start
            logger.warning("self manifest: web pages not read: %s: %s", type(e).__name__, e)
            web, server = prev_web, prev.get("server")
            unread = True
        web_version = version_of(web) if isinstance(web, dict) else None
        # the entries there were when the pages were last compared
        old_ids = _strs(prev.get("notes_then"))
        if not isinstance(prev.get("notes_then"), list):
            try:
                old_ids = [e["id"] for e in parse_changelog(
                    (store / SNAPSHOTS_DIRNAME / str(prev.get("content")) / CHANGELOG_NAME).read_text(
                        encoding="utf-8", errors="replace"))]
            except OSError:
                old_ids = []
        # a start cut short between its row and current.json wrote this change already: a row current.json does not count
        in_last_row = (isinstance(prev.get("rows"), int) and len(rows) > prev["rows"]
                       and rows[-1].get("pages_version") == web_version)
        # when the pages were last compared: the last start, or an earlier one while they could not be read
        compared = prev.get("compared_at") or prev.get("booted_at")
        if prev_web is not None and isinstance(web, dict) and not in_last_row:
            web_changed = sorted(sum(_diff(prev_web, web), []))
        web_at = (_pages_at(root, web_changed, compared, now).isoformat(timespec="seconds")
                  if web_changed else None)
        attached = set()
        for r in rows:
            attached.update(_strs(r.get("notes")))
            attached.update(_strs(r.get("baseline")))
        row = None
        if not rows:
            # no record: the first one ever, or deploys.jsonl was lost. The changelog's entries so far are a
            # baseline (none arrived with this boot). A lost record with a known previous version still diffs.
            row = {"version": version, "at": now.isoformat(timespec="seconds"), "files_total": len(files),
                   "parent": None, "baseline": ids, "notes": [], "added": [], "removed": [], "modified": []}
            if prev.get("version"):
                # the previous start's snapshot (kept by the prune) holds the changelog it had: entries
                # past it arrived with this start (review r2: they were filed as pre-history)
                try:
                    _old = (store / SNAPSHOTS_DIRNAME / str(prev.get("content") or "") / CHANGELOG_NAME)
                    _old_ids = {e["id"] for e in parse_changelog(_old.read_text(encoding="utf-8", errors="replace"))} \
                        if prev.get("content") and prev.get("content") != content else None
                except OSError:
                    _old_ids = None
                if _old_ids is not None:
                    row["baseline"] = [i for i in ids if i in _old_ids]
                    # a note new since the last start arrives with this row only if the CODE changed too;
                    # on the same version it stays pending, as everywhere else (r5)
                    row["notes"] = ([i for i in ids if i not in _old_ids]
                                    if prev.get("version") != version or web_changed else [])
                row["restarted"] = True
                summary["restarted"] = True
                if prev.get("version") != version and known_files:
                    row["parent"] = prev["version"]
                    row["added"], row["removed"], row["modified"] = _diff(known_files, files)
            else:
                summary["first"] = True
            summary["parent"] = row["parent"]
        elif version != last:
            # always THIS start's time (r5: borrowing current.json's booted_at for "my own lost row" also fired
            # on a rollback after a crash past the append, and dated the rollback hours back)
            row = {"version": version, "at": now.isoformat(timespec="seconds"), "parent": last,
                   "files_total": len(files), "notes": [i for i in ids if i not in attached]}
            if known_files:
                row["added"], row["removed"], row["modified"] = _diff(known_files, files)
            else:
                row["added"] = row["removed"] = row["modified"] = []
                row["files_unknown"] = True       # the previous file list was lost
            summary["changed"] = True
        elif web_changed:
            # the notes written since the pages were last compared; one from before was waiting for something else
            had = attached.union(old_ids)
            row = {"version": version, "at": web_at, "parent": last, "files_total": len(files),
                   "notes": [i for i in ids if i not in had],
                   "added": [], "removed": [], "modified": []}
        if row is not None:
            row["pages"], row["pages_version"] = web_changed, web_version
            if web_at:
                row["pages_at"] = web_at
                row["server_changed"] = server != prev.get("server")
            _append_row(store / DEPLOYS_FILE, row)
            summary.update(added=row["added"], removed=row["removed"], modified=row["modified"],
                           notes=row["notes"], pages=web_changed, files_unknown=bool(row.get("files_unknown")))
        _write_json_atomic(store / CURRENT_FILE, {
            "version": version, "content": content, "boot": BOOT_ID, "pid": os.getpid(),
            "booted_at": now.isoformat(timespec="seconds"), "files": files,
            "root": str(root.resolve()), "pages": web, "server": server,
            "rows": len(rows) + (row is not None),
            **({"notes_then": old_ids, "compared_at": compared} if unread else {})})
        keep = [content]
        if prev.get("content") and prev.get("content") != content:
            keep.append(prev["content"])     # a reader mid-read keeps its tree
        _prune_snapshots(store, keep)
        return summary


def describe_deploy(summary: dict) -> str:
    """The boot log line's content."""
    v = summary.get("version", "?")
    if summary.get("first"):
        return f"version {v} · first deploy record (history starts here)"
    if summary.get("restarted"):
        n = len(summary.get("added") or []) + len(summary.get("removed") or []) + len(summary.get("modified") or [])
        return (f"version {v} · deploy record restarted (the earlier rows were lost)"
                + (f" · {n} file{'s' if n != 1 else ''} changed since {summary.get('parent')}" if summary.get("parent") else ""))
    w = len(summary.get("pages") or [])
    web = f" · {w} web page file{'s' if w != 1 else ''} changed" if w else ""
    if not summary.get("changed"):
        k = len(summary.get("notes") or [])
        return (f"version {v} · code unchanged since the last recorded deploy" + web
                + (f" · {k} changelog note{'s' if k != 1 else ''}" if k else ""))
    n = len(summary.get("added") or []) + len(summary.get("removed") or []) + len(summary.get("modified") or [])
    notes = len(summary.get("notes") or [])
    if summary.get("files_unknown"):
        return (f"version {v} · files changed since {summary.get('parent') or '?'}: not known (the previous file "
                "list is not on record)" + web + " · " + (f"{notes} changelog note{'s' if notes != 1 else ''}" if notes else "no changelog note"))
    return (f"version {v} · {n} file{'s' if n != 1 else ''} changed since {summary.get('parent') or '?'}{web} · "
            + (f"{notes} changelog note{'s' if notes != 1 else ''}" if notes else "no changelog note"))


def record_deploy_in_background(system_dir, repo_root) -> Optional[threading.Thread]:
    """Boot entry point: record the deploy on a daemon thread (the copy and
    the hashes take about a second) and log one 🪪 line. Returns the thread,
    or None when switched off."""
    if not enabled():
        return None

    def _run():
        from ..utils.logging import Icons, pretty_log
        try:
            summary = record_deploy(system_dir, repo_root)
            pretty_log("Self Manifest", describe_deploy(summary), icon=Icons.SELF_DEPLOY, level="INFO")
        except Exception as e:  # noqa: BLE001 — never break the boot
            pretty_log("Self Manifest", f"not recorded: {type(e).__name__}: {e}",
                       icon=Icons.SELF_DEPLOY, level="WARNING")

    t = threading.Thread(target=_run, name="self-knowledge-boot", daemon=True)
    t.start()
    return t


# ── reading (the tool) ───────────────────────────────────────────────────

class NotReady(Exception):
    """No snapshot yet (the boot record has not run, failed, or is off)."""


class Miss(Exception):
    """The call named nothing that exists (no such file, line, part) or gave
    no argument to act on: the tool declares it a failure of the call."""


def current(system_dir) -> Tuple[dict, Path]:
    """(current.json, the snapshot dir) or NotReady: switched off, nothing
    recorded, or a record that THIS start did not make (it is still being
    made, it failed, or another process wrote one since) — an older
    snapshot is never served as the running code."""
    if not enabled():
        raise NotReady(f"switched off: {ENV}=0")
    store = store_dir(system_dir)
    cur = _read_json(store / CURRENT_FILE)
    if not isinstance(cur, dict) or not cur.get("content"):
        raise NotReady("no record of my code yet")
    if cur.get("boot") != BOOT_ID:
        raise NotReady("this start has not recorded its code (the record is still being made, or it failed)")
    snap = store / SNAPSHOTS_DIRNAME / str(cur["content"])
    if not (snap / MANUAL_FILE).is_file():
        raise NotReady("my code snapshot is missing")
    return cur, snap


def _parse_iso(iso):
    try:
        d = datetime.datetime.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=datetime.timezone.utc)


def _stamp(iso) -> str:
    try:
        return datetime.datetime.fromisoformat(str(iso)).strftime(_STAMP_FMT)
    except (TypeError, ValueError):
        return str(iso or "?")


def _head(cur: dict) -> str:
    return f"version {cur.get('version', '?')}, running since {_stamp(cur.get('booted_at'))}"


def _snapshot_files(snap: Path) -> List[str]:
    base = snap / CODE_REL
    return [p.relative_to(base).as_posix() for p in _code_files(snap)]


def _norm_path(raw: str) -> str:
    """A path or module name as the model writes it → a relative path under
    src/ghost_agent (posix, may still be missing). "" when it cannot be one."""
    s = str(raw or "").strip().strip("`'\"").replace("\\", "/")
    if not s or "\0" in s:
        return ""
    if re.fullmatch(r"[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)+", s) and not s.endswith(".py"):
        s = s.replace(".", "/") + ".py"        # ghost_agent.core.agent
    while s.startswith("./"):
        s = s[2:]
    s = s.lstrip("/")
    for prefix in ("src/ghost_agent/", "ghost_agent/", "src/"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    if not s.endswith(".py"):
        s += ".py"
    parts = s.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return ""
    return s


def _dir_of(files: List[str], raw) -> str:
    """The directory (package) a path names — "tools", "core/", "ghost_agent.tools",
    "src/ghost_agent/memory" — when files of the snapshot lie under it; else ""."""
    s = str(raw or "").strip().strip("`'\"").replace("\\", "/")
    if not s or "\0" in s or s.endswith(".py"):
        return ""
    if re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", s):
        s = s.replace(".", "/")
    while s.startswith("./"):
        s = s[2:]
    s = s.strip("/")
    for prefix in ("src/ghost_agent/", "ghost_agent/", "src/"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    if s in ("src/ghost_agent", "ghost_agent", "src"):
        s = ""
    if any(p in (".", "..") for p in s.split("/")) or "//" in s:
        return ""
    if s and not any(f.startswith(s + "/") for f in files):
        return ""
    return s or "."


def _list_dir(snap: Path, cur: dict, d: str, files: List[str]) -> str:
    """A package named as a path (live 12-08: `path='tools'` was a miss twice and the turn failed):
    its files with their one-line summaries from the manual, capped."""
    under = [f for f in files if d == "." or f.startswith(d + "/")]
    summary = {}
    try:
        for mods in (_load_manual(snap).get("packages") or {}).values():
            for x in mods:
                summary[x["module"] + ".py"] = x.get("summary") or ""
    except Exception:  # noqa: BLE001 — the listing does not need the manual
        pass
    label = "src/ghost_agent/" + ("" if d == "." else d + "/")
    out = [f"My code: {label} holds {len(under)} file{'s' if len(under) != 1 else ''} ({_head(cur)}); "
           "read one with action='code', path=…:"]
    used = len(out[0])
    for i, f in enumerate(under):
        row = f"- {f}" + (f": {summary[f]}" if summary.get(f) else "")
        if used + len(row) + 1 > READ_MAX_CHARS - 80:     # room for the "more" line
            out.append(f"… ({len(under) - i} more not shown; search with action='code', query=…)")
            break
        out.append(row)
        used += len(row) + 1
    return "\n".join(out)


def own_code_path(raw) -> Optional[str]:
    """The path relative to src/ghost_agent when ``raw`` names a file of the agent's OWN source as the
    running tree has it (``core/agent.py``, ``src/ghost_agent/tools/x.py``, ``ghost_agent.core.strikes``);
    else None. For a hint only — live 12-08: twice the model tried `file_system` on its own source first,
    which is not in the sandbox, and lost a call."""
    s = str(raw or "").strip().strip("`'\"").replace("\\", "/").lstrip("./")
    # only a path that SAYS it is the agent's own (review: a bare `main.py` or `utils/helpers.py` is far more often
    # the user's project file — the hint sent the model away from it)
    if not (s.startswith(("src/ghost_agent/", "ghost_agent/"))
            or re.fullmatch(r"ghost_agent(?:\.[A-Za-z_]\w*)+", s)):
        return None
    rel = _norm_path(raw)
    if not rel:
        return None
    try:
        p = Path(__file__).resolve().parents[1] / rel
        return rel if p.is_file() and not p.is_symlink() else None
    except (OSError, ValueError):
        return None


def resolve_path(snap: Path, raw: str) -> Tuple[Optional[str], List[str]]:
    """(the relative path, []) when ``raw`` names one file of the snapshot;
    (None, candidates) otherwise — several files share the name, or the
    closest names to a miss."""
    files = _snapshot_files(snap)
    rel = _norm_path(raw)
    if rel and rel in files:
        return rel, []
    name = rel.rsplit("/", 1)[-1] if rel else str(raw or "").strip()
    same = [f for f in files if f.rsplit("/", 1)[-1] == name]
    if rel and len(same) == 1 and "/" not in rel:
        return same[0], []
    if len(same) > 1:
        return None, same
    return None, difflib.get_close_matches(rel or name, files, n=5, cutoff=0.5)


#: lines kept above the first match when a read is aimed by a query, and the other matches listed
READ_QUERY_CONTEXT = 5
READ_QUERY_MAX_LISTED = 20


def read_code(system_dir, path, line=None, count=None, query=None) -> str:
    """Lines of one file of the snapshot, numbered. With a ``query`` and no
    ``line`` the window opens just above the first line that contains it
    (literal, case-insensitive) and the header lists where the others are
    (live 12-08: `path` + `query` returned lines 1–150 twice, the query
    ignored, and the loop breaker stopped the turn as "no new info")."""
    cur, snap = current(system_dir)
    if str(path or "").strip():
        # a package path lists BEFORE the one-basename fallback (review: `memory` read tools/memory.py, not memory/)
        files = _snapshot_files(snap)
        d = _dir_of(files, path)
        if d and _norm_path(path) not in files:
            out = _list_dir(snap, cur, d, files)
            if str(query or "").strip():     # re-review: a dropped query gave the same listing twice (loop-breaker shape)
                out = (f"('{_clip(str(query).strip())}' was not applied: a package path lists files; search with "
                       f"action='code', query=… and no path)\n") + out
            return out
    rel, cands = resolve_path(snap, path)
    if rel is None:
        if not str(path or "").strip():
            raise Miss("SYSTEM ERROR: 'path' is required to read a file of my code (or pass 'query' to search it).")
        if cands:
            raise Miss(f"No single file of my code is called '{_clip(path)}'. Did you mean: "
                       + ", ".join(cands) + "? (paths are relative to src/ghost_agent)")
        raise Miss(f"No file of my code is called '{_clip(path)}'. Search with action='code' and a 'query' to find it.")
    target = (snap / CODE_REL / rel)
    base = (snap / CODE_REL).resolve()
    if target.is_symlink() or not target.resolve().is_relative_to(base):
        raise Miss(f"No file of my code is called '{_clip(path)}'.")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    try:
        start = max(1, int(line)) if line is not None else 1
    except (TypeError, ValueError, OverflowError):
        start = 1
    try:
        n = int(count) if count is not None else READ_DEFAULT_LINES
    except (TypeError, ValueError, OverflowError):
        n = READ_DEFAULT_LINES
    n = max(1, min(n, READ_MAX_LINES))
    if total == 0:
        return f"My code: src/ghost_agent/{rel} ({_head(cur)}) is empty."
    q = str(query or "").strip()[:SEARCH_MAX_QUERY].lower()
    aim = ""
    if q:
        hits = [i for i, t in enumerate(lines, 1) if q in t.lower()]
        if not hits:
            aim = f"; '{_clip(q)}' does not occur in this file"
        else:
            if line is None:
                start = max(1, hits[0] - READ_QUERY_CONTEXT)
            shown = ", ".join(str(h) for h in hits[:READ_QUERY_MAX_LISTED])
            more = f" (+{len(hits) - READ_QUERY_MAX_LISTED} more)" if len(hits) > READ_QUERY_MAX_LISTED else ""
            aim = f"; '{_clip(q)}' on line{'s' if len(hits) != 1 else ''} {shown}{more}"
    if start > total:
        raise Miss(f"No line {start} in my code's src/ghost_agent/{rel}: it has {total:,} lines.")
    out: List[str] = []
    used = 0
    end = start - 1
    for i in range(start, min(total, start + n - 1) + 1):
        text = lines[i - 1]
        if len(text) > READ_LINE_CHARS:
            text = text[:READ_LINE_CHARS] + "…"
        row = f"{i:>6}  {text}"
        if used + len(row) + 1 > READ_MAX_CHARS and out:
            break
        out.append(row)
        used += len(row) + 1
        end = i
    head = f"My code: src/ghost_agent/{rel}, lines {start}–{end} of {total:,} ({_head(cur)}{aim}):"
    tail = f"\n(more: line={end + 1})" if end < total else ""
    return head + "\n" + "\n".join(out) + tail


def search_code(system_dir, query, limit=None) -> str:
    """Case-insensitive literal search over the snapshot's code (file paths
    included). One line per hit: ``path:line: text``."""
    cur, snap = current(system_dir)
    q = str(query or "").strip()
    if not q:
        raise Miss("SYSTEM ERROR: 'query' is required to search my code (or pass 'path' to read a file).")
    q = q[:SEARCH_MAX_QUERY]
    try:
        lim = int(limit) if limit is not None else SEARCH_DEFAULT_LIMIT
    except (TypeError, ValueError, OverflowError):
        lim = SEARCH_DEFAULT_LIMIT
    lim = max(1, min(lim, SEARCH_MAX_LIMIT))
    ql = q.lower()
    base = snap / CODE_REL
    shown: List[str] = []
    per_file: Dict[str, int] = {}
    path_hits: List[str] = []
    total = 0
    unreadable = 0
    for p in _code_files(snap):
        rel = p.relative_to(base).as_posix()
        if ql in rel.lower():
            path_hits.append(rel)
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            unreadable += 1
            continue
        if ql not in text.lower():
            continue
        for i, ln in enumerate(text.splitlines(), 1):
            if ql in ln.lower():
                total += 1
                per_file[rel] = per_file.get(rel, 0) + 1
                if len(shown) < lim:
                    s = ln.strip()
                    if len(s) > SEARCH_LINE_CHARS:
                        s = s[:SEARCH_LINE_CHARS] + "…"
                    shown.append(f"{rel}:{i}: {s}")
    head = (f"Search of my code for '{q}' ({_head(cur)}): {total:,} matching line"
            f"{'s' if total != 1 else ''} in {len(per_file)} file{'s' if len(per_file) != 1 else ''}")
    parts = [head + ("." if total or path_hits else ". Nothing matched.")]
    if path_hits:
        parts.append("Files whose path matches: " + ", ".join(path_hits[:SEARCH_MORE_FILES])
                     + (f" (+{len(path_hits) - SEARCH_MORE_FILES} more)" if len(path_hits) > SEARCH_MORE_FILES else ""))
    if shown:
        parts.append("\n".join(shown))
    if total > len(shown):
        rest = sorted(per_file.items(), key=lambda x: (-x[1], x[0]))
        lst = ", ".join(f"{f} ({n})" for f, n in rest[:SEARCH_MORE_FILES])
        extra = f", +{len(rest) - SEARCH_MORE_FILES} files" if len(rest) > SEARCH_MORE_FILES else ""
        parts.append(f"({total - len(shown):,} more not shown; by file: {lst}{extra}. "
                     "Narrow the query, or read a file with path=… and line=….)")
    if unreadable:
        parts.append(f"({unreadable} file{'s' if unreadable != 1 else ''} could not be read — the result may be incomplete.)")
    parts.append("Paths are relative to src/ghost_agent; read one with action='code', path=…, line=….")
    return "\n".join(p for p in parts if p)


def _load_manual(snap: Path) -> dict:
    data = _read_json(snap / MANUAL_FILE)
    return data if isinstance(data, dict) else {}


#: the manual's front page in the tool (about 7,000 characters live)
MANUAL_OVERVIEW_MAX_CHARS = 12000


def not_configured_here(context) -> str:
    """One line naming what this installation has no setting for, "" when everything is there (or it is not known).
    §5BH: the pages describe the installation they were written on; a second one told its owner about labs and small
    computers he does not have. From the settings alone: never a host name, never whether a service answers."""
    args = getattr(context, "args", None)
    if args is None:
        return ""
    try:
        from ..selfhood.sentiment import enabled as messages_read
        from ..tools.labs import labs_configured
        from ..tools.portfolio import portfolio_configured
        missing = [what for what, there in (
            ("lab machines", labs_configured(context)),
            ("drawing pictures", str(getattr(args, "image_gen_nodes", None) or "").strip()),
            ("speech to text", (os.environ.get("GHOST_STT_URL") or os.environ.get("GHOST_AUDIO_NODE_URL") or "").strip()),
            ("the portfolio service", portfolio_configured()),
            ("the tone reading of messages", messages_read(getattr(context, "llm_client", None)))) if not there]
    except Exception:  # noqa: BLE001 — not known: nothing is said
        return ""
    if not missing:
        return ""
    return (f"NOT CONFIGURED on this installation: {', '.join(missing)}. The text below describes "
            f"{'it' if len(missing) == 1 else 'them'} all the same, with the computer it runs on where the text was written: "
            f"do not say that you have {'this' if len(missing) == 1 else 'these'} here. Everything else in it stands.")


def manual_overview(system_dir, max_chars: Optional[int] = None) -> str:
    """The manual's front page: every feature in a line, every package with
    its modules' names; cut at ``max_chars`` (default the tool's cap)."""
    max_chars = MANUAL_OVERVIEW_MAX_CHARS if max_chars is None else max_chars
    cur, snap = current(system_dir)
    m = _load_manual(snap)
    lines = [f"My manual ({_head(cur)}), built from my own docs and code when this version started. "
             "Where the docs and the code disagree, the code is right: read it with action='code'.",
             "", "What I can do (section=<name> for one in full):"]
    for f in m.get("features") or []:
        sub = f" — {f['subtitle']}" if f.get("subtitle") else ""
        lines.append(f"- {f.get('slug')}: {f.get('title')}{sub}")
    lines += ["", "What I am made of (src/ghost_agent; section=<package> lists its modules):"]
    for pkg, mods in sorted((m.get("packages") or {}).items()):
        names = [x["module"].split("/", 1)[-1] for x in mods if not x["module"].endswith("__init__")]
        lines.append(f"- {pkg} ({len(mods)} modules): " + ", ".join(names))
    text = "\n".join(lines)
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n…"
    return text


def manual_section(system_dir, section) -> str:
    """One feature in full, or one package's modules with their summaries."""
    cur, snap = current(system_dir)
    m = _load_manual(snap)
    key = str(section or "").strip().lower()
    feats = m.get("features") or []
    pkgs = m.get("packages") or {}
    for f in feats:
        if key in (str(f.get("slug", "")).lower(), str(f.get("title", "")).lower()):
            out = [f"My manual, {f.get('title')} ({_head(cur)}):"]
            if f.get("subtitle"):
                out.append(f["subtitle"])
            for sid, label in FEATURE_SECTIONS:
                body = (f.get("sections") or {}).get(sid)
                if body:
                    out += ["", f"{label}:", body]
            text = "\n".join(out)
            if len(text) > MANUAL_SECTION_MAX_CHARS:
                text = text[:MANUAL_SECTION_MAX_CHARS].rstrip() + "\n… (cut; search my code for the rest)"
            return text
    for prefix in ("src/ghost_agent/", "ghost_agent/", "ghost_agent."):
        key = key.removeprefix(prefix)
    pkg = key.replace(".", "/").split("/", 1)[0]
    if pkg in pkgs:
        out = [f"My manual, package {pkg} ({len(pkgs[pkg])} modules, {_head(cur)}):"]
        for x in pkgs[pkg]:
            out.append(f"- {x['module']}.py" + (f": {x['summary']}" if x.get("summary") else ""))
        text = "\n".join(out)
        if len(text) > MANUAL_SECTION_MAX_CHARS:
            text = text[:MANUAL_SECTION_MAX_CHARS].rstrip() + "\n… (cut; search my code for the rest)"
        return text
    names = [str(f.get("slug")) for f in feats] + sorted(pkgs)
    raise Miss(f"My manual has no part called '{_clip(section)}'. Parts: " + ", ".join(names) + ".")


def _named(files: List[str]) -> str:
    """"3 files changed — a, b, c", at most CHANGES_FILES_SHOWN of them by name."""
    more = len(files) - CHANGES_FILES_SHOWN
    return (f"{len(files)} file{'s' if len(files) != 1 else ''} changed — " + ", ".join(files[:CHANGES_FILES_SHOWN])
            + (f", +{more} more" if more > 0 else ""))


def _pages_line(at, pages: List[str]) -> str:
    return f"{_stamp(at)} web pages updated (live at once, no restart): {_named(pages)}"


def _pages_only(row: dict) -> bool:
    return bool(row.get("pages")) and not row.get("files_unknown") and not row.get("restarted") and not any(
        row.get(k) for k in ("added", "removed", "modified"))


def _with_pages(at, server_too=False) -> str:
    return f"with the web pages updated {_stamp(at)}, live at once" + (
        "; the web server's own code changed too and works from its next restart" if server_too else "")


def _live(cur: dict, now: datetime.datetime) -> Tuple[str, List[str], Optional[str], bool]:
    """What the tree holds that this start's record does not: (the changelog now, the web pages changed since,
    when they changed, whether code, the agent's or the web server's, may wait for a restart). Nothing is written; a tree that cannot be read
    gives nothing new."""
    root, had = cur.get("root"), _stored_pages(cur)
    if not root:
        return "", [], None, False
    try:
        changelog = (Path(root) / CHANGELOG_NAME).read_text(encoding="utf-8", errors="replace")
        web = sorted(sum(_diff(had, hash_pages(root)), [])) if had is not None else []
        at = _pages_at(root, web, cur.get("compared_at") or cur.get("booted_at"), now).isoformat(timespec="seconds") if web else None
        waits = version_of(hash_code(root)) != cur.get("version") or _server_version(root) != cur.get("server")
        return changelog, web, at, waits
    except OSError:                       # a file replaced while it was read: the record alone, as before §5AD
        return "", [], None, False


def _deploy_line(row: dict) -> str:
    web = list(row.get("pages") or [])
    changed = list(row.get("modified") or []) + list(row.get("added") or []) + list(row.get("removed") or [])
    head = f"{_stamp(row.get('at'))} deploy {row.get('version')}"
    also = f"; web pages, live since {_stamp(row.get('pages_at'))}: {_named(web)}" if web else ""
    if row.get("restarted"):
        head += " (my deploy record restarted here: the rows before it were lost)"
        if not row.get("parent"):
            return head + also
    elif row.get("baseline") is not None and not row.get("parent"):
        return head + ": the first deploy on record (my history before it is in the changelog only)"
    if row.get("files_unknown"):
        return head + ": the files changed are not known (the previous file list is not on record)" + also
    if not changed:
        return _pages_line(row.get("at"), web) if _pages_only(row) else head + ": no file changed"
    shown = []
    for k in ("modified", "added", "removed"):
        for f in row.get(k) or []:
            shown.append(f if k == "modified" else f"{f} ({k})")
    return head + ": " + _named(shown) + also


def changes_text(system_dir, query=None, limit=None, hours=None, now=None) -> str:
    """The changelog and the deploy record, newest first. Each changelog
    entry says which deploy it arrived with (or that it predates the
    record); a deploy with no note lists the files it changed. Entries written
    since this start are read from the tree (§5AD) and say what is known: that
    they came with an update of the web pages, that other changes may wait for
    a restart too, or that they are not deployed yet."""
    cur, snap = current(system_dir)
    try:
        entries = parse_changelog((snap / CHANGELOG_NAME).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        entries = []
    live_log, web, web_at, code_waits = _live(cur, now or _now())
    known = {e["id"] for e in entries}
    fresh = [e for e in parse_changelog(live_log) if e["id"] not in known]
    entries = fresh + entries
    new_ids = {e["id"] for e in fresh}
    if isinstance(cur.get("notes_then"), list):          # the last start could not read the pages
        new_ids |= known - set(_strs(cur["notes_then"]))
    rows = read_deploys(system_dir)
    try:
        lim = int(limit) if limit is not None else CHANGES_DEFAULT_LIMIT
    except (TypeError, ValueError, OverflowError):
        lim = CHANGES_DEFAULT_LIMIT
    lim = max(1, min(lim, CHANGES_MAX_LIMIT))
    since: Optional[datetime.datetime] = None
    hours_used: Optional[float] = None
    hours_note = ""
    if hours is not None:
        try:
            h = float(hours)
        except (TypeError, ValueError, OverflowError):
            h = float("nan")
        if h > 0:
            hours_used = min(h, CHANGES_MAX_HOURS)
            since = (now or _now()) - datetime.timedelta(hours=hours_used)
        else:
            hours_note = f"; hours={_clip(repr(hours), 40)} ignored (it must be a positive number)"
    arrived: Dict[str, dict] = {}
    baseline = set()
    # the file order of the rows is the truth; a clock set back must not sort a later deploy below an
    # earlier one (review r2): each row's sort time is at least the one before it
    order_at: Dict[int, str] = {}
    _run = ""
    for r in rows:
        for i in r.get("notes") or []:
            arrived.setdefault(i, r)
        baseline.update(r.get("baseline") or [])
        _at = str(r.get("at") or "")
        _d, _p = _parse_iso(_at), _parse_iso(_run)
        if _p is not None and (_d is None or _d <= _p):
            _at = (_p + datetime.timedelta(seconds=1)).isoformat(timespec="seconds")
        order_at[id(r)] = _run = _at

    # one timeline: (sort key, rank, text, search text, time for the hours filter) — a deploy's line
    # (rank 1) comes before the notes that arrived with it (rank 0, same time). Last: a note's title. The sort key is the
    # clamped file-order time; the hours filter reads the deploy's OWN time (review r3)
    _now_iso = (now or _now()).isoformat(timespec="seconds")
    _top = _parse_iso(_run) if _run else None
    _np = _parse_iso(_now_iso)
    _pending_key = ((_top + datetime.timedelta(seconds=1)).isoformat(timespec="seconds")
                    if _top is not None and _np is not None and _top >= _np else _now_iso)
    items: List[Tuple[str, int, str, str, str, str]] = []
    for e in entries:
        r = arrived.get(e["id"])
        when = order_at.get(id(r), r.get("at")) if r else e["date"]
        own = str(r.get("at")) if r else e["date"]
        if r and _pages_only(r):
            where = _with_pages(r.get("at"), r.get("server_changed"))
        elif r:
            where = f"arrived with deploy {r.get('version')} on {_stamp(r.get('at'))}"
        elif e["id"] in baseline:
            # the date leads the line, but "before my deploy record began" alone read as "no date": live 12-08
            # the agent twice said the voice change had "no exact date" (it is the entry's own date)
            where = f"dated {e['date']}; written before my deploy record began, so no deploy time"
        elif rows and web and e["id"] in new_ids and code_waits:
            where = (f"written since my last start; the web pages updated {_stamp(web_at)} are live, "
                     "other changes may wait for a restart")
            when, own = _pending_key, _now_iso
        elif rows and web and e["id"] in new_ids:
            where, when, own = _with_pages(web_at), web_at, web_at
        else:
            where = "not deployed yet" if rows else "deploy record not started"
            when, own = _pending_key, _now_iso     # written after the last deploy: above every deploy
        body = e["body"]
        if len(body) > CHANGES_BODY_MAX_CHARS:
            body = body[:CHANGES_BODY_MAX_CHARS].rstrip() + " … (cut)"
        text = f"{e['date']} — {e['title']} [{where}]" + (f"\n{body}" if body else "")
        # the query reads the entry itself, never the [where] label (review r2: "deploy" matched every entry)
        items.append((str(when), 0, text, f"{e['date']} {e['title']}\n{e['body']}", own,
                      _clip(f"{e['date']} — {e['title']}", CHANGES_TITLE_MAX_CHARS)))
    for r in rows:
        line = _deploy_line(r)
        items.append((order_at.get(id(r), str(r.get("at"))), 1, line,
                      line + " " + " ".join((r.get("modified") or []) + (r.get("added") or [])
                                            + (r.get("removed") or []) + (r.get("pages") or [])), str(r.get("at")), ""))
    if web:
        line = _pages_line(web_at, web)
        items.append((web_at, 1, line, line + " " + " ".join(web), web_at, ""))

    tz = (now or _now()).tzinfo

    def _key_dt(k: str):
        try:
            d = datetime.datetime.fromisoformat(k)
        except ValueError:
            return None
        return d if d.tzinfo else d.replace(tzinfo=tz)

    if since is not None:
        # a dated-only entry (no deploy time) counts from the END of its day
        kept = []
        for it in items:
            d = _key_dt(it[4])
            if d is not None and len(it[4]) == 10:
                d = d + datetime.timedelta(days=1)
            if d is not None and d >= since:
                kept.append(it)
        items = kept
    q = str(query or "").strip().lower()
    if q:
        items = [it for it in items if q in it[3].lower()]

    _floor = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
    items.sort(key=lambda it: (_key_dt(it[0]) or _floor, it[1]), reverse=True)
    first = rows[0].get("at") if rows else None
    head = (f"What changed in me, newest first ({_head(cur)}; "
            + (f"deploys recorded since {_stamp(first)}" if first else "no deploy recorded yet")
            + (f"; matching '{_clip(str(query).strip())}'" if q else "")
            + (f"; last {hours_used:g} hours" if since is not None else "") + hours_note + "):")
    if not items:
        return head + "\nNothing " + ("matches." if (q or since is not None) else "on record.")
    out = [head]
    used = len(head)
    n_shown = 0
    # §5BJ: what does not fit in full is named by its title. Four days of deploys were cut at the size cap,
    # and the answer advised a higher limit, which could not help: the model asked three times.
    budget = CHANGES_MAX_CHARS - 400          # the words around the titles fit inside the cap
    for it in items[:lim]:
        titles = min(CHANGES_TITLES_MAX_CHARS, sum(len(x[5]) + 3 for x in items[n_shown + 1:] if x[5]))
        room = budget - titles - used - 2
        if n_shown and len(it[2]) > room:
            break
        room = max(0, room)
        out.append(it[2] if len(it[2]) <= room else it[2][:max(0, room - 8)].rstrip() + " … (cut)")
        used += 2 + len(out[-1])
        n_shown += 1
    rest = items[n_shown:]
    if rest:
        named, size = [], 0
        for it in rest:
            if it[5] and size + len(it[5]) + 3 <= CHANGES_TITLES_MAX_CHARS:
                named.append("- " + it[5])
                size += len(it[5]) + 3
        notes = sum(1 for it in rest if it[5])
        more = "" if n_shown < lim or lim >= CHANGES_MAX_LIMIT else f"; limit up to {CHANGES_MAX_LIMIT} gives more in full"
        text = f"({len(rest)} older not shown in full{more}; query=<words copied from a title> gives that one.)"
        if named:
            text = "Older, by title only:\n" + "\n".join(named) + "\n" + text
        left = [f"{notes - len(named)} older titles" if notes > len(named) else "",
                f"{len(rest) - notes} deploy records (which files changed)" if len(rest) > notes else ""]
        if any(left):
            text += "\n(Left out entirely: " + " and ".join(x for x in left if x) + ".)"
        out.append(text)
    return "\n\n".join(out)
