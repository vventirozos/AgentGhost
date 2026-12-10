"""What a project task description declares it will produce (§4QA, 2026-10-18).

Decomposed tasks are written like ``Task 1.3: Analyze recursion depth models
→ research/recursion-depth-models.md`` — a numbering prefix, the topic, and a
declared deliverable after the arrow. Project 448d5afa86f0 showed three ways
the raw string hurt:

- autoadvance web-searched the WHOLE description, so ``task 1.3`` and the
  ``→ path`` tail went into the query; the off-topic filter found neither in
  any result and task 1.3 FAILED (``task 6.2`` passed as "low relevance");
- the research brief was written to ``research/<slug of the title>.md``
  (``task-6-2-compare-…md``) while the task declared
  ``theory/comparison-with-existing-frameworks.md`` — nothing ever read the
  declared path, so the final reply linked a file that never existed;
- tasks closed DONE with the declared file missing (written one folder
  deeper) or holding three bytes (``...``).

:func:`task_topic` is what to search for, :func:`declared_deliverable` is the
path the task promised, :func:`hollow_document_reason` says a document has no
content, and :func:`deliverable_problem` checks a workspace for the promised
file — the gate ``manage_projects task_update`` applies before a DONE.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger("GhostAgent")

# "Task 1.3:", "1.3.", "Step 2 -", "Phase 4 —", "#7)" at the very start.
_NUM_PREFIX_RE = re.compile(
    r"^\s*(?:(?:task|step|phase)\s*#?\s*\d+(?:\.\d+)*|#?\d+(?:\.\d+)+|#?\d+)"
    r"\s*(?:[:.)]|[-–—](?=\s))\s*", re.I)    # "5-7 year outlook" is no prefix
# A trailing "→ path" (also -> and =>), optionally in backticks and closing
# the sentence ("→ `report/final.md`.").
_ARROW_TAIL_RE = re.compile(r"\s*(?:→|->|=>)\s*`?(?P<path>[^\s`]+)`?[.,;:]?\s*$")
# A workspace-relative file path with an extension; no spaces, no "..".
_PATH_RE = re.compile(r"^[\w.\-]+(?:/[\w.\-]+)*\.[A-Za-z0-9]{1,8}$")
# A bare name (no folder) is a file only with an extension a deliverable has:
# "→ Vue.js" / "-> socket.io" / "→ Python3.12" / "→ e.g." name a technology.
_FILE_SUFFIXES = frozenset({
    "md", "markdown", "rst", "txt", "pdf", "html", "htm", "css", "csv", "tsv", "json", "jsonl",
    "yaml", "yml", "toml", "xml", "ini", "cfg", "py", "ipynb", "js", "mjs", "ts", "tsx", "jsx",
    "sh", "sql", "r", "jl", "tex", "bib", "svg", "png", "jpg", "jpeg", "gif", "webp", "mp3",
    "wav", "mp4", "docx", "xlsx", "pptx", "zip", "c", "h", "cpp", "hpp", "go", "rs", "java",
    "kt", "swift", "rb", "php", "lua", "dart", "vue", "svelte", "log"})
_JS_LIBRARY_RE = re.compile(
    r"^(?:node|vue|next|nuxt|react|three|d3|chart|express|socket|ember|backbone|angular|alpine"
    r"|p5|ml5|tensorflow|brain|moment|underscore|nest|solid|preact|ionic|meteor|deno)\.js$", re.I)

#: Documents judged by :func:`hollow_document_reason`. Code and ``.txt`` are not
#: (``requirements.txt`` is two words); an empty
#: ``__init__.py`` is a real file.
DOC_SUFFIXES = (".md", ".markdown", ".rst")
#: Fewer words than this and a document has no content.
MIN_DOC_WORDS = 8

_ELISION_ONLY_RE = re.compile(r"^\s*(?:[-*>#]\s*)*(?:\.\.\.|…|tbd|todo|tba)?\s*$", re.I)
_WORD_RE = re.compile(r"[^\W_]{2,}", re.UNICODE)
# Chinese/Japanese/Korean text has no spaces: a paragraph is one "word" to
# _WORD_RE. Two such characters count as one word.
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


_PROJECT_PREFIX_RE = re.compile(r"^projects/[0-9a-f]{12}/")


def _normalise(path: str) -> Optional[str]:
    p = (path or "").strip().strip("`'\"").rstrip(".,;:)")
    for head in ("/workspace/", "./"):
        if p.startswith(head):
            p = p[len(head):]
    # "/workspace/projects/<id>/results/x.md" is the project's results/x.md
    # (the writer resolves it so) — r9: the gate looked for ws/projects/<id>/…
    p = _PROJECT_PREFIX_RE.sub("", p, count=1)
    if p.startswith("/") or not _PATH_RE.match(p):
        return None
    if any(part in ("", ".", "..") for part in p.split("/")):
        return None
    if "/" not in p and (p.rsplit(".", 1)[-1].lower() not in _FILE_SUFFIXES
                         or _JS_LIBRARY_RE.match(p)):
        return None
    return p


def declared_deliverable(description) -> Optional[str]:
    """The workspace-relative path after a trailing arrow, or None.

    Only a PATH counts: ``… → get actual scores`` is prose, not a file."""
    m = _ARROW_TAIL_RE.search(str(description or ""))
    if not m:
        return None
    return _normalise(m.group("path"))


def task_topic(description) -> str:
    """The description without its numbering prefix and declared-path tail —
    what a web search or a research brief should be about."""
    s = str(description or "")
    if declared_deliverable(s):
        s = _ARROW_TAIL_RE.sub("", s)
    s = _NUM_PREFIX_RE.sub("", s, count=1)
    return s.strip() or str(description or "").strip()


def hollow_document_reason(text, path) -> Optional[str]:
    """Why ``text`` is no document for ``path`` — or None.

    A ``.md``/``.rst`` whose lines are only elision markers
    (``...``, ``…``, TODO) or which holds fewer than :data:`MIN_DOC_WORDS`
    words. Other suffixes are never judged."""
    if not str(path or "").lower().endswith(DOC_SUFFIXES):
        return None
    lines = [ln for ln in str(text or "").splitlines() if not _ELISION_ONLY_RE.match(ln)]
    joined = "\n".join(lines)
    words = len(_WORD_RE.findall(_CJK_RE.sub(" ", joined))) + len(_CJK_RE.findall(joined)) // 2
    if words >= MIN_DOC_WORDS:
        return None
    return (f"{path} has no content ({words} word(s); a document needs at least "
            f"{MIN_DOC_WORDS}) — write the actual text, not a placeholder")


def elided_document_reason(text, path) -> Optional[str]:
    """Why ``text`` is only a placeholder for document ``path`` — every line
    blank or an elision marker (``...``, ``…``, TODO). The coding executor's
    floor for ANY document it writes; the word floor of
    :func:`hollow_document_reason` is for a document a task PROMISED (a
    one-line README is a weak file, not a refusal)."""
    if not str(path or "").lower().endswith(DOC_SUFFIXES):
        return None
    if any(not _ELISION_ONLY_RE.match(ln) for ln in str(text or "").splitlines()):
        return None
    return (f"{path} is only a placeholder (blank or '...' lines) — write the "
            f"actual text")


def _read_head(path: Path, limit: int = 65536, ws=None) -> Optional[str]:
    """First ``limit`` bytes of a REGULAR file that is not itself a symlink.

    §4XC r2 D: read at the path AS CHECKED through the pinned walk from the
    outer root of ``ws`` (the workspace; default: the outermost project scope in the path, §4XC E) —
    O_NOFOLLOW at every folder and at the leaf, a FIFO refused. The r2 version
    re-resolved the folder at the moment of use, so a folder swapped for a link
    after :func:`deliverable_problem` looked was followed."""
    from ..utils.host_paths import read_agent_path, scope_of
    if ws is None:                       # §4XC E: no workspace — the path's OUTERMOST scope, never its own folder
        ws = scope_of(path)              # (the registered sandbox roots apply besides, in read_agent_path)
    try:
        return read_agent_path(path, limit, sandbox_dir=ws).decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None


def _find_elsewhere(ws: Path, rel: str, max_files: int = 5000) -> Optional[str]:
    """A file under ``ws`` whose path ENDS with ``/rel`` (written one or more
    folders deeper — the stray-prefix case). Symlinked dirs are not entered."""
    seen = 0
    from .workspace_cleanup import _walk      # §4XC r2 D: listed relative to pinned fds (no host names)
    for root, dirs, files in _walk(ws):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            seen += 1
            if seen > max_files:
                return None
            full = Path(root) / f
            r = full.relative_to(ws).as_posix()
            if r != rel and r.endswith("/" + rel):
                return r
    return None


def deliverable_problem(ws, description) -> Optional[str]:
    """Why the task's declared deliverable is not in workspace ``ws`` — None
    when the task declares none, or the file exists with content. (Its quotes
    are checked apart, advisory: :func:`note_misquotes`.)"""
    rel = declared_deliverable(description)
    if not rel or ws is None:
        return None
    ws = Path(ws)
    target = ws / rel
    if os.path.islink(target):
        return f"the declared deliverable {rel} is a symbolic link, not a file"
    try:
        # O_NOFOLLOW guards the last component only: a symlinked FOLDER on
        # the way ("linked/z.md", linked → /elsewhere) leaves the workspace
        _real_ws = os.path.realpath(ws)
        if os.path.lexists(target) and not os.path.realpath(target).startswith(_real_ws + os.sep):
            return f"the declared deliverable {rel} is reached through a symbolic link out of the workspace"
    except (OSError, ValueError):
        return None
    text = _read_head(target, ws=ws)
    if text is None:
        other = _find_elsewhere(ws, rel)
        if other:
            return (f"the declared deliverable {rel} does not exist — a file with that "
                    f"name is at {other} (one folder off). Move it to {rel} "
                    f"(file_system operation=move) or write {rel}")
        return f"the declared deliverable {rel} does not exist — write it first"
    return hollow_document_reason(text, rel)


#: §4UY P7: a file's content time within this much before the task's creation is still the task's (clock skew,
#: the plan call and its first write in one batch)
DELIVERABLE_SINCE_SLACK_S = 5.0


#: §4UY P7 (review): the files each request's own successful tool calls wrote, read or ran ({request id: set of
#: resolved paths}) — the evidence a task that declares an ALREADY EXISTING file must have (14 of 16 live DONE
#: results named their file: result prose is no evidence). Bounded (newest requests kept).
_TOUCHED: Dict[str, set] = {}
TOUCHED_MAX = 256
_TOUCHED_LOCK = threading.Lock()
#: a path-like word of a command (§4XE r2: was a second `_WORD_RE`, which replaced the word count's)
_PATH_WORD_RE = re.compile(r"[\w.~/*-]+")


def note_touched(request_id: str, paths) -> None:
    rid = str(request_id or "")
    if not rid:
        return
    with _TOUCHED_LOCK:
        bucket = _TOUCHED.setdefault(rid, set())
        for p in paths or ():
            try:
                bucket.add(str(Path(p).resolve()))
            except (OSError, ValueError):
                continue
        while len(_TOUCHED) > TOUCHED_MAX:
            _TOUCHED.pop(next(iter(_TOUCHED)))


def touched_in(request_id: str) -> set:
    with _TOUCHED_LOCK:
        return set(_TOUCHED.get(str(request_id or ""), ()))


_CONTENTS_HDR_RE = re.compile(r"^--- .+ CONTENTS ---$", re.M)


def _call_succeeded(name: str, res) -> bool:
    """§4UY P7 review 2: did the call succeed — judged by its OUTCOME or its header, never by a file's content
    (a read of a file that starts "Error:" or holds "EXIT CODE: 1" succeeded). `execute`: its exit banner."""
    st = getattr(getattr(res, "status", None), "value", None)
    if st is not None:
        return st == "ok"
    text = str(res or "")
    if name == "execute":
        from .project_turns import _succeeded
        return _succeeded(text)
    m = _CONTENTS_HDR_RE.search(text)
    head = text[:m.start()] if m else text.split("\n", 1)[0]
    if m and not head.strip():
        return True                                  # a read: the header, then the file's own text
    from ..tools.tool_failure import result_is_failure
    return not result_is_failure(head.split("\n", 1)[0] if not m else head)


def _word_hits(words, root: Path, base: Path) -> list:
    """The files of ``root`` the words name (each word on its own, read in ``base`` then ``root``)."""
    from .project_turns import project_rel
    hits = []
    rroot = root.resolve()
    for w in [str(w) for w in words if w]:
        try:
            rel = project_rel(w, root)
            if not rel:
                continue
            for d in ((base, root) if base != root else (root,)):
                f = d / rel
                if f.is_file() and rroot in f.resolve().parents:
                    hits.append(str(f))
                    break
        except (OSError, ValueError):
            continue                             # ENAMETOOLONG and the like: this word only
    return hits


#: an address in a command (inside quotes or code too): a scheme URL, or a local host with a path
_ADDR_RE = re.compile(r"https?://[^\s'\"<>()`]+|\b(?:localhost|127\.0\.0\.1|0\.0\.0\.0)(?::\d+)?/[^\s'\"<>()`]*")


def _url_paths(values) -> list:
    """§4XE M3: the path of each address of this machine (``http://localhost:8000/dash/index.html`` →
    ``dash/index.html``) — a word `_word_hits` resolves EXACTLY in the project folder (m2: never by suffix); a
    folder address (``…/``, no path) is the folder's ``index.html``."""
    from urllib.parse import urlsplit
    from .project_turns import _local_url
    out = []
    for v in values:
        v = str(v or "").strip().strip("'\"")
        if not v or not _local_url(v):
            continue
        try:
            path = urlsplit(v if "://" in v else "http://" + v).path
        except ValueError:
            continue
        path = path.lstrip("/")
        out.append(path + "index.html" if not path or path.endswith("/") else path)   # r2 m4: a folder's page
    return out


def _file_url_words(values) -> list:
    """``file:///workspace/projects/<id>/index.html`` → its path; a plain path as it is."""
    out = []
    for v in values:
        v = str(v or "").strip()
        if v.lower().startswith("file:"):
            p = v[5:]
            while p.startswith("//"):
                p = p[1:]
            out.append(p)
        elif v and "://" not in v:
            out.append(v)
    return out


def _touch_file_system(kwargs, res, root, _name) -> list:
    if not _call_succeeded("file_system", res):
        return []
    return _word_hits([kwargs.get(k) for k in ("path", "filename", "file", "destination", "source")], root, root)


def _touch_execute(kwargs, res, root, _name) -> list:
    if not _call_succeeded("execute", res):
        return []
    from .project_turns import leading_cd
    cmd = str(kwargs.get("command") or kwargs.get("cmd") or "")
    words = [kwargs.get("filename"), kwargs.get("file"), kwargs.get("script")] + _PATH_WORD_RE.findall(cmd)
    base = leading_cd(cmd, root) if cmd else root
    return _word_hits(words + _url_paths(_ADDR_RE.findall(cmd)), root, base)


def _touch_browser(kwargs, res, root, _name) -> list:
    op = str(kwargs.get("action") or kwargs.get("operation") or "").strip().lower()
    if op == "close" or not _call_succeeded("browser", res):
        return []
    vals = [kwargs.get(k) for k in ("url", "path", "file", "target", "page")]
    acts = kwargs.get("actions")
    if isinstance(acts, list):
        vals += [a.get("url") for a in acts if isinstance(a, dict)]
    vals = [str(v) for v in vals if isinstance(v, str) and v]
    return _word_hits(_file_url_words(vals) + _url_paths(vals), root, root)


def _touch_run(kwargs, res, root, name) -> list:
    """A `run start` / `restart` that came up, or a `run collect` that exited 0, whose COMMAND names the file (a
    restart / collect: the command its run row stored). A lab's run: its files are the lab's."""
    from .project_turns import leading_cd, run_call, run_row_of, run_start_ok
    act, _rn, cmd = run_call(name, kwargs)
    if act in ("start", "restart"):
        if not run_start_ok(name, kwargs, res):
            return []
    elif act == "collect":
        from ..distill.outcome_heuristics import run_ran_nothing
        if getattr(getattr(res, "status", None), "value", None) != "ok" or run_ran_nothing(res, "run"):
            return []
    else:
        return []
    if act == "start":
        if str(kwargs.get("where") or "workspace").strip().lower() != "workspace":
            return []
    else:
        row = run_row_of(name, kwargs)
        if row is None or str(row.get("place") or "") != "workspace":
            return []
        cmd = str(row.get("command") or "")
    return _word_hits(_PATH_WORD_RE.findall(cmd), root, leading_cd(cmd, root)) if cmd else []


#: §4XE M3: what counts as THIS request touching a declared file that already existed — ONE table: the tools the
#: registry wraps (`EVIDENCE_TOOLS`), what each books (`note_tool_evidence`) and what the stale refusal says
#: (`stale_deliverable_problem` lists every entry; a test checks it names each one). (tools, phrase, booking)
DELIVERABLE_TOUCHES = (
    (("file_system",), "a file_system call on it (read, write, edit …)", _touch_file_system),
    (("execute",), "an execute whose command names it or fetches its address on this machine "
                   "(curl http://localhost:<port>/<file>)", _touch_execute),
    (("browser",), "opening it in the browser (its file:// path, or its address on this machine)",
     _touch_browser),
    (("run", "manage_services", "jobs"), "a `run start` / `run restart` that came up, or a `run collect` that "
                                         "exited 0, whose command names it", _touch_run),
)
EVIDENCE_TOOLS = tuple(t for tools, _p, _f in DELIVERABLE_TOUCHES for t in tools)


def note_tool_evidence(request_id: str, name: str, kwargs: dict, res, folder) -> None:
    """§4UY P7 (review): after a tool call — the files of ``folder`` (the project's working folder) a SUCCESSFUL
    call touched are this request's own evidence, by `DELIVERABLE_TOUCHES` (§4XE M3: `file_system` any operation,
    `execute` naming it, the browser opening it, a run whose folder holds it / whose command names it). Words go
    through the one normalisation (`project_turns.project_rel`), a command's words are read in the folder its
    leading `cd` moved to, each word is tried on its own, success is the outcome / header, never the file's content.
    Never raises."""
    try:
        if not folder:
            return
        root = Path(str(folder))
        hits: list = []
        for tools, _phrase, book in DELIVERABLE_TOUCHES:
            if name in tools:
                hits += book(kwargs or {}, res, root, name)
        if hits:
            note_touched(request_id, hits)
    except Exception:  # noqa: BLE001
        logger.debug("task evidence not noted", exc_info=True)


def stale_deliverable_problem(ws, description, *, since: Optional[float], touched=()) -> Optional[str]:
    """§4UY P7: why the declared file (it exists, with content) is not this task's work — None when it was written
    after the task was created (``since``), when this request's own successful tool calls touched it
    (``touched``: `touched_in`, booked by `DELIVERABLE_TOUCHES`), or when nothing is known. Review: the close's
    `result` prose is not evidence (live, 14 of 16 DONE results named their file)."""
    rel = declared_deliverable(description)
    if not rel or ws is None or not since:
        return None
    target = Path(ws) / rel
    try:
        # §4XC E: pinned lstat from the workspace's outer root — `os.stat` by path followed a planted link and
        # put a HOST file's mtime ("last written 2017-…") in the refusal
        from ..utils.host_paths import lstat_in_sandbox
        import stat as _stat
        _st = lstat_in_sandbox(ws, target)
        if not _stat.S_ISREG(_st.st_mode):
            return None
        mt = _st.st_mtime
    except (OSError, ValueError):
        return None
    if mt >= float(since) - DELIVERABLE_SINCE_SLACK_S:
        return None
    try:
        if str(target.resolve()) in set(touched or ()):
            return None
    except (OSError, ValueError):
        pass
    ways = "; ".join(p for _t, p, _f in DELIVERABLE_TOUCHES)
    return (f"the declared deliverable {rel} already existed before this task (last written "
            f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(mt))}) and nothing in this task touched it — write "
            f"what the task asks into it, or, if it already does that, check it and close again. What counts: "
            f"{ways}")


#: the owner's ledger line — fixed text, no transcript words (r32: the ledger
#: is shown as trusted every turn and keeps only 2400 characters), and ONE
#: line per project, rewritten in place (r33: a line per task — 12 rerun
#: tasks — pushed the owner's design lines out)
_NOTE_PREFIX = "§4QA-e quote check (advisory)"
_NOTE_SHOWN = 5


def _note_ledger(store, project_id, task_id) -> None:
    def _mutate(meta):
        raw = meta.get("quote_check_tasks")
        ids = [str(t) for t in raw] if isinstance(raw, list) else []
        if str(task_id) not in ids:
            ids.append(str(task_id))
        shown = ", ".join(ids[-_NOTE_SHOWN:]) + (f" (+{len(ids) - _NOTE_SHOWN} earlier)"
                                                   if len(ids) > _NOTE_SHOWN else "")
        line = (f"{_NOTE_PREFIX}: the write-ups of {len(ids)} closed task(s) — {shown} — seem to quote "
                "the probe answers with words changed; the closes stood, the quotes in those files "
                "should be fixed.")
        lines = [l for l in (meta.get("design_ledger") or "").splitlines()
                 if l.strip() and not l.startswith(_NOTE_PREFIX)]
        lines.append(line)
        lines = lines[-store.LEDGER_MAX_LINES:]
        while len(lines) > 1 and len("\n".join(lines)) > store.LEDGER_MAX_CHARS:
            lines.pop(0)
        meta["design_ledger"] = "\n".join(lines)
        meta["quote_check_tasks"] = ids
        return meta
    store._atomic_metadata_update(project_id, _mutate)


async def note_misquotes(store, project_id, task_id, description, stored_description=None) -> Optional[str]:
    """§4QA-e (operator 2026-10-19, "advisory"): the quote check never holds a
    close. Reviews r27–r31 each found 3–9 MAJOR defects in a BLOCKING fuzzy
    judge — honest write-ups refused, close rewordings let through — so a
    write-up that seems to reword the model's answers is NOTED: one ledger
    line for the owner, and the text returned for the model to fix. None when
    nothing looks reworded (or the check could not run). Call it only after
    the task really closed DONE (r32: a later gate's refusal was logged as
    "closed"). The check runs in a worker thread (r32: seconds on the event
    loop); the store is touched only here, on the caller's thread."""
    import asyncio
    try:
        ws = store.ensure_workspace(project_id)
        args = (ws, description, getattr(store, "memory_dir", None), project_id,
                stored_description, project_quote_text(store, project_id))
        why = await asyncio.to_thread(quote_problem_of, *args)
    except Exception:  # noqa: BLE001 — advisory: a failed check never touches the close
        logger.warning("quote check skipped for task %s", task_id, exc_info=True)
        return None
    if why:
        try:
            _note_ledger(store, project_id, task_id)
        except Exception:  # noqa: BLE001
            logger.warning("quote check: ledger line for task %s not written", task_id, exc_info=True)
    return why


def project_quote_text(store, project_id) -> str:
    """The project's title and goal — words a write-up may quote (§4QA-e r29)."""
    try:
        p = store.get_project(project_id) or {}
    except Exception:  # noqa: BLE001
        return ""
    return f"{p.get('title') or ''}\n{p.get('goal') or ''}"


#: §4QA-e r30: the quote check reads this much of a write-up (the 64 KB head
#: cut a verbatim answer mid-word and refused it)
_QUOTE_READ = 1 << 20


def quote_problem_of(ws, description, memory_dir, project_id=None, stored_description=None,
                     project_text="") -> Optional[str]:
    """§4QA-e: the declared deliverable rewords a quote of a probe transcript
    it cites. The task's STORED description is the quote source, and the file
    it declared is checked too (r27 M3: a description rewritten in the
    closing call — a quote added to it, or the deliverable re-pointed at the
    transcript itself — let the reworded write-up close DONE)."""
    if not memory_dir or ws is None:
        return None
    from .probe_transcripts import quote_problem
    ws = Path(ws)
    pid = str(project_id or ws.name)
    stored = str(stored_description if stored_description is not None else description or "")
    rels = [r for r in dict.fromkeys([declared_deliverable(description), declared_deliverable(stored)]) if r]
    for rel in rels:
        target = ws / rel
        if os.path.islink(target):
            continue
        text = _read_head(target, _QUOTE_READ, ws=ws)
        if text and len(text.encode("utf-8", errors="replace")) >= _QUOTE_READ:
            text = text.rsplit("\n", 1)[0]       # r30: never a word cut in half
        if text:
            why = quote_problem(memory_dir, pid, text, rel, stored, project_text)
            if why:
                return why
    return None
