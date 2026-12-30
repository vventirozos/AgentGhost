"""Auto-research subsystem for long-term projects.

Projects are not just code — they can be any multi-session effort. This
module lets the agent research topics relevant to the active project,
summarise the findings into a durable Markdown brief inside the project's
own workspace, register the brief as an artifact + event, and maintain a
lightweight ``research_index`` in project metadata so the briefing can
surface "what you've already researched" on every turn.

Three entry points:
  * ``research_topic``    — research ONE explicit topic (search → summarise
                            → persist).
  * ``research_project``  — research SEVERAL topics; when none are given it
                            auto-derives them from the project goal + open
                            tasks via :func:`propose_topics`.
  * ``persist_research_from_output`` — used by the autoadvancer to turn a
                            search result it already fetched into a durable
                            brief without spending a second search.

Everything degrades gracefully: no LLM client → a heuristic summary; no
search runner → a brief noting that; no workspace → a clean error result.
A research failure must never crash the caller (tool, advancer, or HTTP).
"""

from __future__ import annotations

from .model_profile import no_think_kwargs as _no_think_kwargs   # §4VM
import datetime
import hashlib
import logging
import os
import stat
import re
import unicodedata
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional
from ..tools.file_system import read_text_nofollow, walk_nofollow  # §4GJ: symlink-safe walk/read over a model-writable tree

logger = logging.getLogger("GhostAgent")

RESEARCH_SUBDIR = "research"
INDEX_META_KEY = "research_index"
MAX_TOPICS_DEFAULT = 5
_MAX_INDEX_ENTRIES = 50  # cap the metadata index so it can't grow unbounded

ToolRunner = Callable[[str, Dict[str, Any]], Awaitable[str]]

_OPEN_TASK_STATUSES = {"PENDING", "READY", "IN_PROGRESS", "PAUSED", "NEEDS_USER"}


@dataclass
class ResearchResult:
    """Outcome of a single research run.

    ``path`` is workspace-relative (e.g. ``research/foo.md``) so it reads
    cleanly in briefings and matches how the model references files while a
    project is active. ``ok`` is False only on a genuine failure (no
    workspace / write error) — a topic that simply turned up no sources
    still succeeds and writes a brief saying so.
    """

    ok: bool
    topic: str
    slug: str = ""
    path: str = ""
    abs_path: str = ""
    summary: str = ""
    sources: List[str] = field(default_factory=list)
    error: str = ""


# ------------------------------------------------------------------ helpers

#: a file stem with no folder, no dot-start, no traversal
_PLAIN_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,79}")


_BRIEF_MAX_BYTES = 4 * 1024 * 1024


#: §4XC M2: the most bytes read of one research note / findings file — they
#: live in the sandbox, where the container can grow them without limit
_RESEARCH_READ_CAP = 2 * 1024 * 1024

def _sha_nofollow(path: Path) -> Optional[str]:
    """sha256 of a regular file read without following a final symlink;
    "" when it does not exist, None when it cannot be judged (a link, a
    FIFO, unreadable, oversized)."""
    try:
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return ""
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _BRIEF_MAX_BYTES:
            return None
        from ..tools.file_system import _block_if_regular
        _block_if_regular(fd, st)                               # §4SD: virtiofs EAGAIN
        h = hashlib.sha256()
        while True:
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                return h.hexdigest()
            h.update(chunk)
    except OSError:
        return None
    finally:
        os.close(fd)


def _brief_state(store, project_id: str, rel: str) -> str:
    """"absent", "ours" (byte for byte a brief this writer made — its sha256
    is in the ``research_brief_shas`` map), "other" (a regular file: someone's work) or
    "unsafe" (a link, a FIFO, unreadable — never written through, §4LP)."""
    try:
        ws = store.ensure_workspace(project_id)
    except Exception:  # noqa: BLE001
        return "unsafe"
    if ws is None:
        return "unsafe"
    digest = _sha_nofollow(Path(ws) / rel)
    if digest == "":
        return "absent"
    if not digest:
        return "unsafe"
    known = _brief_shas(store, project_id)
    return "ours" if known.get(rel) == digest else "other"


def backfill_legacy_brief_shas(store, project_id: str, dry_run: bool = False) -> List[str]:
    """One-time §4QA migration: record the sha256 of each brief written
    before hashes existed — an index entry with no ``origin`` (not a direct
    write) whose regular file still starts with the writer's heading and ends
    with its footer. Run with the agent stopped; afterwards any edit makes
    the file someone's work. (A runtime heading+footer rule let an owner's
    edit in the MIDDLE of an old brief be overwritten — r7 m1; an edit made
    before the migration is still frozen as ours, once.) Returns the paths it
    recorded — or, with ``dry_run``, would record."""
    try:
        ws = store.ensure_workspace(project_id)
    except Exception:  # noqa: BLE001
        return []
    if ws is None:
        return []
    known = _brief_shas(store, project_id)
    done: List[str] = []
    for e in get_research_index(store, project_id):
        rel = e.get("path") if isinstance(e, dict) else None
        if not isinstance(rel, str) or e.get("origin") or rel in known or rel in done:
            continue
        # §4XC r2: ONE capped read through the pinned walk from the outer
        # root — the sha and the text are of the same bytes (a hash then a
        # `read_text` by path re-opened the name: a FIFO planted in between
        # hung the migration, a swapped parent read a host file)
        try:
            from ..utils.host_paths import read_in_sandbox
            raw = read_in_sandbox(ws, Path(ws) / rel, _BRIEF_MAX_BYTES + 1)
            if len(raw) > _BRIEF_MAX_BYTES:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            text = raw.decode("utf-8", errors="strict")
        except (OSError, ValueError):
            continue
        if text.startswith("# Research: ") and text.rstrip().endswith(_BRIEF_FOOTER):
            if not dry_run:
                _record_brief_sha(store, project_id, rel, digest)
            done.append(rel)
    return done


#: path → sha256 of the bytes the writer last wrote there. Its own uncapped
#: map: in the slug-keyed, 50-entry index the hash was dropped by a slug
#: collision with a direct write and evicted in big projects (r6 m2/m3).
BRIEF_SHAS_META_KEY = "research_brief_shas"
_BRIEF_FOOTER = "_Auto-generated by Ghost Agent project research._"


def _brief_shas(store, project_id: str) -> Dict[str, str]:
    try:
        m = ((store.get_project(project_id) or {}).get("metadata") or {}).get(BRIEF_SHAS_META_KEY)
    except Exception:  # noqa: BLE001
        return {}
    return dict(m) if isinstance(m, dict) else {}


def _record_brief_sha(store, project_id: str, rel: str, digest: str) -> None:
    def _up(meta):
        m = dict(meta.get(BRIEF_SHAS_META_KEY) or {})
        m[rel] = digest
        meta[BRIEF_SHAS_META_KEY] = m
        return meta
    if callable(getattr(store, "_atomic_metadata_update", None)):
        store._atomic_metadata_update(project_id, _up)
        return
    proj = store.get_project(project_id) or {}
    store.update_project(project_id, metadata=_up(dict(proj.get("metadata") or {})))


def is_generated_brief(store, project_id: str, rel: str) -> bool:
    """True when the research file ``rel`` is absent, or still holds — byte for
    byte — a brief this writer made. Anything else is someone's work: never
    overwritten by a fresh brief (§4QA r5 MAJOR-1 — a heading check let the
    owner's notes appended to one of our briefs be overwritten). A brief with
    no recorded hash (older than hashes and missed by
    ``backfill_legacy_brief_shas``) counts as someone's: the safe direction."""
    return _brief_state(store, project_id, rel) in ("absent", "ours")


def research_brief_slug(declared) -> Optional[str]:
    """The brief name for a declared ``research/<name>.md`` deliverable — or
    None when the brief writer could not put a brief at exactly that path
    (a nested folder, another suffix, a name it would slugify, or the
    INDEX.md it rewrites itself). §4QA r2."""
    d = str(declared or "")
    if not (d.startswith(RESEARCH_SUBDIR + "/") and d.count("/") == 1 and d.endswith(".md")):
        return None
    stem = d[len(RESEARCH_SUBDIR) + 1:-len(".md")]
    if not _PLAIN_NAME_RE.fullmatch(stem) or stem.lower() == "index":
        return None
    return stem


def _slugify(topic: str, maxlen: int = 60) -> str:
    """Filesystem-safe slug. Alphanumerics + dashes only, so a topic can
    never escape the research dir via path traversal."""
    s = re.sub(r"[^a-z0-9]+", "-", (topic or "").strip().lower()).strip("-")
    s = s[:maxlen].strip("-")
    return s or "topic"


def _extract_sources(search_output: str) -> List[str]:
    """Pull the ``[Source: url]`` markers the search tool emits."""
    if not search_output:
        return []
    seen: List[str] = []
    # §4PG (R3-5): only a marker the TOOL wrote — at the start of its own
    # line — counts; a snippet carrying "[Source: …]" could plant a source
    for m in re.findall(r"^\s*\[Source:\s*([^\]\n]+)\]", search_output, flags=re.MULTILINE):
        u = m.strip().split(" — ", 1)[0]          # §5BL: "<url> — Wikipedia" is the url and a tag
        if u and u != "#" and u not in seen:
            seen.append(u)
    return seen


def _first_line(text: str) -> str:
    """First meaningful prose line — skips Markdown headings (e.g. the
    '## Summary' the summary starts with) and bullet markers so the index
    preview is a real sentence, not a section title."""
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        s = s.lstrip("-*").strip()
        if s:
            return s
    return ""


def _note_research_write(path) -> None:
    """§4UM round 2 M2: the research mirror is the system's writing — never an owner change of the project."""
    try:
        from ..memory.projects import note_system_path
        note_system_path(path)
    except Exception:  # noqa: BLE001
        pass


def _research_dir(store, project_id: str) -> Optional[Path]:
    ws = store.ensure_workspace(project_id)
    if ws is None:
        return None
    d = Path(ws) / RESEARCH_SUBDIR
    try:
        # §4LP CRIT: the workspace is under the sandbox bind mount — a symlink
        # planted at `research/` (or a file name in it) redirected these
        # host-side writes to any host file. Refuse a linked or escaping dir;
        # the writers below refuse a linked FILE (write_text_nofollow_in_dir).
        from ..memory.projects import _inside_sandbox
        # the WORKSPACE itself first, BEFORE anything is created (a linked
        # projects/<pid> made mkdir create research/ at the link's target)
        if Path(ws).is_symlink() or not _inside_sandbox(store, Path(ws)) or d.is_symlink():
            logger.warning("research dir %s or its workspace is a link / outside the sandbox — refusing", d)
            return None
        d.mkdir(parents=True, exist_ok=True)
    except Exception as e:  # pragma: no cover - exotic FS
        logger.warning("Could not create research dir %s: %s", d, e)
        return None
    return d


def _resolve_runner(context, tool_runner: Optional[ToolRunner]) -> Optional[ToolRunner]:
    """Use the caller's runner, else build one from the tool registry.

    Returns None when no registry is reachable (e.g. minimal test contexts
    without a real tool map) — callers then skip the search step.
    """
    if tool_runner is not None:
        return tool_runner
    try:
        from ..tools.registry import get_available_tools
        tmap = get_available_tools(context)
    except Exception:
        return None
    if not tmap:
        return None

    async def _run(name: str, args: Dict[str, Any]) -> str:
        handler = tmap.get(name)
        if not handler:
            return f"ERROR: tool {name} unavailable"
        return await handler(**args)

    return _run


def get_research_index(store, project_id: str) -> List[Dict[str, Any]]:
    """Return the project's research index (most-recent last)."""
    try:
        proj = store.get_project(project_id) or {}
    except Exception:
        return []
    idx = (proj.get("metadata") or {}).get(INDEX_META_KEY) or []
    return list(idx) if isinstance(idx, list) else []


def _heading_or_topic(text: str, fallback: str) -> str:
    """First Markdown heading in the brief (the agent's own title), else a
    de-slugified fallback. Bounded to keep the index line compact."""
    for ln in (text or "").splitlines()[:12]:
        s = ln.strip()
        if s.startswith("#"):
            t = s.lstrip("#").strip()
            # Strip the auto-generator's "Research: " prefix if present.
            t = re.sub(r"^research:\s*", "", t, flags=re.IGNORECASE)
            if t:
                return t[:80]
    return (fallback or "").replace("-", " ").replace("_", " ").strip()[:80] or "research"


def reconcile_research_dir(store, project_id: str) -> int:
    """Register any ``**/research/*.md`` brief written DIRECTLY (via a plain
    ``file_system`` write) that isn't already in the metadata index.

    The agent often saves a research brief with a bare ``file_system`` write
    instead of ``manage_projects action=research`` / the autoadvancer — and
    those direct writes never reached the index, so the brief was invisible to
    the briefing and the agent never re-read its own work (observed live:
    ``PetAI/research/transformer-from-scratch.md`` written once, never used).
    This scans the project workspace for research briefs anywhere (the agent
    may nest them under a self-named subdir) and indexes the new ones, keyed by
    PATH so a brief already indexed by the research tool is not duplicated.
    Returns the count newly indexed. Best-effort; never raises.
    """
    try:
        root = getattr(store, "sandbox_root", None)
        pid = str(project_id or "").strip().lower()
        if not root or not pid:
            return 0
        base = Path(root) / "projects" / pid
        if not base.is_dir():
            return 0
        known_paths = {e.get("path") for e in get_research_index(store, project_id)
                       if isinstance(e, dict)}
        added = 0
                # §4GJ round 3: see `project_advancer` — a linked FILE is listed by
        # `os.walk` and read straight through. Regular files only, dir_fd read.
        for dirpath, files, _dfd in walk_nofollow(base):
            # Only descend interest: a file is a research brief when one of its
            # parent directories is literally "research".
            rel_dir = Path(dirpath).relative_to(base).as_posix()
            parts = [p for p in rel_dir.split("/") if p]
            if "research" not in parts:
                continue
            for fn in sorted(files):
                if not fn.lower().endswith(".md") or fn.lower() == "index.md":
                    continue
                rel = (Path(dirpath) / fn).relative_to(base).as_posix()
                if rel in known_paths:
                    continue
                try:
                    text = read_text_nofollow(fn, dir_fd=_dfd, errors="replace",
                                              max_bytes=_RESEARCH_READ_CAP)   # §4XC M2
                except (OSError, ValueError):
                    continue
                entry = {
                    "topic": _heading_or_topic(text, Path(fn).stem),
                    "slug": _slugify(rel[:-3]),          # path-based → unique
                    "path": rel,
                    "ts": os.stat(fn, dir_fd=_dfd, follow_symlinks=False).st_mtime,   # §4XC E: through the fd
                    "summary_preview": _first_line(text)[:160],
                    "sources_count": 0,
                    "origin": "direct_write",
                }
                _upsert_index(store, project_id, entry)
                known_paths.add(rel)
                added += 1
        return added
    except Exception:
        logger.debug("reconcile_research_dir failed", exc_info=True)
        return 0


def _upsert_index(store, project_id: str, entry: Dict[str, Any]) -> None:
    """Insert/replace an index entry by slug, newest last, capped."""
    if callable(getattr(store, "_atomic_metadata_update", None)):
        def _up(meta):                       # atomic (§4LZ C2)
            idx = [e for e in (meta.get(INDEX_META_KEY) or [])
                   if isinstance(e, dict) and e.get("slug") != entry["slug"]]
            idx.append(entry)
            meta[INDEX_META_KEY] = idx[-_MAX_INDEX_ENTRIES:]
            return meta
        store._atomic_metadata_update(project_id, _up)
        return
    proj = store.get_project(project_id) or {}
    meta = dict(proj.get("metadata") or {})
    idx = [e for e in (meta.get(INDEX_META_KEY) or [])
           if isinstance(e, dict) and e.get("slug") != entry["slug"]]
    idx.append(entry)
    if len(idx) > _MAX_INDEX_ENTRIES:
        idx = idx[-_MAX_INDEX_ENTRIES:]
    meta[INDEX_META_KEY] = idx
    store.update_project(project_id, metadata=meta)


def _render_doc(topic: str, proj: Dict[str, Any], summary_md: str,
                sources: List[str], ts: float) -> str:
    iso = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Research: {topic}",
        "",
        f"_Project: {proj.get('title', '')} · generated {iso}_",
        "",
        (summary_md or "").strip(),
        "",
    ]
    if sources:
        lines.append("## Sources")
        lines.extend(f"- {s}" for s in sources)
        lines.append("")
    lines.append("---")
    lines.append("_Auto-generated by Ghost Agent project research._")
    return "\n".join(lines).rstrip() + "\n"


def _write_index_md(store, project_id: str, rdir: Path) -> None:
    """Mirror the metadata index into a human-readable research/INDEX.md."""
    idx = get_research_index(store, project_id)
    lines = ["# Project Research Index", ""]
    for e in idx:
        prev = (e.get("summary_preview") or "").strip()
        prev = f" — {prev}" if prev else ""
        lines.append(f"- **{e.get('topic', '')}** → `{e.get('path', '')}`{prev}")
    try:
        from ..tools.file_system import write_text_nofollow_in_dir
        _note_research_write(Path(rdir) / "INDEX.md")
        write_text_nofollow_in_dir(Path(rdir), "INDEX.md", "\n".join(lines) + "\n")
    except Exception:  # pragma: no cover
        logger.debug("research INDEX.md write skipped", exc_info=True)


# ---------------------------------------------------------------------------
# Main-loop research write-back (2026-09-03, §4EK)
# ---------------------------------------------------------------------------
# Live 2026-09-03 (request 463111ad): the main loop ran six web searches
# about the project and threw the results away — only the conversation saw
# them, and the coding leaves read the project's research/ files, nothing
# else. The leaves then built from a 3 KB brief that said "talismans and
# stat allocation are not covered", and shipped wrong facts. Every relevant
# main-loop search is now appended (newest first, bounded) to
# research/main-loop-findings.md, which _gather_research_briefs already
# picks up. Zero LLM calls: the raw results with their URLs are the record.

MAIN_LOOP_FINDINGS_FILE = "main-loop-findings.md"
MAIN_LOOP_FINDINGS_SLUG = "main-loop-findings"
MAIN_LOOP_FINDINGS_TOPIC = "Main-loop search findings (auto)"
MAIN_LOOP_FINDINGS_MAX_SEARCHES = 8
MAIN_LOOP_FINDINGS_MAX_RESULTS = 5
#: §5BL: deep_research entries kept beside the searches, on their own count
MAIN_LOOP_FINDINGS_MAX_DEEP = 3
#: the longest query an entry is headed and compared by
MAIN_LOOP_FINDINGS_QUERY_CHARS = 200
#: stands before the " — " of a deep entry's heading, where no query can write it
_DEEP_ENTRY_MARK = " (deep research)"
MAIN_LOOP_FINDINGS_SNIPPET_CHARS = 200
_FINDINGS_HEADER = (
    "# Main-loop search findings (auto)\n\n"
    "_Raw web-search results and deep-research facts the agent found while working on this project "
    "in conversation — newest first, bounded. Not a brief: cite the URLs and "
    "verify claims before building on them._\n"
)
_SEARCH_BLOCK_RE = re.compile(
    r"###\s*\d+\.\s*(?P<title>.*?)\n(?P<body>.*?)\n\[Source:\s*(?P<url>[^\]]+)\]",
    re.DOTALL)


#: Function words longer than three letters that carry no topic (§4FD).
#: Filtered from the REQUEST side of the overlap so "what" in a stored
#: constraint ("Start with: What it means…") cannot make "what is 17 times
#: 4?" relevant.
RELEVANCE_STOPWORDS = frozenset({
    "what", "with", "that", "this", "from", "have", "will", "your", "about",
    "into", "then", "than", "they", "them", "when", "where", "which", "make",
    "more", "some", "such", "only", "also", "just", "like", "does", "done",
    "been", "were", "want", "need", "here", "there", "please", "thanks",
    "should", "would", "could", "give", "tell", "show", "know", "think",
    "over", "under", "after", "before", "again", "still", "very", "much",
    "many", "each", "every", "other", "another", "same", "these", "those",
    "using", "used", "means", "start", "starting", "with",
    # NOT "user": it is a content word here ("fix the user page" must overlap
    # a "User Management" project — review §4FH).
})

#: Words a continuation request is made of (§4FD). A request consisting only
#: of these (after the >3-char token filter) is relevant to the ACTIVE
#: project by virtue of the conversation binding, not by lexical overlap.
CONTINUATION_TOKENS = frozenset({
    "proceed", "continue", "carry", "next", "task", "tasks", "step", "steps",
    "again", "retry", "resume", "start", "begin", "finish", "complete",
    "done", "okay", "please", "then", "with", "this", "that", "them", "these",
    "those", "rest", "remaining", "project", "keep", "going", "ahead", "move",
    "forward", "first", "second", "third", "last", "another", "more", "work",
    "advance", "build", "implement", "everything", "whole", "plan", "yes",
    "sure", "just", "only", "also", "same", "thing", "item", "items",
    # Greek continuations (the operator's other language; §4FH M1)
    "συνέχισε", "συνέχεια", "συνεχίζουμε", "προχώρα", "προχωράμε", "εντάξει",
    "κάνε", "κάντο", "επόμενο", "επόμενη", "ξανά", "συνέχισέ",
})


def _fold_token(tok: str) -> str:
    """Accent-fold one lower-cased token (NFD, drop combining marks) so a
    request typed without accents ("δαπανες") still equals the accented
    title token ("δαπάνες"). Nothing else is normalised: see the note on
    inflection inside `request_relevant_to_project`."""
    try:
        return "".join(c for c in unicodedata.normalize("NFD", tok)
                       if unicodedata.category(c) != "Mn")
    except Exception:
        return tok


def request_relevant_to_project(store, project_id, request, cmds=None) -> bool:
    """True when ``request`` plausibly concerns ``project_id``: shares a
    significant token with the project title/description or its task
    descriptions, or a command in ``cmds`` names the project's directory.
    Fail-OPEN (True) on any store error — the gate exists to drop obvious
    off-topic interludes, never to lose real work records. This is THE
    authority: Agent._request_relevant_to_project delegates here and the
    findings recorder uses the same verdict (one input, one story)."""
    try:
        # Unicode word tokens (§4FH M1): the first version matched only
        # [a-z0-9]+, so every Greek request had ZERO tokens and returned
        # False before any other rule — 23 Greek-script requests and 11
        # short acks ("ok", "yes", "do it") in the corpus silently dropped
        # their project constraints. Content = tokens that are neither
        # function words nor continuation words.
        raw = [_fold_token(t) for t in re.findall(r"\w+", str(request or "").lower())
               if len(t) > 3]
        # the comparison sets are folded the same way, or an accented
        # continuation word ("συνέχισε") would stop being a continuation
        _stop = {_fold_token(t) for t in RELEVANCE_STOPWORDS}
        _cont = {_fold_token(t) for t in CONTINUATION_TOKENS}
        content = {t for t in raw if t not in _stop and t not in _cont}
        for _cmd in (cmds or []):
            if project_id and str(project_id) in str(_cmd):
                return True
        # §4FD: a bare continuation ("proceed", "continue with task 5", "do
        # the next one", "ok", "ναι") names nothing but IS about the bound
        # project — the chess-session request that wrote the forbidden
        # engine was the single word "proceed." A request with NO content
        # tokens is relevant to the bound project; one that carries content
        # ("how's the weather?") must earn relevance by overlap.
        if project_id and not content:
            return True
        if not content:
            return False
        req_tokens = content
        proj = store.get_project(project_id) or {}
        hay = str(proj.get("title") or "") + " " + str(proj.get("description") or "")
        # §4FD: the goal and the stored constraints are part of what the
        # project is ABOUT — "make the AI opponent smarter" overlaps the
        # constraint "don't come up with some random AI" even when the
        # title does not mention an opponent.
        hay += " " + str(proj.get("goal") or "")
        try:
            _meta = proj.get("metadata") or {}
            _cons = _meta.get("constraints") if isinstance(_meta, dict) else None
            if isinstance(_cons, str):
                _cons = [_cons]
            for c in (_cons or []):
                hay += " " + str(c)
        except Exception:
            pass
        try:
            for t in store.list_tasks(project_id) or []:
                hay += " " + str(t.get("description") or "")
        except Exception:
            pass
        # No stopword filter on this side: the request side already
        # removed them, and (req − S) ∩ hay == (req − S) ∩ (hay − S) — a
        # second filter here was proven equivalent by mutation (§4FD).
        # Unicode on this side too, or a Greek title can never overlap.
        # Exact (accent-folded) token equality on purpose: inflection is NOT
        # matched. A 5-character prefix stem was measured on the request
        # corpus × live projects (§4FH: 2,097 user requests × 4 projects =
        # 8,036 pairs) and raised relevant pairs from 2,704 to 3,267 —
        # "creatine" reached a project via "create", "complain" via
        # "complete", "confirm" via "config" — which is the off-topic
        # constraint replay this gate exists to stop. Accent folding changed
        # no verdict on that corpus (2,704 → 2,704); it is kept because it
        # cannot widen beyond accent-only spellings.
        hay_tokens = {
            _fold_token(t) for t in re.findall(r"\w+", hay.lower()) if len(t) > 3}
        return bool(req_tokens & hay_tokens)
    except Exception:
        return True


def parse_search_results(output: str) -> List[Dict[str, str]]:
    """The search tool's ``### N. title / body / [Source: url]`` blocks as
    dicts. Anything else (error strings, empty output) parses to []."""
    out: List[Dict[str, str]] = []
    for m in _SEARCH_BLOCK_RE.finditer(output or ""):
        url = m.group("url").strip().split(" — ", 1)[0]
        if not url or url == "#":
            continue
        out.append({"title": " ".join(m.group("title").split()),
                    "body": " ".join(m.group("body").split()),
                    "url": url})
    return out


#: §5BL: what one source of a deep_research report keeps in the findings file (its extracted facts are the
#: result of minutes of reading; a search snippet keeps 200)
DEEP_FINDINGS_SOURCE_CHARS = 1_200


def parse_deep_report(output: str) -> List[Dict[str, Any]]:
    """The sources of a deep_research report that hold facts: ``{"title", "date", "facts", "url"}``. A page that
    failed, held nothing, or is there only as raw text is not a finding."""
    from ..tools.search import distilled_block_has_facts, page_line_title, source_block_failed
    out: List[Dict[str, Any]] = []
    text = str(output or "").split("\n\nSYSTEM INSTRUCTION:", 1)[0]
    for block in re.split(r"(?m)^(?=### SOURCE: )", text)[1:]:
        head, mark, facts = block.partition("[EDGE EXTRACTED FACTS]:")
        if not mark or source_block_failed(block) or not distilled_block_has_facts(block):
            continue
        lines = head.split("\n")
        page = next((ln for ln in lines if ln.startswith("[PAGE] ")), "")
        url = lines[0].split("### SOURCE:", 1)[1].strip().split(" ", 1)[0]
        out.append({"url": url, "title": page_line_title(block) or url,
                    "date": page.split("Date: ", 1)[-1].split(" | Title:", 1)[0].strip() if page else "",
                    "facts": [ln.strip() for ln in facts.split("\n") if ln.strip()]})
    return out


def _render_deep_finding(query: str, sources: List[Dict[str, Any]], ts: float) -> str:
    """One deep_research call as an entry of the findings file. Every fact is indented, so a page's own "## …"
    line never opens an entry."""
    lines = [f"## {datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M')}{_DEEP_ENTRY_MARK} — {query.strip()}"]
    for r in sources:
        lines.append(f"- **{r['title']}**" + (f" — {r['date']}" if r["date"] else "") + f"\n  {r['url']}")
        used = 0
        for fact in r["facts"]:
            if used and used + len(fact) > DEEP_FINDINGS_SOURCE_CHARS:
                lines.append("  …")
                break
            lines.append("  " + fact[:DEEP_FINDINGS_SOURCE_CHARS])
            used += len(fact)
    return "\n".join(lines) + "\n"


def _render_finding(query: str, results: List[Dict[str, str]], ts: float) -> str:
    iso = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    lines = [f"## {iso} — {query.strip()}"]
    for r in results[:MAIN_LOOP_FINDINGS_MAX_RESULTS]:
        snip = r["body"][:MAIN_LOOP_FINDINGS_SNIPPET_CHARS].rstrip()
        if len(r["body"]) > MAIN_LOOP_FINDINGS_SNIPPET_CHARS:
            snip += "…"
        lines.append(f"- **{r['title']}** — {snip}\n  {r['url']}")
    return "\n".join(lines) + "\n"


def _split_findings(text: str) -> List[str]:
    """Existing entries (each starting with '## '), header dropped."""
    body = text.split("\n## ", 1)
    if len(body) < 2:
        return []
    return ["## " + part.strip() + "\n" for part in body[1].split("\n## ") if part.strip()]


def _entry_query(entry: str) -> str:
    first = entry.split("\n", 1)[0]
    return first.split(" — ", 1)[1].strip().lower() if " — " in first else first.lower()


def _entry_is_deep(entry: str) -> bool:
    return entry.split("\n", 1)[0].split(" — ", 1)[0].endswith(_DEEP_ENTRY_MARK)


def _entry_in(entry: str, room: int) -> str:
    """An entry of the findings file in at most ``room`` characters, the room split evenly over its sources: each
    keeps its address whole and as much of its title and facts as its share holds."""
    if len(entry) <= room:
        return entry.rstrip()
    head, *sources = re.split(r"\n(?=- \*\*)", entry.rstrip())
    out, left = [head], room - len(head)
    for i, src in enumerate(sources):
        share = left // (len(sources) - i) - 1
        lines = src.split("\n")
        url = next((ln for ln in lines if ln.startswith("  http")), "")
        facts = [ln for ln in lines[1:] if ln is not url]
        m = re.match(r"- \*\*(.*)\*\*(.*)", lines[0])
        title, tail = (m.group(1)[:40], m.group(2)) if m else ("", lines[0])
        block = f"- **{title}**" + (tail[:27] if facts else tail[:max(0, share - len(title) - len(url) - 8)]) + "\n" + url
        if len(block) > share:
            block = f"-{url[1:]}"
        for fact in facts:
            free = share - len(block) - 1
            if free < 20:
                break
            block += "\n" + (fact if len(fact) <= free else fact[:free - 1] + "…")
        if len(block) > share:                     # not even the address fits: said, never cut
            out.append(f"(+{len(sources) - i} more sources in the file)")
            break
        out.append(block)
        left -= len(block) + 1
    return "\n".join(out)


#: the file's own warning (`_FINDINGS_HEADER`), short, for an excerpt that has no room for the header
_FINDINGS_WARNING = "_Not a brief: cite the URLs and verify claims before building on them._"


def findings_excerpt(text: str, limit: int) -> str:
    """§5BL: the head of the findings file as a coding leaf reads it. The newest entry and the newest
    deep_research entry share the room, each spread over its sources (a plain cut showed two sources of eight);
    what they leave goes to the next entries, the last of them spread too. The file's warning stands first."""
    entries = _split_findings(text)
    if len(text) <= limit or not entries:
        return text[:limit].rstrip()
    first = [0] + [i for i, e in enumerate(entries) if _entry_is_deep(e)][:1]
    first = sorted(set(first))
    left, out = limit - len(_FINDINGS_WARNING) - 2, {}
    for n, i in enumerate(sorted(first, key=lambda i: len(entries[i]))):
        out[i] = _entry_in(entries[i], left // (len(first) - n) - 2)
        left -= len(out[i]) + 2
    for i, e in enumerate(entries):
        if i not in out:
            if len(e) + 2 > left:
                if left > len(e.split("\n", 1)[0]) + 150:         # room for its heading and a source
                    out[i] = _entry_in(e, left - 2)
                break
            out[i] = e.rstrip()
            left -= len(e) + 2
    return "\n\n".join([_FINDINGS_WARNING] + [out[i] for i in sorted(out)])[:limit]


def record_main_loop_findings(store, project_id: str, query: str, output: str,
                              *, ts: Optional[float] = None, deep: bool = False) -> Optional[str]:
    """``deep``: ``output`` is a deep_research report (§5BL). Append a relevant main-loop search to the project's
    ``research/main-loop-findings.md`` (newest first; a repeated query
    replaces its own entry, never one of the other kind; the newest ``MAIN_LOOP_FINDINGS_MAX_SEARCHES``
    searches and ``MAIN_LOOP_FINDINGS_MAX_DEEP`` reports
    survive) and keep the research index in step. Returns the project-
    relative path when written, else None. Never raises."""
    try:
        query = " ".join(str(query or "").split())
        if deep and not query:             # pages read by address, nothing asked: their titles say what it was
            query = "; ".join(r["title"] for r in parse_deep_report(output))[:200]
        if not query or not project_id:
            return None
        if not request_relevant_to_project(store, project_id, query):
            return None
        results = parse_deep_report(output) if deep else parse_search_results(output)
        if not results:
            return None
        rdir = _research_dir(store, project_id)
        if rdir is None:
            return None
        ts = time.time() if ts is None else float(ts)
        path = rdir / MAIN_LOOP_FINDINGS_FILE
        from ..tools.file_system import read_bytes_nofollow, write_text_nofollow_in_dir
        try:
            existing = (read_bytes_nofollow(path, max_bytes=_RESEARCH_READ_CAP, from_start=True)   # §4XC M2
                        .decode("utf-8", "replace") if path.exists() else "")
        except ValueError:             # a symlink planted at the findings file
            return None
        query = query[:MAIN_LOOP_FINDINGS_QUERY_CHARS].rstrip()
        entries = [e for e in _split_findings(existing) if _entry_is_deep(e) != deep
                   or _entry_query(e)[:MAIN_LOOP_FINDINGS_QUERY_CHARS].rstrip() != query.lower()]
        entries.insert(0, (_render_deep_finding if deep else _render_finding)(query, results, ts))
        room = {True: MAIN_LOOP_FINDINGS_MAX_DEEP, False: MAIN_LOOP_FINDINGS_MAX_SEARCHES}
        kept = []
        for e in entries:                  # newest first, each kind on its own count
            room[_entry_is_deep(e)] -= 1
            if room[_entry_is_deep(e)] >= 0:
                kept.append(e)
        entries = kept
        text = _FINDINGS_HEADER + "\n" + "\n".join(entries)
        # atomic, and still never through a link: the temp file is written
        # nofollow, and rename REPLACES a link at the name, never its target
        _tmp = f".{MAIN_LOOP_FINDINGS_FILE}.tmp"
        _note_research_write(path)
        write_text_nofollow_in_dir(rdir, _tmp, text)
        import os as _os
        _os.replace(rdir / _tmp, path)
        rel = f"{RESEARCH_SUBDIR}/{MAIN_LOOP_FINDINGS_FILE}"
        _upsert_index(store, project_id, {
            "slug": MAIN_LOOP_FINDINGS_SLUG,
            "topic": MAIN_LOOP_FINDINGS_TOPIC,
            "path": rel,
            "summary_preview": f"latest: {query[:80]} ({len(entries)} searches kept)",
            "ts": ts,
        })
        _write_index_md(store, project_id, rdir)
        return rel
    except Exception:  # noqa: BLE001 — a record must never fail the search
        logger.debug("main-loop findings write-back skipped", exc_info=True)
        return None


def _fallback_summary(topic: str, search_output: str) -> str:
    """Heuristic brief when no LLM is available: list the result titles."""
    if not search_output:
        return (f"## Summary\nNo web results were available for \"{topic}\" at "
                "research time.\n")
    titles = re.findall(r"^#{1,6}\s*\d+\.\s*(.+)$", search_output, flags=re.M)
    bullets = "\n".join(f"- {t.strip()}" for t in titles[:7]) or "- (see sources)"
    return (f"## Summary\nCollected web results for \"{topic}\". An LLM summary "
            f"was unavailable, so the top result titles are listed below.\n\n"
            f"## Key findings\n{bullets}\n")


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_think(text: str) -> str:
    """Remove a reasoning model's <think> preamble from a utility response.

    Strips closed ``<think>…</think>`` blocks; if a <think> opens and never
    closes (the whole budget went to reasoning), drops everything from it.
    """
    if not text:
        return ""
    text = _THINK_RE.sub("", text)
    if "<think>" in text.lower():
        text = re.split(r"(?i)<think>", text)[0]
    return text.strip()


def _message_text(resp: Dict[str, Any]) -> str:
    msg = ((resp or {}).get("choices", [{}]) or [{}])[0].get("message", {}) or {}
    out = _strip_think(msg.get("content") or "")
    if not out:
        # Last resort: content was empty because the budget went to <think>.
        # Salvage the reasoning rather than drop the summary entirely.
        out = _strip_think(msg.get("reasoning_content") or "")
    return out


def _idle_invocation(context) -> bool:
    """True when NO interactive user request is in flight — i.e. this
    research run started from an idle/background context (idle autoadvance
    tick, dream pass, HTTP/Slack project routes) rather than inline on a
    user's own turn (``manage_projects action=research/advance``).

    Mirrors the deadlock guard in ``tools/delegate.py``:
    ``LLMClient.foreground_requests`` is held > 0 for the WHOLE life of a
    user request (``api/routes.py:_mark_foreground``) and is 0 in
    idle/autoadvance contexts — so it discriminates exactly the two
    invocation paths this module is shared by. The answer decides whether
    the summariser's LLM calls are marked ``is_background`` (park politely
    behind a live user turn) or stay foreground (they ARE the user's turn;
    marking those background would park them behind their OWN request —
    the 600s self-stall delegate.py documents).

    Fail-safe: a missing or non-int counter (minimal test stubs, exotic
    clients) means we cannot rule out being inline on a user request, so
    we report NOT idle and keep the plain-foreground status quo — a
    contended slot beats a 10-minute self-stall.
    """
    fr = getattr(getattr(context, "llm_client", None),
                 "foreground_requests", None)
    return isinstance(fr, int) and not isinstance(fr, bool) and fr <= 0


def _resolve_background(context, background: Optional[bool]) -> bool:
    """Resolve an entry point's ``background`` argument: an explicit bool
    wins; ``None`` auto-detects from the invocation context (captured ONCE
    at run start, so an idle run keeps parking politely even when a user
    turn arrives mid-run)."""
    if background is None:
        return _idle_invocation(context)
    return bool(background)


async def _llm_complete(context, prompt: str, *, max_tokens: int,
                        temperature: float = 0.3, timeout: float = 120,
                        is_background: bool = False) -> str:
    """One no-think utility completion. Returns '' on any failure — but a
    background call put off for the owner's request raises (§5AZ: read as '' it
    wrote a brief with no summary and closed the task on it).

    The upstream is a reasoning model (``--deep-reason``); a utility call
    that leaves thinking ON burns the entire token budget inside ``<think>``
    and returns an EMPTY ``content`` (verified live: finish_reason=length,
    900 reasoning tokens, content=""). We disable thinking the way
    ``core/dream.py`` does for its utility calls — the ``/no_think``
    soft-switch + ``enable_thinking=False`` hard-switch + a system nudge —
    give the budget headroom, and strip any stray ``<think>`` block.

    Deliberately a MAIN-model call (no ``use_worker``/``use_critic``): a
    worker node (Nova) is live these days, but rerouting would change which
    model writes the research brief — the summary quality is the point, so
    it stays on the main model. Contention with a live user turn is handled
    by ``is_background`` instead: idle/autoadvance runs pass True (the call
    then parks on ``_wait_for_foreground_clear`` behind an active user
    request instead of bumping ``foreground_tasks`` and stealing the single
    35B slot); runs inline on the user's own turn pass False (background
    would park them behind their own request — see ``_idle_invocation``).
    Since this is a plain main call, ``off_main_only`` does not apply and
    any other failure still degrades to '' → the heuristic summary.
    """
    from .llm import BackgroundDeferred
    llm = getattr(context, "llm_client", None)
    if llm is None:
        return ""
    try:
        r = await llm.chat_completion({
            "model": getattr(getattr(context, "args", None), "model", "default"),
            "messages": [
                {"role": "system",
                 "content": "Answer directly and concisely. Do NOT emit a <think> block."},
                {"role": "user", "content": prompt + "\n\n/no_think"},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": _no_think_kwargs(),
        }, timeout=timeout, is_background=is_background,
           # §4SC-b: inline on the user's turn it is a main call without the
           # head — a side call, so the conversation is saved first
           side_main=not is_background, task_label="research-summary")
        return _message_text(r)
    except BackgroundDeferred:
        raise
    except Exception as e:
        logger.debug("research LLM call failed: %s", e)
        return ""


#: §5BL: the most of a topic's search output the summariser reads, over all its queries (it was the first
#: 6,000 characters: the pages web_search had opened, and a whole second query, were cut off)
SUMMARY_INPUT_CHARS = 30_000
#: what a small context keeps back for the instructions and the answer, in tokens
_SUMMARY_RESERVE_TOKENS = 2_500


def _summary_room(context) -> int:
    """How many characters of search output fit the configured context (two characters a token: the safe side)."""
    try:
        ctx = int(getattr(getattr(context, "args", None), "max_context", 0) or 0)
    except (TypeError, ValueError):
        ctx = 0
    if ctx <= 0:
        return SUMMARY_INPUT_CHARS
    return max(1_000, min(SUMMARY_INPUT_CHARS, (ctx - _SUMMARY_RESERVE_TOKENS) * 2))


def _pages_first(output: str) -> str:
    """One search's output with the pages the tool OPENED before the snippets: a cut takes the snippets."""
    try:
        from ..tools.search import without_read_section
        listing = without_read_section(output)
    except Exception:  # noqa: BLE001 — the order is a nicety
        return output
    pages = output[len(listing):].strip()
    return f"{pages}\n\nSEARCH SNIPPETS:\n{listing.strip()}" if pages and listing.strip() else output


def summary_input(outputs: List[str], limit: int) -> str:
    """The searches of one topic as the summariser reads them: at most ``limit`` characters, split evenly; what
    a short one leaves goes to the longer ones."""
    parts = [_pages_first(str(o)) for o in outputs if str(o or "").strip()]
    room, left = max(0, int(limit) - 2 * max(0, len(parts) - 1)), len(parts)
    cut: Dict[int, str] = {}
    for i in sorted(range(len(parts)), key=lambda k: len(parts[k])):
        cut[i] = parts[i][: room // left]
        room -= len(cut[i])
        left -= 1
    return "\n\n".join(cut[i] for i in range(len(parts)))


async def _summarize(context, topic: str, proj: Dict[str, Any],
                     search_output: str,
                     llm_summarizer: Optional[Callable[..., Awaitable[str]]],
                     *, background: bool = False, outputs: Optional[List[str]] = None) -> str:
    """``outputs``: the searches ``search_output`` was joined from, when there were several."""
    if llm_summarizer is not None:
        from .llm import BackgroundDeferred
        try:
            out = (await llm_summarizer(topic, search_output) or "").strip()
            if out:
                return out
        except BackgroundDeferred:
            raise
        except Exception:
            logger.debug("custom research summarizer failed", exc_info=True)
    if search_output and getattr(context, "llm_client", None) is not None:
        goal = (proj.get("goal") or "")[:300]
        prompt = (
            f"You are researching the topic \"{topic}\" for a project.\n"
            f"Project goal: {goal}\n\n"
            "Below are raw web search results. Write a concise research "
            "brief in Markdown with exactly two sections: '## Summary' "
            "(3-5 sentences) and '## Key findings' (3-7 bullet points). Be "
            "factual and specific; do NOT invent facts or sources. Output "
            "ONLY the Markdown.\n\n"
            f"SEARCH RESULTS:\n{summary_input(outputs or [search_output], _summary_room(context))}"
        )
        out = await _llm_complete(context, prompt, max_tokens=1500,
                                  temperature=0.3, timeout=120,
                                  is_background=background)
        if out:
            return out
    return _fallback_summary(topic, search_output)


# ------------------------------------------------------------------ persist core

async def _persist(context, project_id: str, topic: str, search_output: str, *,
                   task_id: Optional[str] = None,
                   llm_summarizer: Optional[Callable[..., Awaitable[str]]] = None,
                   background: Optional[bool] = None,
                   slug: Optional[str] = None,
                   outputs: Optional[List[str]] = None,
                   ) -> ResearchResult:
    """Summarise an already-fetched search output and write the brief.

    Shared by :func:`research_topic` (which fetches first) and
    :func:`persist_research_from_output` (which reuses the advancer's
    output). Returns a ResearchResult with ``ok=False`` on a hard failure;
    raises only a deferral (`_llm_complete`). ``background=None`` auto-detects the invocation context
    (see :func:`_idle_invocation`): idle/autoadvance runs mark their LLM
    calls ``is_background`` so they yield the main slot to a live user
    turn; runs inline on a user's own turn stay foreground.
    """
    background = _resolve_background(context, background)
    store = getattr(context, "project_store", None)
    if store is None:
        return ResearchResult(False, topic, error="no project_store")
    try:
        proj = store.get_project(project_id)
    except Exception as e:
        return ResearchResult(False, topic, error=str(e))
    if not proj:
        return ResearchResult(False, topic, error="project not found")

    rdir = _research_dir(store, project_id)
    if rdir is None:
        return ResearchResult(False, topic, error="no workspace for project")

    summary_md = await _summarize(context, topic, proj, search_output,
                                  llm_summarizer, background=background, outputs=outputs)
    sources = _extract_sources(search_output)[:12]
    # §4QA: the task's declared research/<name>.md names the file — kept
    # EXACTLY when it is a plain name (recursion_depth stays snake_case, or
    # the task's own path never existed), slugified otherwise so it can never
    # leave the research dir
    _named = bool(slug)
    slug = (slug if slug and _PLAIN_NAME_RE.fullmatch(slug)
            else _slugify(slug) if slug else _slugify(topic))
    if slug.lower() == "index":
        slug = "index-brief"        # INDEX.md is the research index (and macOS folds case)
    # §4QA r5: never over someone's work — a named brief (the task's declared
    # file) is refused; a topic-derived name moves to the next free one
    _state = _brief_state(store, project_id, f"{RESEARCH_SUBDIR}/{slug}.md")
    if _state == "unsafe":
        return ResearchResult(False, topic, slug=slug,
                              error=f"{RESEARCH_SUBDIR}/{slug}.md is a link or not a regular file — not written")
    if _state == "other":
        if _named:
            return ResearchResult(False, topic, slug=slug,
                                  error=f"{RESEARCH_SUBDIR}/{slug}.md holds work that is not a "
                                        f"generated research brief — not overwritten")
        base = slug
        for n in range(2, 100):
            slug = f"{base}-{n}"
            if _brief_state(store, project_id, f"{RESEARCH_SUBDIR}/{slug}.md") in ("absent", "ours"):
                break
        else:
            return ResearchResult(False, topic, slug=base, error="no free brief name")
    ts = time.time()
    doc = _render_doc(topic, proj, summary_md, sources, ts)

    path = rdir / f"{slug}.md"
    try:
        from ..tools.file_system import write_text_nofollow_in_dir
        _note_research_write(Path(rdir) / f"{slug}.md")
        write_text_nofollow_in_dir(rdir, f"{slug}.md", doc)
    except Exception as e:
        return ResearchResult(False, topic, slug=slug, error=f"write failed: {e}")

    rel = f"{RESEARCH_SUBDIR}/{slug}.md"
    preview = _first_line(summary_md)[:160]
    entry = {
        "topic": topic, "slug": slug, "path": rel, "ts": ts,
        "summary_preview": preview, "sources_count": len(sources),
    }
    try:
        # what makes it OURS later (is_generated_brief): the bytes written
        _record_brief_sha(store, project_id, rel, hashlib.sha256(doc.encode("utf-8")).hexdigest())
    except Exception:
        logger.debug("research brief sha record failed", exc_info=True)
    try:
        _upsert_index(store, project_id, entry)
    except Exception:
        logger.debug("research index upsert failed", exc_info=True)
    if task_id:
        # A research brief is a real deliverable in a research/general project,
        # but in a CODING project it is just working context — registering it
        # as a `file` artifact made the end-of-project cleanup KEEP a pile of
        # research/*.md as "deliverables" (observed live). Still written and
        # indexed (surfaced in the briefing); just not a kept deliverable here.
        try:
            _kind = (store.get_project(project_id) or {}).get("kind", "")
        except Exception:
            _kind = ""
        if str(_kind).upper() != "CODING":
            try:
                store.add_artifact(task_id, "file", rel)
            except Exception:
                logger.debug("research artifact add skipped", exc_info=True)
    try:
        store.log_event(project_id, task_id, "research_added",
                        {"topic": topic, "path": rel,
                         "sources": len(sources), "summary_preview": preview})
    except Exception:
        logger.debug("research event log skipped", exc_info=True)
    _write_index_md(store, project_id, rdir)

    return ResearchResult(True, topic, slug=slug, path=rel, abs_path=str(path),
                          summary=summary_md, sources=sources)


async def persist_research_from_output(context, project_id: str, topic: str,
                                       search_output: str, *,
                                       task_id: Optional[str] = None,
                                       llm_summarizer=None,
                                       background: Optional[bool] = None,
                                       slug: Optional[str] = None,
                                       ) -> ResearchResult:
    """Public wrapper: persist a brief from a search output already in hand
    (used by the autoadvancer's research path so it doesn't search twice).

    ``background=None`` (the default the advancer uses) auto-detects: an
    idle autoadvance tick summarises with ``is_background=True``; the same
    ``advance_once`` reached via ``manage_projects action=advance`` inside
    a live user turn stays foreground (see :func:`_idle_invocation`).
    """
    return await _persist(context, project_id, topic, search_output,
                          task_id=task_id, llm_summarizer=llm_summarizer,
                          background=background, slug=slug)


# ------------------------------------------------------------------ search + persist

async def research_topic(context, project_id: str, topic: str, *,
                         tool_runner: Optional[ToolRunner] = None,
                         llm_summarizer=None,
                         queries: Optional[List[str]] = None,
                         task_id: Optional[str] = None,
                         background: Optional[bool] = None) -> ResearchResult:
    """Research ONE topic: run web search(es), summarise, persist the brief.

    ``queries`` overrides the search terms (defaults to the topic itself).
    Falls back to the tool registry for search when ``tool_runner`` is
    omitted; with no runner available it still writes a (sourceless) brief
    so the topic is recorded. When no search returned anything usable the
    result is ``ok=False`` with the reason, and nothing is written. ``background=None`` auto-detects the
    invocation context ONCE, up front — before the searches — so a run
    that started idle keeps parking its LLM calls behind a user turn that
    arrives mid-run (see :func:`_idle_invocation`).
    """
    if not topic or not topic.strip():
        return ResearchResult(False, topic, error="empty topic")
    background = _resolve_background(context, background)
    topic = topic.strip()
    runner = _resolve_runner(context, tool_runner)
    from .llm import BackgroundDeferred
    chunks: List[str] = []
    refused = ""
    if runner is not None:
        # §5BL: the advancer's two checks — a failed or off-topic search is not a finding. Its error text was
        # summarised, saved and listed as research already done
        from .project_advancer import _looks_like_failure, _research_output_usable
        for q in (queries or [topic])[:2]:
            try:
                out = await runner("web_search", {"query": str(q)[:200]})
            except BackgroundDeferred:
                raise
            except Exception as e:
                logger.warning("research search failed: %s", e)
                refused = str(e) or type(e).__name__
                continue
            if isinstance(out, str) and not _looks_like_failure(out) and _research_output_usable(out):
                chunks.append(out)
            else:
                refused = str(out or "") or "the search returned nothing"
        if not chunks:
            return ResearchResult(False, topic, error="no usable search result, so no note was written: "
                                  + " ".join(refused.split())[:300])
    return await _persist(context, project_id, topic, "\n\n".join(chunks),
                          task_id=task_id, llm_summarizer=llm_summarizer,
                          background=background, outputs=chunks)


# ------------------------------------------------------------------ topic discovery

async def propose_topics(context, project_id: str, n: int = MAX_TOPICS_DEFAULT,
                         llm_proposer=None, *,
                         background: Optional[bool] = None) -> List[str]:
    """Derive up to ``n`` distinct research topics from the project goal +
    open tasks. LLM-driven when a client is present; otherwise falls back to
    the open task descriptions, then the goal. ``background=None``
    auto-detects the invocation context (see :func:`_idle_invocation`)."""
    background = _resolve_background(context, background)
    store = getattr(context, "project_store", None)
    if store is None:
        return []
    proj = store.get_project(project_id) or {}
    goal = (proj.get("goal") or proj.get("title") or "").strip()
    try:
        tasks = store.list_tasks(project_id)
    except Exception:
        tasks = []
    open_descs = [t["description"] for t in tasks
                  if str(t.get("status", "")).upper() in _OPEN_TASK_STATUSES][:10]

    if llm_proposer is not None:
        try:
            out = await llm_proposer(goal, open_descs)
            topics = _clean_topic_lines(out, n)
            if topics:
                return topics
        except Exception:
            logger.debug("custom topic proposer failed", exc_info=True)

    if getattr(context, "llm_client", None) is not None and (goal or open_descs):
        task_block = "\n".join(f"- {d}" for d in open_descs) or "(none yet)"
        prompt = (
            f"Project goal: {goal}\nOpen tasks:\n{task_block}\n\n"
            f"Propose up to {n} concise, DISTINCT research topics (3-8 words "
            "each) whose findings would help advance this project. Output ONE "
            "topic per line — no numbering, no commentary, no blank lines."
        )
        out = await _llm_complete(context, prompt, max_tokens=400,
                                  temperature=0.4, timeout=90,
                                  is_background=background)
        topics = _clean_topic_lines(out, n)
        if topics:
            return topics

    fallback = open_descs[:n] or ([goal] if goal else [])
    return fallback


#: what stands before a topic on its line: bullets, "#", a list number — never the topic's own figure
#: (§5BL: "2026 ferry prices" lost its year, "3D printing" its 3)
_TOPIC_LEAD_RE = re.compile(r"^(?:[-*•#]+\s*|\d{1,3}[.)]\s+)+")


def _clean_topic_lines(text: str, n: int) -> List[str]:
    out: List[str] = []
    for ln in (text or "").splitlines():
        s = _TOPIC_LEAD_RE.sub("", ln.strip()).strip().strip('"')
        if s and len(s) > 2 and s not in out:
            out.append(s)
        if len(out) >= n:
            break
    return out


async def research_project(context, project_id: str, *,
                           topics: Optional[List[str]] = None,
                           max_topics: int = MAX_TOPICS_DEFAULT,
                           tool_runner: Optional[ToolRunner] = None,
                           llm_summarizer=None,
                           background: Optional[bool] = None,
                           ) -> List[ResearchResult]:
    """Research several topics. When ``topics`` is empty, auto-derive them
    from the project goal/tasks via :func:`propose_topics`.

    ``background`` is resolved ONCE for the whole multi-topic run (see
    :func:`_idle_invocation`), so an idle run stays background for every
    topic even when a user turn arrives between topics."""
    background = _resolve_background(context, background)
    if not topics:
        topics = await propose_topics(context, project_id, max_topics,
                                      background=background)
    results: List[ResearchResult] = []
    for t in (topics or [])[:max_topics]:
        results.append(await research_topic(
            context, project_id, t,
            tool_runner=tool_runner, llm_summarizer=llm_summarizer,
            background=background))
    return results
