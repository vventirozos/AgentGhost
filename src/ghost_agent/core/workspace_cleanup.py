"""Cleanup of a project's workspace: the DONE sweep and the recurring tidy.

§5AT (2026-12-28) — the contract, inverted. Both cleaners take out of
``<sandbox>/projects/<id>/`` ONLY what ``_removable`` lists:

  * known debris — a short, literal list of generated things
    (``_is_known_debris``: cache folders, bytecode, the agent's runner files,
    hidden temp files);
  * screenshots the AGENT took (recorded by the browser tool,
    ``turn_scratch.is_agent_screenshot``) that no source file mentions, no
    task names and nobody registered.

Everything else STAYS — registered or not, whatever its suffix or name. What
is taken is MOVED to the host trash for 30 days (``_move_out``), never
unlinked, and a file that cannot be moved is left where it is.

Until §5AT it was the other way round: the DONE sweep kept an allow-list of
"source" suffixes and moved the rest away (``index.php``, ``go.mod``,
``.env``, ``key.pem``, ``backup.tar.gz``, fonts …), and the tidy UNLINKED
every picture nobody had registered — an uploaded passport scan among them —
plus ``temp_*.xlsx``, ``*.bak``, unknown dotfiles and logs. An allow-list of
what survives is wrong on every file type nobody thought of; a list of what
goes is wrong only by leaving a stray file behind.

Registration still matters for the RECORD, not for survival: when a project
reaches DONE with files nobody registered, the sweep registers the
source/document-shaped ones (``_recover_deliverables``,
``_recover_unregistered_sources``) so the deliverables list is truthful
(the index.html, chess and report.pdf incidents). ``_is_debris`` and the
suffix sets below serve only that registration and the change log's skip
list; they decide nothing about what is removed.

The sweep is conservative about *where* it operates so a cleanup bug can
never escape the project's own scratch space:

  * It only ever walks ``<sandbox_root>/projects/<project_id>/``.
  * It does not follow symlinks out of that tree.
  * If it cannot read the keep-set it removes **nothing** (fail-safe).
  * It never raises into the completion path — a cleanup failure must
    not strand a project mid-transition.

Wired onto ``ProjectStore.on_project_done`` in ``main.py`` so it fires
automatically the moment a project's tasks all settle to DONE. It fires
only on the *transition to DONE* — FAILED / NEEDS_USER projects stay
resumable, so their files are left untouched.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ..utils.logging import Icons, pretty_log

logger = logging.getLogger("GhostAgent")


#: §4ST: refused model-run write-ups (core.experiment_gate.QUARANTINE_DIR) — kept on disk,
#: never registered as deliverables by a recovery
_QUARANTINE_DIR = "simulated"

def _project_dir(store, project_id: str) -> Optional[Path]:
    """``<sandbox_root>/projects/<id>/`` — the single source of truth for a
    project's working directory (mirrors ``file_system.project_scoped_sandbox``).
    Returns ``None`` when the store has no sandbox root or the id is blank."""
    root = getattr(store, "sandbox_root", None)
    pid = str(project_id or "").strip().lower()
    if not root or not pid:
        return None
    # §5AT S-M1: a link at projects/<id> is not the project's folder — a cleaner asked for project A must
    # never work in the folder of the project the link points at
    path = Path(root) / "projects" / pid
    if os.path.islink(path):
        logger.warning("project %s: projects/%s is a link, not the project's folder: nothing cleaned", pid, pid)
        return None
    return path


def _cleanable_root(store, project_id: str) -> tuple:
    """``(resolved project folder, "")`` or ``(None, "skipped: <why>")`` — the
    one answer of both cleaners to "is there a folder I may work in"."""
    proj_dir = _project_dir(store, project_id)
    if proj_dir is None:
        sroot = getattr(store, "sandbox_root", None)
        pid = str(project_id or "").strip().lower()
        if sroot and pid and os.path.islink(Path(sroot) / "projects" / pid):
            return None, "skipped: the project folder is a link"      # R2-W7: it said "no sandbox_root"
        return None, "skipped: no sandbox_root"
    try:
        root = proj_dir.resolve()
    except OSError:
        return None, "skipped: unresolvable dir"
    if _escapes_projects_root(store, project_id, root):
        return None, "skipped: path escape"
    if not root.is_dir():
        return None, "skipped: no project dir"
    return root, ""


def _escapes_projects_root(store, project_id: str, root: Path) -> bool:
    """Defense-in-depth containment check (2026-07-20 review, C1): the tool
    boundary validates project ids, but a ``..``-bearing id that slips
    through makes ``_project_dir`` resolve OUTSIDE the sandbox, and the walks
    below would then delete the parent tree. True ⇒ do not walk. Any doubt
    (including an unexpected exception) reads as an escape — this must never
    raise into the completion path."""
    try:
        pid = str(project_id or "").strip()
        if "/" in pid or "\\" in pid or ".." in Path(pid).parts:
            return True
        projects_root = (Path(store.sandbox_root) / "projects").resolve()
        # strictly inside: the projects root itself is never a project dir
        return root == projects_root or not root.is_relative_to(projects_root)
    except Exception:
        return True


def _normalize_rel(payload: str, project_id: str) -> Optional[str]:
    """Reduce an artifact ``file`` payload to a clean project-relative POSIX
    path, or ``None`` if it cannot be trusted.

    Payloads are stored relative to the project dir (e.g. ``research/x.md``),
    but a few producers prepend the redundant ``projects/<id>/`` prefix the
    model sees in directory listings, and some pass the absolute sandbox path
    (``/workspace/projects/<id>/x.png``). Both must collapse to the same
    project-relative key the sweep's walk produces, or the registered file
    reads as unprotected and gets deleted (2026-07-20 review, H9). The shared
    contract (``register_file_artifact`` stores the same form): project-
    relative POSIX, no leading ``/``, no ``workspace/`` segment, no
    ``projects/<id>/`` prefix, ``..`` rejected.
    """
    if not payload:
        return None
    rel = str(payload).strip().replace("\\", "/")
    # ⚠ COLLAPSE REPEATED SEPARATORS, THEN STRIP EACH PREFIX EXACTLY ONCE
    # (2026-08-11, §4AT-D). The measured divergence was narrow: a DOUBLED
    # SLASH (`/workspace//projects/<id>/x.png`) left `projects/<id>/` in place
    # here while the store's `_normalize_rel_path` removed it — one file, two
    # keys, so the registration stopped protecting and the sweep deleted it.
    #
    # ⚠⚠ A FIXED-POINT LOOP WAS TRIED FIRST AND WAS WORSE. Stripping
    # repeatedly also eats a LEGITIMATE top-level `workspace/` directory
    # inside a project, so `projects/<id>/workspace/hero.png` keyed as
    # `hero.png` and the registered deliverable was deleted — a NEW loss path
    # with a wider blast radius than the bug being fixed. Collapsing
    # separators addresses the actual divergence and nothing else; a repeated
    # real directory name is DATA, not a prefix to peel.
    while "//" in rel:
        rel = rel.replace("//", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    rel = rel.lstrip("/")
    if rel.lower().startswith("workspace/"):
        rel = rel[len("workspace/"):]
    pref = f"projects/{project_id}/"
    if rel.lower().startswith(pref.lower()):
        rel = rel[len(pref):]
    rel = rel.strip()
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


# ── no-registration recovery ────────────────────────────────────────────
# Transient debris a build leaves behind that is NEVER a deliverable. Used
# ONLY when a project reaches DONE with an EMPTY keep-set (the agent never
# registered anything). There the old policy — "nothing registered ⇒
# everything is scratch ⇒ delete it all" — destroyed the deliverable: a
# one-turn single-file build wrote index.html, marked the task DONE without
# `deliverables=[...]`, and the sweep wiped the project's only file (observed
# live). In that case we delete just this debris and KEEP + register
# everything else, recovering the deliverable set the agent forgot to mark.
# Deliberately conservative: anything not obviously debris is kept, because
# losing a real deliverable is far worse than leaving a stray scratch file.
_SCRATCH_DIRS = {
    "__pycache__", ".browser_profile", ".pytest_cache", ".ipynb_checkpoints",
    ".cache", ".git", ".mypy_cache", ".ruff_cache",
}
_SCRATCH_NAMES = {".ds_store", "thumbs.db", ".browser_runner.py"}
_SCRATCH_SUFFIXES = {".pyc", ".pyo", ".log", ".tmp", ".bak", ".swp", ".swo"}
_SCRATCH_PREFIXES = ("temp_", "tmp_", "scratch_", "debug_")

# Dotfiles that are legitimate project deliverables/config — NOT debris.
_KEEP_DOTFILES = frozenset({
    ".htaccess", ".env", ".env.example", ".gitignore", ".gitattributes",
    ".dockerignore", ".editorconfig", ".npmrc", ".nvmrc", ".babelrc",
    ".eslintrc", ".prettierrc", ".flaskenv",
    # CI/tooling config — deliverables an operator would be startled to lose.
    # `.gitlab-ci.yml` was measured being deleted from an ACTIVE project by the
    # idle tidy (2026-08-11, §4AT-D).
    ".gitlab-ci.yml", ".travis.yml", ".pre-commit-config.yaml",
    ".ruff.toml", ".python-version", ".tool-versions", ".nojekyll",
})


def _is_kept_dotfile(name: str) -> bool:
    """True for well-known config/deliverable dotfiles, INCLUDING their
    format variants — real projects spell them ``.eslintrc.json``,
    ``.babelrc.js``, ``.env.local`` — which the exact-match set missed, so
    they were classified debris and deleted (2026-07-20 review, H8)."""
    return name in _KEEP_DOTFILES or any(
        name.startswith(k + ".") for k in _KEEP_DOTFILES)


def _in_git_tree(rel: str) -> bool:
    """True for ``.git`` itself or anything under a ``.git/`` directory
    (including a worktree/submodule ``.git`` pointer file). Version-control
    state is never cleanup's to delete — tidying an in-flight clone corrupts
    the whole repo (2026-07-20 review, H8) — so both the recurring tidy and
    the DONE sweep skip this subtree outright. ``.git`` stays in
    ``_SCRATCH_DIRS`` so the recovery passes don't register its internals
    as deliverables; this guard is what keeps the files on disk."""
    return ".git" in rel.lower().split("/")


def _is_debris(rel: str) -> bool:
    """True for a project-relative path that is categorically transient —
    bytecode caches, browser scaffolding, editor swap/backup files, dotfiles.
    Conservative on purpose (see module note): everything else is a candidate
    deliverable and is kept by the no-registration recovery path."""
    parts = rel.split("/")
    if any(p in _SCRATCH_DIRS for p in parts[:-1]):
        return True
    name = parts[-1].lower()
    if name in _SCRATCH_NAMES:
        return True
    # Dotfiles are debris EXCEPT well-known config/deliverable dotfiles — a web
    # build's `.htaccess`, a `.env`, or a `.gitignore` are real deliverables and
    # were being deleted by the no-registration recovery path.
    if name.startswith(".") and not _is_kept_dotfile(name):
        return True
    if name.startswith(_SCRATCH_PREFIXES):
        return True
    dot = name.rfind(".")
    suffix = name[dot:] if dot > 0 else ""
    return suffix in _SCRATCH_SUFFIXES


# Files that read as SOURCE or DOCUMENT — the shape of a build's actual
# substance. Used by the partial-keep-set recovery: an unregistered file of
# one of these kinds is treated as a forgotten deliverable, not as scratch.
# Media/binary files (e.g. .png screenshots) deliberately stay OUT of this
# set: they are the sweep's primary cleanup target, and a media deliverable
# is protected by registering it (or by the empty-keep-set recovery, which
# keeps everything non-debris when there is no registration signal at all).
_SOURCE_SUFFIXES = {
    ".html", ".htm", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".css", ".scss", ".py", ".rb", ".go", ".rs", ".java", ".c", ".h",
    ".cpp", ".hpp", ".sh", ".bash", ".zsh", ".sql", ".md", ".rst",
    ".txt", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".csv", ".tsv", ".xml", ".svg",
}
_SOURCE_NAMES = {"makefile", "dockerfile", "readme", "license", "notice"}

# Binary/data DELIVERABLES the agent commonly produces but forgets to
# register: app databases, trained model weights, datasets. Distinct from
# media SCRATCH (.png screenshots, .mp4 renders) which the sweep exists to
# remove. On a PARTIAL keep-set these were deleted at the moment of
# completion because the source-only recovery didn't cover them — a real
# completion-time data-loss path (a coding project's seeded data.db /
# model.pt vanished when app.py alone was registered).
_DATA_DELIVERABLE_SUFFIXES = {
    ".db", ".sqlite", ".sqlite3", ".parquet", ".feather", ".arrow",
    ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".pb", ".h5", ".hdf5",
    ".npy", ".npz", ".pkl", ".pickle", ".joblib", ".model",
}


def _is_data_deliverable(rel: str) -> bool:
    """True for a binary/data deliverable (database / model weights /
    dataset) — a plausibly-forgotten deliverable, NOT media scratch."""
    name = rel.split("/")[-1].lower()
    return any(name.endswith(s) for s in _DATA_DELIVERABLE_SUFFIXES)


# §4SS (req b45ec99f, 2026-11-01): office/document DELIVERABLES. The project's
# last task compiled `report.pdf` (+ a copy `report_pdf.pdf`), closed with a
# `result` but no `deliverables=[...]`, and the DONE sweep deleted both 40 s
# later — `.pdf` was neither source-like nor a data deliverable, so the
# partial-keep-set recovery treated the goal's own "final PDF report" as
# scratch. A rendered document is what a project hands over, never debris.
_DOCUMENT_DELIVERABLE_SUFFIXES = {
    ".pdf", ".docx", ".doc", ".odt", ".rtf", ".epub",
    ".pptx", ".ppt", ".odp", ".key",
    ".xlsx", ".xls", ".ods", ".pages", ".numbers",
}


def _is_document_deliverable(rel: str) -> bool:
    """True for a rendered document (PDF / office / e-book) — a deliverable
    the agent plausibly forgot to register, NOT media scratch."""
    name = rel.split("/")[-1].lower()
    dot = name.rfind(".")
    return dot > 0 and name[dot:] in _DOCUMENT_DELIVERABLE_SUFFIXES


def _project_texts(store, project_id: str) -> List[str]:
    """The project's goal plus every task's description and result summary —
    where the agent SAYS which files it made. Best-effort: [] on any read
    failure (the other protections still apply)."""
    texts: List[str] = []
    try:
        proj = store.get_project(project_id) or {}
        texts.append(str(proj.get("goal") or ""))
    except Exception:
        logger.debug("named-file scan: goal unreadable", exc_info=True)
    try:
        for t in store.list_tasks(project_id) or []:
            texts.append(str(t.get("description") or ""))
            texts.append(str(t.get("result_summary") or ""))
    except Exception:
        logger.debug("named-file scan: tasks unreadable", exc_info=True)
    return texts


#: one path-shaped run of text: `results/plot.png`, `/workspace/…/report.pdf`
_PATH_RUN_RE = re.compile(r"[\w.\-/]+")


def _named_tokens(texts) -> tuple:
    """(names, paths) the texts mention, lowercased, extracted ONCE.

    A run of path characters (letters, digits, ``_ . - /``) is split on
    ``/``; trailing sentence dots are dropped ("Wrote report.pdf."). Every
    segment is a NAME, and every trailing chain of segments is a PATH
    (`/workspace/projects/x/results/plot.png` → `plot.png`,
    `results/plot.png`, …). A longer token never names a shorter file:
    "old_report.pdf", "final.report.pdf", "report.pdf.bak" and
    "report.pdf-old" are their own tokens. §4SS review: a regex per file over
    the whole text took 9 s for a 10k-file tree and blocked the event loop."""
    names: Set[str] = set()
    paths: Set[str] = set()
    for text in texts:
        low = _nfc(str(text or "").lower()).replace("\\", "/")     # r2: Windows paths
        for m in _PATH_RUN_RE.finditer(low):
            segs = [g.rstrip(".") for g in m.group(0).split("/")]
            segs = [g for g in segs if g]
            names.update(segs)
            # the last _PATH_CHAIN_MAX segments only: r2 — every chain of a
            # 10k-segment run was 150 MB of strings
            for k in range(max(0, len(segs) - _PATH_CHAIN_MAX), len(segs)):
                paths.add("/".join(segs[k:]))
    return names, paths


#: deepest project-relative path a mention can name (§4SS r2)
_PATH_CHAIN_MAX = 32


def _nfc(s: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFC", s)


def _named_by_project(store, project_id: str, root: Path) -> Set[str]:
    """§4SS: workspace files the project's own words name — a task result
    "Wrote report.pdf (81019 bytes)" or a description "→ results/plot.png".

    A file with an extension is named when the goal, a task description or a
    task result mentions it as a whole token (case-insensitive,
    `_named_tokens`): its basename is enough, EXCEPT for media — a nested
    screenshot-shaped file must be named by its path (`results/plot.png`),
    because "checked screenshot.png" in a verify step would otherwise keep
    every screenshot in the tree, the tidy's main target. Names are matched
    against files that EXIST, so text can only keep, never delete. Debris and
    symlinks are never kept this way."""
    names, paths = _named_tokens(_project_texts(store, project_id))
    found: Set[str] = set()
    if not names:
        return found
    for dirpath, _dirnames, filenames in _walk(root, topdown=True):
        base = Path(dirpath)
        for fname in filenames:
            fpath = base / fname
            try:
                if fpath.is_symlink():
                    continue
                rel = fpath.relative_to(root).as_posix()
            except (OSError, ValueError):
                continue
            if _words_name(rel, names, paths):
                found.add(rel)
    return found


def _words_name(rel: str, names, paths) -> bool:
    """The rule of `_named_by_project` for ONE project-relative path
    (``names, paths`` = `_named_tokens` of the project's words) — also asked
    by the turn's check-file move, which knows its paths and walks nothing."""
    # §4SU Phase 0: a .log the project NAMES ("wrote results/train.log")
    # is its output, not scratch
    if _is_debris(rel) and not rel.lower().endswith(".log"):
        return False
    low = _nfc(rel.lower())
    name = low.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    if dot <= 0:
        return False                      # "data", "out": ordinary words, not names
    if name[dot:] in _MEDIA_SUFFIXES:
        return low in paths
    return name in names


def _is_source_like(rel: str) -> bool:
    """True when a project-relative path looks like source/documentation —
    a candidate deliverable the agent plausibly forgot to register."""
    name = rel.split("/")[-1].lower()
    if name in _SOURCE_NAMES:
        return True
    dot = name.rfind(".")
    return dot > 0 and name[dot:] in _SOURCE_SUFFIXES


def _any_task_id(store, project_id: str) -> Optional[str]:
    """The most-recent task id for the project, to hang recovered-deliverable
    artifacts on. ``register_file_artifact`` needs a task; recovery is
    best-effort, so ``None`` (no tasks) just means we keep without persisting
    a row — a later sweep re-derives the same keep-set."""
    try:
        tasks = store.list_tasks(project_id) or []
    except Exception:
        return None
    if not tasks:
        return None
    tasks = sorted(tasks, key=lambda t: t.get("updated_at") or t.get("created_at") or "")
    return tasks[-1].get("id")


def _recover_deliverables(store, project_id: str, root: Path,
                          *, dry_run: bool = False, system: Set[str] = frozenset()) -> Set[str]:
    """Keep-set for a project that registered NOTHING: every non-debris,
    non-symlink file under the workspace. Registers what it finds (best-effort,
    skipped on dry_run) so the record becomes truthful and the files survive
    any future sweep. Symlinks are never recovered — a link could point
    outside the tree, so it is nobody's deliverable.

    §5AT: a screenshot the AGENT took is not recovered either — with nothing
    registered it was promoted to a deliverable here, so the one rule of what
    a cleaner removes (`_removable`) gave a different answer on a project
    that registered nothing. `_removable` still keeps it when a source file
    shows it or a task names it."""
    keep: Set[str] = set()
    try:
        from ..tools.turn_scratch import agent_screenshot_times, is_agent_screenshot
        from ..utils.host_paths import lstat_under
        shots = agent_screenshot_times()
    except Exception:  # noqa: BLE001 — no record: every picture is recovered, as before
        shots = {}
    for dirpath, _dirnames, filenames in _walk(root, topdown=True):
        base = Path(dirpath)
        for fname in filenames:
            fpath = base / fname
            try:
                if fpath.is_symlink():
                    continue
                rel = fpath.relative_to(root).as_posix()
                if shots and is_agent_screenshot(fpath, lstat_under(_outer(root), fpath).st_mtime, shots) \
                        and not rel.lower().endswith(_CHART_FILES):
                    continue
            except (OSError, ValueError):
                continue
            if not _is_debris(rel):
                keep.add(rel)
    _sys_low = _lower_keys(system)
    if keep - {r for r in keep if r.lower() in _sys_low}:      # §4WF: only system files there = nothing to recover
        tid = None if dry_run else _any_task_id(store, project_id)
        if tid:
            for rel in sorted(keep):
                if rel.split("/", 1)[0] == _QUARANTINE_DIR or rel.lower() in _sys_low:
                    continue        # §4ST: kept, never promoted to a deliverable (§4WF: nor a system file)
                try:
                    store.register_file_artifact(tid, rel)
                except Exception:
                    logger.debug("recovery registration skipped: %s", rel, exc_info=True)
        pretty_log(
            "Cleanup",
            f"project {project_id}: no deliverables were registered — recovered "
            f"{len(keep)} file(s) from the workspace and registered them. "
            f"The build path should register deliverables explicitly.",
            icon=Icons.WARN, level="WARNING",
        )
    return keep


def _recover_unregistered_sources(store, project_id: str, root: Path,
                                  keep: Set[str],
                                  *, dry_run: bool = False) -> Set[str]:
    """Partial-registration recovery (chess incident, 2026-07-02): the set of
    unregistered, non-debris, non-symlink SOURCE files — and binary/data
    deliverables (databases, model weights, datasets) — under the workspace.

    A non-empty keep-set proves the agent engaged with registration, not
    that it finished the job — one registered file out of four built ones
    let the old sweep delete the build at the moment of completion.
    Source/document files are what builds are made of, so an unregistered
    one is treated as a forgotten deliverable: kept, and registered
    (best-effort, skipped on dry_run) so the record becomes truthful and a
    later sweep keeps it through the normal keep-set. Unregistered media/
    binary files stay deletable — they are the scratch (screenshots,
    renders) this sweep exists to remove."""
    found: Set[str] = set()
    _keep_low = _lower_keys(keep)
    for dirpath, _dirnames, filenames in _walk(root, topdown=True):
        base = Path(dirpath)
        for fname in filenames:
            fpath = base / fname
            try:
                if fpath.is_symlink():
                    continue
                rel = fpath.relative_to(root).as_posix()
            except ValueError:
                continue
            if rel.lower() in _keep_low or _is_debris(rel):
                continue
            # Rescue source-like files AND binary/data deliverables
            # (databases, model weights, datasets) — both are plausibly
            # forgotten deliverables. Media scratch (screenshots, renders)
            # is neither and stays deletable.
            if not (_is_source_like(rel) or _is_data_deliverable(rel)
                    or _is_document_deliverable(rel)):
                continue
            found.add(rel)
    if found:
        tid = None if dry_run else _any_task_id(store, project_id)
        if tid:
            for rel in sorted(found):
                if rel.split("/", 1)[0] == _QUARANTINE_DIR:
                    continue        # §4ST: kept, never promoted to a deliverable
                try:
                    store.register_file_artifact(tid, rel)
                except Exception:
                    logger.debug("partial-recovery registration skipped: %s",
                                 rel, exc_info=True)
        pretty_log(
            "Cleanup",
            f"project {project_id}: keep-set was PARTIAL — recovered "
            f"{len(found)} unregistered source file(s) "
            f"(registered as deliverables). Close tasks with "
            f"deliverables=[...] so recovery isn't needed.",
            icon=Icons.WARN, level="WARNING",
        )
    return found


def _lower_keys(items) -> Set[str]:
    """Lowercase projection of a protection set, built ONCE per sweep.

    Membership is then a plain `rel.lower() in keep_low` — O(1) per file, and
    obvious at the call site rather than hidden behind an overridden operator.

    ⚠ 2026-08-11 (§4AT-D). Protection was exact-case while the walk yields the
    ON-DISK spelling, so a deliverable registered ``assets/hero.png`` and
    written ``assets/Hero.png`` was unprotected and deleted — by the DONE
    sweep AND the tidy. On macOS those are ONE file, so nothing else in the
    stack ever surfaces the drift; the registration silently stops working.

    Case-INSENSITIVE is the right safety bias on both filesystem types: on a
    case-insensitive volume the two names ARE one file, and on a
    case-sensitive one the worst case is keeping a file that could have been
    deleted. A spare file costs disk; a deleted deliverable is irreversible
    and unlogged.

    ⚠⚠ A `set` SUBCLASS WAS TRIED FIRST AND WAS A LANDMINE. Overriding
    `__contains__`/`add`/`__or__` left `update`, `|=`, `discard`, `remove`,
    `pop`, `clear`, `copy`, `union`, `-`, `&`, `^` unguarded — several of
    which silently return a PLAIN set (protection lost) or desync the mirror
    (a present key reporting absent ⇒ deleting a kept file). It also missed
    `_recover_deliverables`, which returns an ordinary `Set[str]`, so the
    empty-registration recovery — the module's own safety net — stayed
    case-sensitive. A projection built at the call site takes whatever set it
    is handed and cannot be bypassed by an operation nobody thought to
    override.
    """
    return {str(x).lower() for x in (items or ())}


def _system_files(store, project_id: str) -> Set[str]:
    """§4WF (req 000fe1a0): the files the SYSTEM writes into a project folder — the change log and the map
    (`memory.projects._CHANGE_SKIP_NAMES`), the research index and the briefs it lists. They are kept, and they
    are nobody's deliverable: the sweep registered PROJECT_MAP.md, research/INDEX.md and a research brief on
    the last task closed and warned that the keep-set was partial, though every close had named its files."""
    out: Set[str] = set()
    pid = str(project_id or "").strip().lower()
    try:
        from ..memory.projects import _CHANGE_SKIP_NAMES
        from .project_research import RESEARCH_SUBDIR, get_research_index
        out.update(_CHANGE_SKIP_NAMES)
        out.add(f"{RESEARCH_SUBDIR}/INDEX.md")
        for e in get_research_index(store, project_id):
            if str((e or {}).get("origin") or "") == "direct_write":
                continue        # review 2: a research file the MODEL wrote is indexed too — it is a deliverable
            norm = _normalize_rel(str((e or {}).get("path") or ""), pid)
            if norm and norm.split("/", 1)[0] == RESEARCH_SUBDIR:
                out.add(norm)
    except Exception:  # noqa: BLE001
        logger.debug("system files of %s not listed", project_id, exc_info=True)
    # §4WI (req 10ead76e): a transcript `probe_model save_to` wrote is the system's record of an experiment —
    # kept, and credited to no task here (the close that cites it registers it; the sweep put nine of them on
    # the owner-review task under a "keep-set was PARTIAL" warning)
    try:
        from .experiment_gate import kept_transcript_paths
        for rel in kept_transcript_paths(store, project_id):
            norm = _normalize_rel(str(rel), pid)
            if norm:
                out.add(norm)
    except Exception:  # noqa: BLE001
        logger.debug("kept transcripts of %s not listed", project_id, exc_info=True)
    return out


def _keep_set(store, project_id: str) -> Optional[Set[str]]:
    """The set of project-relative paths to preserve: every registered
    ``file`` artifact. Returns ``None`` if the artifact list can't be read —
    the caller treats that as "delete nothing"."""
    pid = str(project_id or "").strip().lower()
    try:
        artifacts = store.list_artifacts(project_id=project_id)
    except Exception:
        logger.warning(
            "workspace cleanup: could not read artifacts for %s; keeping all files",
            project_id, exc_info=True,
        )
        return None
    keep: Set[str] = set()
    for art in artifacts or []:
        if (art.get("kind") or "") != "file":
            continue
        norm = _normalize_rel(art.get("payload") or "", pid)
        if norm:
            keep.add(norm)
    # §4UM: the owner's changes register their files (PROJECT_CHANGES.md, every path a change added or changed,
    # and the ones a running request is still writing) — a sweep at "planned work finished" must keep them
    _cf = getattr(store, "change_files", None)
    if callable(_cf):
        try:
            for p in _cf(project_id) or ():
                norm = _normalize_rel(str(p), pid)
                if norm:
                    keep.add(norm)
        except Exception:
            logger.warning("workspace cleanup: change log unreadable for %s; keeping all files",
                           project_id, exc_info=True)
            return None
    return keep


#: deleted paths a removal mark keeps (§4SS r2: 64 made a big sweep's later
#: files read "not created" in the reply's link notice); 16 projects max
_MARK_MAX_PATHS = 512


def _mark_removal(store, project_id, deleted=None, *, dry_run=False) -> None:
    """Record that files under ``project_id`` were REALLY removed just now.

    ⚠ Mark it where you catch it: the verifier's FILE-ARTIFACT re-read can
    race a removal fired by ANOTHER request while the verdict is in flight —
    a missing ledger-written file then reads as a failed delivery when the
    truth is "this project was just swept/deleted". The verdict consults
    this (recency-gated) and reports could-not-check instead of refuting.

    The first version was a single raw tuple and an audit broke it four
    ways at once: a DRY-RUN armed it (status stays "ok" and `deleted` lists
    what WOULD go); a second sweep of any other project evicted the slot
    inside the window, re-opening the race for the first; the mark carried
    no file list, so a tidy that deleted one stale screenshot "explained"
    the absence of `app.py` — a file tidy is structurally incapable of
    deleting; and the pid was stamped raw while `_project_dir` lowercases,
    so a mixed-case id missed in the false-refute direction. Hence: a
    dry-run guard, a per-project DICT (capped), the deleted list itself
    (``None`` = the whole tree went — hard delete), and casefolded keys.
    """
    if dry_run:
        return
    try:
        import time as _t
        marks = getattr(store, "recent_workspace_removals", None)
        if not isinstance(marks, dict):
            marks = {}
        key = str(project_id or "").strip().casefold()
        if not key:
            return
        rels = (None if deleted is None
                else [str(d).replace("\\", "/").casefold()
                      for d in list(deleted)[:_MARK_MAX_PATHS]])
        # ⚠ UNION with a still-fresh earlier mark: a second sweep/tidy of
        # the same project inside the window used to overwrite the first
        # list, un-explaining files the first sweep really deleted.
        prev = marks.get(key)
        if (prev and rels is not None and prev[1] is not None
                and _t.time() - prev[0] < 900):
            rels = list(dict.fromkeys(list(prev[1]) + rels))[:2 * _MARK_MAX_PATHS]
        elif prev and prev[1] is None:
            rels = None                       # whole-tree removal absorbs
        marks[key] = (_t.time(), rels)
        if len(marks) > 16:                    # cap; drop the oldest
            for stale in sorted(marks, key=lambda k: marks[k][0])[:-16]:
                marks.pop(stale, None)
        setattr(store, "recent_workspace_removals", marks)
    except Exception:
        pass


def sweep_project_workspace(store, project_id: str, *,
                            dry_run: bool = False) -> Dict[str, Any]:
    """Sweep a finished project's workspace: register the deliverables
    nobody registered (see the module note), then take out ONLY what
    ``_removable`` lists (`_move_out`: debris is deleted, a screenshot goes
    to the host trash) and prune the folders that emptied. Everything else is kept.

    Returns a summary dict — ``{project_id, status, deleted, moved,
    not_moved, trash, kept, dirs_removed, freed_bytes, kept_referenced}``
    (``deleted`` = what left the folder: moved files and removed links; plus
    ``recovered`` when a recovery pass registered files) — and never raises. ``status`` is
    ``"ok"`` on a real sweep, ``"trash refused: …"`` when the trash took none
    of the files it was asked to take, or ``"skipped: <reason>"`` when there is
    nothing safe to do (no sandbox root, escaped/missing dir, unreadable
    keep-set). With
    ``dry_run=True`` it reports what it *would* remove without touching disk.
    """
    summary: Dict[str, Any] = {
        "project_id": project_id, "status": "ok",
        "deleted": [], "kept": [], "dirs_removed": [], "freed_bytes": 0,
        "moved": [], "not_moved": [], "trash": "",
    }

    if not dry_run:
        _purge_quietly(store)               # R2-W6: every real pass, not only one that moved something
    root, _why = _cleanable_root(store, project_id)
    if root is None:
        summary["status"] = _why
        return summary

    keep = _keep_set(store, project_id)
    if keep is None:
        summary["status"] = "skipped: artifact read failed"
        return summary

    # An EMPTY keep-set on a finished project means the agent registered no
    # deliverables — NOT that the whole workspace is scratch. Recover the
    # deliverable set (keep + register every non-debris file) so the sweep
    # removes only true debris instead of wiping the build. A workspace that
    # holds nothing but debris yields an empty keep-set here too, and the
    # normal pass below then deletes that debris (e.g. a lone __pycache__).
    if not keep:
        _sys = _system_files(store, project_id)
        keep = _recover_deliverables(store, project_id, root, dry_run=dry_run, system=_sys)
        summary["recovered"] = sorted(r for r in keep if r.lower() not in _lower_keys(_sys))
    else:
        keep = keep | _system_files(store, project_id)       # §4WF: kept, never "recovered" as a deliverable
        # A PARTIAL keep-set is evidence of what IS a deliverable, never
        # proof of what isn't: recover unregistered source files instead of
        # deleting the build (media/binary scratch stays deletable).
        recovered = _recover_unregistered_sources(
            store, project_id, root, keep, dry_run=dry_run)
        if recovered:
            keep = keep | recovered
            summary["recovered"] = sorted(recovered)

    # §4SS: a file the project's goal or a task's description/result NAMES is
    # a deliverable by the agent's own account ("Wrote report.pdf (81019
    # bytes)"), whatever its suffix and whether or not it was registered.
    named = _named_by_project(store, project_id, root) - set(keep)
    if named:
        keep = keep | named
        summary["kept_named"] = sorted(named)

    # §5AT: what goes is ONE short list (`_removable`), the same the idle tidy
    # uses, without its age gate. Everything else in the folder stays,
    # registered or not, whatever its suffix.
    to_remove, referenced = _removable(store, project_id, root, keep)
    out = _move_out(store, project_id, root, to_remove, dry_run=dry_run)
    _gone_low = _lower_keys(out["deleted"])
    kept: List[str] = []
    for dirpath, _dirnames, filenames in _walk(root, topdown=True):
        base = Path(dirpath)
        for fname in filenames:
            try:
                rel = (base / fname).relative_to(root).as_posix()
            except ValueError:
                continue
            if not _in_git_tree(rel) and rel.lower() not in _gone_low:
                kept.append(rel)
    summary.update(deleted=out["deleted"], moved=out["moved"], not_moved=out["not_moved"],
                   kept=kept, dirs_removed=out["dirs_removed"], freed_bytes=out["freed"],
                   trash=out["trash"], kept_referenced=sorted(referenced))
    _record_removal(store, project_id, summary, out, "workspace_sweep", "Cleanup", dry_run=dry_run)
    return summary


def _purge_quietly(store) -> None:
    try:
        purge_project_trash(store)
    except Exception:  # noqa: BLE001
        logger.debug("project trash purge skipped", exc_info=True)


#: folders whose content is somebody else's code or a cache: a mention in
#: there says nothing about this project's own files (R2-W2), and the check
#: of a turn's files never reads them (R2-W1)
_DEPENDENCY_DIRS = frozenset({"node_modules", ".venv", "venv", "site-packages", ".tox", ".git"})


def _not_ours(dirname: str) -> bool:
    return dirname in _DEPENDENCY_DIRS or dirname in _KNOWN_DEBRIS_DIRS


#: R2-W1: what ONE check of a turn's files may cost, all its files together
MENTION_MAX_ENTRIES = 5000          # directory entries listed
MENTION_MAX_FILES = 300             # source files opened
MENTION_FILE_HEAD_BYTES = 256 * 1024    # read of each (its head: a README, a page, a module)
MENTION_MAX_BYTES = 16 * 1024 * 1024    # read in all


def new_mention_budget() -> Dict[str, int]:
    return {"entries": MENTION_MAX_ENTRIES, "files": MENTION_MAX_FILES, "bytes": MENTION_MAX_BYTES}


def mentioned_in_sources(folder: Path, needles: Dict[str, str], budget: Dict[str, int], *,
                         recursive: bool, skip=()) -> tuple:
    """R2-W1: which keys of ``needles`` ({key: text}) a source-like file under
    ``folder`` mentions — ONE bounded pass for all of them. Dependency and
    cache folders are not entered; of each file only the head is read;
    ``budget`` (`new_mention_budget`, shared by the caller's passes) is spent
    as it goes. Returns ``(found, complete)``; ``complete`` False = the budget
    ran out or a file could not be read while a needle was still unmatched, so
    a key that is not in ``found`` has no answer (R3-W1: what WAS found stays
    found). ``skip`` = file paths that are not evidence (the check files themselves)."""
    from ..utils.host_paths import stat_agent_path
    found: Set[str] = set()
    complete = True
    if not needles:
        return found, complete
    skip = {str(p) for p in skip}
    for dirpath, dirnames, filenames in _walk(folder, topdown=True):
        if recursive:
            dirnames[:] = [d for d in dirnames if not _not_ours(d)]
        else:
            dirnames[:] = []
        budget["entries"] -= len(filenames) + len(dirnames)
        if budget["entries"] < 0:
            return found, False
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not _is_source_like(fname) or str(fpath) in skip:
                continue
            try:
                size = min(stat_agent_path(fpath).st_size, MENTION_FILE_HEAD_BYTES)
                budget["files"] -= 1
                budget["bytes"] -= size
                if budget["files"] < 0 or budget["bytes"] < 0:
                    return found, False
                found |= _scan_for_basenames(fpath, needles, found, max_bytes=MENTION_FILE_HEAD_BYTES)
            except (OSError, ValueError):
                try:
                    if _lsize(folder, fpath)[0]:
                        continue                  # a link is not a file of this folder (§5AT m6)
                except (OSError, ValueError):
                    pass
                complete = False                  # the other files can still answer
                continue
            if len(found) == len(needles):
                return found, True
    return found, complete


#: §5AT: the ONLY things an automatic cleaner takes out of a project folder.
#: A short, literal list of generated things — nothing here is a guess about
#: what a name or a suffix "probably" is. (`.git` is never touched at all.)
_KNOWN_DEBRIS_DIRS = frozenset({
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".ipynb_checkpoints", ".browser_profile", ".cache",
})
#: the agent's own runner files and the two desktop droppings
_KNOWN_DEBRIS_NAMES = frozenset({
    ".browser_runner.py", ".jupyter_runner.py", ".ds_store", "thumbs.db",
})
_KNOWN_DEBRIS_SUFFIXES = (".pyc", ".pyo")
#: a HIDDEN temp file (`.FINDINGS.md.tmp`, `.notes.txt.swp`): what an atomic
#: write or an editor leaves behind. A visible `export.tmp` is not on the list.
_HIDDEN_TEMP_SUFFIXES = (".tmp", ".swp", ".swo")


def _is_known_debris(rel: str) -> bool:
    """§5AT: True only for the literal list above — a cache folder's content,
    a runner file, bytecode, a hidden temp file. `_is_debris` (name prefixes,
    `.log`, `.bak`, every unknown dotfile) no longer decides what is removed:
    it took `temp_budget.xlsx`, `contract.pdf.bak`, `.secrets` and a job's
    `run.log`. It only says what is not worth REGISTERING as a deliverable."""
    parts = str(rel).split("/")
    if any(p in _KNOWN_DEBRIS_DIRS for p in parts[:-1]):
        return True
    name = parts[-1].lower()
    if name in _KNOWN_DEBRIS_NAMES or name.endswith(_KNOWN_DEBRIS_SUFFIXES):
        return True
    return name.startswith(".") and name.endswith(_HIDDEN_TEMP_SUFFIXES)


def _removable(store, project_id: str, root: Path, keep: Set[str], *,
               age_cutoff: Optional[float] = None) -> tuple:
    """§5AT: THE rule of what an automatic cleaner may take out of a project
    folder — used by the DONE sweep and by the tidy (idle, `cleanup`,
    `release`), so no caller has a list of its own. Returns
    ``(paths to remove, referenced screenshots kept)``.

    Removable:
      * known debris (`_is_known_debris`);
      * a screenshot the AGENT took (`turn_scratch.is_agent_screenshot`: the
        browser tool noted the path when it wrote it, and the file on disk is
        still that write) that no source file mentions and no task names.

    Never removable: anything in ``keep`` (registered files, every path a
    change entry names), the `.git` tree, a chart file, and every file the
    agent did not make as a screenshot — so an uploaded picture, a generated
    image, a spreadsheet, a log, a dotfile all stay, whatever they are called.
    ``age_cutoff``: only entries last written at or before it (the tidy's
    grace period); a link on the debris list has no age."""
    import stat as _st
    from ..utils.host_paths import lstat_under
    try:
        from ..tools.turn_scratch import agent_screenshot_times, is_agent_screenshot
        shots = agent_screenshot_times()
    except Exception:  # noqa: BLE001 — no record ⇒ no screenshot is taken away
        logger.warning("workspace cleanup: the agent's screenshot record is unreadable; "
                       "screenshots are kept", exc_info=True)
        shots = {}
    keep_low = _lower_keys(keep)
    debris: List[str] = []
    shot_cands: List[str] = []
    outer = _outer(root)
    for dirpath, _dirnames, filenames in _walk(root, topdown=True):
        base = Path(dirpath)
        for fname in filenames:
            fpath = base / fname
            try:
                rel = fpath.relative_to(root).as_posix()
            except ValueError:
                continue
            if _in_git_tree(rel) or rel.lower() in keep_low:
                continue
            known = _is_known_debris(rel)
            if not known and not shots:
                continue
            try:
                st = lstat_under(outer, fpath)             # §4XC r2: pinned, never fpath.stat()
            except (OSError, ValueError):
                continue
            link = _st.S_ISLNK(st.st_mode)
            if known:
                if link or age_cutoff is None or st.st_mtime <= age_cutoff:
                    debris.append(rel)
                continue
            if link or not _st.S_ISREG(st.st_mode) or rel.lower().endswith(_CHART_FILES):
                continue
            if (is_agent_screenshot(fpath, st.st_mtime, shots)
                    and (age_cutoff is None or st.st_mtime <= age_cutoff)):
                shot_cands.append(rel)
    referenced = _referenced_media(root, shot_cands)
    ref_low = _lower_keys(referenced)
    # §4SS: a picture a task names ("→ results/plot.png") is that task's output
    named_low = (_lower_keys(_named_by_project(store, project_id, root))
                 if shot_cands else set())
    return (debris + [s for s in shot_cands
                      if s.lower() not in ref_low and s.lower() not in named_low],
            referenced)


def _move_out(store, project_id: str, root: Path, rels, *, dry_run: bool = False) -> Dict[str, Any]:
    """§5AT: take ``rels`` out of the project folder — THE removal step of
    every automatic cleaner.

    R2-W3 (decision): what is on the literal debris list (`_is_known_debris`:
    caches, bytecode, runner files, the browser profile, hidden temp files)
    can be made again, so it is UNLINKED, as before §5AT — copying it to the
    trash kept a browser profile with its cookies for 30 days and a model
    cache twice. A link is unlinked too (the link, never its target). The one
    judged item — a screenshot — is MOVED to the host trash (30 days); when it
    cannot be moved it STAYS where it is (`not_moved`). Then the folders this
    emptied are pruned — those only, never a folder that was empty before.
    ``unlinked`` = everything removed for good, ``moved`` = what is in the trash."""
    import time as _time
    out: Dict[str, Any] = {"deleted": [], "moved": [], "unlinked": [], "not_moved": [],
                           "dirs_removed": [], "freed": 0, "trash": ""}
    stamp = _time.strftime("%Y%m%d")
    for rel in rels:
        fpath = root / rel
        try:
            is_link, size = _lsize(root, fpath)           # §4XC r2: pinned, never fpath.stat()
        except (OSError, ValueError):
            continue                                       # gone, or its parent is no longer a real folder
        if dry_run:
            out["deleted"].append(rel)
            out["freed"] += size
            continue
        try:
            _note_swept(fpath)              # §4UM round 2: a cleaner's removal is not the owner's change
            if is_link or _is_known_debris(rel):
                _rm_file(root, fpath)       # §4XC r2: pinned — a link is removed, never followed
                out["unlinked"].append(rel)
            elif _to_project_trash(store, project_id, root, fpath, rel, stamp):
                out["moved"].append(rel)
            else:
                out["not_moved"].append(rel)
                continue
            out["deleted"].append(rel)
            out["freed"] += size
        except (OSError, ValueError) as e:
            logger.debug("workspace cleanup: could not remove %s: %s", fpath, e)
    if out["moved"]:
        # R2-W5: as the owner finds it under the agent's data folder (the briefing shows this field)
        out["trash"] = "/".join(("system", PROJECT_TRASH_DIRNAME, stamp,
                                 re.sub(r"[^0-9A-Za-z_-]", "_", str(project_id))))
    if out["not_moved"]:
        pretty_log(
            "Cleanup",
            f"project {project_id}: {len(out['not_moved'])} file(s) could not be moved to the trash and "
            f"were LEFT IN PLACE ({', '.join(out['not_moved'][:3])})",
            icon=Icons.WARN, level="WARNING")
    if not dry_run:
        tried: Set[str] = set()
        for rel in out["deleted"]:
            parts = rel.split("/")[:-1]
            while parts:
                drel = "/".join(parts)
                if drel in tried or _in_git_tree(drel):
                    break
                tried.add(drel)
                try:
                    # §4XC r2: rmdir relative to the pinned parent's fd — ENOTEMPTY
                    # when it is not empty, ENOTDIR/ELOOP when a link sits there
                    _rmdir_if_empty(root, root / drel)
                except (OSError, ValueError):
                    break
                out["dirs_removed"].append(drel)
                parts.pop()
    return out


def tidy_note(moved: int, trash_folders, freed_bytes: int = 0, not_moved: int = 0, removed: int = 0) -> str:
    """§5AT: the one short line that tells the owner what a cleanup pass did
    with their project folders: how many screenshots it MOVED and the trash
    folder they are in (as found under the agent's data folder), how many
    cache/temp files and links it deleted (``removed``), and what it could not move."""
    parts = []
    if moved:
        where = ", ".join(f"{t}/" for t in (trash_folders or ()))
        parts.append(f"moved {int(moved)} screenshot(s) to the trash {where} "
                     f"(kept {PROJECT_TRASH_KEEP_DAYS} days)")
    if removed:
        parts.append(f"deleted {int(removed)} cache or temp file(s)")
    line = " and ".join(parts) if parts else "moved nothing"
    if parts and freed_bytes >= 1024:
        line += f", {int(freed_bytes) / 1024:,.0f} KB"
    if not_moved:
        line += f"; {int(not_moved)} could not be moved and were left in place"
    return line


def cleanup_activity_line(summary: Dict[str, Any]) -> str:
    """R2-W5: the activity-record line of ONE cleaner's summary ('' when it did
    nothing worth a record) — the DONE sweep writes the same record the idle tidy does."""
    moved, deleted = summary.get("moved") or [], summary.get("deleted") or []
    stuck = summary.get("not_moved") or []
    if not deleted and not stuck:
        return ""
    return tidy_note(len(moved), [str(summary["trash"]).rsplit("/", 1)[0]] if summary.get("trash") else [],
                     int(summary.get("freed_bytes") or 0), len(stuck), len(deleted) - len(moved))


def record_finished_cleanup(activity_log, project_id: str, summary: Dict[str, Any]) -> None:
    """The DONE sweep's activity record (`main._on_project_done`). Never raises: closing a project must not
    fail over it. A probe that finishes its own project writes nothing in the owner's record (R3-W6)."""
    try:
        from ..utils.logging import request_kind
        line = cleanup_activity_line(summary)
        if line and activity_log is not None and request_kind() != "probe":
            activity_log.record("workspace_tidy", f"project {project_id} finished: {line}")
    except Exception:  # noqa: BLE001
        logger.warning("project %s: the clean-up's activity record was not written", project_id, exc_info=True)


def _record_removal(store, project_id: str, summary: Dict[str, Any], out: Dict[str, Any],
                    event_type: str, label: str, *, dry_run: bool = False) -> None:
    """§5AT: what every cleaner leaves behind after `_move_out` — the log
    line, the removal mark, the file map without the moved files, and ONE
    project event whose first two fields are the count and the trash folder
    (the briefing's RECENT EVENTS shows the first two fields of an event, so
    the owner can ask "what did the cleanup move?" and get the folder)."""
    deleted = out["deleted"]
    stuck = out["not_moved"]
    if stuck and not out["moved"]:            # (a dry run asks no trash: nothing is ever stuck)
        # R2-W5: every file the trash was asked to take is still in the folder — that is not "ok"
        summary["status"] = f"trash refused: {len(stuck)} file(s) left in place"
    if not deleted and not out["dirs_removed"] and not stuck:
        return
    if deleted:
        pretty_log(
            label,
            f"project {project_id}: " + (
                f"would remove {len(deleted)} file(s)" if dry_run else
                " and ".join(
                    ([f"moved {len(out['moved'])} screenshot(s) to the trash {out['trash']}"] if out["moved"] else [])
                    + ([f"deleted {len(out['unlinked'])} cache or temp file(s)"] if out["unlinked"] else [])))
            + f" ({out['freed']:,} bytes)",
            icon=Icons.CUT)
    if deleted:
        _mark_removal(store, project_id, deleted, dry_run=dry_run)
    if dry_run or not (deleted or stuck):
        return
    try:
        # the briefing shows the FIRST TWO fields, each cut at 40 characters: the count and the trash's day
        # folder as the owner finds it (R2-W5: it lacked `system/`; the files are in `<that>/<project id>/`,
        # the full folder is `trash_folder`) — or, when the trash took nothing, the count and how many stayed
        store.log_event(project_id, None, event_type, {
            "moved_to_trash": len(out["moved"]),
            **({"left_in_place": len(stuck)} if stuck and not out["moved"] else {}),
            "trash": out["trash"].rsplit("/", 1)[0], "trash_folder": out["trash"],
            "keep_days": PROJECT_TRASH_KEEP_DAYS,
            "moved": out["moved"][:200], "unlinked": out["unlinked"][:50],
            **({"not_moved": stuck[:50]} if stuck else {}),
            "freed_bytes": out["freed"]})
    except Exception:  # noqa: BLE001
        logger.warning("%s: event not recorded", event_type, exc_info=True)
    if not deleted:
        return
    try:
        # m2: the file map went on listing a file the cleaner had moved away
        # (a deliverable's row is in the keep-set, so it is never among these)
        # the store's one rule for "a clean-up removed these" (case, really gone, never a deliverable's row;
        # it re-renders the map itself); the older method for a store that predates it
        _fr = getattr(store, "forget_removed_files", None)
        if callable(_fr):
            _fr(project_id, deleted)
        else:
            _fm = getattr(store, "forget_manifest_files", None)
            if callable(_fm) and _fm(project_id, deleted):
                store.render_project_map(project_id)
    except Exception:  # noqa: BLE001
        logger.debug("file map not updated after a cleanup of %s", project_id, exc_info=True)


#: §4SU Phase 0: where the DONE sweep moves files — the HOST system dir
#: (``<memory_dir>/../project_trash/<YYYYMMDD>/<project>/<rel>``), never the
#: sandbox; day folders older than this are purged
PROJECT_TRASH_DIRNAME = "project_trash"
PROJECT_TRASH_KEEP_DAYS = 30


def _outer(root) -> Path:
    """§4XC r2: the OUTER sandbox root every action below is walked from (a
    project dir is ``<root>/projects/<id>``)."""
    from ..utils.host_paths import sandbox_boundary
    return sandbox_boundary(root)


def _lsize(root, fpath) -> tuple:
    """``(is_link, size)`` of a workspace entry, parents walked with O_NOFOLLOW
    (never ``fpath.stat()`` — a parent swapped for a link was followed)."""
    import stat as _st
    from ..utils.host_paths import lstat_under
    st = lstat_under(_outer(root), fpath)
    link = _st.S_ISLNK(st.st_mode)
    return link, (0 if link else st.st_size)


def _rm_file(root, fpath) -> None:
    """Unlink one workspace entry through a pinned parent (a link is removed,
    never followed; a directory is refused)."""
    from ..utils.host_paths import unlink_under
    unlink_under(_outer(root), fpath)


def _rmdir_if_empty(root, d) -> bool:
    """Remove an EMPTY directory through a pinned parent (``rmdir`` relative to
    the parent's fd: a link there is ENOTDIR, a non-empty dir ENOTEMPTY)."""
    from ..utils.host_paths import pinned_parent
    with pinned_parent(_outer(root), d) as (dfd, name):
        os.rmdir(name, dir_fd=dfd)
    return True


def _walk(root, *, topdown: bool = True):
    """§4XC r2: `os.walk(root)` without a path in sight — the project folder is
    opened through the pinned walk from the outer root and listed with
    ``host_paths.walk_fd`` relative to dir fds (§4XC r2 D: each folder opened
    O_DIRECTORY|O_NOFOLLOW|O_NONBLOCK — a folder swapped for a link or a FIFO
    mid-walk is skipped, never followed or waited on; ``os.fwalk`` opened
    sub-folders with a plain O_RDONLY, which a link to a FIFO wedged). Yields ``(dirpath, dirnames, filenames)`` spelled
    under ``root`` as os.walk did. Nothing (no error) when the folder is gone
    or refused."""
    from ..utils.host_paths import pinned_parent
    root = Path(root)
    base = _outer(root)
    if base == root.resolve():               # not a project scope: it is its own outer root — walk from its parent
        base = base.parent
    try:
        ctx = pinned_parent(base, root)
        dfd, name = ctx.__enter__()
    except (OSError, ValueError):
        return
    try:
        from ..utils.host_paths import walk_fd             # §4XC r2 D: never os.fwalk (plain-open subfolders)
        for dirpath, dirnames, filenames, _fd in walk_fd(name, dfd, topdown=topdown):
            rel = dirpath[len(name):].lstrip("/")
            yield (str(root / rel) if rel else str(root)), dirnames, filenames
    finally:
        ctx.__exit__(None, None, None)


def project_trash_dir(store) -> Optional[Path]:
    md = getattr(store, "memory_dir", None)
    return (Path(md).parent / PROJECT_TRASH_DIRNAME) if md else None


def _note_swept(fpath) -> None:
    try:
        from ..memory.projects import note_system_path
        note_system_path(fpath)
    except Exception:  # noqa: BLE001
        pass


def _to_project_trash(store, project_id: str, root: Path, fpath: Path, rel: str, stamp: str) -> bool:
    """Move one regular workspace file to the host project trash; False when
    it could not be moved — the caller then LEAVES IT IN PLACE (§5AT m5: it
    used to delete it, so an unwritable trash meant a permanent delete).

    §4XC r2: the source is OPENED through the pinned walk from the outer root
    (a link or a parent swapped for one is refused, a FIFO cannot wedge it),
    copied into the host trash (a host folder the agent owns), then unlinked
    through the same pinned walk — never `shutil.move` by path."""
    trash = project_trash_dir(store)
    if trash is None:
        return False
    from ..utils.host_paths import open_regular_under, unlink_under
    fd = None
    dest = None
    made = False
    try:
        if trash.is_symlink():
            return False
        fd = open_regular_under(_outer(root), fpath)
        dest = trash / stamp / re.sub(r"[^0-9A-Za-z_-]", "_", str(project_id)) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        n = 1
        while os.path.lexists(str(dest)):
            n += 1
            dest = dest.with_name(f"{Path(rel).stem}.{n}{Path(rel).suffix}")
        with os.fdopen(fd, "rb") as src:
            fd = None
            with open(str(dest), "xb") as out:
                made = True                    # this call created `dest` (never an earlier day's copy)
                shutil.copyfileobj(src, out, 1024 * 1024)
        unlink_under(_outer(root), fpath)
        return True
    except (OSError, ValueError, shutil.Error) as e:
        if fd is not None:
            os.close(fd)
        if made:
            try:                               # the file stays in the folder: no half copy of it in the trash
                os.unlink(str(dest))
            except OSError:
                pass
        d = dest.parent if dest is not None else None
        while d is not None and d != trash and trash in d.parents:
            try:                               # R2-W7: nor the empty folders made for it
                os.rmdir(str(d))
            except OSError:
                break
            d = d.parent
        logger.warning("workspace cleanup: could not move %s to the trash (left in place): %s", rel, e)
        return False


def purge_project_trash(store, now: Optional[float] = None) -> int:
    """Delete project-trash day folders older than PROJECT_TRASH_KEEP_DAYS
    (a symlinked trash or day folder is never followed)."""
    import shutil
    import time as _time
    trash = project_trash_dir(store)
    if trash is None or trash.is_symlink() or not trash.is_dir():
        return 0
    now = _time.time() if now is None else now
    n = 0
    for d in trash.iterdir():
        if d.is_symlink() or not d.is_dir() or not re.fullmatch(r"\d{8}", d.name):
            continue
        try:
            day = _time.mktime(_time.strptime(d.name, "%Y%m%d"))
        except ValueError:
            continue
        if now - day > (PROJECT_TRASH_KEEP_DAYS + 1) * 86400:
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n


# ── recurring tidy (2026-07-18) ─────────────────────────────────────────
#
# The DONE sweep above fires exactly once, on the transition. But work on
# a project doesn't stop at DONE: verification and post-completion
# debugging keep producing screenshots and helper scripts, and those land
# AFTER the sweep — so they accumulate until the operator deletes them by
# hand. Live case: the game project rolled DONE at 21:41 and had SIX
# unswept screenshots by the next morning (debug_start.png at 21:55
# through screenshot.png at 08:13). The tidy pass below is the recurring
# counterpart: safe to run on ANY project in ANY status, repeatedly.
#
# §5AT: it removes exactly what the DONE sweep removes (`_removable`), with
# an age gate — the tidy runs on ACTIVE projects, so even a cache or a temp
# file gets its grace period — and a screenshot is MOVED to the 30-day
# trash like the sweep's (round 2: the debris list itself is deleted, it can
# be made again). Its list used to be wider than the sweep's in one way that
# mattered: every unregistered picture older than a day was unlinked,
# uploaded ones included. The `.git/` subtree is never touched at all
# (`_in_git_tree`).

#: picture suffixes: a NESTED picture counts as named by a task only when the
#: task gives its path (`_named_by_project`).
#: §4XZ: a chart the `chart` tool drew for a reply (tools/chart.py). A saved conversation shows it for as long as the
#: conversation exists, so it is never a stray screenshot.
_CHART_PICTURE = ".chart.png"
_CHART_FILES = (_CHART_PICTURE, ".chart.json")

_MEDIA_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff",
}

#: how old (hours) a removable entry must be before the idle tidy moves it.
#: In-flight verification screenshots stay put.
TIDY_MIN_AGE_HOURS = 24.0

#: Bound on how much source text the referenced-media check will read per
#: file.
#:
#: ⚠ RAISED FROM 512 KB IN §4GK ROUND 5. The old bound was chosen as "plenty
#: for any real index.html/css", which is true of hand-written sources and
#: false of the build output that sits beside them — a bundled `app.js`, a
#: sprite sheet manifest, a minified vendor file. Once round 5 made an
#: over-cap file inconclusive rather than silently half-scanned, a single
#: 600 KB bundle disabled the media tidy for that workspace permanently. The
#: work this cap was protecting against is a substring search for a handful
#: of basenames — microseconds per megabyte, no parsing — so the cap only
#: ever needed to stop a pathological file, not an ordinary bundle.
_REFERENCE_SCAN_MAX_BYTES = 8 * 1024 * 1024

#: One chunk of the streamed basename scan (§4GK round 6).
_REFERENCE_SCAN_CHUNK_BYTES = 1 * 1024 * 1024


def _scan_for_basenames(fpath: Path, basenames: Dict[str, str],
                        already: Set[str], max_bytes: int = 0) -> Set[str]:
    """Which of ``basenames`` appear anywhere in ``fpath``.

    Streamed in bounded chunks so a large bundle is answered COMPLETELY
    rather than partly (§4GK round 6). A basename split across a chunk
    boundary is caught by carrying an overlap of the longest name.
    Raises the same `OSError`/`ValueError` the caller already handles.
    """
    wanted = {rel: name.lower() for rel, name in basenames.items()
              if rel not in already}
    if not wanted:
        return set()
    # ⚠ THE OVERLAP IS IN BYTES, BECAUSE THE BOUNDARY IS (§4GK round 7). The
    # first version took `overlap` in CHARACTERS from decoded text while the
    # chunk boundary is a BYTE offset — so a non-ASCII basename straddling it
    # was mangled by `errors="replace"` in BOTH windows and found in neither.
    # Measured through the real scan on this box (a Greek locale, so the case
    # is not exotic): `εικόνα.png`, referenced at the 1 MB boundary, came back
    # unreferenced — and the caller turns that straight into `to_delete`,
    # which is the false DELETE this function's own contract forbids. Reading
    # the overlap back as BYTES makes the seam decode as one piece.
    overlap = max(len(n.encode("utf-8")) for n in wanted.values())
    found: Set[str] = set()
    from ..tools.file_system import read_text_nofollow
    from ..utils.host_paths import stat_agent_path   # §4XC E: pinned lstat
    size = stat_agent_path(fpath).st_size
    if max_bytes:
        size = min(size, int(max_bytes))        # R2-W1: the bounded check reads a head only
    pos = 0
    while pos < size and wanted:
        # Step back by the overlap in BYTES and re-read that seam, rather than
        # carrying decoded characters across a boundary that split a codepoint.
        _start = pos if pos == 0 else max(0, pos - overlap)
        chunk = read_text_nofollow(fpath, errors="replace",
                                   max_bytes=min(_REFERENCE_SCAN_CHUNK_BYTES, size - pos)
                                   + (pos - _start),
                                   offset=_start)
        if not chunk:
            break
        pos += _REFERENCE_SCAN_CHUNK_BYTES
        hay = chunk.lower()
        for rel, name in list(wanted.items()):
            if name in hay:
                found.add(rel)
                wanted.pop(rel, None)
    return found


def _referenced_media(root: Path, media_rels: List[str]) -> Set[str]:
    """Return the subset of ``media_rels`` whose BASENAME appears in any
    source-like file of the project — i.e. media that is an asset the
    build points at (sprite sheet, texture, favicon), not a stray
    screenshot. Basename matching is deliberately loose: a false KEEP
    costs a few kilobytes, a false DELETE breaks the build."""
    if not media_rels:
        return set()
    basenames = {rel: rel.split("/")[-1] for rel in media_rels}
    hit: Set[str] = set()
    # ⚠ AN INCOMPLETE SCAN MUST NOT AUTHORISE A DELETE (§4GK round 4). Every
    # source-like file this loop cannot read — unreadable, a symlink the
    # hardened reader refuses, or over the size cap — used to be skipped
    # silently, and its references vanished with it. The caller turns "not in
    # the returned set" straight into `to_delete`, so one unreadable
    # `index.html` was enough to delete the assets it points at. This
    # function's own contract is that a false KEEP costs kilobytes and a
    # false DELETE breaks the build, so an unscanned file makes the answer
    # inconclusive and everything is kept.
    unscanned: List[str] = []
    #: Source files the scan could not read at all. Their silence is not
    #: evidence, so an unmatched candidate is kept when any exist.
    partial: List[str] = []          # kept for the report shape; no longer filled
    for dirpath, _dirnames, filenames in _walk(root, topdown=True):
        # R2-W2: a package's README that shows `screenshot.png` is not this project naming its picture
        _dirnames[:] = [d for d in _dirnames if not _not_ours(d)]
        base = Path(dirpath)
        for fname in filenames:
            fpath = base / fname
            try:
                rel = fpath.relative_to(root).as_posix()
            except ValueError:
                continue
            if not _is_source_like(rel):
                continue
            try:
                # §4GJ round 3: the `is_symlink()` pre-check left a
                # check-then-read window on a tree the model can rewrite.
                # `read_text_nofollow` makes the refusal part of the open —
                # the streaming scan below opens it that way per chunk.
                # ⚠ SCANNED WHOLE, IN BOUNDED CHUNKS (§4GK round 6).
                #
                # Round 4 refused any file over the cap, which made the answer
                # inconclusive and permanently disabled the media tidy for any
                # workspace holding one ordinary bundle. Round 5 scanned the
                # HEAD instead — better, but an unmatched candidate still fell
                # back to keep-everything, so the tidy still could not DELETE
                # anything in such a workspace. Both were fighting a cap that
                # never needed to exist here: the question is "does any source
                # file MENTION this basename", which is a substring search, not
                # a parse. Streaming it costs one chunk of memory and answers
                # completely, so there is no partial state left to reason about.
                #
                # The overlap carries the longest basename across a chunk
                # boundary, so a name split by the read is still found.
                _hits_here = _scan_for_basenames(fpath, basenames, hit)
                if _hits_here:
                    hit.update(_hits_here)
                continue
            except (OSError, ValueError):
                # §5AT m6: a LINK that is named like a source file (`hosts.txt`
                # → /etc/hosts) is refused by the no-follow read — and that
                # refusal made the scan "incomplete" on every pass, so one link
                # switched the screenshot tidy off for good. A link is not a
                # file of this project: what it points at is either inside the
                # tree (and scanned as itself) or not the project's. Anything
                # else that cannot be read still makes the answer inconclusive.
                try:
                    if _lsize(root, fpath)[0]:
                        continue
                except (OSError, ValueError):
                    pass
                unscanned.append(rel)
                continue
            # (The CASE-INSENSITIVE match of §4AT-D — an `index.html` writing
            # `src="assets/hero.png"` against a disk file `assets/Hero.png`
            # found no reference and the asset was deleted — now lives in
            # `_scan_for_basenames`, which lowercases both the needle and every
            # chunk. The inline loop that used to do it here became dead code
            # after the streaming rewrite and referenced a name that no longer
            # exists; the lint gate caught it, §4GK round 6.)
        if len(hit) == len(basenames):
            break
    _unmatched = [m for m in media_rels if m not in hit]
    if (unscanned or partial) and _unmatched:
        # Only inconclusive about the candidates NOTHING matched: a file that
        # was matched is referenced whatever the unread tail says.
        _why = []
        if unscanned:
            _why.append(f"{len(unscanned)} unreadable ({', '.join(unscanned[:3])})")
        if partial:
            _why.append(f"{len(partial)} read only to the {_REFERENCE_SCAN_MAX_BYTES // (1024 * 1024)} MB "
                        f"cap ({', '.join(partial[:3])})")
        pretty_log(
            "Workspace Tidy",
            f"referenced-media scan is INCOMPLETE — {'; '.join(_why)} — so "
            f"{len(_unmatched)} unmatched candidate(s) are KEPT this pass "
            "rather than deleted on an answer the scan could not give.",
            level="WARNING", icon=Icons.WARN)
        return set(media_rels)
    return hit


def tidy_project_workspace(store, project_id: str, *,
                           min_age_hours: float = TIDY_MIN_AGE_HOURS,
                           dry_run: bool = False) -> Dict[str, Any]:
    """Recurring, status-agnostic tidy for one project workspace.

    Takes away exactly what ``_removable`` lists — known debris and the
    agent's own unreferenced screenshots — and only when older than
    ``min_age_hours``. A screenshot is MOVED to the 30-day host trash, debris
    is deleted (``_move_out``). Logs one ``workspace_tidy`` project event
    naming the trash folder and the count. Returns the same summary shape as
    ``sweep_project_workspace``; never raises."""
    import time as _time

    summary: Dict[str, Any] = {
        "project_id": project_id, "status": "ok",
        "deleted": [], "kept": [], "dirs_removed": [], "freed_bytes": 0,
        "moved": [], "not_moved": [], "trash": "",
    }
    if not dry_run:
        _purge_quietly(store)               # R2-W6: every real pass, not only one that moved something
    root, _why = _cleanable_root(store, project_id)
    if root is None:
        summary["status"] = _why
        return summary
    keep = _keep_set(store, project_id)
    if keep is None:
        # fail-safe, same contract as the sweep: unreadable keep-set ⇒
        # remove nothing.
        summary["status"] = "skipped: artifact read failed"
        return summary

    age_cutoff = _time.time() - max(0.0, float(min_age_hours)) * 3600.0
    to_remove, referenced = _removable(store, project_id, root, keep, age_cutoff=age_cutoff)
    out = _move_out(store, project_id, root, to_remove, dry_run=dry_run)
    summary.update(deleted=out["deleted"], moved=out["moved"], not_moved=out["not_moved"],
                   dirs_removed=out["dirs_removed"], freed_bytes=out["freed"], trash=out["trash"],
                   kept_referenced=sorted(referenced))
    _record_removal(store, project_id, summary, out, "workspace_tidy", "Workspace Tidy", dry_run=dry_run)
    return summary
