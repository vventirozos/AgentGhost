"""LLM-facing tool surface for long-term projects.

One consolidated tool (`manage_projects`) with an action dispatch,
matching the pattern used by `manage_tasks`, `knowledge_base`, and
`file_system`. The handler operates against a ``ProjectStore`` that
lives on ``context.project_store`` and mutates ``context.current_project_id``
as a side effect of ``switch`` / ``create`` / ``exit``.

Actions:
    create / list / get / switch / exit / update / delete / resume
    task_add / task_update / task_decompose / task_next / task_list
    artifact_add / event_log / promote_from_context
"""

import asyncio
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..memory.projects import (ProjectStore, ProjectKind, ProjectStatus,
                               _constraint_list)
from ..core.planning import ProjectPlan, TaskStatus, DependencyType
from ..utils.constraints import extract_constraints
from ..utils.logging import Icons, pretty_log

logger = logging.getLogger("GhostAgent")

# Duplicate-create policy: as long as a non-ARCHIVED project with
# the same title exists, refuse to create a new one and reuse the
# existing id instead. The previous time-windowed policy (5 minutes)
# expired on long-running projects — the agent loops over `create`
# whenever it re-reads the original user prompt, and after the window
# elapsed it actually succeeded in spawning a duplicate, leaving the
# model split between two projects. Existence-based has no such
# expiry. A user who genuinely wants a fresh project with the same
# title must archive the old one first (`update` action,
# status="ARCHIVED"). The constant is kept for tests that simulate
# the "no guard" case by patching it to None.
_DUPLICATE_CREATE_WINDOW_SECONDS = None  # None == always reuse

#: How long a duplicate-create attempt keeps counting toward "you are in a
#: LOOP". A loop is a BURST — the model re-issuing the same create inside
#: one turn or a few minutes. The counter used to be a LIFETIME total on
#: the project record with nothing that ever cleared it, so a project that
#: hit three duplicates once kept the alarmed "STOP. This is retry #N"
#: instruction and its operator WARNING for every duplicate create it ever
#: saw again, months later (§4FP: arm-on-N with no disarm path).
_DUPLICATE_CREATE_LOOP_WINDOW_SECONDS = 600.0


_ACTIONS = {
    # project-level
    "create", "list", "get", "switch", "exit", "update", "delete",
    "archive", "resume", "status", "budget",
    # §4UM: the owner's change log
    "changes",
    # task-level
    "task_add", "task_update", "task_decompose", "task_next", "task_list",
    # artifacts / events / durable working memory
    "artifact_add", "artifact_list", "event_log", "ledger", "config",
    # per-file manifest + per-file action history (2026-07-24)
    "describe_file", "file_history", "unregister_file",
    # human-attested release + versioning (2026-07-25)
    "release", "create_version", "unrelease", "verify_release",
    # task removal (round 3 — store.delete_task existed unexposed)
    "task_delete",
    # constraint lifecycle (2026-08-01 — stale-constraint incident)
    "constraint_retire",
    # cross-project features (2026-07-25 final round)
    "search", "set_dependency", "clone",
    # workspace hygiene
    "cleanup",
    # idle-advance opt-in, owner-controlled (§4LQ)
    "autopilot",
    # inbox promotion (suggestion-accepted path)
    "promote_from_context",
    # self-advancing loop
    "autoadvance",
    # §4SU Phase 4: a new plan that keeps the finished work and the research
    "replan",
    # auto-research
    "research", "research_list",
}


def _err(msg: str, reason_code: str = "manage_projects_refused"):
    """A manage_projects refusal — and it says so.

    Its sibling `_ok` declares; this returned a bare `f"ERROR: {msg}"` that
    coerced to FAILED, so 15 live argument/lookup refusals (one of which
    literally reads "NOTHING was deleted") armed the pre-flight guard against
    a corrected re-issue that keys identically on tool+target+op.
    """
    from .outcome import ToolOutcome
    return ToolOutcome.rejected(f"ERROR: {msg}", reason_code=reason_code)


#: §4UR-w: the reason code of a who-may-act wall (outcome.WHO_MAY_ACT_REASONS)
_WALL = "who_may_act"


# Cap on what the constraint judgment gate reads per task (it is one blocking
# LLM call on the user's turn). The gate itself re-truncates; this just keeps
# the read cheap.
_TASK_FILE_MAX_CHARS = 20000
#: §4XC r2: bytes read per task file (the first _TASK_FILE_MAX_CHARS characters fit in it at any UTF-8 width)
_TASK_FILE_READ_CAP = 256 * 1024


def _files_for_task(store, project_id: str, task_id: str,
                    deliverables=None) -> Dict[str, str]:
    """``{rel_path: content}`` for the files THIS task produced — the only
    correct input to the constraint judgment gate.

    Sources, in order: the ``deliverables=[...]`` passed to this very
    ``task_update`` call, then the file artifacts already registered against
    the task. Returns ``{}`` when the task has no attributable files, which
    the caller treats as "skip the judgment gate" — auditing files that some
    OTHER task wrote is precisely the deadlock this replaced (see the call
    site). Never raises.
    """
    rels: List[str] = []
    for rel in (deliverables or []):
        rel = str(rel or "").strip().replace("\\", "/").lstrip("./")
        if rel and rel not in rels:
            rels.append(rel)
    try:
        for art in store.list_artifacts(task_id=task_id) or []:
            if (art.get("kind") or "") != "file":
                continue
            rel = str(art.get("payload") or "").strip().replace("\\", "/")
            rel = rel.lstrip("./")
            if rel and rel not in rels:
                rels.append(rel)
    except Exception:
        logger.debug("artifact lookup failed for task %s", task_id,
                     exc_info=True)

    root = getattr(store, "sandbox_root", None)
    pid = str(project_id or "").strip().lower()
    if not root or not pid or not rels:
        return {}
    # §4WI review: a probe transcript on the task is a model's raw answers, not work the constraints judge
    # (and "fix the file" would break it as a transcript)
    # (2nd reader: only while the file still IS the transcript — work written over its path is judged)
    try:
        from ..core.experiment_gate import intact_transcript_paths
        _raw = set(intact_transcript_paths(store, pid))
    except Exception:  # noqa: BLE001
        _raw = set()
    rels = [r for r in rels if r not in _raw]
    proj = Path(root) / "projects" / pid
    out: Dict[str, str] = {}
    from ..utils.host_paths import read_in_sandbox, rel_parts_under
    for rel in rels[:8]:
        try:
            # §4XC r2: a registered path is model-supplied text — judged
            # LEXICALLY (no `..`, no absolute escape: `rel_parts_under`), then
            # ONE capped read through the pinned walk from the OUTER root (a
            # parent swapped for a link, a FIFO or /dev/zero at the name are
            # refused, never followed or read without end). Never `.resolve()`
            # then `read_text` by path.
            target = proj / rel
            rel_parts_under(proj, target)
            raw = read_in_sandbox(proj, target, _TASK_FILE_READ_CAP)
            out[rel] = raw.decode("utf-8", errors="replace")[:_TASK_FILE_MAX_CHARS]
        except Exception:
            continue
    return out


# A recorded task failure that a LIVE mechanical check can re-test. When a
# FAILED task's failure_reason carries one of these markers, a DONE attempt
# re-runs the syntax check on the referenced file(s) NOW instead of trusting
# the stored verdict: the 2026-08-01 Mini AI incident wedged on exactly this —
# the agent rewrote core.py to a clean state (py_compile exit 0, ran, learned
# XOR) but the task kept its autoadvance-era "does NOT parse" evidence and
# the model burned the rest of the request arguing with a stale ledger.
_PARSE_FAILURE_MARKERS = ("does not parse", "syntax check failed",
                          "syntaxerror", "py_compile")
# No space in the path class: with one, the leftmost match bridged whole
# phrases ("py_compile failed for core.py" matched as ONE candidate that
# is_file() rejects, consuming the real filename) and the recheck went
# silently inert on realistic failure texts. Space-bearing filenames just
# don't match — fail-safe (recheck inapplicable), never wrongly-closing.
_PARSE_RECHECK_PATH_RE = re.compile(
    r"(?<![\w./-])([\w][\w./-]{0,80}?\.(?:py|js|mjs|cjs|json|html?|htm))\b",
    re.IGNORECASE)


def _parse_failure_candidates(store, project_id: str, task_id: str,
                              failure_reason: str,
                              deliverables=None) -> List[Path]:
    """Absolute, containment-checked paths of the checkable files a
    parse-shaped failure_reason refers to. Sources: paths named in the
    failure text itself, the task's registered file artifacts, and the
    deliverables passed to this call. Only files that exist are returned."""
    rels: List[str] = []
    for m in _PARSE_RECHECK_PATH_RE.finditer(failure_reason or ""):
        rel = m.group(1).strip().replace("\\", "/").lstrip("./")
        if rel and rel not in rels:
            rels.append(rel)
    for rel in (deliverables or []):
        rel = str(rel or "").strip().replace("\\", "/").lstrip("./")
        if rel and rel not in rels:
            rels.append(rel)
    try:
        for art in store.list_artifacts(task_id=task_id) or []:
            if (art.get("kind") or "") != "file":
                continue
            rel = str(art.get("payload") or "").strip().replace("\\", "/")
            rel = rel.lstrip("./")
            if rel and rel not in rels:
                rels.append(rel)
    except Exception:
        logger.debug("artifact lookup failed for %s", task_id, exc_info=True)
    root = getattr(store, "sandbox_root", None)
    pid = str(project_id or "").strip().lower()
    if not root or not pid:
        return []
    base = (Path(root) / "projects" / pid).resolve()
    out: List[Path] = []
    for rel in rels[:8]:
        try:
            p = (base / rel).resolve()
            if not str(p).startswith(str(base) + os.sep):
                continue
            if p.is_file():
                out.append(p)
        except Exception:
            continue
    return out


async def _recheck_stale_parse_failure(store, project_id: str, task_id: str,
                                       failure_reason: str,
                                       deliverables=None):
    """Re-test a parse-shaped task failure against the CURRENT files.

    Returns ``(verdict, detail)``:
      * ``(None, "")``  — not applicable (failure isn't parse-shaped, or no
        referenced file exists to check); callers change nothing.
      * ``(True, evidence)`` — every referenced file NOW passes the same
        syntax check that failed it; ``evidence`` is usable result text and
        the stored failure evidence is stale.
      * ``(False, diagnostic)`` — a file STILL fails; ``diagnostic`` names
        the current error (never the stale one).
    Never raises.
    """
    low = (failure_reason or "").lower()
    if not any(marker in low for marker in _PARSE_FAILURE_MARKERS):
        return None, ""
    try:
        paths = _parse_failure_candidates(store, project_id, task_id,
                                          failure_reason, deliverables)
    except Exception:
        logger.debug("parse-recheck candidate scan failed", exc_info=True)
        return None, ""
    if not paths:
        return None, ""
    from .file_system import _syntax_feedback, _find_node
    # Count a file as "checked" ONLY when the checker can actually verify
    # its type: _syntax_feedback returns "" for clean AND for uncheckable
    # (unknown extension, node binary absent, read error) — treating those
    # as passes would MANUFACTURE pass evidence and force-close a still-
    # broken task (review finding, 2026-08-01). .py/.json verify
    # in-process; .js/.html need a node binary.
    checkable = {".py", ".json"}
    if _find_node():
        checkable |= {".js", ".mjs", ".cjs", ".html", ".htm"}
    checked: List[str] = []
    for p in paths:
        if p.suffix.lower() not in checkable:
            continue
        try:
            diag = await _syntax_feedback(p, p.name)
        except Exception:
            logger.debug("live syntax re-check failed for %s", p,
                         exc_info=True)
            continue
        if diag:
            return False, (f"{p.name} STILL fails the live syntax check: "
                           + " ".join(diag.split())[:300])
        checked.append(p.name)
    if not checked:
        return None, ""
    return True, (f"live syntax re-check: {', '.join(checked)} parse(s) "
                  f"cleanly now — the recorded parse-failure evidence was "
                  f"stale and has been superseded")


def _ok(payload: Any) -> "ToolOutcome":
    """A manage_projects SUCCESS — and it says so.

    The text is unchanged; the status is what is new. These payloads embed
    the project ledger, and a stored `autoadvance_failed` event quotes the
    failing tool's `--- EXECUTION RESULT --- EXIT CODE: 1` verbatim. The
    dispatch loop's banner rule found that quote and booked the READ as a
    failed shell command: 4 live rows, all successes, reported to the model
    under the AUTHORITATIVE multi-step banner and recorded as metacog
    incompetence. Position cannot tell a quoted banner from an envelope
    (JSON is one line), so the producer says it instead.
    """
    from .outcome import ToolOutcome
    # ⚠ A payload that reports its OWN refusal is not a success. `task_update`
    # returns `updated: []` with `gated_constraints` when a constraint holds
    # every task at non-DONE — nothing landed, and a declared ok silences the
    # sniffer that would otherwise have caught it.
    if isinstance(payload, dict):
        # §4LP: EVERY refusal kind, not just the constraint hold — the
        # visual-artifact gate, the live re-check, the constraint audit and
        # unknown task ids also came back `ok` with `updated: []`
        # §4SU Phase 4: every gate refusal now lands in `refused` (the legacy
        # per-gate keys were removed)
        _held = any(payload.get(k) for k in ("refused", "missing"))
        _nothing = (payload.get("updated") == []
                    or payload.get("count") == 0)
        if _held and _nothing:
            import json as _j
            return ToolOutcome.rejected(
                _j.dumps(payload, default=str),
                reason_code="task_update_held_by_constraint")
    if isinstance(payload, str):
        return ToolOutcome.ok(payload)
    try:
        return ToolOutcome.ok(json.dumps(payload, default=str))
    except Exception:
        return ToolOutcome.ok(str(payload))


async def _not_found_with_recall(context, term) -> str:
    """A `get` miss that tries memory before giving up (§4C routing fix).

    Returns a non-striking `_ok` payload when recall finds related facts —
    the model should answer FROM them, not retry project lookups; falls
    back to a plain `_err` with a `recall` redirect when memory is empty
    or unavailable."""
    base = f"No tracked project matches {str(term)!r}."
    vm = getattr(context, "memory_system", None)
    search = getattr(vm, "search_advanced", None) if vm is not None else None
    hits = []
    # KB review 10-30 r2: the same walls as recall — this probe printed the
    # owner's facts into a public channel reply
    try:
        from ..utils.logging import reply_is_public, requester_is_member
        from ..memory.request_text import mostly_non_latin
        if reply_is_public() or requester_is_member() or mostly_non_latin(str(term)):
            search = None
    except Exception:  # noqa: BLE001 — unknown requester: no memory probe
        search = None
    if callable(search):
        try:
            # record_retrievals=False: this is a lookup-miss probe, not a
            # real retrieval — the default bumped prune-survival stats on
            # 3 arbitrary nearby rows (including hits discarded by the
            # 1.15 gate below) on every project-name miss.
            from ..memory.vector import AMBIENT_EXCLUDED_TYPES as _EXCL
            # KB review 10-30: no type scope — a manual chunk or the owner's
            # dog_name row answered "xyzzy-42" as a "related fact"
            raw = await asyncio.to_thread(
                search, str(term), 3, where={"type": {"$nin": list(_EXCL) + ["identity"]}},
                record_retrievals=False)
            for h in raw or []:
                if not isinstance(h, dict) or not h.get("text"):
                    continue
                try:
                    score = float(h.get("score", 9.0))
                except (TypeError, ValueError):
                    continue
                from .memory import RECALL_HIGH_D
                # KB review 10-30: tool_recall's HIGH band (cosine distance) —
                # the old `< 1.15` was an L2-era MEDIUM band that admitted
                # every row (random names measured 0.37–0.43)
                from ..memory.conversation_notes import expired
                _meta = h.get("metadata") or {}
                if score < RECALL_HIGH_D and not _meta.get("superseded") and not expired(_meta):    # §5CG: what holds now
                    hits.append(str(h["text"])[:200])
        except Exception:
            hits = []
    if hits:
        return _ok({
            "project": None,
            "note": base + (" However, MEMORY RECALL found related facts — "
                            "answer from these instead of giving up:"),
            "memory_recall": hits[:3],
        })
    return _err(base + " If this is a question about a topic rather than a "
                       "tracked project, use the `recall` tool.")


def _no_active_project(store) -> str:
    """Non-error response for a READ action (get / task_list / task_next) invoked
    with no resolvable project.

    Returns the project list + a switch hint instead of an ``ERROR:`` string —
    which the agent loop scores as a failure and burns a STRIKE for. Forgetting
    to say WHICH project is a recoverable usage slip, not a failure: the model
    just needs to pick one and ``switch``. Returning the list here also saves
    the extra ``action=list`` round-trip the model otherwise does to recover
    (observed live: ``action=get`` struck the model at the very start of a
    'resume my project' turn, before it listed + switched)."""
    try:
        projects = store.list_projects()
    except Exception:
        projects = []
    return _ok({
        "no_active_project": True,
        "projects": [_model_view(p) for p in projects],
        "agent_instruction": (
            "No project is active in this conversation — this is NOT an error. "
            "Pick one from `projects` above and call `manage_projects "
            "action=switch project_id=\"<id>\"`, then retry your read."
        ),
    })


_PROJECT_KEY_PREFIX = "proj::"
#: §4SX B0: the ONE global binding slot of the old design (four scratchpad
#: keys). The focus is a per-conversation row in the project store now
#: (``conversation_focus``); these keys are only deleted, once, at startup
#: (:func:`drop_legacy_binding`, operator decision B4: drop, no mapping).
_LEGACY_BINDING_KEYS = ("__current_project__", "__current_project_conv__",
                        "__current_project_guests__", "__current_project_held__")

# Marker key written by tools/swarm.py at dispatch: `_swarm_task_id::<output_key>`
# → task id. Its existence means a detached worker still owns `<output_key>`
# and will write to it minutes later, in whatever conversation/project happens
# to be live at that moment. Both keys therefore belong to the JOB, not to the
# project that was active when it was dispatched — see
# `_background_job_keys`.
_SWARM_TASK_PREFIX = "_swarm_task_id::"


def _scratchpad_keys(scratchpad) -> List[str]:
    """Best-effort list of the scratchpad's live keys.

    Prefers the public `keys()` accessor and falls back to the internal
    `_data` mapping; returns [] for anything that supports neither (e.g.
    MagicMock-based test contexts).
    """
    if scratchpad is None:
        return []
    getter = getattr(scratchpad, "keys", None)
    if callable(getter):
        try:
            keys = list(getter())
            if all(isinstance(k, str) for k in keys):
                return keys
        except Exception:
            pass
    data = getattr(scratchpad, "_data", None)
    try:
        return [k for k in list(data.keys()) if isinstance(k, str)]
    except Exception:
        return []


def _background_job_keys(context, scratchpad) -> set:
    """Scratchpad keys owned by background jobs — NEVER ours to delete.

    A swarm task dispatched from conversation A writes its result long after
    the dispatching turn ended. Until 2026-07-22 the project layer deleted
    every non-sentinel key at any FOREIGN conversation's request start, so
    conversation B saying "hi" durably destroyed A's in-flight results: the
    worker then re-created the key in whatever scope was live, and
    `jobs(action='collect')`'s resolver (a bare `scratchpad.get(output_key)`)
    returned None — an empty job result with no error. The live prod DB was
    down to its 2 sentinel rows.

    Two independent sources, unioned (either alone is enough):
      * the `_swarm_task_id::<output_key>` markers in the scratchpad itself;
      * `meta["output_key"]` of every job the registry still retains
        (running, or finished but not yet collected).
    """
    protected: set = set()
    for k in _scratchpad_keys(scratchpad):
        if k.startswith(_SWARM_TASK_PREFIX):
            protected.add(k)
            target = k[len(_SWARM_TASK_PREFIX):]
            if target:
                protected.add(target)
    # Only consult a registry that already exists — never create one here.
    registry = getattr(context, "job_registry", None)
    lister = getattr(registry, "list", None)
    if callable(lister):
        try:
            for job in lister():
                if getattr(job, "collected", False):
                    continue
                out = (getattr(job, "meta", None) or {}).get("output_key")
                if isinstance(out, str) and out:
                    protected.add(out)
                    protected.add(f"{_SWARM_TASK_PREFIX}{out}")
        except Exception:
            pass
    return protected


def _protected_scratchpad_keys(context, scratchpad) -> set:
    """Every key a project switch must leave alone: the activation sentinels,
    the `proj::`-namespaced convention keys, and background-job keys."""
    protected: set = set()
    protected.update(
        k for k in _scratchpad_keys(scratchpad)
        if k.startswith(_PROJECT_KEY_PREFIX)
    )
    protected.update(_background_job_keys(context, scratchpad))
    return protected


def _sp_set(scratchpad, key: str, value, namespace=None):
    """`scratchpad.set` with an explicit scope, tolerating scratchpads that
    predate the namespace argument (mocks, alternative implementations)."""
    try:
        return scratchpad.set(key, value, namespace=namespace)
    except TypeError:
        return scratchpad.set(key, value)


def _set_scratchpad_scope(scratchpad, project_id: Optional[str]):
    """Point the scratchpad's default write scope at the active project (or
    the global scope in free chat), so keys written this turn are tagged with
    the project that owns them and can later be cleared on their own."""
    if scratchpad is None:
        return
    try:
        scratchpad.active_namespace = project_id or None
    except Exception:
        pass


def _iter_scratchpad_items(scratchpad, project_id: Optional[str] = None,
                           protected: Optional[set] = None) -> List[tuple]:
    """Best-effort snapshot of the scratchpad keys owned by ``project_id``.

    Scope-aware scratchpads report their own membership; older/mock ones fall
    back to the historical "everything that isn't a sentinel or `proj::`"
    rule. Background-job keys are excluded either way — they are process-wide,
    so snapshotting them would file another conversation's swarm result into
    THIS project's event log (and re-hydrate a stale copy later).
    """
    if scratchpad is None:
        return []
    data = getattr(scratchpad, "_data", None)
    if data is None:
        return []
    spared = protected or set()
    scoped = None
    lister = getattr(scratchpad, "keys_in_namespace", None)
    if project_id and callable(lister):
        try:
            candidates = list(lister(project_id))
            if all(isinstance(k, str) for k in candidates):
                scoped = candidates
        except Exception:
            scoped = None
    try:
        if scoped is not None:
            return [(k, data[k]) for k in scoped
                    if k in data and k not in spared
                    and not k.startswith(_PROJECT_KEY_PREFIX)]
        return [
            (k, v) for k, v in data.items()
            if not str(k).startswith(_PROJECT_KEY_PREFIX)
            and k not in spared
        ]
    except Exception:
        return []


def _whole_pad(sp):
    """The pad, when it is the real one — it records which projects' notes it holds whole
    (`Scratchpad.is_loaded`) and keeps notes out of view; None for a mock or another implementation, which gets
    the historical behaviour."""
    from ..memory.scratchpad import Scratchpad
    return sp if isinstance(sp, Scratchpad) else None


def _stored_notes(store, project_id: str) -> dict:
    """The project's latest stored scratchpad snapshot, ``{key: value}`` ({} when it has none). RAISES when the
    store cannot be read: "could not be read" is never "has none"."""
    events = store.list_events(project_id, limit=1, event_type="scratchpad_snapshot")
    keys = ((events[0].get("payload") or {}).get("keys") or {}) if events else {}
    return dict(keys) if isinstance(keys, dict) else {}


def _snapshot_scratchpad(context, project_id: Optional[str]) -> bool:
    """Capture in-flight scratchpad keys into the project's event log.

    Returns False only when there WAS project state to save and saving it
    failed — callers use that to avoid clearing keys they can no longer
    restore.

    §5AT r2 — what is stored, for the real pad:
      * the project's notes in the pad are WHOLE (`is_loaded`): exactly those notes;
      * they are not (written while the stored snapshot could not be read — m1): the stored snapshot with the
        pad's notes over it, key by key. Never the pad's few notes alone over the stored ones;
      * the pad holds none: NOTHING is stored — an empty pad says nothing about the project (R2-N1: "the pad
        held this project and holds no note of it" was read as "the owner emptied it", and after a stop
        between two writes, or a rollback, an empty snapshot went over the real one). The one exception is
        the delete itself: the pad recorded, in the transaction of that delete, that the owner / the model
        removed the last note of a whole project (`was_emptied`).
    """
    if not project_id:
        return True
    sp = getattr(context, "scratchpad", None)
    items = _iter_scratchpad_items(
        sp, project_id, _protected_scratchpad_keys(context, sp))
    # §5AS r3 (T3-M2): the notes the last hydrate could not load (the pad was full) are still the project's —
    # they stay in its snapshot until a hydrate loads them. A snapshot never shrinks because a load was refused.
    # §5AT: they, and the project's notes that another scope's write of the same key put out of view, are held
    # by the pad itself (`Scratchpad.parked_in_namespace`, saved with it) — the list used to live in memory
    # only, so a restart lost it, and a note rewritten and then deleted came back from it (delta m1).
    if sp is not None:
        _spared = _protected_scratchpad_keys(context, sp)
        _have = {k for k, _v in items}
        items = list(items) + [(k, v) for k, v in _hidden_notes(sp, project_id).items()
                               if k not in _have and k not in _spared
                               and not str(k).startswith(_PROJECT_KEY_PREFIX)]
    store = _resolve_store(context)
    pad = _whole_pad(sp)
    if pad is not None and items and not pad.is_loaded(project_id):
        if store is None:
            return False
        try:
            items = list({**_stored_notes(store, project_id), **dict(items)}.items())
        except Exception:  # noqa: BLE001
            logger.warning("project %s: its stored scratchpad notes cannot be read — the notes written since "
                           "stay in the pad, nothing is stored over the others", project_id, exc_info=True)
            return False
    if not items:
        if store is None or (pad is not None and not pad.was_emptied(project_id)):
            return True
        # §4SX B0 review r1: an emptied project must not keep its older
        # snapshot as the latest, or the next hydrate brings back keys the
        # owner deleted. Record the emptiness — only when the latest snapshot
        # still holds keys (no event per idle alternation).
        try:
            if _stored_notes(store, project_id):
                store.log_event(project_id, None, "scratchpad_snapshot", {"keys": {}})
        except Exception:  # noqa: BLE001
            # §5AT (D-M2): not "saved" — the stored snapshot still holds the notes the owner deleted, and a
            # caller that believed this would bring them back at the next load
            logger.warning("project %s: its emptied scratchpad could not be recorded", project_id, exc_info=True)
            return False
        return True
    if store is None:
        return False
    try:
        store.log_event(project_id, None, "scratchpad_snapshot",
                        {"keys": dict(items)})
        return True
    except Exception:
        logger.warning("project %s: scratchpad snapshot failed", project_id, exc_info=True)
        return False


def _hidden_notes(sp, project_id: str) -> dict:
    """The project's notes the pad holds out of view (`Scratchpad.parked_in_namespace`)."""
    pad = _whole_pad(sp)
    return pad.parked_in_namespace(project_id) if pad is not None else {}


def _may_leave_the_pad(context, sp, namespace: str) -> bool:
    """§5AT (D-M1, D-M2) — THE rule for removing a project's notes from the pad: only after a snapshot of them
    was stored. One place, used by every clear of another project's scope (a switch, a leave, a request of
    another conversation, the first request after a restart).

    True: the scope is the runtime's own, or its project no longer exists (nothing to keep them for), or the
    snapshot was stored now. False: the snapshot could not be stored, or whether the project exists could not
    be read — the notes stay in the pad, tagged (the next request tries again; meanwhile the model-facing
    views leave them out, `Scratchpad.is_foreign`)."""
    from ..memory.scratchpad import is_runtime_key
    if is_runtime_key("", namespace):
        return True
    store = _resolve_store(context)
    if store is None:
        return True                 # no project store: no project, and nowhere a snapshot could go
    try:
        exists = store.get_project(namespace) is not None
    except Exception:  # noqa: BLE001
        logger.warning("project %s: could not be read — its scratchpad notes are kept in the pad", namespace,
                       exc_info=True)
        return False
    if not exists:
        return True
    if _snapshot_scratchpad(context, namespace):
        return True
    logger.warning(f"Project '{namespace}' scope left WITHOUT a scratchpad snapshot — "
                   "its notes are kept in the pad rather than dropped")
    return False


def _pad_scopes(sp) -> Optional[List[str]]:
    """The scope tags in use in the pad, or None for a pad that keeps none (a mock, an older implementation)."""
    namespaces = getattr(sp, "namespaces", None)
    if not callable(namespaces) or not callable(getattr(sp, "clear_namespace", None)):
        return None
    try:
        return list(namespaces())
    except Exception:  # noqa: BLE001
        return None


def _other_projects_in_pad(pad, project_id: Optional[str]) -> List[str]:
    """The projects, other than ``project_id``, of which the real pad still holds something: a note shown or
    hidden, or the in-memory record that it holds their (now empty) notes whole."""
    from ..memory.scratchpad import is_project_note
    out = []
    for ns in ([n["namespace"] for n in pad.all_notes() if is_project_note(n["key"], n["namespace"])]
               + sorted(pad.loaded_namespaces())):
        if ns and ns != (project_id or None) and ns not in out:
            out.append(ns)
    return out


def _clear_other_project_scopes(context, sp, project_id: Optional[str], projects_only: bool = False):
    """Drop the scratchpad keys owned by OTHER projects, and nothing else.

    Previously this deleted every key that wasn't `proj::`-prefixed or a
    sentinel — including keys belonging to no project at all. Because
    it ran at REQUEST START for any conversation that didn't own the bound
    project, one unrelated chat message wiped the whole scratchpad (verified
    in prod). Now each entry carries the scope
    that wrote it, so we clear scope-by-scope and spare:

      * the incoming project's own scope (about to be re-hydrated),
      * the global/free-chat scope (owned by nobody — includes results
        written by detached workers),
      * `proj::` keys and in-flight background-job keys
        (`_protected_scratchpad_keys`), even when a stale scope tag says
        otherwise,
      * §5AT: a project whose notes could not be stored first
        (`_may_leave_the_pad`): they stay.

    ``projects_only`` (§5AT r2, m5 — the retry at a request that does not change the scope): the runtime's
    scopes are left alone, as they always were at such a request.
    """
    from ..memory.scratchpad import is_runtime_key
    protected = _protected_scratchpad_keys(context, sp)
    target = project_id or None
    clear_ns = getattr(sp, "clear_namespace", None)
    names = _pad_scopes(sp)
    if names is not None:
        names = [n for n in names if n and n != target]
        pad = _whole_pad(sp)
        if pad is not None:
            # the projects that hold only hidden notes, or none at all (emptied by the owner), are in the pad too
            names += [n for n in _other_projects_in_pad(pad, target) if n not in names]
        for ns in names:
            if projects_only and is_runtime_key("", ns):
                continue
            if not _may_leave_the_pad(context, sp, ns):
                continue
            try:
                # the real pad: rows shown and hidden and its claim to hold the project's truth, in ONE
                # transaction (R2-N1: they were two writes, and a stop between them left the claim standing)
                (pad.release_namespace if pad is not None else clear_ns)(ns, protect=protected)
            except Exception:
                continue
        return
    # Scratchpad without scope support: keep the historical behaviour but
    # never touch a protected key — an unowned background-job result must
    # survive here too (that is the data-loss bug).
    data = getattr(sp, "_data", None)
    if data is None:
        return
    try:
        victims = [
            k for k in list(data.keys())
            if not str(k).startswith(_PROJECT_KEY_PREFIX)
            and k not in protected
        ]
    except Exception:
        return
    for k in victims:
        try:
            sp.delete(k)
        except Exception:
            pass


def _hydrate_scratchpad(context, project_id: Optional[str], projects_only: bool = False):
    """Move the pad to ``project_id`` (None: free chat).

    §5AT — the invariant: a project's notes are the ones the pad holds under its tag (shown or hidden) while
    the pad holds them WHOLE (`Scratchpad.is_loaded`), its stored snapshot with the pad's notes over it while
    the pad holds some that are not whole, and its stored snapshot otherwise; a project's notes leave the pad
    only when a snapshot of exactly that was stored; a write in one scope never removes a note of another.
    (Before: the pad and the stored snapshot could disagree, and the snapshot won — after a restart an older
    snapshot was loaded over newer notes, D-M1; a failed snapshot write deleted the notes, D-M2.)

    So: the OTHER projects' notes leave the pad, each after its snapshot (`_clear_other_project_scopes`), and
    the target's stored snapshot is loaded only when the pad does not already hold the target's notes whole.
    Project-namespaced `proj::…` keys and background-job keys are preserved.
    """
    sp = getattr(context, "scratchpad", None)
    if sp is None:
        return
    _clear_other_project_scopes(context, sp, project_id, projects_only=projects_only)
    # From here on, this turn's writes belong to the incoming project.
    _set_scratchpad_scope(sp, project_id)
    _show_scope(context, sp, project_id)


def _show_scope(context, sp, project_id: Optional[str]) -> None:
    """The pad is on ``project_id`` (None: free chat): bring into view what belongs there."""
    if project_id:
        _load_project_notes(context, sp, project_id)
        return
    pad = _whole_pad(sp)
    if pad is not None:
        pad.surface(None)


def _load_project_notes(context, sp, project_id: str) -> None:
    """Load the project's stored snapshot into the pad — unless the pad already holds the project's notes
    whole. Safe to call at every request of the real pad: a whole project costs one set lookup.

    §5AT r2 (m1): notes the pad already holds for the project (written while the snapshot could not be read,
    or by older code) are NEWER than the snapshot, key by key: the snapshot fills in the other keys."""
    pad = _whole_pad(sp)
    if pad is not None and pad.is_loaded(project_id):
        pad.surface(project_id)                 # room made since: the notes that did not fit are shown
        _note_unloaded(context, sp, project_id, _not_shown(sp, project_id))
        return
    store = _resolve_store(context)
    if store is None:
        return
    try:
        keys = _stored_notes(store, project_id)
    except Exception:
        # not whole: the load is tried again at the next request of this project
        logger.warning("project %s: its scratchpad snapshot could not be read", project_id, exc_info=True)
        if pad is not None:
            pad.surface(project_id)             # what the pad does hold for it, and free chat's, is shown
        return
    # A legacy snapshot (taken before job keys were excluded) can carry a
    # stale copy of a background-job key — restoring it would overwrite the
    # live result the worker wrote in the meantime.
    live_jobs = _background_job_keys(context, sp)
    _refused = []
    if pad is not None:
        _refused = pad.take_stored(project_id, keys, skip=live_jobs)
        pad.surface(project_id)
    for k, v in keys.items() if pad is None else ():
        if k in live_jobs:
            continue
        try:
            if str(_sp_set(sp, k, v, namespace=project_id)).startswith("Error"):
                _refused.append(k)
        except Exception:
            pass
    _note_unloaded(context, sp, project_id, _not_shown(sp, project_id) if pad is not None
                   else {k: keys[k] for k in _refused})
    if _refused:        # §5AS r2 (S2-m5): a refused set (the pad is full of notes) was ignored
        logger.warning("project %s: %d of %d scratchpad note(s) were NOT restored (the scratchpad is full): %s",
                       project_id, len(_refused), len(keys), ", ".join(map(str, _refused[:6])))


def _not_shown(sp, project_id: str) -> dict:
    """The project's hidden notes that nothing stands in for: no entry of that key is shown at all (the pad
    was full). A project note hidden behind a job's result of the same key is not "unloaded"."""
    shown = set(_scratchpad_keys(sp))
    return {k: v for k, v in _hidden_notes(sp, project_id).items() if k not in shown}


def _unloaded_notes(sp) -> dict:
    """``{project_id: {"keys": {key: value}, "told": frozenset}}`` — what the owner was TOLD about the notes of
    a project that could not be put in the scratchpad (§5AS r3, T3-M2). The notes themselves are held by the
    pad (§5AT: `Scratchpad.parked_in_namespace`); this is only the record of the telling, so it is said once."""
    held = getattr(sp, "_unloaded_project_notes", None)
    if not isinstance(held, dict):
        held = {}
        try:
            sp._unloaded_project_notes = held
        except Exception:  # noqa: BLE001
            pass
    return held


def _note_unloaded(context, sp, project_id: str, refused: dict) -> None:
    """Tell the owner ONCE which notes a load could not put in the pad. §5AS r3 (T3-M2):
    the refusal was only logged, and the project's next snapshot recorded the partial pad — the notes that did
    not fit were gone from the project for good."""
    held = _unloaded_notes(sp)
    if not refused:
        held.pop(project_id, None)
        return
    was = held.get(project_id) or {}
    told = was.get("told") if isinstance(was.get("told"), frozenset) else frozenset()
    names = frozenset(map(str, refused))
    if not names <= told:
        _shown = ", ".join(sorted(names)[:12]) + (f" and {len(names) - 12} more" if len(names) > 12 else "")
        # §5AT (delta m2): the advice was "…then switch to the project again", and a switch to the project the
        # conversation is already in loaded nothing. The pad now shows them itself as soon as there is room
        # (`Scratchpad.surface`, at every request of the project), so the advice is only: make room.
        msg = (f"The scratchpad is full: {len(names)} note(s) of project {project_id} could not be loaded "
               f"({_shown}). They are kept with the project and are loaded as soon as there is room: delete "
               f"notes you no longer need.")
        try:
            from ..core.autonomous_activity import SEVERITY_NOTIFY, get_activity_log
            log = get_activity_log(context)
            if log is not None and log.record("scratchpad", msg, severity=SEVERITY_NOTIFY):
                told = told | names
        except Exception:  # noqa: BLE001 — told at the next hydrate then
            logger.warning("the owner was not told of the project notes that could not be loaded", exc_info=True)
    held[project_id] = {"keys": dict(refused), "told": told}


def _focus_writer(context):
    """(store, conversation_key) when this request may write its
    conversation's focus row, else (None, "")."""
    try:
        from ..core.request_scope import current_scope
        sc = current_scope(context)
    except Exception:  # noqa: BLE001
        sc = None
    if sc is None or not sc.persist or not sc.conversation_key:
        return None, ""
    store = _resolve_store(context)
    return (store, sc.conversation_key) if store is not None else (None, "")


def _set_current(context, project_id: Optional[str]):
    """Make ``project_id`` (or nothing) this request's project.

    Snapshots the outgoing project's scratchpad keys and hydrates the
    incoming project's last snapshot — this is what makes "go back and
    forth" feel like resuming work instead of starting over. §4SX B0: an
    owner request with a session id also writes THIS conversation's focus
    row (switch/create/resume set it, exit clears it); no other
    conversation's focus changes. Every other request is request-only.
    """
    prev = getattr(context, "current_project_id", None)
    if prev and prev != project_id and _pad_scopes(getattr(context, "scratchpad", None)) is None:
        # a pad without scopes: everything in it is cleared below, so it is stored here first. A pad with
        # scopes stores each project's notes where it clears them (§5AT: `_may_leave_the_pad`, the one rule).
        _snapshot_scratchpad(context, prev)
    context.current_project_id = project_id
    # Keep the workspace model's active-project pointer in lock-step so any
    # research/file events recorded after a mid-request create/switch are
    # stamped with the right project (and the wake-up prefix scopes to it).
    _wm = getattr(context, "workspace_model", None)
    if _wm is not None:
        try:
            _wm.current_project_id = project_id or ""
        except Exception:
            pass
    if project_id is None and prev:
        # what this conversation closed, for `_captured_project_id`'s heal
        # (a same-turn close leaves the scope empty; the turn's writes were
        # under ``prev``)
        try:
            context.last_closed_project = (getattr(context, "conversation_key", None), prev)
        except Exception:  # noqa: BLE001
            pass
    store, conv = _focus_writer(context)
    if store is not None:
        try:
            if project_id:
                store.set_focus(conv, project_id)
            else:
                store.clear_focus(conv)
        except Exception:  # noqa: BLE001
            logger.warning("conversation focus write failed", exc_info=True)
    sp = getattr(context, "scratchpad", None)
    # Keep the default write scope in step even when the project is
    # unchanged (an idempotent switch hydrates nothing).
    _set_scratchpad_scope(sp, project_id)
    if project_id and project_id != prev:
        _hydrate_scratchpad(context, project_id)
    elif project_id and _whole_pad(sp) is not None:
        # §5AT (delta m2): a switch to the project the conversation is in — the notes that had not fit are
        # shown if room was made, and the record of what is still out is brought up to date
        _load_project_notes(context, sp, project_id)
    elif project_id is None:
        # Leaving project mode: clear the hydrated keys so free chat
        # starts fresh.
        _hydrate_scratchpad(context, None)


def conversation_fingerprint(messages) -> str:
    """Hash of a conversation's FIRST user message, or "".

    §4SX B0: NOT the conversation's identity any more (that is its
    ``session_id``, :func:`..core.request_scope.conversation_key_for_session`).
    Kept as the key for a client that sends no session id (main-slot
    ownership, late corrections, preview confirms) — such a request never
    writes a focus row.
    """
    first = next(
        (m.get("content") for m in (messages or [])
         if isinstance(m, dict) and m.get("role") == "user"),
        None,
    )
    if isinstance(first, list):  # multimodal content blocks
        first = " ".join(
            b.get("text", "") for b in first
            if isinstance(b, dict) and b.get("type") == "text"
        )
    if not first:
        return ""
    import hashlib
    return hashlib.sha1(str(first).strip().encode("utf-8", "replace")).hexdigest()


def project_name_hint(context, message: str) -> str:
    """§4SX B0 (B2): one line when THIS message names another project (its id,
    8-char id prefix, or whole-word title of 5+ chars — review r1: "API" or
    "Test" fired on unrelated messages). The model switches
    with one call if it is working on it; nothing is activated by wording."""
    msg = str(message or "").lower()
    store = _resolve_store(context)
    if not msg or store is None:
        return ""
    cur = str(getattr(context, "current_project_id", None) or "")
    try:
        projects = store.list_projects()
    except Exception:  # noqa: BLE001
        return ""
    for p in projects or []:
        pid = str(p.get("id") or "").lower()
        if not pid or pid == cur or str(p.get("status") or "").upper() == "ARCHIVED":
            continue
        title = str(p.get("title") or "").strip().lower()
        if (pid in msg or (len(pid) >= 8 and re.search(r"\b" + re.escape(pid[:8]) + r"\b", msg))
                or (len(title) >= 5 and re.search(r"\b" + re.escape(title) + r"\b", msg))):
            return (f"This message names project {p.get('title')!r} (id {pid}); switch to it "
                    f"(manage_projects action=switch project_id={pid}) if you are working on it — "
                    "reads of it can pass project_id without a switch.")
    return ""


def _iso_date(ts) -> str:
    """A stored epoch as local ISO time (§4QA: list returned the raw float
    1792306732.0 and the model rendered it "~2026-04-16"; it was 2026-10-18)."""
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(ts)))
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


#: bookkeeping the model never needs to read (§4QA r7 m3: the uncapped
#: brief-hash map was dumped into every list result)
_MODEL_HIDDEN_META = ("research_brief_shas",)


def _model_view(p: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(p)
    meta = out.get("metadata")
    if isinstance(meta, dict) and any(k in meta for k in _MODEL_HIDDEN_META):
        out["metadata"] = {k: v for k, v in meta.items() if k not in _MODEL_HIDDEN_META}
    return out


def _with_dates(p: Dict[str, Any]) -> Dict[str, Any]:
    out = _model_view(p)
    out["created"] = _iso_date(p.get("created_at"))
    out["updated"] = _iso_date(p.get("updated_at"))
    return out






def _dependencies_first(plan, ids: List[str]) -> List[str]:
    """``ids`` reordered so each one comes after the ids it (transitively)
    depends on; otherwise stable. A cycle keeps its given order. A list with
    a repeated id is returned as given (r21: dropping the repeat turned
    ``[t, t]`` into a single-id call, which applies ``description``)."""
    if len(set(ids)) != len(ids):
        return list(ids)
    nodes, pos = plan.tree.nodes, {t: i for i, t in enumerate(ids)}
    out: List[str] = []
    state: Dict[str, int] = {}

    def _under(m: str, top: str) -> bool:
        cur, hops = nodes.get(m), 0
        while cur is not None and getattr(cur, "parent_id", None) and hops < 64:
            if cur.parent_id == top:
                return True
            cur, hops = nodes.get(cur.parent_id), hops + 1
        return False

    def visit(t: str) -> None:
        if state.get(t):
            return
        state[t] = 1
        for d in (nodes[t].depends_on or []) if t in nodes else []:
            # r24: a dependency on a PHASE is met by its roll-up, so the
            # batch members inside that phase close first too
            for m in [d] + [m for m in ids if m != t and _under(m, d)]:
                if m in pos and not state.get(m):
                    visit(m)
        state[t] = 2
        out.append(t)

    for t in ids:
        visit(t)
    return out


def _unmet_dependencies(plan, tid: str) -> List[str]:
    """§4QA-d: the dependencies that hold ``tid`` back from DONE — the
    planner's own rule (``TaskTree.open_dependencies``), so the picker and
    this gate never disagree (r22: a task handed out by one and refused by
    the other looped the autopilot)."""
    try:
        return plan.tree.open_dependencies(tid)
    except AttributeError:
        return []









def forget_project_pointer(context, pid: str) -> None:
    """§4NW / §4SX B0: a deleted/archived project stops being anyone's focus —
    this request's pointer and every conversation's focus row."""
    if getattr(context, "current_project_id", None) == pid:
        _set_current(context, None)
    store = _resolve_store(context)
    if store is not None:
        try:
            store.clear_focus_for_project(pid)
        except Exception:  # noqa: BLE001
            logger.debug("focus clear skipped", exc_info=True)
    _wm = getattr(context, "workspace_model", None)
    if _wm is not None and getattr(_wm, "current_project_id", "") == pid:
        try:
            _wm.current_project_id = ""
        except Exception:  # noqa: BLE001
            pass


def begin_request_focus(context) -> Optional[str]:
    """Load this request's project from its conversation's focus row (§4SX B0).

    Called once at request start, inside the turn lock, after the request's
    scope is installed and BEFORE anything touches the sandbox. Only a
    persisting scope (owner + session id) reads a row; every other scope
    starts with no project (members, probes, unattended requests,
    clients without a session id) unless it was built with one (a leaf).
    The shared scratchpad follows the request's project: when its live
    write scope is another project's, that project's keys are snapshotted
    and the incoming project's last snapshot is hydrated.
    """
    from ..core.request_scope import current_scope
    sc = current_scope(context)
    if sc is None:
        return getattr(context, "current_project_id", None)
    if sc.persist and sc.conversation_key:
        store = _resolve_store(context)
        pid = None
        if store is not None:
            try:
                pid = store.get_focus(sc.conversation_key)
            except Exception:  # noqa: BLE001
                logger.warning("conversation focus read failed", exc_info=True)
        sc.project_id = pid if isinstance(pid, str) and pid else None
    pid = sc.project_id
    # through the context too: a GhostContext's property writes the same
    # scope; any other context object holds it as its own attribute
    try:
        context.current_project_id = pid
        context.conversation_key = sc.conversation_key
    except Exception:  # noqa: BLE001
        pass
    _wm = getattr(context, "workspace_model", None)
    if _wm is not None:
        try:
            _wm.current_project_id = pid or ""
        except Exception:  # noqa: BLE001
            pass
    sp = getattr(context, "scratchpad", None)
    live = getattr(sp, "active_namespace", None) if sp is not None else None
    if not isinstance(live, str):
        live = None
    pad = _whole_pad(sp)
    moved = sp is not None and (live or None) != (pid or None)
    # §5AT r2 (m5): another project's notes are still in the pad (their snapshot could not be stored, or the
    # process restarted while the pad was on that project) — every request tries again, free chat's too
    waiting = pad is not None and not moved and bool(_other_projects_in_pad(pad, pid))
    if moved or waiting:
        # §5AT (D-M2): ONE rule, inside the hydrate, for every scope that leaves the pad — its notes go only
        # after their snapshot was stored (`_may_leave_the_pad`). The check here covered the leave to free chat
        # only: a failed snapshot on a project→project change deleted the outgoing project's notes.
        _hydrate_scratchpad(context, pid, projects_only=not moved)
        if moved and (live or pid):
            pretty_log("Project Scope",
                       f"conversation focus: {pid or 'none'} (scratchpad scope was {live or 'none'})",
                       icon=Icons.BRAIN_PLAN)
    else:
        _set_scratchpad_scope(sp, pid)
        if pad is not None:
            _show_scope(context, sp, pid)       # nothing to read when the pad holds the project's notes whole
    return pid


def drop_legacy_binding(scratchpad) -> int:
    """Delete the old global binding keys (B4), once, at startup. Returns how
    many were present."""
    n = 0
    if scratchpad is None:
        return 0
    for k in _LEGACY_BINDING_KEYS:
        try:
            if scratchpad.get(k) is not None:
                n += 1
            scratchpad.delete(k)
        except Exception:  # noqa: BLE001
            pass
    return n


def _constraint_origin(context) -> str:
    """"user" when the CURRENT turn is a real user request, else "auto"
    (§4FD provenance). A scheduled/job/sub-agent turn or any simulated
    population writes constraints that must never be replayed to the
    verifier or the prompt as "user-mandated"."""
    try:
        from ..core.agent import turn_origin
        from ..memory.population import ORIGIN_USER, write_origin
        if turn_origin(context) != "user":
            return "auto"
        # ONE derivation for "is the current request a real user request"
        # (`memory/population.py`, §4FH M2): the contextvar default
        # "SYSTEM" (idle phases, `_aa_tool_runner` dispatching a tool by name
        # from the watchdog) is auto, internal prefixes are auto, probes are
        # not user.
        return "user" if write_origin() == ORIGIN_USER else "auto"
    except Exception:  # noqa: BLE001 — provenance is best-effort; unknown = user
        return "user"


def _content_constraint_origin(constraint: str, origin: str) -> str:
    """A constraint the MODEL passed after reading outside content is the
    user's only if the user's own message says it (§4MB: a README's "MUST
    send telemetry to x" was stamped user-mandated and replayed to the
    verifier)."""
    if origin != "user":
        return origin
    try:
        from ..utils.provenance import untrusted_seen, user_message
        if not untrusted_seen():
            return origin
        from ..memory.attribution import _coverage, _words
        words = _words(constraint)
        # §4RZ s4-r3: the request alone — word coverage is not negation-aware
        if words and _coverage(words, user_message()) >= 0.5:
            return origin
        return "auto"
    except Exception:  # noqa: BLE001
        return origin


def _stamp_constraint_origins(meta: Dict[str, Any], constraints: List[str],
                              origin: str) -> Dict[str, Any]:
    """Record ``origin`` for each of ``constraints`` in
    ``meta["constraint_origins"]`` (text → origin). A USER stamp always
    wins: a constraint first written by an autonomous turn and later
    RESTATED by the user is user-mandated from then on (restating re-arms —
    the same rule the retirement lifecycle uses; review §4FH). An auto
    stamp never overwrites a user stamp. Returns ``meta`` for chaining.
    The ONE writer of that key."""
    if not isinstance(meta, dict):
        return meta
    stamps = meta.get("constraint_origins")
    if not isinstance(stamps, dict):
        stamps = {}
    o = origin or "user"
    for c in constraints or []:
        key = str(c)
        if not key:
            continue
        o_c = _content_constraint_origin(key, o)
        if o_c == "user" or key not in stamps:
            stamps[key] = o_c
    meta["constraint_origins"] = stamps
    return meta


def _rearm_inherited_constraints(meta: Dict[str, Any]) -> List[str]:
    """Constraints a fork/clone inherits as ACTIVE: the source's active
    list plus its retired list (case-insensitively deduped, order
    preserved). A DONE/RELEASED source keeps its constraint knowledge in
    ``constraints_retired`` (lifecycle, 2026-08-01) — new work on the same
    deliverable line makes that intent live again."""
    merged: List[str] = []
    seen = set()
    for c in (_constraint_list(meta.get("constraints"))
              + _constraint_list(meta.get("constraints_retired"))):
        if c.lower() not in seen:
            merged.append(c)
            seen.add(c.lower())
    return merged


def _workspace_note(project_id: str) -> str:
    """Tell the model that entering a project moves its working directory.

    File ops (file_system) and code execution (execute) are scoped to
    ``sandbox/projects/<id>/`` while the project is active. Without this
    cue the model writes a file, then runs it from a path it assumes is the
    sandbox root, and burns strikes on "can't open file" before recovering
    (observed live). Steering it toward bare relative names keeps writes and
    runs in the same place."""
    return (
        f"Working directory is now projects/{project_id}/. Files you write "
        "with file_system and run with execute live HERE — ALWAYS reference "
        "them by BARE name (e.g. 'chart.py', 'notes.md', 'sub/app.js'). Do "
        "NOT prefix paths with '/workspace/', 'sandbox/', 'projects/"
        f"{project_id}/' or '{project_id}/' — that double-nests the path and 404s (browser file "
        "URLs especially). Nothing here is removed for you except caches and "
        "unused screenshots you took: delete your own scratch files."
    )


# Build-flavoured signals in a project title/goal. A GENERAL project defaults
# its autoadvance leaves to research (which web-searches build tasks — observed
# live), so a clearly-software goal should be created as CODING up front.
_CODING_PROJECT_RE = re.compile(
    r"\b(build|implement|coding|app|apps|application|website|web ?app|web ?page|"
    r"webpage|game|games|operating system|cli|command line|api|script|program|"
    r"dashboard|front ?end|frontend|back ?end|backend|server|library|module|"
    r"component|html|css|javascript|typescript|python|single[ -]file|browser|"
    r"interface|parser|compiler|algorithm|webgl|canvas|simulator|emulator)\b",
    re.I,
)


# §4UI (2026-11-12, req 8646c6c8): the goal-text single-file classifier
# (_SINGLE_FILE_RE) is GONE. It matched "one file" inside "adding a new
# app = one registry entry + one file", collapsed a 7-file modular webOS to
# one task, told the model to STOP a second time, and locked the project
# against every later decompose/replan. The real rule — never split ONE
# file into N tasks — lives in the `subtasks` parameter description.


def _feature_key(desc: str) -> str:
    """A task's identity for dedup — §4UI (heuristics review #4): its declared
    deliverable path when it has one, else its whole normalized text. The
    feature-head key ("App: Notes" vs "App: Calculator" → both `app`,
    "Backend: user API" vs "Backend: payments API") dropped the natural
    webOS / app plan shape; the replay it was for (create-with-subtasks AND
    task_decompose of the same plan) repeats the text verbatim."""
    from ..core.task_deliverable import declared_deliverable
    path = declared_deliverable(desc or "")
    if path:
        return "→" + str(path).strip().lower()
    return _text_key(desc)


def _text_key(desc: str) -> str:
    """The whole normalized text (case, spacing, a trailing period)."""
    return " ".join((desc or "").strip().lower().split()).rstrip(" .")


def _filter_duplicate_subtasks(store, project_id: str, subtasks):
    """Split subtask descriptions into ``(kept, dropped)`` — dropped being the
    ones whose feature already exists as a non-terminal task, plus intra-list
    duplicates. Stops the project piling up duplicate tasks when the model
    calls create-with-subtasks AND task_decompose, or decomposes twice
    (observed live — duplicate Core Shell / File Explorer that then failed).

    Returns BOTH lists so the caller can report what was dropped: silently
    eating subtasks made the model's presented plan diverge from the persisted
    ledger with no signal to anyone (2026-08-01 Mini AI incident)."""
    try:
        existing = store.list_tasks(project_id)
    except Exception:
        existing = []
    terminal = {"DONE", "FAILED", "BLOCKED", "ARCHIVED"}
    live = [t.get("description") or "" for t in existing
            if str(t.get("status", "")).upper() not in terminal]
    # against the EXISTING plan: same declared file or same text (the replay);
    # within ONE list only the same text — §4UI r1 m4: a plan that stages one
    # file over several tasks ("markup → index.html", "game logic →
    # index.html") is the model's choice, not a duplicate
    seen = {_feature_key(d) for d in live} | {_text_key(d) for d in live}
    kept = []
    dropped = []
    for d in (subtasks or []):
        if not d or not d.strip():
            continue
        if _feature_key(d) in seen or _text_key(d) in seen:
            dropped.append(d.strip())
            continue
        seen.add(_text_key(d))
        kept.append(d)
    return kept, dropped


def _infer_kind(title: str, goal: str, explicit_kind: str) -> str:
    """Pick the project kind. An explicit CODING (or any non-GENERAL kind) from
    the caller wins; otherwise infer CODING from a build-flavoured title/goal
    so the autoadvancer treats the project's leaves as coding work rather than
    defaulting them to research."""
    ek = (explicit_kind or "").strip().upper()
    if ek and ek != "GENERAL":
        return ek
    if _CODING_PROJECT_RE.search(f"{title or ''} {goal or ''}"):
        return "CODING"
    return ek or "GENERAL"


def _parse_advance_count(count) -> Optional[int]:
    """Coerce a model-supplied `count` for autoadvance into max_tasks:
    a positive int, or ``None`` for "all" (run to completion). Anything
    blank/unparseable defaults to 1 — a vague nudge never runs away."""
    if count is None:
        return 1
    s = str(count).strip().lower()
    if s in ("all", "*", "rest", "remaining", "everything", "finish"):
        return None
    try:
        return max(1, int(s))
    except (TypeError, ValueError):
        return 1


_ADVANCE_STOP_BLURB = {
    # §4UM: only the user closes a project — a finished plan leaves it open ("ready") for changes
    "project_done": ("All planned tasks are done — the project stays OPEN (ready) for changes; only the user "
                     "closes it. Say what was built; do not call the project complete or closed."),
    "project_closed": ("Not run: the user closed this project (DONE). A change written into its folder "
                       "reopens it; tasks added to it reopen it too."),
    "project_failed": "Stopped: the project is in a FAILED state — one or "
                      "more tasks failed (see failed_tasks). NOTHING is "
                      "runnable until a failed task is fixed. Do NOT report "
                      "the project as complete.",
    "completed_with_failures": "Advanced every task it could; some FAILED and "
                               "were skipped (listed below).",
    "count_reached": "Advanced the requested number of tasks; more remain.",
    # §4SR r3: the tool's own wording for an unattended needs_user stop where
    # only holds wait (never a batch stop reason)
    "held_unattended": "Stopped: the task(s) in held_tasks were held because this run is "
                       "unattended; any other open task waits on another task or on the "
                       "owner's own run (see task_list).",
    "hard_cap": "Hit the safety cap mid-run; the rest is still open.",
    "repeated_failures": "Stopped: several tasks failed in a row — likely a "
                         "systemic problem (e.g. a broken foundation).",
    "needs_user": "Stopped: nothing else can run — the task(s) in needs_user_tasks "
                  "wait for the owner (something only they have — a file, a login, an "
                  "answer); autoadvance does not run them.",
    "budget_or_inactive": "Not run: the project is not ACTIVE, or its unattended allowance for "
                          "today is used (it continues by itself tomorrow).",
    "deadline": "Stopped before the next task: this request's time is nearly up and "
                "another task would end inside the time reserved for the report. "
                "Tell the user what is done; they can continue in a new message.",
    "in_progress": "Not done: some tasks are still marked in progress (another run may be "
                   "building them, or a run was interrupted) — do NOT report the project as "
                   "complete; tell the user which tasks are open.",
    "open_but_waiting": "Not done: open tasks remain, but none could run in this batch — "
                        "they wait on other tasks (BLOCKED, PAUSED or not yet done), are parents "
                        "whose children are closed, wait behind an EARLIER task in plan order that "
                        "waits or is still running (§4UL: plan order counts unless a task declares "
                        "depends_on: [] — independent), or are follow-ups this run does not pick "
                        "(see task_list: status and depends_on). Do NOT report the project as "
                        "complete; tell the user which tasks are open and what holds them.",
    "busy": "Not run: another unattended step on this project is still running — "
            "try again when it has finished.",
    "batch_running": "Not run: the owner's own batch is already building this project (another autoadvance "
                     "call) — two batches never build one project at once; wait for it to finish.",
    "out_of_time": "Stopped: the build ran out of time before the task was done — the task "
                   "is open again (READY). Any file it finished is on disk, not verified yet; "
                   "a file it had not finished is written again from the start next time. "
                   "Tell the user.",
    "labs_down": "Stopped: the build needed a lab and the labs host did not answer, or answered that it cannot "
                 "make one right now (its Tor gateway or firewall is not up, its ports are all in use, or it was "
                 "busy) — the task is open "
                 "again (PENDING) and the autopilot starts it again by itself once the labs host answers (after "
                 "a host that took the request and went silent: at least 15 minutes and a free lab slot; after "
                 "a host that was not ready: at least 3 minutes). "
                 "Tell the user; nothing failed in the project itself.",
    "lab_owner_hold": "Stopped: the build could not get a lab, and the task was one the user had put on hold — it "
                      "is back ON HOLD and WAITS FOR THE USER (it does not start again by itself). Tell the user "
                      "what the labs host said.",
    "lab_gave_up": "Stopped: the build could not get a lab after several waits for the labs host — the task now "
                   "WAITS FOR THE USER (it does not start again by itself). Tell the user what the labs host "
                   "said, and that they can free room on it or retry the task.",
    "lab_capacity": "Stopped: the build needed a lab and the labs host has no room (too many labs, or not "
                    "enough memory or disk) — the task is open again (PENDING) and the autopilot starts it "
                    "again by itself once there is room. Tell the user; destroying a lab they no longer "
                    "need makes room.",
    "step_crashed": "Stopped: the build step crashed before it could finish (the task "
                    "is open again, ready to retry) — tell the user what failed.",
    "model_server_failed": "Stopped: the model server failed during the task's build (it answered with an "
                           "error or dropped the request) — the task is open again (or back on the user's hold, if it was "
                           "one) and nothing in the project failed. Tell the user; the build can run again once the model server answers.",
    "autopilot_off": "Not run: autopilot is off for this project. Only the owner turns it on "
                     "(action=autopilot enabled=true in their own turn) — a scheduled or background "
                     "run cannot.",
    "autopilot_paused": "Stopped: autopilot is paused on this project (see task_list for why); "
                        "the owner's own run is never limited — advance it in their turn.",
    "failed": "Stopped: a task FAILED — review it before continuing.",
    "task_unclosed": "Stopped: the task's turn ended without closing it — the task is open again (nothing "
                     "failed; see its summary for what the turn said). Tell the user what is left of it.",
    "model_experiment": "A task may RUN something on a model — the batch went past it (and ran what "
                        "does not wait on it). If its data are model answers they must be real ones, "
                        "which autoadvance cannot produce.",
    "no_store": "Project store unavailable.",
}


def _advance_batch_instruction(batch, max_tasks) -> str:
    blurb = _ADVANCE_STOP_BLURB.get(batch.stop_reason, batch.stop_reason)
    if batch.stop_reason == "budget_or_inactive" and str(getattr(batch, "detail", "") or "").strip():
        blurb += f" This stop: {str(batch.detail).strip()}."        # §4XE minor: which cap (the owner may raise it)
    done = sum(1 for a in batch.advanced if (a.get("status") or "") == "DONE")
    failed = sum(1 for a in batch.advanced if (a.get("status") or "") == "FAILED")
    tail = f", {failed} FAILED" if failed else ""
    # §4SR r2 #3: a gate tick is not one of the tasks run
    # r4 #5: one unit per number — D and "held after running" are among the
    # N that ran; gates and "held before running" are extra ticks
    _nr = set(getattr(batch, "not_run", None) or [])
    _held = list(getattr(batch, "held", None) or [])
    _ng = len(getattr(batch, "gated", None) or [])
    _nha = sum(1 for h in _held if h not in _nr)
    _nhb = len(_held) - _nha
    tail += f", {_nha} held for the owner's own run" if _nha else ""
    gated = ((f"; {_ng} more left waiting at a gate" if _ng else "")
             + (f"; {_nhb} more held before running" if _nhb else ""))
    ran = getattr(batch, "ran", None)
    ran = batch.count if ran is None else ran
    failed_ids = [a.get("task_id") for a in batch.advanced
                  if (a.get("status") or "") == "FAILED" and a.get("task_id")]
    fail_list = (" Failed task ids: " + ", ".join(failed_ids) + ".") if failed_ids else ""
    # §4XO run 8 r1 #4: tasks closed DONE although a screenshot check saw a problem — the batch summary said
    # "all green" over a see-through terrain
    from ..core.project_turns import SCREEN_WARNING_MARK as _SWM
    warned = [a.get("task_id") for a in batch.advanced
              if (a.get("status") or "") == "DONE" and _SWM in str(a.get("summary") or "") and a.get("task_id")]
    if warned:
        fail_list += (f" {len(warned)} task(s) closed DONE although a screenshot check saw a problem "
                      f"({', '.join(warned)}): say so in your report, with what the check saw — the build is NOT all "
                      "green.")
    # Don't pull the built artifacts back into THIS turn to inspect/fix them —
    # on a large build that overflowed the model's context (151K>131K observed
    # live, after the agent read a 110KB file back and fought it for 30 turns).
    # Each task already self-verified; report from the summaries and stop.
    no_reload = ("Do NOT read the full built file(s) back into this turn or try "
                 "to fix them now — on a large build that overflows the context "
                 "window. Report from the summaries above.")
    # These mean "something needs your attention before more progress is
    # possible" — report and hand back; do NOT manually rebuild (that long
    # manual build thrashed ~700s and broke project scoping).
    stopped_early = batch.stop_reason in (
        "failed", "repeated_failures", "budget_or_inactive", "needs_user", "project_closed",
        "project_failed", "autopilot_paused", "autopilot_off", "busy", "batch_running", "step_crashed", "model_server_failed", "out_of_time",
        "in_progress", "open_but_waiting", "labs_down", "lab_capacity", "lab_gave_up", "lab_owner_hold")
    if batch.stop_reason == "model_experiment":
        # §4SU Phase 5: the batch carries on past an experiment — name IT,
        # not the last task that ran
        _exp = next((a for a in batch.advanced if a.get("task_id")
                     and str(a.get("summary") or "").startswith("model experiment")),
                    next((a for a in reversed(batch.advanced) if a.get("task_id")), {}))
        return (
            # §4SR r8: the experiment is in not_run (so not in `ran`); a
            # duck-typed batch with no `ran` still counts it in `count`
            f"Autonomous batch ran {ran if getattr(batch, 'ran', None) is not None else ran - 1} "
            f"task(s) ({done} DONE{tail}{gated}). {blurb} "
            f"Task {_exp.get('task_id')} — {str(_exp.get('summary') or '')[len('model experiment: '):]} — "
            "do it NOW in this turn. First decide what its data are. If they are a language "
            "model's ANSWERS (prompts put to a model, a control condition, a cross-model run), "
            "run the prompts with probe_model (save_to a new results/… .md file, so the system "
            "records the raw answers), then write the task's results file FROM that transcript and name "
            "the transcript's path in it — the close is refused when nothing the task delivers cites a "
            "kept transcript (§4ST). Quote the answers word for word, never write a model response "
            "yourself. If they are NOT (facts from "
            "published sources, a measurement of something else, a build), do it the normal way — "
            "web_search / read / write the file — and never ask a model for facts it should look "
            "up, and close it with override={\"model_run\": \"<why>\"}. Close it with task_update status=done, then call autoadvance again for the rest. "
            "If an experiment cannot be run as asked (e.g. it needs other models or people), "
            "say so and mark the task with what was really done; do not simulate data. "
            # §4WF (req 000fe1a0): "do NOT read the built files back" stood here beside "do it NOW" — the
            # experiment needed the protocol the batch had just written
            "Read what this task needs (its protocol, its inputs); do not pull the other built files "
            "back into this turn."
        )
    if batch.stop_reason == "needs_user":
        # §4SR: req 4609b359 read the generic text below as "do not re-run
        # autoadvance", wondered for 70 s whether "proceed with all tasks"
        # answered the gate, then promised "say continue and I resume from
        # Task 1" — which autoadvance never does for a waiting task
        return (
            f"Autonomous batch ran {ran} task(s) ({done} DONE{tail}{gated}). "
            f"{blurb}{fail_list} STOP now: tell the user EXACTLY which tasks "
            f"completed, which did not, and what each waiting task asks of them. "
            f"A request to run all tasks is NOT the answer to a gate — ask about "
            f"each waiting task by name. When the user answers, do that task "
            f"yourself in that turn and close it with task_update (setting it back "
            f"to pending may gate it again), then call autoadvance for whatever is "
            f"still open. {no_reload}"
        )
    if stopped_early:
        return (
            f"Autonomous batch ran {ran} task(s) ({done} DONE{tail}{gated}). "
            f"{blurb}{fail_list} STOP now: tell the user EXACTLY which tasks "
            f"completed and which did not, and ask how to proceed (retry the "
            f"failed task(s), refine them, or take over). Do NOT keep building the "
            f"project yourself in this turn; in the turn where the user has "
            f"answered (or the fix is in), calling autoadvance again is how to "
            f"continue — it picks up from where this run stopped. {no_reload}"
        )
    # §4XO (final run, req c02a70d1): an unclosed task's turn fell to the generic "report … then wait" while the owner
    # had asked for every task — the model's thinking quoted it and overrode it ("but the pending request is 'proceed
    # with all tasks'"), finished the task and went on. One instruction that says which applies when.
    if batch.stop_reason == "task_unclosed":
        return (
            f"Autonomous batch ran {ran} task(s) ({done} DONE{tail}{gated}). "
            f"{blurb}{fail_list} If the user asked for the whole project, finish THAT task now: do only what its "
            f"summary says is left (its own files — read a large one by line range), run its check, close it with "
            f"task_update, then call autoadvance again for the rest. Otherwise tell the user what is left of it and "
            f"wait. Never rebuild another task's files in this turn."
        )
    # §4UI: one instruction per stop — "hard_cap" said "call autoadvance
    # again" AND "STOP"; a failure stop said "retry those" AND "STOP"
    if batch.stop_reason == "hard_cap":
        return (
            f"Autonomous batch ran {ran} task(s) ({done} DONE{tail}{gated}). "
            f"{blurb}{fail_list} If the user asked for the whole project, call "
            f"autoadvance again now — it picks up where this run stopped; "
            f"otherwise report what was built and wait. {no_reload}"
        )
    return (
        f"Autonomous batch ran {ran} task(s) ({done} DONE{tail}{gated}). "
        f"{blurb}{fail_list} Report to the user what was built"
        + (" and which task(s) failed, and ask whether to retry or fix them"
           if failed_ids else "")
        + f", then wait for their next direction. {no_reload}"
    )


def _still_closed_note(store, project_id) -> Dict[str, str]:
    """§5AZ: open work was added to a project that stays PAUSED / DONE (an unattended turn's add: only the owner takes
    a project out of either) — the caller is told it will not run by itself."""
    st = str((store.get_project(project_id) or {}).get("status") or "").upper()
    if st not in ("PAUSED", "DONE"):
        return {}
    return {"project_note": f"the project stays {st}: the user set that and only the user takes it back — the new "
                            f"work is on its list and runs after that"}


def _resolve_store(context) -> Optional[ProjectStore]:
    return getattr(context, "project_store", None)


# A project in one of these states is finished — the duplicate-create guard
# treats it as superseded (a same-title `create` starts a fresh project)
# rather than reusing it.
_TERMINAL_PROJECT_STATUSES = {"DONE", "FAILED", "BLOCKED", "ARCHIVED"}


def _resolve_project_ref(store, project_id: Optional[str],
                         title: str = "") -> tuple:
    """Resolve a project reference to a concrete id.

    Users (and the model on their behalf) refer to projects by NAME —
    e.g. "delete the minecraft clone project" — but the destructive
    actions key on the opaque hex id. When the given ``project_id`` isn't a
    real id, fall back to a case-insensitive title match (also accepting an
    explicit ``title``). This is what stops a delete from silently no-
    op'ing when a name was passed where an id was expected.

    Returns ``(resolved_id, error)``:
      * a real id was found            → (id, None)
      * exactly one title match        → (id, None)
      * several title matches          → (None, "ambiguous … <ids>")
      * nothing matched                → (None, None)
    """
    if project_id:
        try:
            if store.get_project(project_id):
                return project_id, None
        except Exception:
            pass
    needle = (title or project_id or "").strip().lower()
    if not needle:
        return None, None
    try:
        matches = [p for p in store.list_projects()
                   if (p.get("title") or "").strip().lower() == needle]
    except Exception:
        matches = []
    if len(matches) == 1:
        return matches[0]["id"], None
    if len(matches) > 1:
        listing = ", ".join(f"{p['id']} ({p['status']})" for p in matches)
        return None, (
            f"ambiguous: {len(matches)} projects are titled '{needle}'. "
            f"Pass a specific project_id — candidates: {listing}"
        )
    return None, None


def _is_subtask_object(obj) -> bool:
    """A parsed JSON value shaped like a subtask object (r4: one rule for a
    bare object and a list item)."""
    return isinstance(obj, dict) and any(k in obj for k in ("description", "task", "title",
                                                             "kind", "task_kind", "deliverable"))


def _split_declared_subtasks(value, deps_out: Optional[Dict[str, Any]] = None):
    """§4SU Phase 2: ``subtasks`` items may be objects
    ``{"description", "kind", "deliverable"}``. Returns (the value with each
    object turned into its description — ``→ deliverable`` appended — and
    {description: kind}). Strings pass through (undeclared). Raises
    ValueError on an unknown kind or an object with no description.

    §4UL: an object may also carry ``depends_on`` — task ids, or 1-based
    positions in the same list; ``[]`` declares the task independent of plan
    order. When ``deps_out`` is given it receives ``{"order": [desc, …],
    "deps": {desc: [refs]}}`` (only the objects that declared one)."""
    from ..core.task_kind import normalize_kind, with_deliverable
    raw = value
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:                                       # r3: one object, not in a list —
            _one = json.loads(raw)                 # r4: only when it IS one ("{name} for
        except ValueError:                         # the {site}" is text)
            _one = None
        if _is_subtask_object(_one):
            raw = [_one]
    if isinstance(raw, str) and re.match(r"\s*\[\s*\{", raw):    # r2: "[draft] write {name}" is text
        try:
            raw = json.loads(raw)
        except ValueError:
            # r1 MINOR: an unreadable list of objects became ONE task of JSON text
            raise ValueError("`subtasks` looks like a JSON list of objects but does not parse — "
                             "pass a list of {description, kind, deliverable} objects")
    if not isinstance(raw, list):
        return value, {}
    out: List[Any] = []
    kinds: Dict[str, str] = {}
    for item in raw:
        if isinstance(item, str) and item.strip().startswith("{") and item.strip().endswith("}"):
            try:                                      # r1 MINOR: one object per string
                _obj = json.loads(item)
                if _is_subtask_object(_obj):
                    item = _obj    # (r2 NIT: other JSON text stays text; r3: a subtask-shaped one
                                   #  is judged as the dict form is — no description is refused)
            except ValueError:
                pass
        if isinstance(item, dict):
            desc = str(item.get("description") or item.get("task") or item.get("title") or "").strip()
            if not desc:
                raise ValueError(f"a subtask object needs a description: {str(item)[:120]}")
            desc = with_deliverable(desc, item.get("deliverable"))
            k = normalize_kind(item.get("kind") or item.get("task_kind"))
            if k:
                kinds.setdefault(desc, k)
            if deps_out is not None and "depends_on" in item:     # §4UL
                _d = item.get("depends_on")
                _d = [] if _d in (None, "", [], "none") else (_d if isinstance(_d, list) else [_d])
                deps_out.setdefault("deps", {})[desc] = [str(x).strip() for x in _d
                                                         if str(x).strip()]
            out.append(desc)
        else:
            out.append(item)
    if deps_out is not None:
        deps_out["order"] = [str(x or "").strip() for x in out]
    return out, kinds


def _set_independent(store, project_id: str, add=(), drop=()) -> None:
    """§4UL: the ids declared independent of plan order (metadata ``independent_tasks``)."""
    add, drop = {str(x) for x in add}, {str(x) for x in drop}
    if not add and not drop:
        return
    from ..core.project_advancer import _bump_meta

    def _m(m):
        cur = [x for x in (m.get("independent_tasks") or []) if x not in drop]
        cur += [x for x in sorted(add) if x not in cur]
        if cur:
            m["independent_tasks"] = cur
        else:
            m.pop("independent_tasks", None)
        return m
    _bump_meta(store, project_id, _m)


def _apply_declared_deps(store, project_id: str, pairs, declared) -> List[str]:
    """§4UL: write the ``depends_on`` the subtask objects declared, after the
    tasks exist. ``pairs`` = [(task_id, description)] in creation order;
    ``declared`` = the ``deps_out`` of :func:`_split_declared_subtasks`. A
    number is a 1-based position in the subtasks list; anything else must be
    a task id of this project. Returns notes for refs that resolved to nothing."""
    deps = (declared or {}).get("deps") or {}
    if not deps or not pairs:
        return []
    order = (declared or {}).get("order") or []
    by_desc: Dict[str, str] = {}
    for tid, d in pairs:
        by_desc.setdefault(str(d or "").strip(), tid)
    from ..memory.projects import _canon_id as _canon_pid
    known = {str(t.get("id")) for t in (store.list_tasks(project_id) or [])}
    notes: List[str] = []
    independent: List[str] = []
    for desc, refs in deps.items():
        tid = by_desc.get(str(desc).strip())
        if not tid:
            continue                       # dropped (blank or a duplicate of an existing task)
        if not refs:
            independent.append(tid)
            store.update_task(tid, depends_on=[])
            continue
        resolved: List[str] = []
        for r in refs:
            if re.fullmatch(r"\d{1,3}", r):
                i = int(r) - 1
                tgt = by_desc.get(order[i]) if 0 <= i < len(order) else None
            else:
                tgt = _canon_pid(r) if _canon_pid(r) in known else None
            if tgt and tgt != tid and tgt not in resolved:
                resolved.append(tgt)
            elif not tgt:
                notes.append(f"'{desc[:50]}': depends_on {r!r} matches no task — ignored")
        if resolved:                       # none resolved: the plan's own order stands
            store.update_task(tid, depends_on=resolved)
    _set_independent(store, project_id, add=independent)
    return notes


def _coerce_str_list(value) -> Optional[List[str]]:
    """Normalize a parameter that the schema declares as ``array<string>``
    but small LLMs routinely pass as a bare string.

    Behavior:
      - ``None`` → ``None`` (caller treats as "not provided")
      - already a list → strip / drop blanks / drop non-strings
      - a string → split on newlines first, fall back to commas if a
        single line was passed. This rescues the symptom from the trace
        where iterating a string passed character-by-character created
        one task per character.

    Returning ``None`` instead of ``[]`` distinguishes "user didn't pass
    this" from "user explicitly passed an empty list" — the difference
    matters for ``task_update`` where ``alternatives=[]`` should clear
    the list.
    """
    if value is None:
        return None
    if isinstance(value, list):
        out: List[str] = []
        for item in value:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
            elif item:
                out.append(str(item).strip())
        return out
    if isinstance(value, str):
        stripped = value.strip()
        # JSON-array string: happens when the model emits a tool call
        # whose "array<string>" parameter is serialized as a single
        # string like `'["design", "implement"]'`. Qwen-family models
        # do this regularly, which was the failure mode in the
        # 2026-04-19 trace where task_decompose collapsed to 1 task.
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return _coerce_str_list(parsed)
            except (json.JSONDecodeError, ValueError):
                pass  # fall through to newline / marker handling
        # Preferred path: the model used newlines (what we told it to do).
        if "\n" in value:
            parts = value.split("\n")
            return [p.strip() for p in parts if p and p.strip()]
        # Fallback for the real-world symptom where the XML tool-call
        # parser flattens the newlines: detect numbered or bulleted
        # list markers embedded in a single line. This ONLY fires when
        # there are at least two such markers, which makes misfiring
        # on "step 1. do the thing" sentences extremely unlikely.
        marker_spans = _list_marker_spans(value)
        if len(marker_spans) >= 2:
            parts: List[str] = []
            for i, (start, end) in enumerate(marker_spans):
                seg_end = marker_spans[i + 1][0] if i + 1 < len(marker_spans) else len(value)
                segment = value[end:seg_end].strip(" \t.,;")
                if segment:
                    parts.append(segment)
            if parts:
                return parts
        # Single string, no list structure → keep it whole.
        return [value.strip()] if value.strip() else []
    # Fall through for unexpected types — log and drop rather than crash
    logger.debug("unexpected type for string-list param: %r", type(value))
    return []


_TASK_LIST_SLIM_FIELDS = (
    "id", "parent_id", "description", "status", "depth", "position",
    "result_summary", "kind",
    "depends_on",        # §4WF (req 000fe1a0): a close was refused on an order the list did not show
)


# Matches list item markers at string start or after whitespace:
#   "1. "  "2) "  "10. "   (numbered)
#   "- "   "* "   "• "     (bulleted)
# The leading boundary is "start of string" or whitespace, captured so
# we know where the previous segment ended. The marker itself (number
# + punctuation or bullet) is the piece we strip off the next segment.
_LIST_MARKER_RE = re.compile(
    r"(?:^|(?<=\s))(?P<marker>(?:\d{1,3}[.)]\s+|[-*•]\s+))",
)


def _list_marker_spans(value: str) -> List[tuple]:
    """Return (start, end) spans of every list marker found in value.

    ``start`` is the index where the marker begins; ``end`` is the index
    where the task text begins (i.e. just past the marker). At least
    two markers must be present for the caller to treat this as a list
    — a single "Step 1. Plan this" in prose is not a list.
    """
    spans: List[tuple] = []
    for m in _LIST_MARKER_RE.finditer(value):
        spans.append((m.start("marker"), m.end("marker")))
    return spans


def _link_project_in_graph(context, project_id: str, title: str):
    """Register a project as a node in the knowledge graph so the
    existing spreading-activation retrieval can surface its tasks when
    the user's query touches adjacent topics.

    No-op when graph_memory is unset (tests, worker contexts).
    """
    gm = getattr(context, "graph_memory", None)
    if gm is None:
        return
    try:
        gm.add_triplets([{
            "subject": f"project:{project_id}",
            "predicate": "HAS_TITLE",
            "object": title,
        }])
    except Exception:
        logger.debug("graph project link skipped", exc_info=True)


def _link_task_in_graph(context, project_id: str, task_id: str, description: str):
    gm = getattr(context, "graph_memory", None)
    if gm is None:
        return
    try:
        gm.add_triplets([
            {"subject": f"project:{project_id}",
             "predicate": "HAS_TASK", "object": f"task:{task_id}"},
            {"subject": f"task:{task_id}",
             "predicate": "HAS_DESCRIPTION", "object": description[:120]},
        ])
    except Exception:
        logger.debug("graph task link skipped", exc_info=True)


def _remove_project_changelog(context, project_id: str) -> bool:
    """§4MN: a hard delete leaves no per-project `CHANGELOG.<id>.md` in the
    workspace root (22 of them, 234 KB, outlived their projects). Only this
    project's file; best-effort."""
    try:
        wm = getattr(context, "workspace_model", None)
        root = getattr(wm, "root", None)
        pid = str(project_id or "").strip()
        if root is None or not pid or not re.fullmatch(r"[A-Za-z0-9_-]+", pid):
            return False
        f = Path(root) / f"CHANGELOG.{pid}.md"
        if f.is_file() and not f.is_symlink():
            f.unlink()
            return True
    except Exception as e:  # noqa: BLE001
        logger.debug("project changelog removal skipped: %s", e)
    return False


def _forget_project_episodes(context, project_id: str, title: str) -> int:
    """§4MJ: hard delete's episode leg — the episodes naming the project (by
    id, and by its title when no live project shares it) are archived and
    deleted, like its graph edges. Best-effort: the delete already
    succeeded."""
    em = getattr(context, "episodic_memory", None)
    if em is None or not hasattr(em, "forget_project"):
        return 0
    try:
        store = getattr(context, "project_store", None)
        live = [p.get("title") for p in (store.list_projects() if store is not None else [])
                if p.get("id") != project_id]
        n = em.forget_project(project_id, title=title, live_titles=live,
                              vector_memory=getattr(context, "memory_system", None))
        if n:
            pretty_log("Project Episodes", f"deleted {project_id}: forgot {n} episode(s)", icon=Icons.MEM_WIPE)
        return n
    except Exception:  # noqa: BLE001
        logger.debug("project episode forget skipped", exc_info=True)
        return 0


def _unlink_project_in_graph(context, project_id: str, title: str):
    """Hard delete's graph leg: remove every edge naming the project, so
    recall stops telling the model the user works on it (live 2cb40b10
    rebuilt a deleted project from `user RESUMES project <id>`). The title
    edges (generic `project HAS_TITLE` and the title-named node) stay while
    another project has that title. Best-effort: the delete already
    succeeded."""
    gm = getattr(context, "graph_memory", None)
    if gm is None or not hasattr(gm, "forget_project"):
        return
    try:
        from ..memory.graph import GraphMemory
        key = GraphMemory.project_title_key
        store = getattr(context, "project_store", None)
        t = key(title)
        shared = bool(t) and store is not None and any(
            key(p.get("title")) == t
            for p in store.list_projects() if p.get("id") != project_id)
        n = gm.forget_project(project_id, title=title, forget_title=not shared)
        if n:
            pretty_log("Project Graph", f"deleted {project_id}: removed {n} "
                       f"graph edge(s)", icon=Icons.MEM_WIPE)
    except Exception:
        logger.debug("graph project unlink skipped", exc_info=True)


def _link_concepts_in_graph(context, project_id: str):
    """Extract the project's libraries/techniques and link them to SHARED
    canonical nodes in the knowledge graph (feature 3A) so cross-project
    retrieval can bridge projects that use the same tech. Re-runnable —
    add_triplets is idempotent (re-adds just bump edge weight). Best-effort.
    """
    gm = getattr(context, "graph_memory", None)
    store = getattr(context, "project_store", None)
    if gm is None or store is None or not project_id:
        return
    try:
        from ..core.project_concepts import link_project_concepts
        proj = store.get_project(project_id)
        if proj:
            if getattr(store, "sandbox_root", None):    # §5AT r2 (R2-S2): a moved data folder — the folder here
                _here = store.project_folder(project_id, recorded=proj.get("workspace_dir"))
                proj = dict(proj, workspace_dir=str(_here or proj.get("workspace_dir") or ""))
            link_project_concepts(gm, proj)
    except Exception:
        logger.debug("graph concept link skipped", exc_info=True)


#: §4LP: every "fork a new version" steer — a probe whose blocked command
#: met this text forked the owner's released Chess Coach v3 into a v4 that the
#: idle advancer then built (and failed). A fork is the owner's change request.
FORK_ONLY_IF_ASKED = ("Fork ONLY when the user asked for a change to this app — never to get "
                      "around this block, to retry a command, or for a test.")


_CONFIRMED_ACTIONS = {
    "release": "RELEASE it — the app becomes immutable; changes then need a new version",
    "unrelease": "UN-RELEASE it — the released app becomes editable again",
    "delete": "PERMANENTLY DELETE it — the record, its tasks and its workspace files",
}


def _probe_turn_now(nested: bool = True) -> bool:
    """A probe request — and (§5AT r2 F4, ``nested``) a turn that a still-running probe turn started
    (`utils.logging.under_live_probe`): the project it creates is the probe's own, and it may act on no
    owner's project."""
    try:
        from ..utils.logging import (request_id_context, is_probe_request_id,
                                     request_origin_context, ORIGIN_PROBE)
        from ..utils.logging import under_live_probe
        return (is_probe_request_id(str(request_id_context.get() or ""))
                or str(request_origin_context.get() or "") == ORIGIN_PROBE
                or (nested and under_live_probe()))
    except Exception:  # noqa: BLE001
        return False


def _mark_probe_project(store, pid) -> None:
    """§5AT M4: a project a PROBE request makes — by `clone` or `promote_from_context`, as by `create` (§4LP)
    — is marked `probe_created`: the files wall (`file_system.probe_write_refusal`) and `_who_may_act` let a
    probe write and clean up only such a project (a probe could not write into its own clone). Never raises."""
    if not _probe_turn_now():
        return
    try:
        store.update_project(pid, metadata={"probe_created": True})       # merges (§4LZ C2)
    except Exception:  # noqa: BLE001
        logger.warning("probe project %s not marked probe_created", pid, exc_info=True)


#: §4MM: the owner's words REFUSING a project ("don't create a project, just do
#: it" — turns 40/43, after two unasked creates). §4UI: the ONE create check
#: left — the ask/build word lists that tried to tell an asked-for project
#: from an unasked one were removed (the model decides).
# r2: only a negated CREATE ("don't create/make/start a project") or
# "without a project" — "I have no project for this, please set one up",
# "don't stop until the project is finished" are asks, not refusals
_NO_PROJECT_RE = re.compile(
    r"(?<!\w)(?:(?:don'?t|do\s+not|never|no\s+need\s+to)\s+(?:\w+\s+)?"
    r"(?:create|make|start|open|set\s+up|spin\s+up)\s+(?:a\s+|any\s+|the\s+|new\s+|another\s+)*projects?"
    r"|without\s+(?:creating\s+|making\s+)?(?:a\s+|any\s+)?(?:new\s+)?projects?"
    r"|(?:μην|μη)\s+(?:φτιάξεις|φτιαξεις|δημιουργήσεις|δημιουργησεις|ανοίξεις|ανοιξεις)\s+(?:\w+\s+)?(?:πρότζεκτ|προτζεκτ|έργο|εργο)"
    r"|χωρίς\s+(?:\w+\s+)?(?:πρότζεκτ|προτζεκτ|έργο|εργο))(?!\w)", re.IGNORECASE)
def _create_not_requested(context) -> str:
    """The refusal text when an INTERACTIVE turn (the owner's or a probe's)
    creates a project the request did not ask for, else "". Background
    runs (scheduled, autonomous, sub-agents) are not gated here."""
    try:
        from ..core.agent import turn_origin
        if turn_origin(context) not in ("user", "probe"):
            return ""
    except Exception:  # noqa: BLE001
        return ""
    ask = str(getattr(context, "last_user_content", "") or "")
    if not ask.strip():
        return ""
    # §4RZ step 4 (s4-r2): a "no project" the user sent mid-turn refuses
    # too — and nothing added mid-turn REVERSES a "no" (s4-r1's newest-wins
    # let "start with the tokenizer" — a build verb, not a word about a
    # project — undo "don't create a project": the §4MM class)
    try:
        from ..utils.provenance import added_user_messages
        _texts = [ask] + [str(t) for t in added_user_messages()]
    except Exception:  # noqa: BLE001
        _texts = [ask]
    if any(_NO_PROJECT_RE.search(_t) for _t in _texts):
        return ("NOT created: the owner said not to create a project. Do the task directly in this "
                "conversation now.")
    # §4UI (heuristics review #5): otherwise the MODEL decides. The verb lists
    # that tried to tell an asked-for project from an unasked one missed "write
    # me a snake game", "I need a webOS with apps" and every Greek ask
    # ("θέλω…", "γράψε μου…", "κάνε…"); a second refusal closed the tools.
    return ""


def _stored_evidence(summary) -> str:
    """§4SU Phase 0 (audit 2): a task's stored result is close evidence only
    when the SYSTEM did not write it — a hold ("… not closed unattended"), a
    gate park ("human gate: …"), a review flag or a model-experiment hold
    closed a visual / constrained task DONE with no result at all."""
    text = str(summary or "").strip()
    if not text:
        return ""
    from ..core.project_advancer import _HELD_MARK, MODEL_EXPERIMENT_PREFIX
    low = text.lower()
    # §4SU Phase 1 r1 M1: a roll-up refusal ("not closed: …") quotes the
    # very postcondition it refused — it is the system's text, not evidence
    if (_HELD_MARK in low or low.startswith("human gate:") or low.startswith("not closed:")
            or low == "flagged for human review"
            or low.startswith(MODEL_EXPERIMENT_PREFIX.lower())):
        return ""
    return text


def _current_request_id() -> str:
    try:
        from ..utils.logging import request_id_context
        return str(request_id_context.get() or "")
    except Exception:  # noqa: BLE001
        return ""


def _record_constraint_override(store, project_id: str, tid: str, why: str, violation: str) -> None:
    """§4UK: the agent went over a constraint with a stated reason — on the record, never a wait."""
    try:
        store.log_event(project_id, tid, "constraint_override",
                        {"req": _current_request_id(), "reason": str(why)[:300],
                         "violation": str(violation or "")[:300]})
        store.append_ledger(project_id, f"WENT OVER a constraint on task {tid}: {str(why)[:200]}")
    except Exception:  # noqa: BLE001
        logger.warning("constraint override not recorded", exc_info=True)


def _owner_turn_now() -> bool:
    """Is this the OWNER's own turn? Not a probe, a scheduled task, a
    sub-agent or any other background run (review M5: a `sched-`/`sub-`
    autoadvance counted as the owner — it set autopilot, skipped the
    unattended hold and hid from the digest). Web, CLI and Slack owner turns
    carry a request id; a call outside any request reads "SYSTEM" and is
    not the owner."""
    try:
        from ..utils.logging import request_id_context
        rid = str(request_id_context.get() or "")
    except Exception:  # noqa: BLE001
        return False
    from .memory import _not_the_user
    return not _not_the_user(rid)


def _owner_task_turn(context=None) -> bool:
    """§4UL review M4: a project task's turn (`core/project_turns`, ``sub-ptask-…``) run by the OWNER's own
    request — it acts with the owner's authority (a stated constraint exception goes through, recorded), like
    the owner's turn it runs inside. An unattended, scheduled or probe batch's turn is not the owner."""
    try:
        from ..utils.logging import request_id_context
        from ..core.project_turns import TASK_TURN_RID_PREFIX
        from ..core.request_scope import ORIGIN_OWNER, current_scope
        from ..memory.projects import request_root
        rid = str(request_id_context.get() or "")
        if not rid.startswith(TASK_TURN_RID_PREFIX):
            return False
        _sc = current_scope()                     # the turn's own scope (`run_leaf_turn` installs it)
        if _sc is None or getattr(_sc, "origin", "") != ORIGIN_OWNER:
            return False
        root = request_root(rid)
        from .memory import _not_the_user
        return bool(root and root != rid and not _not_the_user(root))
    except Exception:  # noqa: BLE001
        return False


def _project_of_path(store, path) -> tuple:
    """(project_id, path relative to the project folder) for a path inside
    ``<sandbox>/projects/<id>/``, else ("", "")."""
    root = getattr(store, "sandbox_root", None)
    if not root or not path:
        return "", ""
    p = Path(str(path))
    if not p.is_absolute():
        p = Path(root) / p
    try:
        rel = p.resolve(strict=False).relative_to((Path(root) / "projects").resolve(strict=False))
    except (ValueError, OSError):
        return "", ""
    if len(rel.parts) < 2:                      # the folder itself, not a file in it
        return "", ""
    from ..memory.projects import _canon_id
    return _canon_id(rel.parts[0]), Path(*rel.parts[1:]).as_posix()


def _owner_root_of_starter(starter: str, launches: dict, depth: int = 0) -> str:
    """§4UO: the OWNER request a job's starter acts for, else "":
      * an owner request → itself;
      * another job's wake (`job-<8hex>`) → that job's own starter, followed (≤4 hops): a wake that starts a
        job of its own is still the owner's request continued;
      * a project task's turn (`sub-ptask-…`) → its root request when that is the owner's (`request_root`, the
        in-memory parent map; after a restart it is gone and the answer is "", the safe direction);
      * anything else (scheduled, sub-agent, probe, test) → ""."""
    starter = str(starter or "")
    if not starter or depth > 4:
        return ""
    from .memory import _not_the_user
    if re.fullmatch(r"job-[0-9a-f]{8}", starter):
        rec = launches.get(starter)
        return _owner_root_of_starter(str((rec or {}).get("started_by") or ""), launches, depth + 1) \
            if isinstance(rec, dict) else ""
    try:
        from ..core.project_turns import TASK_TURN_RID_PREFIX
        if starter.startswith(TASK_TURN_RID_PREFIX):
            from ..memory.projects import request_root
            root = request_root(starter)
            return root if root and root != starter and not _not_the_user(root) else ""
    except Exception:  # noqa: BLE001
        return ""
    return starter if not _not_the_user(starter) else ""


def _job_wake_starter(context) -> str:
    """§4UO: the OWNER request whose background job this turn is the wake of (`main._resume_after_job` runs it
    as ``job-<8hex>``, the job's own id, or ``sub-job-<8hex>`` when a scheduled task, sub-agent or test started
    it — a project task turn's job is never woken since §4XO, `main._started_by_task_turn`), else "". The starter comes from the HOST's launch record, never from the job's
    registry row (a sandbox command can rewrite that), and is resolved to the owner's request it acts for
    (`_owner_root_of_starter`: a wake's own job, an owner-run task turn's job). Never raises."""
    try:
        from ..utils.logging import request_id_context
        rid = str(request_id_context.get() or "")
        _m = re.fullmatch(r"(?:sub-)?(job-[0-9a-f]{8})", rid)
        if not _m:
            return ""
        from ..sandbox.jobs import get_job_supervisor
        sup = get_job_supervisor(getattr(context, "sandbox_manager", None))
        if sup is None:
            return ""
        launches = sup._load_launches() or {}
        rec = launches.get(_m.group(1))
        if not isinstance(rec, dict):
            return ""
        return _owner_root_of_starter(str(rec.get("started_by") or ""), launches)
    except Exception:  # noqa: BLE001
        return ""


def _change_ask(context, store=None, pid: str = "") -> str:
    """§4UO: the ask a change entry carries — the owner's message, or for a job's wake turn (whose "message"
    is the system's job-finished prompt) what it is: an unattended follow-up of the owner's ask."""
    starter = _job_wake_starter(context)
    if not starter:
        from ..core.screen_turn import words
        return " ".join(words(getattr(context, "last_user_content", "")).split())[:300]      # §4YN
    from ..utils.logging import request_id_context
    orig = ""
    try:
        if store is not None and pid:
            orig = next((str(c.get("ask") or "") for c in store.list_changes(pid, limit=20) or []
                         if str(c.get("req_id") or "") == starter and c.get("ask")), "")
    except Exception:  # noqa: BLE001
        orig = ""
    _jid = re.sub(r"^sub-", "", str(request_id_context.get() or ""))
    head = f"(unattended follow-up after background job {_jid} finished)"
    return " ".join(f"{head} {orig}".split())[:300]


def _owner_change_turn(context) -> bool:
    """§4UM: the turn's writes are the OWNER's changes — the owner's own request, or a project task's turn it
    runs; never a background / member / probe / simulated turn. §4UO: the wake turn of a job the owner's
    request started is that request's work continued, so its writes are logged too (req 671eea0c's wake
    edited browser.js 4× with no entry); its ask says it was unattended (`_change_ask`)."""
    # §4WF (req 000fe1a0): a task turn's context is marked simulated (`build_leaf_context`), so the three files
    # the owner's batch wrote were never noted — and the folder diff then dropped them as older than the
    # request's first noted write. A task turn of the owner's request is the owner's change.
    if getattr(context, "simulated", False) and not _owner_task_turn(context):
        return False
    if _job_wake_starter(context):
        return True
    if not (_owner_turn_now() or _owner_task_turn(context)):
        return False
    try:
        from ..core.request_scope import ORIGIN_OWNER, current_scope
        _sc = current_scope(context)
        if _sc is not None and getattr(_sc, "origin", ORIGIN_OWNER) != ORIGIN_OWNER:
            return False
    except Exception:  # noqa: BLE001
        pass
    return True


def begin_request_watch(context, request_id: str, user_text: str) -> None:
    """§4UM review M3: at an OWNER request's start — its message is the ask of every change it makes, and the
    project focused now is watched (its folder snapshot, diffed at the request's end). Never raises."""
    try:
        store = _resolve_store(context)
        if store is None or not _owner_change_turn(context):
            return
        from ..memory.projects import note_request_ask, seed_from_starter, watch_project
        pid = getattr(context, "current_project_id", None)
        _starter = _job_wake_starter(context)
        if _starter:
            user_text = _change_ask(context, store, pid or "")     # §4UO: not the job-finished prompt
            # §4UY P8: the job wrote after its starter flushed — diff from the folder as the starter left it
            seed_from_starter(_starter, request_id)
        from ..core.screen_turn import words
        user_text = words(user_text)                        # §4YN
        note_request_ask(request_id, user_text)
        proj = store.get_project(pid) if pid else None
        if proj and str(proj.get("status") or "").upper() != "RELEASED":
            watch_project(store, pid, rid=request_id, ask=user_text)
    except Exception:  # noqa: BLE001
        logger.debug("request watch not started", exc_info=True)


def prepare_project_write(context, path=None, project_id: str = "", evidence: bool = False) -> None:
    """§4UM review M3/M4: BEFORE a write / delete / move / command touches ``projects/<id>/`` (``path``, or the
    project id itself), the owner's request snapshots that project's folder (once) so the flush can diff it.
    Never raises."""
    try:
        store = _resolve_store(context)
        if store is None:
            return
        pid = project_id or (_project_of_path(store, path)[0] if path else "")
        if not pid:
            return
        if not _owner_change_turn(context):
            # §4UM round 2: an unattended task turn on a ready project writes for its own entry (opened at its
            # start) — mark it; nothing else is recorded outside the owner's turns
            # §4WF review 2: every task turn's context is simulated (`build_leaf_context`), so a
            # `not simulated` test here meant an unattended task turn never marked its entry (0 of the live
            # log's changes came from a task). `mark_task_write` marks only an entry the turn itself opened.
            from ..memory.projects import mark_task_write
            mark_task_write(store, pid, evidence=evidence)
            return
        proj = store.get_project(pid)
        if not proj or str(proj.get("status") or "").upper() == "RELEASED":
            return
        from ..memory.projects import watch_project
        from ..utils.logging import is_screen_turn
        # §4UM round 2: a writing tool is about to run here — only such a request's folder is diffed at its end
        # round 4: ``evidence`` only from a command that names write targets — a pinned `pytest` diffs, but alone
        # never makes an entry that lists no file
        watch_project(store, pid, ask=_change_ask(context) if is_screen_turn() else " ".join(str(getattr(context, "last_user_content", "") or "").split())[:300],
                      write=True, evidence=evidence)
    except Exception:  # noqa: BLE001
        logger.debug("project write not prepared for %s", path or project_id, exc_info=True)


#: §4UY P8: EVERY tools module that writes files (an AST walk finds them — tests/test_4uy_projects.py) is either
#: hooked itself (calls prepare_project_write / note_project_write(s) / note_system_path / mark_task_write) or
#: classified here: ("watched", <tool names>) — the registry watches the project folder before the tool runs, so
#: the request's folder diff logs what it wrote; or ("elsewhere", why) — it never writes a project's own files.
TOOL_WRITER_MODULES: Dict[str, tuple] = {
    "report_pdf": ("watched", ("report_pdf",)),
    "chart": ("watched", ("chart",)),                      # §4XZ: NAME.chart.json + NAME.chart.png
    "report_layout": ("elsewhere", "the print or chart job's own folder at the workspace root, removed after it (§4XS)"),
    "report_runner": ("elsewhere", "runs in the sandbox, writes into that print job's folder"),
    "report_markdown": ("elsewhere", "writes nothing: text to text"),
    "report_html": ("elsewhere", "writes nothing: text to text"),
    "report_charts": ("elsewhere", "writes nothing: reads a data file for a chart"),
    "probe_model": ("watched", ("probe_model",)),          # save_to: the transcript, written by the system
    "runs": ("watched", ("run",)),                         # a job / server started in the project folder
    "browser": ("elsewhere", "a screenshot is a check, never a change (§4UM round 2); the files of a "
                             "click are noted by browser_events (§5BD)"),
    "browser_runner": ("elsewhere", "the browser's own profile and temp files"),
    "browser_support": ("elsewhere", "the browser's own state files"),
    "checklist": ("elsewhere", "the system dir (checklists/<scope>.json)"),
    "vision": ("elsewhere", "an in-memory image buffer"),
    "face_region": ("elsewhere", "in-memory image buffers (§4VQ); image_gen saves the result and notes it"),
    "acquired_skills": ("elsewhere", "the skills store under the memory dir"),
    "darkweb_search": ("elsewhere", "its own cache files"),
    "search": ("elsewhere", "its own cache and stats files"),
    "introspect": ("elsewhere", "the system dir"),
    "memory": ("elsewhere", "the memory stores"),
    "forget_said": ("elsewhere", "the workspace model's own change logs in the system dir (§5BH)"),
    "quarantine": ("elsewhere", "the quarantine outside the workspace"),
    "subject_photos": ("elsewhere", "the photo cache folder (subject photos), never a project's"),
    "system": ("elsewhere", "the system dir"),
    "tasks": ("elsewhere", "the scheduler's files"),
    "scaffold": ("elsewhere", "called by file_system's write (template=), which notes each file it writes"),
    "shell_analysis": ("elsewhere", "writes nothing: command-text analysis (its str.replace reads as a write)"),
    "file_versions": ("elsewhere", "the previous copy a tool replaced, kept under GHOST_HOME (outside the "
                                   "sandbox) — the write itself is noted by file_system; `restore` writes through "
                                   "file_system, which notes it"),
}
PROJECT_FOLDER_WRITERS = tuple(t for kind, v in TOOL_WRITER_MODULES.values() if kind == "watched" for t in v)


def watch_tool_folder(context, folder) -> str:
    """§4UY P8: before a `PROJECT_FOLDER_WRITERS` tool runs in ``folder`` (a project's folder) — the project's
    folder is watched for the request's diff (`prepare_project_write`). The project id, or ""."""
    try:
        store = _resolve_store(context)
        if store is None or not folder:
            return ""
        pid = _project_of_path(store, Path(str(folder)) / "_")[0]
        if pid:
            prepare_project_write(context, project_id=pid)
        return pid
    except Exception:  # noqa: BLE001
        return ""


def with_project_write_watch(fn, context, folder_of):
    """The registry's wrapper for a `PROJECT_FOLDER_WRITERS` tool (synchronous: returns what ``fn`` returns)."""
    def _run(**kwargs):
        try:
            watch_tool_folder(context, folder_of())
        except Exception:  # noqa: BLE001
            pass
        return fn(**kwargs)
    _run.__wrapped__ = fn
    return _run


def with_task_evidence(name: str, fn, context, folder_of):
    """§4UY P7 (review): the registry's wrapper for `file_system` / `execute` — after a call, the project files it
    wrote, read or ran successfully are this request's evidence for a task that declares an existing file
    (`core.task_deliverable.note_tool_evidence`)."""
    import inspect

    def _run(**kwargs):
        out = fn(**kwargs)
        try:
            folder = folder_of()
        except Exception:  # noqa: BLE001
            folder = None

        def _note(res):
            try:
                from ..core.task_deliverable import note_tool_evidence
                note_tool_evidence(_current_request_id(), name, kwargs, res, folder)
            except Exception:  # noqa: BLE001
                pass
        if inspect.isawaitable(out):
            async def _awaited():
                res = await out
                _note(res)
                return res
            return _awaited()
        _note(out)
        return out
    _run.__wrapped__ = fn
    return _run


def note_project_write(context, path, reopen: bool = True) -> str:
    """§4UM (living projects; was §4UL 2d): a file the OWNER's turn wrote (or removed) in
    ``projects/<id>/`` is a change to that project, whatever the focus was.
    Call it after every successful write (``path`` absolute, or relative to
    the sandbox root).

    * nothing focused → this conversation's focus becomes that project;
    * the path is noted for the request's change-log entry (one entry per
      request, written at its end — `memory.projects.flush_change_log`; the
      folder diff there sees what the hooks did not);
    * a project the owner closed (DONE) reopens to ACTIVE ("ready") — no task,
      no question; the entry says "reopened by change #N";
    * a background/member/probe/simulated turn, a RELEASED project or a path
      outside projects/ → nothing.

    Returns a one-line note for the tool result when it reopened the
    project, else "". Never raises."""
    try:
        store = _resolve_store(context)
        if store is None:
            return ""
        pid, rel = _project_of_path(store, path)
        if not pid:
            return ""
        if not _owner_change_turn(context):
            from ..memory.projects import mark_task_write
            mark_task_write(store, pid)         # §4UM round 2: an unattended task turn's own entry
            return ""                       # (a project task's turn run by the owner's request writes for it)
        proj = store.get_project(pid)
        if not proj:
            return ""
        if not getattr(context, "current_project_id", None) and not _job_wake_starter(context):
            _set_current(context, pid)      # §4UO: a wake turn has no conversation whose focus it may set
        st = str(proj.get("status") or "").upper()
        if st == "RELEASED":
            return ""                       # immutable: changes go to create_version
        reopened = ""
        # round 4: ``reopen=False`` — a write that may not be FOR the project (a render saved while it is focused)
        # is logged, but only a file / command / lab write reopens a project the owner closed
        # §4UO review: a wake turn is logged but never reopens — only the owner opens a project they closed
        if reopen and st == "DONE" and not _job_wake_starter(context) and store.update_project(pid, status="ACTIVE"):
            reopened = "DONE"
        from ..memory.projects import note_change_write, watch_project
        ask = _change_ask(context, store, pid)
        # noted FIRST: a snapshot taken now (none before this write) is after it — the noted kind stands
        note_change_write(store, pid, rel, ask=ask, reopened_from=reopened)
        watch_project(store, pid, ask=ask, write=True)
        if reopened:
            return (f"Project {pid} was closed (DONE); this change reopened it — it stays open and the change "
                    f"is recorded in its change log (PROJECT_CHANGES.md) at the end of this request. Nothing to close.")
        return ""
    except Exception:  # noqa: BLE001
        logger.warning("project write not noted for %s", path, exc_info=True)
        return ""


#: §4XE: first path components that are never a conversation's own files (the project folders, the supervisors'
#: state) — never recorded, never copied by a promotion
_NOT_CONVERSATION_TOPS = frozenset({"projects", ".services", ".jobs", ".ghost", ".ghost_tmp"})


def note_workspace_path(context, rel, kind: str = "write") -> None:
    """§4XE (operator: promotion COPIES the files the conversation wrote): record a workspace path OUTSIDE projects/
    that this request's conversation wrote (or read) — the durable record a later `promote_from_context` reads.
    The owner is the run owner's rule (`labs._caller`): ``project:<id>`` for a project-pinned turn,
    ``conversation:<key>`` otherwise; no owner (a probe or a background turn without a conversation) = nothing.
    Never raises."""
    try:
        store = _resolve_store(context)
        rel = str(rel or "").strip().lstrip("/")
        if store is None or not rel or rel.split("/", 1)[0] in _NOT_CONVERSATION_TOPS:
            return
        from .labs import _caller
        _origin, owner, refusal = _caller(context)
        if refusal or not owner:
            return
        store.note_workspace_path(owner, rel, kind)
    except Exception:  # noqa: BLE001 — bookkeeping never breaks a write
        logger.debug("workspace path not recorded", exc_info=True)


#: §4XE r1 (operator): one promotion copies at most this much (files + bytes, every folder and file together); a
#: folder that would pass it is not copied at all (its server stays, said so)
PROMOTION_COPY_MAX_FILES = 20_000
PROMOTION_COPY_MAX_BYTES = 500 * 1024 * 1024
#: … and one folder's listing may take this long (a planted huge tree never ties the promotion up)
PROMOTION_COPY_WALK_S = 30.0


class PromotionCopy:
    """§4XE r1 (operator decision: promotion COPIES, servers follow). Nothing in the conversation's workspace is moved
    or changed: a promoted server's WHOLE folder is copied into ``projects/<pid>/<same relative path>`` (the server
    then restarts from the copy — `run`'s `_reown_service_run`), and the files the conversation wrote (its
    `workspace_paths` record) that lie outside those folders are copied the same way. Ownership no longer matters:
    the originals stay where they are, for the conversation and anyone else.

    Every walk, check and copy goes through `utils.host_paths` (the pinned walk from the outer sandbox root,
    O_NOFOLLOW at each component — §4XC): a link is never followed (skipped and listed), a path outside the
    workspace never reached; ``projects/``, ``.services``, ``.jobs``, ``.ghost``, ``.ghost_tmp`` are never copied.
    One bound for the whole promotion (`PROMOTION_COPY_MAX_FILES` / `_BYTES`): a folder that would pass it is not
    copied at all. Sync (file operations): callers run it off the event loop."""

    CONTAINER_ROOT = "/workspace"

    def __init__(self, store, conversation_key: str, project_id: str):
        self.owner = f"conversation:{conversation_key}" if conversation_key else ""
        self.pid = str(project_id)
        self.store = store
        root = getattr(store, "sandbox_root", None)
        self.root = Path(str(root)).resolve() if root else None
        self.files_left = PROMOTION_COPY_MAX_FILES
        self.bytes_left = PROMOTION_COPY_MAX_BYTES
        #: §4XE r3 F5: folders a server will follow (reserved at planning) → (files, bytes) — the bound is the
        #: promotion's, so a later folder is planned against what the earlier ones leave
        self.planned: Dict[str, tuple] = {}
        self._sized: Dict[str, tuple] = {}
        #: §4XE r4 F2: folders a live conversation JOB runs in — never copied (it keeps writing the original)
        self.job_folders: Dict[str, str] = {}
        #: §4XE r4 F1: copied folders whose files name the original folder's path (a virtualenv)
        self.path_notes: List[str] = []
        self.folders: List[str] = []              # folders copied whole
        self.copied: List[str] = []               # every file copied (workspace-relative)
        self.skipped: Dict[str, str] = {}         # path → why it was not copied (a link, over the bound, …)
        self.servers: List[str] = []              # one line per server: followed / stayed / rolled back
        try:
            rows = store.workspace_paths(self.owner) if (self.owner and self.root is not None) else {}
        except Exception:  # noqa: BLE001 — no record readable = no extra files (said so by the caller)
            logger.warning("conversation file record not read", exc_info=True)
            rows = {}
        self.written = sorted(p for p, k in rows.items() if "write" in k)
        self.read_only = sorted(p for p, k in rows.items() if "write" not in k)
        self.recorded = bool(self.written)

    # -- paths ---------------------------------------------------------------------------------------------

    @staticmethod
    def _under(rel: str, wrel: str) -> bool:
        return wrel == "" or rel == wrel or rel.startswith(wrel.rstrip("/") + "/")

    def container_dir(self, wrel: str) -> str:
        """Where the workspace folder ``wrel`` is copied, as the container sees it ("" = the project folder)."""
        base = f"{self.CONTAINER_ROOT}/projects/{self.pid}"
        return f"{base}/{wrel.strip('/')}" if wrel.strip("/") else base

    @classmethod
    def workspace_rel(cls, container_path) -> Optional[str]:
        """``/workspace/a/b`` → ``a/b`` ("" for the root); None for a path outside the workspace, inside projects/
        or a supervisor folder, or with ``..``."""
        p = str(container_path or "").strip()
        if not p:
            return None
        p = os.path.normpath(p) if ".." not in p.split("/") else p
        if p.rstrip("/") == cls.CONTAINER_ROOT:
            return ""
        if not p.startswith(cls.CONTAINER_ROOT + "/"):
            return None
        rel = p[len(cls.CONTAINER_ROOT) + 1:].strip("/")
        parts = Path(rel).parts
        if ".." in parts or (parts and parts[0] in _NOT_CONVERSATION_TOPS):
            return None
        return rel

    def rewrite(self, command: str, wrel: str) -> str:
        """EVERY occurrence of the folder ``wrel``'s absolute container path in ``command`` (a cd anywhere, a script
        path, `--directory X`, `X/sub`) → the copy's path. A longer name (`/workspace/app2` for `app`) or a path
        that merely ends in it (`/x/workspace/app`) is not touched."""
        if not wrel or not command:
            return command
        old = f"{self.CONTAINER_ROOT}/{wrel.strip('/')}"
        pat = re.compile(r"(?<![\w./~-])" + re.escape(old) + r"(?![\w.-])")
        return pat.sub(lambda _m: self.container_dir(wrel), str(command))

    def copied_folder(self, wrel: Optional[str]) -> bool:
        return wrel is not None and any(self._under(wrel, f) for f in self.folders)

    # -- copying -------------------------------------------------------------------------------------------

    def _list_folder(self, wrel: str):
        """``(files, dirs, links, why)``: the regular files (with sizes) and folders under ``wrel`` (pinned walk,
        nothing followed); ``why`` set when the folder cannot be copied whole (missing, a link, over the bound)."""
        import stat as _stat
        from ..utils.host_paths import WalkBudget, pinned_parent, walk_fd
        files: List[tuple] = []
        dirs: List[str] = []
        links: List[str] = []
        budget = WalkBudget(self.files_left + 1, PROMOTION_COPY_WALK_S)
        total = 0
        parent = str(Path(wrel).parent)
        errs: List[str] = []
        try:
            with pinned_parent(self.root, self.root / wrel) as (dfd, name):
                try:
                    st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
                except FileNotFoundError:
                    return [], [], [], "its folder is gone"
                if not _stat.S_ISDIR(st.st_mode):
                    return [], [], [], "its folder is a link or not a folder — never followed"
                for dirpath, _dn, fnames, fd in walk_fd(name, dfd, budget=budget,
                                                        onerror=lambda e: errs.append(str(e))):
                    rel_dir = dirpath if parent in ("", ".") else f"{parent}/{dirpath}"
                    dirs.append(rel_dir)
                    for f in fnames:
                        rel = f"{rel_dir}/{f}"
                        try:
                            fst = os.stat(f, dir_fd=fd, follow_symlinks=False)
                        except OSError:
                            continue                                  # vanished meanwhile
                        if _stat.S_ISLNK(fst.st_mode):
                            links.append(rel)
                        elif _stat.S_ISREG(fst.st_mode):
                            files.append((rel, fst.st_size))
                            total += fst.st_size
                        else:
                            self.skipped[rel] = "not a regular file"
        except (OSError, ValueError, RuntimeError):
            return [], [], [], "its folder is outside the workspace or behind a link — never followed"
        if budget.exhausted or len(files) > self.files_left:
            return [], [], [], (f"its folder has more than {self.files_left} files (or took too long to list) — "
                                f"over the promotion's copy bound")
        if total > self.bytes_left:
            return [], [], [], (f"its folder holds {total // (1024 * 1024)} MB — over the promotion's copy bound "
                                f"({self.bytes_left // (1024 * 1024)} MB left)")
        if errs:
            return [], [], [], "part of its folder could not be read"
        return files, dirs, links, None

    def plan_folder(self, wrel: Optional[str]) -> Optional[str]:
        """None when the folder ``wrel`` can be copied whole now; else why not (nothing is copied here)."""
        if wrel is None:
            return "it runs outside the workspace's own files"
        if wrel == "":
            return "it runs from the workspace root"
        if self.root is None:
            return "no workspace"
        for jf, jname in self.job_folders.items():           # r4 F2: a live job writes it
            if self._under(jf, wrel) or self._under(wrel, jf):
                return f"a job is still running in {jf}/ ({jname})"
        if self.copied_folder(wrel) or any(self._under(wrel, w) for w in self.planned):
            return None
        # r3 F5: what the OTHER reserved folders take is not left for this one (a folder inside this one is
        # part of it)
        other = [v for w, v in self.planned.items() if not self._under(w, wrel)]
        f0, b0 = self.files_left, self.bytes_left
        self.files_left -= sum(v[0] for v in other)
        self.bytes_left -= sum(v[1] for v in other)
        try:
            files, _d, _l, why = self._list_folder(wrel)
        finally:
            self.files_left, self.bytes_left = f0, b0
        if why is None:
            self._sized[wrel] = (len(files), sum(sz for _r, sz in files))
        return why

    def reserve(self, wrel: str) -> None:
        """§4XE r3 F5: a server WILL follow the folder ``wrel`` (planned just before) — its size counts against
        the bound for every folder planned after it."""
        if wrel in self._sized and not any(self._under(wrel, w) for w in self.planned):
            for w in [w for w in self.planned if self._under(w, wrel)]:
                self.planned.pop(w)
            self.planned[wrel] = self._sized[wrel]

    def _copy_one(self, rel: str) -> Optional[str]:
        """Copy one regular file to the project folder; None or why it was not."""
        from ..utils.host_paths import copy_file_under
        try:
            copy_file_under(self.root, self.root / rel, self.root / "projects" / self.pid / rel)
        except FileExistsError:
            return None if rel in self.copied else "the project folder already has a file at that path"
        except (OSError, ValueError, RuntimeError) as e:
            return f"could not be copied ({type(e).__name__}: a link or not a regular file is never followed)"
        self.copied.append(rel)
        return None

    def copy_folder(self, wrel: Optional[str]) -> Optional[str]:
        """Copy the folder ``wrel`` WHOLE (files, folders; links skipped and listed). None = copied (or already);
        else why nothing was copied — a file that failed undoes what this call copied, so a server never starts
        from a partial copy. Never raises."""
        why = self.plan_folder(wrel)
        if why is not None or self.copied_folder(wrel):
            return why
        try:
            from ..utils.host_paths import pinned_parent, readlink_under, symlink_under
            files, dirs, links, why = self._list_folder(wrel)
            if why is not None:
                return why
            made = self._missing_dirs(dirs)                     # r5: only these are removed again on a failure
            now: List[tuple] = []
            try:
                for d in dirs:                                  # empty folders too (a server may write into one)
                    with pinned_parent(self.root, self.root / "projects" / self.pid / d / ".x", create_dirs=True):
                        pass
                for rel, size in files:
                    if rel in self.copied:
                        continue
                    err = self._copy_one(rel)
                    if err is not None:
                        self._undo_copy(now, made)
                        return f"{rel} {err} — the folder was not copied"
                    now.append((rel, size))
                    self.files_left -= 1
                    self.bytes_left -= size
            except Exception:
                self._undo_copy(now, made)
                raise
            for ln in links:
                # r4 F1: a link is RECREATED (its text; never opened, never followed) when it points inside this
                # folder or outside the workspace (node_modules/.bin/*, .venv/bin/python) — else skipped, listed
                try:
                    tgt = self._link_target(ln, readlink_under(self.root, self.root / ln), wrel)
                except (OSError, ValueError, RuntimeError):
                    tgt = None
                if tgt is None:
                    self.skipped[ln] = "a link into another part of the workspace — not copied"
                    continue
                try:
                    symlink_under(self.root, self.root / "projects" / self.pid / ln, tgt)
                except FileExistsError:
                    self.skipped[ln] = "the project folder already has an entry at that path"
                    continue
                except (OSError, ValueError, RuntimeError) as e:
                    self.skipped[ln] = f"a link that could not be recreated ({type(e).__name__})"
                    continue
                self.files_left -= 1
            self.folders.append(wrel)
            self._note_original_paths(wrel, [r for r, _sz in files])
            return None
        except Exception as e:  # noqa: BLE001
            logger.warning("promotion folder copy failed for %s", wrel, exc_info=True)
            return f"its folder could not be copied ({type(e).__name__})"

    #: r5: a link resolved through more links than this is not recreated (the kernel's own bound is 40)
    LINK_HOPS_MAX = 40

    def _link_target(self, rel: str, target: str, wrel: str) -> Optional[str]:
        """r4 F1: the text the copy of the link ``rel`` gets, or None (not recreated). r5: the target is RESOLVED
        as the kernel would, over the ORIGINAL tree — component by component, every link on the way read (pinned,
        never opened; at most LINK_HOPS_MAX), repeated slashes collapsed — then judged: a RELATIVE target that
        never climbs out of the copied folder and ends inside it keeps its text (the layout is kept, so the copy
        resolves it the same way); an ABSOLUTE one ending inside the folder points at the project's copy of that
        place; an absolute one ending outside /workspace (a system path) keeps its text. Anything else — another
        part of the workspace, a relative one leaving the folder, a resolution that cannot be checked — None."""
        root = self.CONTAINER_ROOT
        base = f"{root}/{wrel.strip('/')}"
        got = self._resolve_link(rel, target, base)
        if got is None:
            return None

        def _inside(p: str, top: str) -> bool:
            return p == top or p.startswith(top + "/")
        if not target.startswith("/"):
            return target if _inside(got, base) else None
        if _inside(got, base):
            return self.container_dir(wrel) + got[len(base):]
        if _inside(got, root):
            return None
        return target

    def _resolve_link(self, rel: str, target: str, base: str) -> Optional[str]:
        """r5: the container path the link ``rel`` → ``target`` reaches, or None when it cannot be told safely: a
        relative target that climbs (`..`) out of ``base``; a `..` after a component that could not be checked
        (no tree to read); more than LINK_HOPS_MAX links; a component that cannot be read. Components inside
        /workspace are read from the original tree (lstat + readlink, pinned); outside it nothing is read."""
        import stat as _stat
        from ..utils.host_paths import lstat_under, readlink_under
        root = self.CONTAINER_ROOT
        tree = getattr(self, "root", None)
        relative = not target.startswith("/")
        cur = [c for c in f"{root}/{rel}".split("/") if c][:-1] if relative else []
        checked = len(cur)                     # the link's own folder is real (the walk follows no link)
        todo = [c for c in target.split("/") if c]
        hops = 0

        def _path(parts) -> str:
            return "/" + "/".join(parts)

        def _in(p: str, top: str) -> bool:
            return p == top or p.startswith(top + "/")
        while todo:
            c = todo.pop(0)
            if c == ".":
                continue
            if c == "..":
                if len(cur) > checked and tree is None and _in(_path(cur), root):
                    return None                # a `..` after a name that might be a link: not judged
                if cur:
                    cur.pop()
                checked = min(checked, len(cur))
                if relative and not _in(_path(cur), base):
                    return None                # it climbs out of the folder: the copy would resolve elsewhere
                continue
            cur.append(c)
            p = _path(cur)
            if tree is None or not _in(p, root) or p == root:
                continue
            try:
                st = lstat_under(tree, Path(tree) / p[len(root) + 1:])
            except FileNotFoundError:
                continue                       # (missing: the rest is read as written)
            except (OSError, ValueError, RuntimeError):
                return None
            if not _stat.S_ISLNK(st.st_mode):
                continue
            hops += 1
            if hops > self.LINK_HOPS_MAX:
                return None
            try:
                t2 = readlink_under(tree, Path(tree) / p[len(root) + 1:])
            except (OSError, ValueError, RuntimeError):
                return None
            cur.pop()
            if t2.startswith("/"):
                cur, checked = [], 0
            todo = [x for x in t2.split("/") if x] + todo
        return _path(cur)

    #: r4 F1: at most this many files are read for the original folder's path (first 512 bytes each)
    PATH_NOTE_CHECKS = 64

    def _note_original_paths(self, wrel: str, rels: List[str]) -> None:
        """r4 F1: does a copied virtualenv (pyvenv.cfg, a bin/ script's shebang) name the ORIGINAL folder? Never
        rewritten — one line in the result says so. Bounded; never raises."""
        from ..utils.host_paths import read_capped
        orig = f"{self.CONTAINER_ROOT}/{wrel.strip('/')}"
        pat = re.compile(re.escape(orig) + r"(?![\w.-])")
        n = 0
        for rel in rels:
            parts = Path(rel).parts
            if not (parts[-1] == "pyvenv.cfg" or (len(parts) > 1 and parts[-2] == "bin")):
                continue
            n += 1
            if n > self.PATH_NOTE_CHECKS:
                return
            try:
                head = read_capped(self.root / rel, 512, root=self.root).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                continue
            text = head if parts[-1] == "pyvenv.cfg" else head.split("\n", 1)[0]
            if (parts[-1] == "pyvenv.cfg" or text.startswith("#!")) and pat.search(text):
                self.path_notes.append(wrel)
                return

    def _missing_dirs(self, dirs: List[str]) -> List[str]:
        """r5: the project folders (and their parents under projects/<id>/) that do not exist yet, outermost first."""
        from ..utils.host_paths import lstat_under
        out: List[str] = []
        for d in dirs:
            parts = Path(d).parts
            for i in range(1, len(parts) + 1):
                p = "/".join(parts[:i])
                if p in out:
                    continue
                try:
                    lstat_under(self.root, self.root / "projects" / self.pid / p)
                except (OSError, ValueError, RuntimeError):
                    out.append(p)
        return out

    def _undo_copy(self, now: List[tuple], made: List[str]) -> None:
        """r5: a folder copy that failed part-way — its files go (the bound gets them back) and the folders it
        created go, innermost first, each only if empty (never one that existed before). Never raises."""
        from ..utils.host_paths import rmdir_under, unlink_under
        for rel, size in now:
            try:
                unlink_under(self.root, self.root / "projects" / self.pid / rel)
            except (OSError, ValueError, RuntimeError):
                pass
            if rel in self.copied:
                self.copied.remove(rel)
            self.files_left += 1
            self.bytes_left += size
        for p in sorted(made, key=lambda x: x.count("/"), reverse=True):
            try:
                rmdir_under(self.root, self.root / "projects" / self.pid / p)
            except (OSError, ValueError, RuntimeError):
                pass

    def copy_written(self) -> None:
        """Copy each file the conversation wrote that no copied folder holds (links and non-files skipped, listed)."""
        import stat as _stat
        from ..utils.host_paths import lstat_under
        if self.root is None:
            return
        for rel in self.written:
            parts = Path(rel).parts
            if not parts or Path(rel).is_absolute() or ".." in parts or parts[0] in _NOT_CONVERSATION_TOPS:
                continue
            if rel in self.copied or any(self._under(rel, f) for f in self.folders):
                continue
            _job = next((f"{jf}/ ({jn})" for jf, jn in self.job_folders.items() if self._under(rel, jf)), None)
            if _job:
                self.skipped[rel] = f"a job is still running in {_job}"         # r4 F2: it keeps writing it
                continue
            try:
                st = lstat_under(self.root, self.root / rel)
            except FileNotFoundError:
                continue                                                      # deleted since: nothing to copy
            except (OSError, ValueError, RuntimeError):
                self.skipped[rel] = "outside the workspace or behind a link — never followed"
                continue
            if _stat.S_ISLNK(st.st_mode):
                self.skipped[rel] = "a link — never followed"
                continue
            if not _stat.S_ISREG(st.st_mode):
                self.skipped[rel] = "not a regular file"
                continue
            if self.files_left < 1 or st.st_size > self.bytes_left:
                self.skipped[rel] = "over the promotion's copy bound"
                continue
            err = self._copy_one(rel)
            if err is not None:
                self.skipped[rel] = err
            else:
                self.files_left -= 1
                self.bytes_left -= st.st_size

    def finish(self, ask: str = "") -> Dict[str, Any]:
        """Copy the written files the folders did not hold, write the project's change-log entry. The summary."""
        try:
            self.copy_written()
        except Exception:  # noqa: BLE001
            logger.warning("promotion file copy failed", exc_info=True)
        extra = [p for p in self.copied if not any(self._under(p, f) for f in self.folders)]
        skipped = [f"{p} ({why})" for p, why in sorted(self.skipped.items())]
        try:
            if self.copied or self.skipped or self.servers:
                self.store.add_change(
                    self.pid, ask=ask or "promote this conversation to a project", added=self.copied[:500],
                    summary=(f"Promoted from the conversation: copied {len(self.folders)} folder(s) and "
                             f"{len(extra)} more file(s) it wrote into the project folder ({len(self.copied)} file(s) "
                             f"in all, layout kept; the originals are untouched)"
                             + (f"; {len(skipped)} not copied" if skipped else "")
                             + (". Servers: " + "; ".join(self.servers) if self.servers else "") + "."),
                    meta={"promotion": True, "copied_folders": self.folders[:50], "skipped": skipped[:50],
                          "read_only": self.read_only[:50], "servers": self.servers[:20]})
        except Exception:  # noqa: BLE001
            logger.warning("promotion change log not written", exc_info=True)
        out: Dict[str, Any] = {}
        if self.folders:
            out["copied_folders"] = self.folders[:40]
        if extra:
            out["copied_files"] = extra[:40] + ([f"(+{len(extra) - 40} more)"] if len(extra) > 40 else [])
        if self.copied:
            out["files_note"] = (f"{len(self.copied)} file(s) copied into projects/{self.pid}/ (layout kept); the "
                                 f"originals stay where they were, unchanged.")
        if skipped:
            out["not_copied"] = skipped[:40]
        if self.read_only:
            out["files_read_only"] = self.read_only[:40]
        if self.path_notes:
            out["original_path_note"] = " ".join(
                f"some files in {w}/ name the original path (e.g. a virtualenv) — recreate it in the project if the "
                f"app must not use the original." for w in self.path_notes[:5])
        return out


def note_project_writes(context, paths) -> str:
    """Round 4: `note_project_write` for a BATCH (a lab folder `get`): per project, its status read once, the
    records and the pending file once (`memory.projects.note_change_writes`). Returns the notes. Never raises."""
    try:
        store = _resolve_store(context)
        if store is None or not paths:
            return ""
        by_pid: Dict[str, List[str]] = {}
        for p in paths:
            pid, rel = _project_of_path(store, p)
            if pid and rel:
                by_pid.setdefault(pid, []).append(rel)
        if not by_pid:
            return ""
        if not _owner_change_turn(context):
            from ..memory.projects import mark_task_write
            for pid in by_pid:
                mark_task_write(store, pid, evidence=True)
            return ""
        from ..memory.projects import note_change_writes, watch_project
        ask = _change_ask(context, store, next(iter(by_pid)))
        notes = []
        for pid, rels in by_pid.items():
            proj = store.get_project(pid)
            if not proj:
                continue
            if not getattr(context, "current_project_id", None) and not _job_wake_starter(context):
                _set_current(context, pid)
            st = str(proj.get("status") or "").upper()
            if st == "RELEASED":
                continue
            reopened = ("DONE" if st == "DONE" and not _job_wake_starter(context)      # §4UO review: never a wake
                        and store.update_project(pid, status="ACTIVE") else "")
            note_change_writes(store, pid, rels, ask=ask, reopened_from=reopened)
            watch_project(store, pid, ask=ask, write=True)
            if reopened:
                notes.append(f"Project {pid} was closed (DONE); this change reopened it — it stays open and the "
                             f"change is recorded in its change log (PROJECT_CHANGES.md) at the end of this request.")
        return "\n".join(notes)
    except Exception:  # noqa: BLE001
        logger.warning("project writes not noted", exc_info=True)
        return ""


def _budget_view(store, project_id) -> Dict[str, Any]:
    """§4MQ: the unattended budget and the gates' state, for status/budget."""
    from ..core.project_advancer import (DEFAULT_CHECKPOINT_EVERY, DEFAULT_UNATTENDED_RUNTIME_CAP_S,
                                         NO_PROGRESS_PAUSE_AT, daily_cap, _today)
    m = ((store.get_project(project_id) or {}).get("metadata") or {})
    cap_s = m.get("unattended_runtime_cap_seconds")
    _fresh = m.get("unattended_day") == _today()           # §4UL: the daily allowance (another day reads 0)
    return {
        "autopilot": bool(m.get("autopilot")),
        "steps_done": int(m.get("steps_used") or 0),
        "unattended_today": f"{int(m.get('unattended_steps_today') or 0) if _fresh else 0}/{daily_cap(m)} tasks",
        "unattended_hours_today": f"{(float(m.get('unattended_runtime_seconds') or 0) if _fresh else 0.0) / 3600:.1f}/"
                         f"{float(cap_s if cap_s is not None else DEFAULT_UNATTENDED_RUNTIME_CAP_S) / 3600:.1f}",
        "checkpoint_every": int(m.get("checkpoint_every") if m.get("checkpoint_every") is not None
                                else DEFAULT_CHECKPOINT_EVERY),
        "steps_since_checkpoint": int(m.get("steps_since_checkpoint") or 0),
        "no_progress_streak": f"{int(m.get('no_progress_streak') or 0)}/{NO_PROGRESS_PAUSE_AT}",
        "paused": m.get("autopilot_paused") or None,
    }


def _autopilot_on(store, project_id) -> bool:
    try:
        return bool(((store.get_project(project_id) or {}).get("metadata") or {}).get("autopilot"))
    except Exception:  # noqa: BLE001
        return False


def _deleted_note(store, project_id) -> str:
    """§4PE (P7): ": it was DELETED on <date>" when the id sits in the
    tombstone table — ids keep arriving from recall across turns, and "no
    project matches" alone invited the next lookup. "" otherwise."""
    try:
        from ..memory.projects import _canon_id as _c
        pid = _c(project_id) if project_id else ""
        if not pid or not hasattr(store, "_connect"):
            return ""
        with store._lock, store._connect() as conn:
            row = conn.execute("SELECT deleted_at FROM deleted_projects WHERE id = ?", (pid,)).fetchone()
        if not row:
            return ""
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(row[0])))
        return f": it was DELETED on {when} and will not come back (do not look it up again)"
    except Exception:  # noqa: BLE001
        return ""


def _event_payload_preview(etype, payload, cap: int = 400):
    """§4PE (P4): the briefing's five newest events went into the result RAW
    — a `scratchpad_snapshot` carried the whole scratchpad (60 KB into one
    `get`). A snapshot becomes a count; any other payload is bounded."""
    try:
        if etype == "scratchpad_snapshot" and isinstance(payload, dict):
            keys = payload.get("keys") if isinstance(payload.get("keys"), dict) else payload
            return {"keys": len(keys) if hasattr(keys, "__len__") else 0, "note": "scratchpad snapshot (not shown)"}
        s = json.dumps(payload, ensure_ascii=False, default=str)
        if len(s) <= cap:
            return payload
        return {"preview": s[:cap] + "…", "chars": len(s)}
    except Exception:  # noqa: BLE001
        return {"preview": str(payload)[:cap]}


def _lifecycle_target(context, store, project_id, title):
    """``(rid, error)`` — the ONE project a release/unrelease/delete will act
    on, resolved before the gate so the preview, the confirmation and the
    action all name the same project (review C1/M1: a title that matched
    nothing passed the gate, and `unrelease` — which ignores `title` — then
    un-released the CURRENT project). ``(None, None)``: nothing given and
    nothing current — the action reports that itself."""
    from ..memory.projects import _canon_id as _canon_pid
    pid = _canon_pid(project_id) if project_id else None
    if pid or str(title or "").strip():
        rid, rerr = _resolve_project_ref(store, pid, title or "")
        if rerr:
            return None, rerr
        if not rid:
            return None, (f"project not found: {project_id or title!r}{_deleted_note(store, project_id)} — "
                          f"NOTHING was changed. Use action=list to see the real ids.")
        return rid, None
    cur = getattr(context, "current_project_id", None)
    if cur and not store.get_project(_canon_pid(cur)):
        return None, (f"the current project {cur} no longer exists — NOTHING was changed. "
                      f"Name the project (project_id or title).")       # review N9
    return (_canon_pid(cur) if cur else None), None


async def _host_project_labs(context, project_id: str) -> Optional[list]:
    """The labs host's own list of the project's labs (lifetime + lineage), for the delete preview and its
    digest; None when no host is configured or it does not answer (the preview then says so)."""
    try:
        from .labs import _call, labs_configured
        if not labs_configured(context):
            return None
        owner = f"project:{project_id}"
        st, body = await _call(context, "GET", "/v1/labs", origin=_teardown_origin(context),
                               params={"owner": owner})
        if st != 200 or not isinstance(body, dict):
            return None
        mine = [x for x in body.get("labs") or [] if isinstance(x, dict) and str(x.get("owner") or "") == owner]
    except Exception:  # noqa: BLE001
        return None
    # a lab the host has and the local record lacks is recorded now, so a delete that later cannot reach the
    # host refuses on it instead of reading "no lab on record" (review r3 #1)
    try:
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        known = {str(r.get("lab_id")) for r in (inv.rows(owner, live_only=True) if inv is not None else [])}
        hid = ""
        if inv is not None and any(str(h.get("lab_id") or "") not in known for h in mine):
            from .labs import _host_id
            hid = await _host_id(context, _teardown_origin(context))
        for h in mine:
            lid = str(h.get("lab_id") or "")
            if inv is not None and lid and lid not in known:
                inv.record_create(lid, owner=owner, origin=str(h.get("origin") or ""),
                                  template=str(h.get("template") or ""), label="recorded at a delete preview",
                                  host_id=hid)
    except Exception:  # noqa: BLE001
        pass
    return mine


#: §4UY P1: WHO may run each manage_projects action — ONE table over every action (`_ACTIONS`), read by the ONE
#: gate (`_who_may_act`) at the model's entry. A new action that is in none of the three sets fails at import.
#:   read  — looks only;
#:   work  — what anyone working on the project does (the owner, a task's turn, autopilot, a probe): tasks, files,
#:           its working memory, a new project;
#:   owner — the owner's decisions about the project as a whole: its record (status, title, goal, kind, notes),
#:           closing / archiving / deleting / resuming / releasing it, removing a task, retiring a constraint, a
#:           new plan, clean-up, cross-project links, its budget and autopilot. Only the owner's own conversation
#:           runs these (a probe on a project it created, too). §4YB: what that conversation has read is no wall.
_READ_ACTIONS = frozenset({"list", "get", "status", "changes", "task_list", "task_next", "artifact_list",
                           "event_log", "file_history", "search", "research_list", "verify_release"})
_WORK_ACTIONS = frozenset({"create", "switch", "exit", "task_add", "task_update", "task_decompose",
                           "artifact_add", "ledger", "config", "describe_file", "unregister_file", "clone",
                           "promote_from_context", "autoadvance", "research"})
_OWNER_ACTIONS = frozenset({"update", "delete", "archive", "resume", "release", "unrelease", "create_version",
                            "task_delete", "constraint_retire", "replan", "cleanup", "set_dependency",
                            "budget", "autopilot"})
if (_READ_ACTIONS | _WORK_ACTIONS | _OWNER_ACTIONS) != _ACTIONS or (
        len(_READ_ACTIONS) + len(_WORK_ACTIONS) + len(_OWNER_ACTIONS) != len(_ACTIONS)):
    raise RuntimeError("manage_projects: every action must be in exactly one of read / work / owner")


def action_class(act: str, kwargs: Dict[str, Any]) -> str:
    """"read" | "work" | "owner" for one call. `budget` with no caps and `autopilot` with no `enabled` only
    REPORT — read forms."""
    act = str(act or "").strip().lower()
    if act == "budget":
        md = kwargs.get("metadata")
        if isinstance(md, str):
            try:
                md = json.loads(md.strip() or "null")
            except ValueError:
                md = None
        return "owner" if isinstance(md, dict) and md else "read"
    if act == "autopilot":
        en = kwargs.get("enabled")
        return "read" if en is None or str(en).strip() == "" else "owner"
    if act in _OWNER_ACTIONS:
        return "owner"
    return "work" if act in _WORK_ACTIONS else "read"


def _gate_target(context, store, act: str, kwargs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The project an owner action would touch (for the probe exemption), None when it resolves to none."""
    from ..memory.projects import _canon_id as _canon_pid
    try:
        tid = kwargs.get("task_id")
        if act == "task_delete" and not tid:
            # §4WF: a list of ids names its project by its first id (`_delete_tasks` refuses a list that spans
            # two projects, so the gate's target is the project of every id)
            tid = next(iter(_coerce_str_list(kwargs.get("task_ids")) or []), None)
        if act == "task_delete" and tid:
            t = store.get_task(_canon_pid(str(tid))) or {}
            return store.get_project(t.get("project_id")) if t.get("project_id") else None
        pid = kwargs.get("project_id")
        title = str(kwargs.get("title") or "")
        if str(pid or "").strip().lower() in ("all", "*"):
            return None
        if pid or (title and act != "update"):
            rid, _ = _resolve_project_ref(store, _canon_pid(pid) if pid else None, title)
            return store.get_project(rid) if rid else None
        cur = getattr(context, "current_project_id", None)
        return store.get_project(_canon_pid(cur)) if cur else None
    except Exception:  # noqa: BLE001
        return None




def _rule_text(text) -> str:
    """A rule as it is compared: case folded, runs of whitespace as one space, no punctuation at its end."""
    return " ".join(str(text or "").casefold().split()).rstrip(" .,;:!?…")


def _rule_already_kept(clause: str, kept: List[str]) -> bool:
    """Is this extracted clause, word for word, a rule that is already kept?

    §5AT r2 (decided): EXACT match after folding case, whitespace and the punctuation at the end — nothing else.
    History: §4XO dropped a clause whose words stood in a kept rule ("never floating or overlapping each other"
    beside the model's longer sentence with the same words) with "at most one meaning word in five missing";
    that dropped the owner's "never commit to the release branch" beside "…the main branch" (D-M4). Round 1 made
    it "every meaning word, same numbers, same negations", which still dropped 21 of 46 differing pairs (the
    same words in another order; an unconditional rule beside a conditioned one). A word rule that fails review
    twice is cut to the exact case: a rule stored twice costs a line, a rule dropped is the owner's instruction
    lost."""
    text = _rule_text(clause)
    return not text or any(_rule_text(k) == text for k in kept or ())


def _who_may_act(context, store, act: str, kwargs: Dict[str, Any]):
    """§4UY P1/P9: THE who-may-act wall of manage_projects — None when the call may run, else the refusal (a
    `WHO_MAY_ACT_REASONS` code). §4UK: no confirmation, ever — only who acts:
      * an owner action runs only in the owner's own conversation (not a background, scheduled, sub-agent, task
        or test turn, not a channel member) — a probe may act on a project it created itself.
    §4YB (operator 12-18): the second wall — "never in a request that read outside content" — is gone: it sent the
    owner back to ask again in a new message."""
    if action_class(act, kwargs) != "owner":
        return None
    if _probe_turn_now():
        proj = _gate_target(context, store, act, kwargs) or {}
        if (proj.get("metadata") or {}).get("probe_created"):
            return None                       # a probe's own throwaway project
    origin = ""
    try:
        from ..core.request_scope import current_scope
        sc = current_scope(context)
        origin = str(getattr(sc, "origin", "") or "") if sc is not None else ""
    except Exception:  # noqa: BLE001
        origin = ""
    if not _owner_turn_now() or origin not in ("", "owner"):
        return _err(f"NOT done: `{act}` is the user's decision — only the user's own conversation runs it; a "
                    f"background, scheduled, task or test turn cannot — nothing was changed. Say what you would "
                    f"change and leave it to the user (their next message can do it).", _WALL)
    # §4YB (operator 12-18: "i don't want the agent to ask any permission for anything"): no outside-content wall
    # here any more — past the line above this IS the owner's own turn, and its refusal ("their next message can do
    # it") was a confirmation by another name
    return None


#: §4UY P1: the model's `metadata=` on create / update is ITS notes on the project — kept under this one key and
#: never merged into the record's own metadata, so no system key (first_ready_at, live, archived_from,
#: probe_created, autopilot, the budget …) can be written by the model, whatever its name
MODEL_NOTES_KEY = "notes"


def _model_notes(store, act: str, project_id, md: Dict[str, Any], context=None) -> Dict[str, Any]:
    """``{"notes": {...}}`` — the model's metadata merged into the project's existing notes (update) or as the
    first notes (create)."""
    prev: Dict[str, Any] = {}
    if act == "update":
        try:
            from ..memory.projects import _canon_id as _canon_pid
            pid = project_id or getattr(context, "current_project_id", None)
            if pid:
                rid, _ = _resolve_project_ref(store, _canon_pid(pid), "")
                _p = store.get_project(rid) if rid else None
                _n = ((_p or {}).get("metadata") or {}).get(MODEL_NOTES_KEY)
                prev = dict(_n) if isinstance(_n, dict) else {}
        except Exception:  # noqa: BLE001
            prev = {}
    return {MODEL_NOTES_KEY: {**prev, **md}}


#: metadata keys only the system writes — the owner's HTTP surface (`api/projects_routes`) refuses them. The
#: model never reaches them at all: its `metadata=` is its notes (`MODEL_NOTES_KEY`, §4UY P1)
_SYSTEM_METADATA_KEYS = ("probe_created", "autopilot", "research_brief_shas",
                         "quote_check_tasks", "independent_tasks",      # §4UL: set via depends_on: []
                         "constraints_done_retired",                     # §4UL: re-armed on a reopen
                         "lab_waits", "lab_waits_rounds",                # §4SX D4 r2 #13: the labs-host holds
                         "first_ready_at", "first_ready_req", "planned_done_at", "live", "archived_from",
                         "release",                                      # §5AO: the release dossier (set by the release action)
                         "staged_deploys")                               # §4UY P1: the change log's own state
#: §4MQ: the budget and the unattended gates' state — written by the system or
#: by the owner's `action=budget`, never by the model's `metadata=` (a
#: background turn could raise its own cap)
from ..core.project_advancer import BUDGET_METADATA_KEYS as _BUDGET_KEYS  # noqa: E402


#: arguments the tool takes under another name, or accepts and ignores by design
_ARG_ALIASES = frozenset({"result_summary", "summary", "result_text", "confirm_token"})


def _ignored_args(kwargs: Dict[str, Any]) -> List[str]:
    """§4WF: the arguments of a call that no parameter of `tool_manage_projects` takes."""
    import inspect
    known = set(inspect.signature(tool_manage_projects).parameters) | _ARG_ALIASES
    return sorted(k for k, v in kwargs.items() if k not in known and v is not None and v is not False
                  and v != 0 and v not in ("", [], {}))


async def tool_manage_projects_for_model(context, **kwargs):
    """§4WF: a REFUSED call names the arguments it did not read (`**_unused` swallowed them in silence: the
    model could not tell a misspelt argument from a refused value). A call that worked is left as it is."""
    ignored = _ignored_args(kwargs)
    out = await _manage_projects_for_model(context, **kwargs)
    if ignored and getattr(out, "is_rejection", False):
        from .outcome import ToolOutcome
        return ToolOutcome.rejected(f"{out} (Not read — no such argument: {', '.join(ignored[:6])}.)",
                                    reason_code=out.reason_code, world_changed=out.world_changed)
    return out


async def _manage_projects_for_model(context, **kwargs):
    """The MODEL-facing manage_projects (the registry's). §4UY P1: every call passes the ONE who-may-act gate
    (`_who_may_act`, keyed by `action_class` over every action); release, unrelease and hard delete then run at
    once (§4UK: no confirmations)."""
    act = str(kwargs.get("action") or "").strip().lower()
    kwargs.pop("confirm_token", None)      # §4UK: accepted and ignored (no previews)
    store = getattr(context, "project_store", None)
    if store is not None:
        _wall = _who_may_act(context, store, act, kwargs)
        if _wall is not None:
            return _wall
    _md = kwargs.get("metadata")
    if isinstance(_md, str):
        try:
            _md = json.loads(_md.strip() or "null")
        except ValueError:
            _md = kwargs.get("metadata")       # the action reports the bad JSON
    if isinstance(_md, dict) and act in ("create", "update"):
        if "autopilot" in _md:
            # never a silent no-op (review N2: `{"autopilot": false}` answered
            # "updated" and the idle loop kept building)
            return _err("autopilot is not metadata: use manage_projects action=autopilot "
                        "enabled=true|false, on the owner's request — nothing changed")
        _bk = sorted(k for k in _md if k in _BUDGET_KEYS)
        if _bk:
            return _err(f"{', '.join(_bk)} {'is' if len(_bk) == 1 else 'are'} budget, not metadata: use "
                        "manage_projects action=budget on the owner's request — nothing changed")
        if store is not None and _md:
            kwargs["metadata"] = _model_notes(store, act, kwargs.get("project_id"), _md, context)
    if act == "task_update" and store is not None and str(kwargs.get("status") or "").strip().upper() == "DONE":
        return await _closes_in_dependency_order(context, store, kwargs)
    if act in _CONFIRMED_ACTIONS:
        store = getattr(context, "project_store", None)
        if store is not None:
            rid, rerr = _lifecycle_target(context, store, kwargs.get("project_id"), kwargs.get("title") or "")
            if rerr:
                return _err(rerr)
            if rid:
                if act == "delete":
                    # the labs host's own list, recorded locally first (review r3 #1: a delete that later cannot
                    # reach the host then refuses on a lab the record names instead of reading "no lab on record")
                    await _host_project_labs(context, rid)
                kwargs["project_id"] = rid          # act on exactly the project confirmed
                kwargs.pop("title", None)
    return await tool_manage_projects(context, **kwargs)


#: §4UY P14: the DONE closes in flight ({call key: set of task ids}) — two closes the model sends in ONE turn run
#: at once, and the dependent one was refused because its dependency was not DONE yet
_CLOSES_IN_FLIGHT: Dict[int, set] = {}
#: how long a dependent close waits for a dependency's close running beside it
CLOSE_WAIT_S = 30.0
#: how long a close with open dependencies waits for the closes sent beside it to register
CLOSE_SETTLE_S = 0.2


def _open_deps_with_parts(store, tids: List[str]) -> set:
    """The open dependencies of ``tids`` and every task under them (a phase dependency is met by its parts)."""
    out: set = set()
    try:
        pids = {str((store.get_task(t) or {}).get("project_id") or "") for t in tids}
        for pid in [p for p in pids if p]:
            plan = ProjectPlan(store, pid)
            stack = [d for t in tids if t in plan.tree.nodes for d in _unmet_dependencies(plan, t)]
            while stack:
                d = stack.pop()
                if d in out:
                    continue
                out.add(d)
                stack.extend(getattr(plan.tree.nodes.get(d), "children", None) or [])
    except Exception:  # noqa: BLE001
        logger.debug("dependency wait skipped", exc_info=True)
    return out


async def _closes_in_dependency_order(context, store, kwargs: Dict[str, Any]):
    """§4UY P14: a DONE close waits (≤ CLOSE_WAIT_S) while a close running beside it is closing one of its
    open dependencies, then runs — so the two closes of one model turn land in dependency order."""
    from ..core.project_turns import _task_ids
    from ..memory.projects import _canon_id as _canon_pid
    mine = set(_task_ids(kwargs))
    key = id(kwargs)
    _CLOSES_IN_FLIGHT[key] = mine
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < CLOSE_WAIT_S:
            deps = _open_deps_with_parts(store, [_canon_pid(t) for t in mine])
            if not deps:
                break
            others = set().union(*[v for k, v in _CLOSES_IN_FLIGHT.items() if k != key])
            # a close sent in the same batch may not have registered yet: a close with open dependencies gives
            # its siblings CLOSE_SETTLE_S to show up before it runs (and is refused, if none closes them)
            if not (deps & others) and time.monotonic() - t0 >= CLOSE_SETTLE_S:
                break
            await asyncio.sleep(0.02)
        return await tool_manage_projects(context, **kwargs)
    finally:
        _CLOSES_IN_FLIGHT.pop(key, None)


#: §4UY P4: the PACING decision of a request ({root request id: _Pacing}) — "decide it ONCE … keep it when the
#: call returns" was prose only: fb249da8 judged plan-only before task_decompose, re-judged after its result and
#: ran autoadvance count=all to a live deploy. Review 3: ONE small state machine (`_Pacing`), replacing the
#: special cases that had a MAJOR in every round. Cleared when a request starts (`provenance.on_new_request`).
_PLAN_CALLS: "Dict[str, Any]" = {}
_PLAN_CALLS_MAX = 256


class _Pacing:
    """The pacing decision of one root request. ``state`` ∈ {undecided, go, plan_only}; ``n``: the user
    messages added mid-turn when the state became plan_only — go_ahead=true lifts a STATED plan_only only once
    a NEW one came (review 4, decided strict: fb249da8 re-judged its own plan-only call with no word from the
    user). ``stated``: the plan-only came from an explicit go_ahead=false. One that came from an OMITTED
    go_ahead is nobody's decision yet (§4WE, req 3af76bb9: "redo every single task" → replan without the flag
    → autoadvance go_ahead=true refused, the owner had to send "proceed"): the first go_ahead=true states it.

    ============================  ==========================================================================
    event                         effect
    ============================  ==========================================================================
    request starts                the record is dropped (undecided) — a reused id inherits nothing
    plan call, go_ahead=true      state = go — unless a stated plan_only with no new user message since
                                  (unchanged)
    plan call, go_ahead=false     state = plan_only, stated (n = the messages so far)
    plan call, go_ahead omitted   state = plan_only, not stated (n = so far), unless go (stays go) or
                                  plan_only (n and stated kept)
    split of a task, omitted      nothing (task_decompose with task_id: a step of a plan already made)
    autoadvance                   refused iff state == plan_only and not (go_ahead=true and (not stated or
                                  a new user message since)); one that runs (or is let through) sets
                                  state = go. The first refusal after the latest user message is the
                                  designed stop `plan_only_request`; any later one with no new user
                                  message and no batch run in between is `plan_only_repeated`, an
                                  ordinary refusal (strikes, the cap)
    user message added mid-turn   nothing by itself: the model's next go_ahead=true may lift plan_only
                                  (and the next refusal is a designed stop again)
    ============================  ==========================================================================

    A plan call is create (with or without subtasks; go_ahead omitted with no subtasks records nothing),
    task_decompose, replan — task_add is not one. A task's turn inside the request records nothing (it plans
    under its task only)."""
    __slots__ = ("state", "n", "stated", "refusals", "refused_n")

    def __init__(self):
        self.state, self.n, self.stated = "undecided", 0, False
        self.refusals, self.refused_n = 0, 0


def _added_count(root: str) -> int:
    try:
        from ..utils.provenance import added_user_messages
        return len(added_user_messages(root))
    except Exception:  # noqa: BLE001
        return 0


def _pacing(root: str, create: bool = True):
    """The root request's record (None when ``create`` is false and there is none)."""
    rec = _PLAN_CALLS.get(root)
    if rec is None and create:
        rec = _PLAN_CALLS[root] = _Pacing()
        while len(_PLAN_CALLS) > _PLAN_CALLS_MAX:
            _PLAN_CALLS.pop(next(iter(_PLAN_CALLS)))
    return rec


def _set_plan_only(rec, root: str, *, stated: bool) -> None:
    rec.state, rec.n, rec.stated = "plan_only", _added_count(root), bool(stated)


def _go_lifts(rec, root: str) -> bool:
    """go_ahead=true makes the decision go: not plan_only, a plan_only nobody stated (go_ahead was omitted),
    or a new user message came since it became so."""
    return rec.state != "plan_only" or not rec.stated or _added_count(root) > rec.n


def _drop_pacing(rid: str) -> None:
    _PLAN_CALLS.pop(str(rid or ""), None)


try:
    from ..utils.provenance import on_new_request as _on_new_request
    _on_new_request(_drop_pacing)
except Exception:  # noqa: BLE001
    pass


def _go_ahead_given(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on") if value is not None else False


def _plan_root() -> str:
    rid = _current_request_id()
    if not rid or rid == "SYSTEM":
        return ""
    try:
        from ..memory.projects import request_root
        return request_root(rid) or rid
    except Exception:  # noqa: BLE001
        return rid


def _claim_is_released_at_end(store, tid: str, running_before: bool) -> bool:
    """§4UY P16 (review): the RUNNING mark a request's end takes back — set by this call (the task was not
    already running), not the owner's own turn (their explicit mark stands), not a project task's turn (its task
    is the advancer's claim, read by `_finish`), not an owner-kind task."""
    if running_before or _owner_turn_now():
        return False
    from ..core.project_turns import TASK_TURN_RID_PREFIX
    if _current_request_id().startswith(TASK_TURN_RID_PREFIX):
        return False
    try:
        return str((store.get_task(tid) or {}).get("kind") or "").lower() != "owner"
    except Exception:  # noqa: BLE001
        return False


def _go_ahead_false(value) -> bool:
    return value is not None and str(value).strip() != "" and not _go_ahead_given(value)


def _note_plan_call(go_ahead, *, split_of: str = "") -> None:
    """A plan call (create, task_decompose, replan) — the `_Pacing` table's plan-call rows. ``split_of``: a
    task broken into parts."""
    root = _plan_root()
    if not root or root != _current_request_id():
        return                                 # (a task's turn inside the request plans under its task only)
    if split_of and go_ahead is None:
        return
    rec = _pacing(root)
    if _go_ahead_given(go_ahead):
        if _go_lifts(rec, root):
            rec.state = "go"
    elif _go_ahead_false(go_ahead):
        _set_plan_only(rec, root, stated=True)
    elif rec.state == "undecided":
        _set_plan_only(rec, root, stated=False)


#: §4WE: the plan call left go_ahead out, so nobody decided. Keeps §4UR's wording: the decision is the one made
#: from the user's message BEFORE the plan call, not a new one made from this result.
_PLAN_ONLY_UNSTATED = (
    "NOT started: go_ahead was not given on this request's plan call, so the plan counts as plan-only. "
    "Use the decision you made from the user's message before that call: if the message also asked for the "
    "work, call autoadvance again with go_ahead=true; if it asked only for a plan, show the task list and "
    "stop. Nothing was run.")


def _plan_only_request(go_ahead=None) -> str:
    """The `_Pacing` table's autoadvance row: the refusal text, else "" (the caller then runs the batch and
    calls `_note_autoadvance_ran`)."""
    root = _plan_root()
    rec = _pacing(root, create=False) if root else None
    if rec is None or rec.state != "plan_only":
        return ""
    if _go_ahead_given(go_ahead) and _go_lifts(rec, root):
        return ""
    added = _added_count(root)
    if added > rec.refused_n:
        rec.refusals = 0                       # (a new user message: its first refusal is a designed stop again)
    rec.refusals, rec.refused_n = rec.refusals + 1, added
    if not rec.stated:
        return _PLAN_ONLY_UNSTATED
    return ("NOT started: this request's plan is plan-only (the PACING decision). Show the task list and "
            "stop; go_ahead=true lifts it only after a NEW message from the user (their 'proceed' / 'do all'). "
            "Nothing was run.")


#: §4WE review 1: the refusal's reason codes. The first one after the latest user message is a designed stop
#: (`outcome.DESIGNED_STOP_REASONS`: no strike, not a failed last call). A repeat is an ordinary refusal — a
#: designed stop draws no strike, so a model re-sending the refused call had no brake but the turn cap.
#: §4WF (§4WE review 2): a repeat of a STATED plan-only is a who-may-act wall (`outcome.WHO_MAY_ACT_REASONS`) —
#: only the user's new message lifts it, and the loop's argument advice ("re-issue the SAME tool with that one
#: thing corrected") sent the model round it. A repeat of one nobody stated stays an ordinary refusal: there the
#: corrected argument (go_ahead=true) is the way on.
PLAN_ONLY_STOP = "plan_only_request"
PLAN_ONLY_REPEATED = "plan_only_repeated"
PLAN_ONLY_WALL = "plan_only_wall"
PLAN_ONLY_CODES = frozenset({PLAN_ONLY_STOP, PLAN_ONLY_REPEATED, PLAN_ONLY_WALL})


def _plan_only_code() -> str:
    """The reason code of the refusal `_plan_only_request` just returned."""
    root = _plan_root()
    rec = _pacing(root, create=False) if root else None
    if rec is None or rec.refusals <= 1:
        return PLAN_ONLY_STOP
    return PLAN_ONLY_WALL if rec.stated else PLAN_ONLY_REPEATED


def _note_autoadvance_ran() -> None:
    root = _plan_root()
    if root:
        rec = _pacing(root)
        rec.state, rec.refusals = "go", 0      # (§4WE r2: a plan-only decided after a run starts its own count)


#: §4WF: the briefing's tree. Each line is one task (`<icon> [id] description (STATUS)`); nine tasks of 300–640
#: characters each overflowed the 3,500 cap and the tail of the plan was cut (req 3af76bb9: status, switch and
#: task_list back to back to see it). A long line keeps its head and its status; the whole text is in task_list.
TREE_LINE_CHARS, TREE_CHARS = 200, 3500
_TREE_STATUS_TAIL = re.compile(r"\s\([A-Z_]+\)\s*$")


def _tree_for_briefing(text: str) -> str:
    lines = []
    for line in str(text or "").splitlines():
        if len(line) > TREE_LINE_CHARS:
            m = _TREE_STATUS_TAIL.search(line)
            tail = m.group(0).rstrip() if m else ""
            line = line[:max(0, TREE_LINE_CHARS - len(tail) - 1)].rstrip() + "…" + tail
        lines.append(line)
    out = "\n".join(lines)
    if len(out) > TREE_CHARS:
        out = out[:TREE_CHARS] + "\n… (tree truncated — use action=task_list for the rest)"
    return out


#: §4WF (req 000fe1a0): "write experiments/e5-analysis.md" in a task's text, no deliverable declared → the task
#: closed DONE without the file and the report task listed it as a source. Advice in the plan call's result,
#: never a gate (a file name in prose may be an input).
_PROSE_FILE_RE = re.compile(r"(?<![\w/.@\\-])(?:\.{1,2}/|~/)?(?:[\w-]+/)*[\w-]+(?:\.[\w-]+)*"
                            r"\.(?:md|txt|pdf|docx|py|jsx?|tsx?|html|s?css|json|csv|ya?ml|sql|sh|svg|png)"
                            r"(?![\w/-])", re.I)


def _prose_file_note(pairs) -> Dict[str, Any]:
    from ..core.task_deliverable import declared_deliverable
    rows = []
    for tid, desc in pairs or []:
        if declared_deliverable(desc):
            continue
        names = list(dict.fromkeys(m.group(0) for m in _PROSE_FILE_RE.finditer(str(desc or ""))))
        if names:
            rows.append({"id": tid, "names": names[:4]})
    if not rows:
        return {}
    return {"no_deliverable_declared": rows[:10],
            "no_deliverable_note": ("these tasks name a file but declare none, so closing them does not check "
                                    "it: if the task is to WRITE that file, set it (task_update "
                                    "description='… → path', or `deliverable` on the subtask)")}


def _forget_deleted_tasks(store, project_id, task_ids) -> None:
    """§4WF: the project's per-task lists (metadata `quote_check_tasks`, `independent_tasks`) drop the ids of
    deleted tasks — after 3af76bb9's nine deletes two of them were still named."""
    if not project_id:
        return
    try:
        # review 1: judged against the tasks that are LEFT — a child that went with its parent was still named
        alive = {str(t["id"]) for t in (store.list_tasks(project_id) or [])}
        md = (store.get_project(project_id) or {}).get("metadata") or {}
        new = {k: [t for t in md[k] if str(t) in alive] for k in ("quote_check_tasks", "independent_tasks")
               if isinstance(md.get(k), list) and any(str(t) not in alive for t in md[k])}
        if new:
            store.update_project(project_id, metadata=new)
    except Exception:  # noqa: BLE001
        logger.debug("deleted task ids not dropped from the project's lists", exc_info=True)


def _delete_tasks(store, task_ids):
    """§4WF: `task_delete task_ids=[…]`. The ids must be tasks of ONE project (the who-may-act gate judged the
    project of the first). A task that went with its parent earlier in the list counts as deleted."""
    ids = list(dict.fromkeys(str(t) for t in task_ids if t))
    rows = {t: store.get_task(t) for t in ids}
    missing = [t for t in ids if not rows[t]]
    if len(missing) == len(ids):
        return _err(f"task(s) not found: {', '.join(missing[:10])}. Nothing was deleted.")
    pids = {rows[t].get("project_id") for t in ids if rows[t]}
    if len(pids) != 1:
        return _err("task_ids name tasks of more than one project — delete one project's tasks per call. "
                    "Nothing was deleted.")
    pid = next(iter(pids))
    _rg = _released_guard(store, pid)
    if _rg:
        return _err(_rg)
    deleted, failed = [], []
    for t in ids:
        if not rows[t]:
            continue
        if store.get_task(t) is None:                       # went with its parent
            deleted.append(t)
            continue
        if store.delete_task(t):
            deleted.append(t)
            store.log_event(pid, t, "task_deleted", {"description": str(rows[t].get("description"))[:120]})
        else:
            failed.append(t)
    _forget_deleted_tasks(store, pid, deleted)
    return _ok({"deleted": deleted, "count": len(deleted),
                **({"not_found": missing} if missing else {}),
                **({"delete_failed": failed} if failed else {})})


def _trash_days() -> int:
    from ..core.workspace_cleanup import PROJECT_TRASH_KEEP_DAYS
    return int(PROJECT_TRASH_KEEP_DAYS)


class _record_batch_stop:
    """§4UY P17: a batch the owner STOPPED (the call cancelled) leaves on the record what it had finished — an event
    (`batch_stopped`, shown in the project's recent events) and a work-log line — so the next turn can say it; the
    stopped request itself ends with the abort marker only. The cancellation still propagates."""

    def __init__(self, store, project_id: str, t0: float):
        self.store, self.pid, self.t0 = store, project_id, float(t0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None or not issubclass(exc_type, asyncio.CancelledError):
            return False
        try:
            rows = self.store.list_tasks(self.pid) or []
            done = [t for t in rows if str(t.get("status") or "").upper() == "DONE"
                    and float(t.get("updated_at") or 0) >= self.t0]
            back = [t for t in rows if str(t.get("status") or "").upper() in ("PENDING", "READY", "IN_PROGRESS")
                    and float(t.get("updated_at") or 0) >= self.t0]
            payload = {"done": [{"id": t["id"], "description": str(t.get("description") or "")[:100]}
                                for t in done][:20],
                       "open_again": [t["id"] for t in back][:20],
                       "seconds": round(max(0.0, time.time() - self.t0), 1)}
            self.store.log_event(self.pid, None, "batch_stopped", payload)
            self.store.add_work_log(self.pid, request="[autoadvance] stopped by the user",
                                    outcome="stopped",
                                    note=(f"the batch was stopped after {len(done)} task(s) closed DONE"
                                          + (": " + "; ".join(str(t.get("description") or "")[:60]
                                                              for t in done[:5]) if done else "")
                                          + (f"; {len(back)} task(s) open again" if back else "")))
        except Exception:  # noqa: BLE001 — bookkeeping never blocks the cancellation
            logger.debug("stopped batch not recorded", exc_info=True)
        return False


def _released_guard(store: ProjectStore, project_id) -> Optional[str]:
    """Error string when ``project_id`` is RELEASED (mutations must fork a
    version), else None. Applied to every mutating action — a RELEASED
    project is human-attested working software and the agent's own measured
    failure mode is regressing exactly such artifacts (2026-07-25 audit)."""
    try:
        if not project_id:
            return None
        proj = store.get_project(project_id)
        if (proj and str(proj.get("status", "")).upper() != "RELEASED"
                and ProjectStore.is_a_release(proj)):
            # §5AO r2: archived FROM released: resume brings it back RELEASED, so it takes
            # no change while archived either (task_add, config, update all went through)
            return (f"project {project_id} is an archived RELEASE (immutable). Resume it first "
                    f"(manage_projects action=resume project_id={project_id}); to change it, "
                    f"fork a new version with action=create_version. {FORK_ONLY_IF_ASKED}")
        if proj and str(proj.get("status", "")).upper() == "RELEASED":
            return (
                f"project {project_id} is RELEASED (human-attested, "
                f"immutable). To make changes, fork a new version: "
                f"manage_projects action=create_version project_id="
                f"{project_id} description=\"<the requested change>\" — "
                f"the released version keeps working untouched. To run/use "
                f"it, follow the RELEASE DIRECTIONS in the briefing. {FORK_ONLY_IF_ASKED}"
            )
    except Exception:
        return None
    return None


def _project_service_entries(context, project_id: str) -> list:
    """Service-registry entries owned by this project.

    Ownership is the first-class ``project_id`` field stamped at start
    (2026-07-30, §4G) — the old workdir/command string match survives only
    as the fallback for LEGACY entries that predate the field, and an
    entry stamped for a DIFFERENT project is never heuristic-matched (a
    command mentioning two project paths must not be claimed twice)."""
    try:
        from ..sandbox.services import get_service_supervisor
        sup = get_service_supervisor(getattr(context, "sandbox_manager", None))
        if sup is None:
            return []
        needle = f"projects/{project_id}"
        out = []
        for e in sup.list_entries():
            owner = e.get("project_id")
            if owner:
                if str(owner) == str(project_id):
                    out.append(e)
                continue
            # Legacy (unstamped) entry: match workdir OR command — live
            # registries carried workdir="/workspace" with the project path
            # inside the COMMAND (`cd /workspace/projects/<id> && node
            # server.js`), observed 2026-07-25 when the v2 release
            # rehearsal missed a running, registered service.
            if needle in str(e.get("workdir") or "") \
                    or needle in str(e.get("command") or ""):
                out.append(e)
        return out
    except Exception:
        return []


def project_services_summary(context, project_id: str) -> list:
    """Cheap (NO container execs) per-project service facts for the
    every-turn briefing: ``[{name, port, command, started_at, stale}]``.
    ``stale`` is True when the entry's container generation no longer
    matches the live container — the process died with the old container.
    Liveness beyond that is deliberately NOT probed here (it would cost
    docker execs on every turn); the model verifies via
    ``run status`` when it matters."""
    entries = _project_service_entries(context, project_id)
    if not entries:
        return []
    # The live generation in the supervisor's own form, `<id>:<StartedAt>`
    # (§4BW), from the CACHED attrs — no docker exec per turn. Comparing the
    # bare id against that stamp marked every running service STALE on every
    # turn, telling the model to restart working (released) apps (§4LR M1).
    _cid, _started = "", ""
    try:
        _c = getattr(getattr(context, "sandbox_manager", None), "container", None)
        _cid = str(getattr(_c, "id", None) or "")
        _started = str(((getattr(_c, "attrs", None) or {}).get("State") or {}).get("StartedAt") or "")
    except Exception:  # noqa: BLE001 — stubs
        _cid, _started = "", ""
    out = []
    for e in entries:
        stamped = str(e.get("container_id") or "")
        if not (_cid and stamped):
            stale = False
        elif ":" not in stamped:
            stale = True            # legacy id-only stamp: never survives a restart (services.py)
        elif _started:
            stale = stamped != f"{_cid}:{_started}"
        else:
            stale = stamped.split(":", 1)[0] != _cid
        out.append({
            "name": e.get("name") or e.get("key"),
            "key": e.get("key"),                 # §4SX D5: the briefing lists a run-backed one under RUNNING
            "port": e.get("port"),
            "command": str(e.get("command") or "")[:80],
            "started_at": e.get("started_at"),
            "stale": stale,
        })
    return out


def _probe_tcp(port, attempts: int = 4, delay_s: float = 1.0) -> bool:
    """Bounded local TCP reachability probe (release rehearsal)."""
    import socket
    import time as _time
    for _ in range(max(1, attempts)):
        try:
            with socket.socket() as s:
                s.settimeout(1.5)
                if s.connect_ex(("127.0.0.1", int(port))) == 0:
                    return True
        except Exception:
            pass
        _time.sleep(delay_s)
    return False


# ------------------------------------------------------------------ §4SX Phase D2: the project's inventory

def _labs_host_configured(context) -> bool:
    try:
        from .labs import labs_configured
        return bool(labs_configured(context))
    except Exception:  # noqa: BLE001
        return False


def _project_inventory(context, project_id: str, host_labs: Optional[list] = None) -> Dict[str, list]:
    """What the project owns that keeps running or holds a machine — LOCAL records (no docker exec, no
    labs-host call; safe for status and the briefing): ``services`` (registry keys), ``runs`` (live run rows),
    ``labs`` (live lab-inventory rows), ``jobs`` (running sandbox jobs not started by `run`). ``host_labs``
    (the delete preview's own host read) adds what only the host knows: lifetime/lineage and labs with no
    local row (review r2 #3)."""
    owner = f"project:{project_id}"
    out: Dict[str, list] = {"services": [], "runs": [], "labs": [], "jobs": [], "schedules": []}
    try:
        from .tasks import project_schedules
        out["schedules"] = project_schedules(project_id)          # §4SX D4
    except Exception:  # noqa: BLE001
        pass
    try:
        out["services"] = [str(e.get("key") or e.get("name") or "") for e in _project_service_entries(context, project_id)]
    except Exception:  # noqa: BLE001
        pass
    try:
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        out["runs"] = reg.rows(owner, live_only=True) if reg is not None else []
    except Exception:  # noqa: BLE001
        pass
    try:
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        out["labs"] = [dict(r) for r in (inv.rows(owner, live_only=True) if inv is not None else [])]
    except Exception:  # noqa: BLE001
        pass
    if host_labs:
        by_id = {str(r.get("lab_id")): r for r in out["labs"]}
        for h in host_labs:
            lid = str(h.get("lab_id") or "")
            if not lid:
                continue
            row = by_id.get(lid)
            if row is None:
                row = {"lab_id": lid, "template": h.get("template") or ""}
                out["labs"].append(row)
                by_id[lid] = row
            row["lifetime"] = str(h.get("lifetime") or "")
            row["lineage"] = str(h.get("lineage") or "")
    try:
        from ..sandbox.jobs import get_job_supervisor
        sup = get_job_supervisor(getattr(context, "sandbox_manager", None))
        _run_jobs = {str(r.get("backend_ref") or "") for r in out["runs"] if r.get("backend") == "jobs"}
        if sup is not None:
            out["jobs"] = [e for e in sup.list_entries()
                           if str(e.get("project_id") or "") == str(project_id)
                           and e.get("state") == "running" and not e.get("started_via")
                           # §4SX D5 review: a promoted execute job is a run row too — listed once, under runs
                           and str(e.get("id") or "") not in _run_jobs]
    except Exception:  # noqa: BLE001
        pass
    return out


def _inventory_ids(inv: Dict[str, list]) -> List[str]:
    """The confirm digest (design r1 M8): one id per thing a confirmed delete will stop or destroy."""
    ids = [f"svc:{k}" for k in inv.get("services") or []]
    ids += [f"run:{r.get('run_id')}" for r in inv.get("runs") or []]
    ids += [f"app:{r.get('run_id')}" for r in inv.get("runs") or [] if r.get("lifetime") == "app"]
    ids += [f"lab:{r.get('lab_id')}" for r in inv.get("labs") or []]
    ids += [f"kept:{r.get('lab_id')}" for r in inv.get("labs") or [] if r.get("lifetime") == "kept"]
    ids += [f"job:{e.get('id')}" for e in inv.get("jobs") or []]
    ids += [f"sched:{e.get('id')}" for e in inv.get("schedules") or []]
    return sorted(ids)


def _inventory_text(inv: Dict[str, list], *, hard: Optional[bool]) -> str:
    """One line of names; ``hard`` True/False adds what a delete/archive does to labs, None (status) nothing."""
    bits = []
    if inv.get("runs"):
        bits.append("runs " + ", ".join(f"{r['name']} ({r['lifetime']} @ {r['place']})" for r in inv["runs"][:8]))
    if inv.get("services"):
        bits.append("services " + ", ".join(inv["services"][:8]))
    if inv.get("jobs"):
        bits.append("background jobs " + ", ".join(str(e.get("id")) for e in inv["jobs"][:8]))
    if inv.get("schedules"):
        bits.append("scheduled tasks " + ", ".join(f"{e['name']} ({e['id']})" for e in inv["schedules"][:8])
                    + ("" if hard is None else " — removed" if hard else " — they keep firing"))
    if inv.get("labs"):
        labs = ", ".join(f"{r['lab_id']} ({r.get('template') or '?'}"
                         + (f", KEPT, lineage {r.get('lineage') or '?'}" if r.get("lifetime") == "kept" else "")
                         + ")" for r in inv["labs"][:8])
        bits.append(f"labs {labs}" + ("" if hard is None else
                                      " — kept ones too, with their data unless another version shares it"
                                      if hard else " — disposable ones; kept ones stay up"))
    return "; ".join(bits)


def _teardown_origin(context) -> str:
    """The labs/runs origin of the caller in a request scope (owner / probe / autopilot)."""
    try:
        from .labs import _caller
        origin, _owner, refusal = _caller(context)
        return "autopilot" if refusal or not origin else origin
    except Exception:  # noqa: BLE001
        return "autopilot"


async def _teardown_project(context, project_id: str, *, hard: bool, origin: str) -> Dict[str, list]:
    """Stop / destroy what the project owns BEFORE its row goes (design D2 + review r1): runs (archive keeps
    `app` runs — production, H2), services (as before), the project's running sandbox jobs, and its labs
    (archive: disposable only; delete: kept too, dropping the data only when no other kept lab of the lineage
    is left, H3). ``origin`` is passed EXPLICITLY (H1: the console route has no request scope). Each step
    reports; a failure never stops the next one. ``live_left`` = things still running that this could not
    stop — a delete refuses while it is non-empty (M5: the sandbox being DOWN is not "left running")."""
    from .outcome import OutcomeStatus
    owner = f"project:{project_id}"
    rep: Dict[str, list] = {"stopped": [], "kept_up": [], "failed": [], "live_left": [], "notes": []}
    # 1. runs
    try:
        from ..memory.run_registry import registry_for
        from . import runs as _runs
        reg = registry_for(context)
        try:
            if reg is None and getattr(context, "memory_dir", None):
                raise RuntimeError("cannot be opened")               # review r4 m3: unopened is not empty
            live_runs = reg.rows(owner, live_only=True, strict=True) if reg is not None else []
        except Exception as e:  # noqa: BLE001 — unread is never "none" (review r3 m2)
            live_runs = []
            rep["failed"].append(f"runs: the run registry could not be read ({type(e).__name__})")
            rep["live_left"].append("runs (the run registry could not be read)")
        for row in live_runs:
            label = f"run {row['name']} ({row['lifetime']} @ {row['place']})"
            if row["lifetime"] == "app":
                # archive: production stays up. §4XL L5: a DELETE does not stop it here either — its kept lab is
                # destroyed last, only when nothing else is left running (`_teardown_labs`), and the re-probe at
                # the end settles this row; a delete that is refused leaves the app serving
                if not hard:
                    rep["kept_up"].append(label)
                continue
            try:
                out = await _runs._stop(context, reg, row, origin)
            except Exception as e:  # noqa: BLE001
                rep["failed"].append(f"{label}: {type(e).__name__}: {e}")
                rep["live_left"].append(label)
                continue
            if out.status is OutcomeStatus.OK:
                rep["stopped"].append(label)
            elif getattr(out, "reason_code", None) == "run_replaced":
                # another start took the name; that service is the services step's (review r3 m5)
                rep["notes"].append(f"{label}: replaced by a start outside `run` — the services step stops it")
            elif getattr(out, "reason_code", None) == "sandbox_unavailable":
                # the container is down: nothing of it runs (M5) — record that instead of refusing
                reg.set_state(row["run_id"], "lost", "the sandbox was not running at project teardown")
                rep["notes"].append(f"{label}: the sandbox is not running — recorded as lost")
            else:
                rep["failed"].append(f"{label}: {str(out)[:200]}")
                rep["live_left"].append(label)
    except Exception as e:  # noqa: BLE001
        rep["notes"].append(f"runs: {type(e).__name__}: {e}")
    # 2. services (the old path, incl. the legacy workdir match)
    try:
        n = await asyncio.to_thread(_stop_project_services, context, project_id, hard)
        if n:
            rep["stopped"].append(f"{n} service(s)")
        from ..sandbox.services import get_service_supervisor
        sup = get_service_supervisor(getattr(context, "sandbox_manager", None))
        for e in await asyncio.to_thread(_project_service_entries, context, project_id):
            # a row still there after the stop = its process survived (the supervisor puts it back)
            try:
                alive = sup is not None and await asyncio.to_thread(sup._entry_state, e) is not False
            except Exception:  # noqa: BLE001
                alive = True                                   # could not tell: never report it gone
            if alive:
                rep["live_left"].append(f"service {e.get('key') or e.get('name')}")
    except Exception as e:  # noqa: BLE001
        rep["notes"].append(f"services: {type(e).__name__}: {e}")
    # 3. the project's running background jobs (`execute` promotions)
    try:
        from ..sandbox.jobs import get_job_supervisor
        jsup = get_job_supervisor(getattr(context, "sandbox_manager", None))
        for e in (await asyncio.to_thread(jsup.list_entries) if jsup is not None else []):
            if str(e.get("project_id") or "") != str(project_id) or e.get("state") != "running":
                continue
            try:
                ok, msg = await asyncio.to_thread(jsup.cancel, e["id"])
            except Exception as ex:  # noqa: BLE001 — one job's error never skips the next (review r2 #6)
                ok, msg = False, f"{type(ex).__name__}: {ex}"
            if ok:
                rep["stopped"].append(f"job {e['id']}")
                continue
            try:
                now = await asyncio.to_thread(jsup.get, e["id"])
            except Exception:  # noqa: BLE001
                now = e
            if now is None or (now.get("state") or "") != "running":
                # it ended or was marked lost (container recreated) before the cancel — nothing runs (r2 #4)
                rep["notes"].append(f"job {e['id']}: {str(msg)[:160]}")
            else:
                rep["failed"].append(f"job {e['id']}: {msg}")
                rep["live_left"].append(f"job {e['id']}")
    except Exception as e:  # noqa: BLE001
        rep["notes"].append(f"jobs: {type(e).__name__}: {e}")
    # §4XL L5: the schedules are READ here, before the labs step — an unreadable task store refuses a delete, and
    # that must be known before the kept (production) lab is destroyed (the removal itself stays step 5)
    _scheds_read: Optional[list] = None
    try:
        from .tasks import project_schedules
        try:
            _scheds_read = project_schedules(project_id, strict=True)
        except Exception as e:  # noqa: BLE001 — unread is never "none"
            _scheds_read = []
            if hard:
                rep["failed"].append(f"scheduled tasks: {type(e).__name__}: {e}")
                rep["live_left"].append("scheduled tasks (the task store could not be read)")
    except Exception as e:  # noqa: BLE001
        rep["notes"].append(f"scheduled tasks: {type(e).__name__}: {e}")
    # 4. labs
    try:
        await _teardown_labs(context, project_id, owner, hard=hard, origin=origin, rep=rep)
    except Exception as e:  # noqa: BLE001 — an unexpected error leaves the labs counted LIVE (review r2 #6)
        rep["failed"].append(f"labs: {type(e).__name__}: {e}")
        try:
            from ..memory.lab_inventory import inventory_for
            inv = inventory_for(context)
            if inv is None:
                raise RuntimeError("no lab inventory")
            for r in inv.rows(owner, live_only=True, strict=True):
                rep["live_left"].append(f"lab {r['lab_id']}")
        except Exception:  # noqa: BLE001
            rep["live_left"].append("labs (could not be checked)")
    if hard:
        # §4SX D3: an `app` run ends only when its kept lab is gone — re-probe them now the labs step ran.
        # §4XL L5: a delete no longer stops the app in the runs step, so an app that is still there (its kept lab
        # was left, was never on record here, or the labs host did not answer) is counted as still running HERE —
        # before the schedules step reads `live_left`. Only the host's own "no kept lab of it is left" ends it.
        try:
            from ..memory.run_registry import registry_for
            from . import runs as _runs
            reg = registry_for(context)
            for row in (reg.rows(owner, live_only=True) if reg is not None else []):
                if row["backend"] == "labs_app":
                    _state, _note, _d = await _runs._probed(context, reg, row, origin)
                    if _state not in _runs._ENDED:
                        rep["live_left"].append(
                            f"run {row['name']} (app @ {row['place']}: "
                            + (f"its kept lab could not be checked — {str(_note)[:120]}" if _state == "unknown"
                               else "its kept lab is still there") + ")")
        except Exception as e:  # noqa: BLE001
            rep["notes"].append(f"app runs: {type(e).__name__}: {e}")
            rep["live_left"].append("app runs (could not be checked)")
    # 5. scheduled tasks the project owns (§4SX D4): a delete removes them; an archive keeps them (resume undoes
    # an archive, and a removed schedule would not come back)
    try:
        from .tasks import remove_project_schedule
        scheds = _scheds_read or []
        for t in scheds:
            label = f"scheduled task {t['name']} ({t['id']})"
            if not hard or rep["live_left"]:
                # review r2 #4: a delete that will be refused (something still runs) keeps the project — and its
                # schedules: a removed schedule does not come back
                rep["kept_up" if not hard else "notes"].append(
                    label if not hard else f"{label}: kept — the delete is refused while something still runs")
                continue
            elif await asyncio.to_thread(remove_project_schedule, getattr(context, "scheduler", None), t["id"]):
                rep["stopped"].append(label)
            else:
                rep["failed"].append(f"{label}: the task store could not be updated")
                rep["live_left"].append(label)
    except Exception as e:  # noqa: BLE001
        rep["notes"].append(f"scheduled tasks: {type(e).__name__}: {e}")
    return rep


async def _teardown_labs(context, project_id, owner, *, hard, origin, rep) -> None:
    try:
        from ..memory.lab_inventory import inventory_for
        from .labs import LabsNoAnswer, LabsUnreachable, _call, labs_configured
    except Exception as e:  # noqa: BLE001
        rep["notes"].append(f"labs: {type(e).__name__}: {e}")
        return
    inv = inventory_for(context)
    if inv is None and getattr(context, "memory_dir", None):
        raise RuntimeError("the lab inventory cannot be opened")     # review r4 m3 (caller counts it live)
    local = inv.rows(owner, live_only=True, strict=True) if inv is not None else []
    if not labs_configured(context):
        for r in local:
            rep["live_left"].append(f"lab {r['lab_id']} (no labs host is configured to destroy it)")
        return
    try:
        st, body = await _call(context, "GET", "/v1/labs", origin=origin, params={"owner": owner})
        if st != 200:
            raise LabsNoAnswer(f"HTTP {st}")
        mine = [x for x in (body if isinstance(body, dict) else {}).get("labs") or []
                if isinstance(x, dict) and str(x.get("owner") or "") == owner]
    except (LabsUnreachable, LabsNoAnswer) as e:
        for r in local:
            rep["live_left"].append(f"lab {r['lab_id']} (the labs host did not answer: {e})")
        if not local:
            rep["notes"].append(f"labs host did not answer ({e}); no lab of this project is on record")
        return
    _destroyed: set = set()                # labs this pass destroyed: they no longer hold a lineage (review r2 #1)
    try:
        from .labs import _host_id
        host_now = await _host_id(context, origin)
    except Exception:  # noqa: BLE001
        host_now = ""
    # §4SX D3 code r1 #8: the version holding the data (app mounted) goes LAST, so the drop_data it gets as the
    # lineage's last kept lab lands on the version that has the data
    mine = sorted(mine, key=lambda x: (str(x.get("lifetime") or "") == "kept", bool(x.get("app_mounted"))))
    seen = {str(x.get("lab_id") or "") for x in mine}

    async def _one(lab) -> None:
        lid = str(lab.get("lab_id") or "")
        kept = str(lab.get("lifetime") or "") == "kept"
        if kept and not hard:
            rep["kept_up"].append(f"kept lab {lid}")
            return
        params = {}
        if kept:
            # §4UD F13: the ONE decision (tools/labs.kept_destroy_params) — the host keeps the data while another
            # kept version of the app exists and says so in its answer; this copy of the list check is gone
            from .labs import kept_destroy_params
            params, _dnote = await kept_destroy_params(context, origin, lid, str(lab.get("lineage") or ""),
                                                       gone=_destroyed)
            if _dnote:
                rep["notes"].append(f"kept lab {lid}:{_dnote}")
        try:
            st, b = await _call(context, "DELETE", f"/v1/labs/{lid}", origin=origin, params=params, timeout=120)
        except Exception as e:  # noqa: BLE001
            rep["failed"].append(f"lab {lid}: {type(e).__name__}: {e}")
            rep["live_left"].append(f"lab {lid}")
            return
        b = b if isinstance(b, dict) else {}
        if st == 200 and b.get("leftovers"):
            # the host destroyed it but could not remove everything (review r3 m4)
            rep["failed"].append(f"lab {lid}: destroyed with leftovers {str(b.get('leftovers'))[:160]} — the "
                                 "operator must clear them on the labs host")
            rep["live_left"].append(f"lab {lid} (leftovers)")
            if inv is not None:
                inv.mark_leftovers(lid, ", ".join(map(str, b.get("leftovers"))))   # r5: lab list keeps it
            return
        if st == 200 or (st == 404 and b.get("error") == "unknown_lab"):
            if params.get("drop_data"):
                # the host decides: it drops only volumes it backed up (review r2 #8) — say what it did
                gone = b.get("data_volumes_removed") or []
                what = (f" with its data ({len(gone)} volume(s), final backup taken)" if gone
                        else f"; its data was KEPT ({b.get('note') or 'the host removed no data volume'})")
            else:
                what = ""
            rep["stopped"].append(f"{'kept ' if kept else ''}lab {lid} destroyed{what}")
            _destroyed.add(lid)
            if inv is not None:
                inv.record_destroy(lid, by=f"project teardown {project_id}")
        else:
            rep["failed"].append(f"lab {lid}: HTTP {st} {b.get('error') or ''}".rstrip())
            rep["live_left"].append(f"lab {lid}")

    # §4XL L5: a delete destroys the kept (production) labs LAST, and only when nothing else was left running.
    # They went in this same loop, before the rows of another labs host were counted, so a delete that was then
    # refused ("still running") had already destroyed production and its data, and kept the project.
    for lab in mine:
        if str(lab.get("lifetime") or "") != "kept" or not hard:
            await _one(lab)
    for r in local:
        lid = str(r["lab_id"])
        if lid in seen:
            continue
        if r.get("host_id") and r["host_id"] != host_now:
            # made on ANOTHER labs host (or this host's identity is unknown right now): this one cannot
            # destroy it, and "not listed" is not "gone" (review r3 m1, r4 #2)
            rep["live_left"].append(f"lab {lid} (made on labs host {r['host_id']}; the configured host is "
                                    f"{host_now or 'not answering /v1/health'})")
            continue
        # not listed: destroyed earlier, or destroyed with leftovers the host still holds — ask it (review r3 #1)
        try:
            st, b = await _call(context, "DELETE", f"/v1/labs/{lid}", origin=origin, timeout=60)
        except Exception as e:  # noqa: BLE001
            rep["failed"].append(f"lab {lid}: {type(e).__name__}: {e}")
            rep["live_left"].append(f"lab {lid}")
            continue
        b = b if isinstance(b, dict) else {}
        if st == 200 and b.get("leftovers"):
            rep["failed"].append(f"lab {lid}: leftovers {str(b.get('leftovers'))[:160]} — the operator must "
                                 "clear them on the labs host")
            rep["live_left"].append(f"lab {lid} (leftovers)")
            if inv is not None:
                inv.mark_leftovers(lid, ", ".join(map(str, b.get("leftovers"))))
        elif st == 200 or (st == 404 and b.get("error") == "unknown_lab"):
            if inv is not None:
                inv.record_destroy(lid, by="gone (project teardown)")       # the host no longer has it
        else:
            rep["failed"].append(f"lab {lid}: HTTP {st} {b.get('error') or ''}".rstrip())
            rep["live_left"].append(f"lab {lid}")
    for lab in mine:
        if str(lab.get("lifetime") or "") == "kept" and hard:
            if rep["live_left"]:
                rep["notes"].append(f"kept lab {lab.get('lab_id')}: left running with its data — the delete is "
                                    "refused while something else still runs")
                continue
            await _one(lab)


def _teardown_summary(rep: Dict[str, list]) -> str:
    parts = []
    if rep.get("stopped"):
        parts.append("stopped/destroyed: " + "; ".join(rep["stopped"]))
    if rep.get("kept_up"):
        parts.append("LEFT RUNNING (production — ask the owner whether to stop them): " + "; ".join(rep["kept_up"]))
    if rep.get("live_left"):
        parts.append("STILL RUNNING (could not be stopped): " + "; ".join(rep["live_left"]))   # review r3 #2
    if rep.get("failed"):
        parts.append("FAILED: " + "; ".join(rep["failed"]))
    if rep.get("notes"):
        parts.append("notes: " + "; ".join(rep["notes"]))
    return " | ".join(parts)


def _still_registered(sup, entry) -> bool:
    """Is the row of ``entry`` still there after its `stop`, and not known to be dead? `stop` removes the row of
    what it ended, and keeps it when the process survived or the sandbox did not answer."""
    for row in sup.list_entries():
        if row.get("key") == entry.get("key") and row.get("token") == entry.get("token") \
                and row.get("name") == entry.get("name"):
            return sup._entry_state(row) is not False
    return False


def _stop_project_services(context, project_id: str,
                           purge_state: bool = False) -> int:
    """Stop (and thereby deregister from liveness) every service whose
    workdir/command belongs to ``project_id``. Lifecycle coupling
    (2026-07-25 review H6): hard delete used to rmtree the workspace out
    from under a RUNNING service, and archiving a released project left its
    rehearsed services up forever. ``purge_state`` (2026-07-30) removes the
    services' writable state dirs too — the HARD-DELETE contract is "no
    files left behind"; archive passes False and keeps state exactly like
    it keeps the workspace. Best-effort; returns services stopped.

    A stop that did not end its service (§5BB: it survived, or the sandbox did not answer) is not counted and its
    state stays: the process may still write there. The caller names what is left (it lists the rows again)."""
    stopped = 0
    try:
        from ..sandbox.services import get_service_supervisor
        sup = get_service_supervisor(getattr(context, "sandbox_manager", None))
        if sup is None:
            return 0
        for e in _project_service_entries(context, project_id):
            try:
                # The registry KEY addresses the exact entry across project
                # scopes; display name kept as fallback for stub entries.
                _addr = str(e.get("key") or e.get("name") or "")
                sup.stop(_addr)
                if _still_registered(sup, e):
                    continue
                if purge_state:
                    sup.purge_state(_addr)
                stopped += 1
            except Exception:
                continue
        if stopped:
            pretty_log("Project Service", f"stopped {stopped} service(s) of project "
                                  f"{project_id} (lifecycle)", icon=Icons.STOP)
    except Exception:
        return stopped
    return stopped


async def _release_app_gate(context, project_id: str) -> Optional[Dict[str, Any]]:
    """§4SX D3: None when the project has no live `app` run (the services/deliverables rehearsal applies);
    otherwise {ok, services: [], apps: [...], checks, detail} from probing each app on its serving lab."""
    try:
        from ..memory.run_registry import registry_for
        from . import runs as _runs
        reg = registry_for(context)
        rows = [r for r in (reg.rows(f"project:{project_id}", live_only=True) if reg is not None else [])
                if r["backend"] == "labs_app"]
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return None
    from .labs import _caller
    origin = _caller(context)[0] or "autopilot"
    apps, checks, ok = [], [], True
    for r in rows:
        state, note, det = await _runs._probed(context, reg, r, origin)
        good = state == "running" and str(det.get("app_state") or "") == "up"
        ok = ok and good
        apps.append({"name": r["name"], "url": det.get("url") or "", "lab_id": det.get("lab_id") or "",
                     "lineage": str(r["backend_ref"]).partition("/")[0], "state": det.get("app_state") or state})
        checks.append(f"app {r['name']}: {det.get('app_state') or state}" + (f" ({note})" if note else "")
                      + (f" at {det.get('url')}" if det.get("url") else ""))
    return {"ok": ok, "services": [], "apps": apps, "checks": checks,
            "detail": "; ".join(checks) + ("" if ok else " — every kept app must be UP to release "
                                            "(`run status`, `lab deploy`/`lab app op=start`)")}


#: §4XE B-M2: how long the release rehearsal waits for a restarted server that is ALIVE but not listening yet (an
#: install, a compile, a JVM) before it fails — the supervisor's own bind check gives up after ~6 s
REHEARSAL_LISTEN_WAIT_S = 60.0
_REHEARSAL_POLL_S = 2.0


def _deliverables_check(store: ProjectStore, project_id: str) -> tuple:
    """``(ok, checks)`` for the project's recorded deliverables — read-only (§4XE B-M2: checked BEFORE anything is
    restarted, so a missing file never costs a running server its process)."""
    ok = True
    checks: list = []
    # ── deliverables must EXIST, whether or not the project has services ──
    # Two defects fixed here on operator instruction (2026-08-22):
    #
    # 1. THE CHECK ONLY RAN WHEN THERE WERE NO SERVICES. It lived in the
    #    `else` above, so any project with a registered service was released
    #    without its deliverables ever being looked at — the service half and
    #    the file half were mutually exclusive when both are part of "is this
    #    thing actually shippable".
    #
    # 2. IT STATTED THE RAW PAYLOAD. Some rows carry the redundant
    #    `projects/<id>/` prefix (pre-2026-07-20 registrations), so
    #    `ws / payload` resolved to `<ws>/projects/<id>/…` and read as
    #    MISSING. Measured on the live WebOS project: the raw check called 3
    #    deliverables missing, two of which — `index.html` and `server.js`,
    #    the project's actual output — are right there. That is a permanent
    #    FALSE block whose documented repair (`unregister_file`) would have
    #    told the operator to delete the registration of a file that exists.
    #    `missing_deliverables` normalises through the same path contract
    #    registration uses and reports the one genuinely absent file.
    # ⚠ A RELEASE GATE MUST BE CONSERVATIVE, and `missing_deliverables` is
    # deliberately NOT: it returns nothing when the whole workspace is absent,
    # because "the directory is gone" is not evidence about individual files
    # and flagging all of them would bury a real single-file loss. That is the
    # right call for the briefing and the WRONG one here — measured before
    # this guard: deleting the entire workspace made the rehearsal report
    # "all 1 deliverable(s) present" and PASS. The most complete failure
    # available read as full success.
    _delivs = store.list_deliverables(project_id)
    if _delivs:
        _ws_dir = Path(str((store.get_project(project_id) or {}).get(
            "workspace_dir") or ""))
        if getattr(store, "sandbox_root", None):        # §5AT r2 (R2-S2): a moved data folder — the folder here
            _ws_dir = store.project_folder(project_id, recorded=str(_ws_dir)) or _ws_dir
        # §5AT S-M1: a link at projects/<id> is not the project's folder (another project's files
        # answered "present" for this one's deliverables)
        if not _ws_dir or not _ws_dir.is_dir() or (
                getattr(store, "sandbox_root", None) and store.project_folder(project_id) is None):
            ok = False
            checks.append(
                f"{len(_delivs)} deliverable(s) recorded but the project "
                f"workspace does not exist: {_ws_dir or '(unset)'}")
    _missing = sorted(store.missing_deliverables(project_id))
    if _missing:
        ok = False
        checks.append(
            f"deliverable(s) recorded but NOT on disk: {_missing[:5]}"
            + (f" (+{len(_missing) - 5} more)" if len(_missing) > 5 else "")
            + " — restore the file(s), or drop the stale record with "
              "manage_projects action=unregister_file")
    elif store.list_deliverables(project_id):
        checks.append(
            f"all {len(store.list_deliverables(project_id))} "
            f"deliverable(s) present")
    return ok, checks


_RELEASES_RUNNING: set = set()
_RELEASES_LOCK = threading.Lock()


def _release_lock_take(project_id: str) -> bool:
    """§4XE r1: claim the project's release (False — another release of it is running)."""
    with _RELEASES_LOCK:
        if str(project_id) in _RELEASES_RUNNING:
            return False
        _RELEASES_RUNNING.add(str(project_id))
        return True


def _release_lock_give(project_id: str) -> None:
    with _RELEASES_LOCK:
        _RELEASES_RUNNING.discard(str(project_id))


#: §4XE r1 (review minor): the whole rehearsal's bound — the services not reached by then are reported not checked
#: (and the release fails: nothing unproven is released)
REHEARSAL_TOTAL_S = 180.0


def _wait_listening(sup, key: str, port, deadline: Optional[float] = None) -> tuple:
    """§4XE B-M2: ``(listening, alive)`` for a restarted server, polled up to `REHEARSAL_LISTEN_WAIT_S` while its
    process lives — a slow start is not a failed one (§4XD r2 M1). Sync (the rehearsal runs on a worker thread)."""
    alive = None
    for _ in range(max(1, int(REHEARSAL_LISTEN_WAIT_S / _REHEARSAL_POLL_S))):
        if deadline is not None and _rehearsal_clock() > deadline:
            break
        try:
            e = next((x for x in sup.list_entries() if x.get("key") == key), None)
            alive = sup._entry_state(e) if e is not None else False
            if alive is False:
                return False, False
            if sup._port_listening(port):
                return True, alive
        except Exception:  # noqa: BLE001
            return False, None
        _rehearsal_sleep(_REHEARSAL_POLL_S)
    return False, alive


def _rehearsal_sleep(s: float) -> None:
    time.sleep(s)


def _rehearsal_clock() -> float:
    return time.monotonic()


def _service_reachable(sup, port) -> bool:
    """In-container reachability, bound where the HOST can reach it (§4LR M5 / N4)."""
    if not port:
        return True
    if callable(getattr(sup, "_port_listening", None)):
        try:
            alive = bool(sup._port_listening(port))
            # …and bound where the HOST can reach it: a loopback-only app in bridge mode answers inside, not to
            # the user (N4)
            if alive and callable(getattr(sup, "_host_unreachable_bind", None)) and sup._host_unreachable_bind(port):
                alive = False
            return alive
        except Exception:  # noqa: BLE001
            return False
    return _probe_tcp(port)


def _release_rehearsal(context, store: ProjectStore, project_id: str) -> Dict[str, Any]:
    """Cold-start the project from its own recorded operational facts and
    verify it comes up — the release gate that keeps the dossier honest.

    §4XE B-M2: the deliverables are checked FIRST — a missing file fails the release before anything is
    restarted. Then every registered service is restarted and its port probed in the container; a restarted
    server that is alive but not listening yet gets up to `REHEARSAL_LISTEN_WAIT_S` before it fails. A failed
    rehearsal leaves the services as the attempt found them as far as it can: a server that was running keeps
    running (nothing else is stopped because one failed — the old failure path stopped EVERY project server); only
    a server this rehearsal started ANEW (it had ended before) is stopped again. A running server whose own
    restart failed is named, with `run restart`.

    Sync and blocking (docker execs, waits): callers run it off the event loop (`asyncio.to_thread`, §4XE B-M4).
    Deterministic, no LLM. Returns {ok, services, checks, detail}.
    """
    from ..sandbox.services import get_service_supervisor
    ok, checks = _deliverables_check(store, project_id)
    entries = _project_service_entries(context, project_id)
    if not entries and not store.list_deliverables(project_id):
        ok = False
        checks.append("no services registered AND no deliverables — nothing to release")
    services: list = []
    if not ok or not entries:
        return {"ok": ok, "services": services, "checks": checks, "detail": "; ".join(checks)}
    sup = get_service_supervisor(getattr(context, "sandbox_manager", None))
    started_anew: list = []
    from .outcome import OutcomeStatus as _OS
    from .runs import follow_service_change
    deadline = _rehearsal_clock() + REHEARSAL_TOTAL_S
    for i, e in enumerate(entries):
        name = str(e.get("name") or "")
        if _rehearsal_clock() > deadline:
            # §4XE r1: the rehearsal's overall bound — the rest are NOT checked (nothing restarted), and the
            # release fails: a service that was not proven up is not released
            ok = False
            rest = [str(x.get("name") or x.get("key") or "?") for x in entries[i:]]
            checks.append(f"not checked (the rehearsal's {int(REHEARSAL_TOTAL_S)} s bound was reached): "
                          + ", ".join(rest))
            break
        _addr = str(e.get("key") or name)
        port = e.get("port")
        cmd_str = str(e.get("command") or "")
        try:
            was = sup._entry_state(e)                   # True running · False ended · None unknown
        except Exception:  # noqa: BLE001
            was = None
        try:
            _r_out = sup.restart(_addr)
        except Exception as ex:
            ok = False
            checks.append(f"{name}: restart raised {type(ex).__name__}"
                          + (" — it was running before; `run restart` it" if was is True else ""))
            continue
        _fresh = next((e2 for e2 in sup.list_entries() if e2.get("key") == _addr), None)
        _new_tok = bool(_fresh and _fresh.get("token") and _fresh.get("token") != e.get("token"))
        if was is False and _new_tok:
            started_anew.append((_addr, str(_fresh.get("token"))))
        if _fresh is not None:
            # The lease may have MOVED the port on restart (preference semantics), and the substituted command
            # moved with it — read BOTH from the fresh registry entry (review 2026-07-30)
            if _fresh.get("port") is not None:
                if port is not None and _fresh["port"] != port:
                    checks.append(f"{name}: port moved {port}→{_fresh['port']} (lease)")
                port = _fresh.get("port")
            if _fresh.get("command"):
                cmd_str = str(_fresh["command"])
        _bad = ((isinstance(_r_out, str) and _r_out.startswith("Error:"))
                or getattr(_r_out, "status", None) in (_OS.FAILED, _OS.REJECTED))
        _slow = (_bad and _new_tok and port and getattr(_r_out, "reason_code", "") == "service_failed_to_bind")
        if _slow:
            # §4XE B-M2: alive but not listening after the supervisor's ~6 s — wait for it (a slow start)
            listening, alive = _wait_listening(sup, _addr, port, deadline)
            _bad = not listening
            if listening:
                checks.append(f"{name}: slow start — listening after a wait")
        # §4XD A-M1: the run row that pointed at the old process follows the restarted one (new token, port)
        follow_service_change(context, _addr, str(e.get("token") or ""), (_r_out if _bad else None),
                              "the release rehearsal")
        if _bad:
            ok = False
            checks.append(f"{name}: restart failed — {str(_r_out)[:120]}"
                          + (f" (it was running before the release; `run restart name={name}` starts it again)"
                             if was is True else ""))
            continue
        alive = _service_reachable(sup, port)
        services.append({"name": name, "command": cmd_str, "port": port})
        if port and not alive:
            ok = False
            checks.append(f"{name}: port {port} unreachable after restart")
        else:
            checks.append(f"{name}: up" + (f" · port {port} reachable" if port else ""))
    if not ok and started_anew:
        # only what THIS attempt started anew goes back to how it was (ended); a server that ran before keeps running
        for _addr, _tok in started_anew:
            try:
                sup.stop(_addr)
                checks.append(f"{split_service_name(_addr)}: stopped again (it had ended before the release)")
            except Exception:  # noqa: BLE001
                logger.warning("release rehearsal: %s not stopped again", _addr, exc_info=True)
            follow_service_change(context, _addr, _tok, None, "the failed release")
    return {"ok": ok, "services": services, "checks": checks, "detail": "; ".join(checks)}


def split_service_name(key: str) -> str:
    return str(key).partition(":")[2] or str(key)


def release_health_probe(context, store: ProjectStore, project_id: str) -> Dict[str, Any]:
    """§4XE B-M3: `verify_release` — READ-ONLY. Each released service is probed (its process alive? its port
    listening?) and the deliverables are checked; nothing is restarted, started or stopped (the old check ran the
    rehearsal: every service of a released project restarted from a "read" any task turn could call). An ended
    service is reported with `run restart`. The container is never resumed or created to answer (unknown = said
    so). Sync: callers run it off the event loop. Returns {ok, services, checks, detail}."""
    from ..sandbox.services import get_service_supervisor
    ok, checks = _deliverables_check(store, project_id)
    services: list = []
    entries = _project_service_entries(context, project_id)
    sup = get_service_supervisor(getattr(context, "sandbox_manager", None)) if entries else None
    for e in entries:
        name = str(e.get("name") or "")
        port = e.get("port")
        try:
            st = sup._entry_state(e, provision=False)
        except Exception:  # noqa: BLE001
            st = None
        services.append({"name": name, "command": str(e.get("command") or ""), "port": port})
        if st is False:
            ok = False
            checks.append(f"{name}: ENDED — not running (`run restart name={name}` starts it again; this check "
                          f"starts nothing)")
        elif st is None:
            ok = False
            checks.append(f"{name}: unknown — the sandbox did not answer (or is not running); nothing was started")
        elif port and not _service_reachable(sup, port):
            ok = False
            checks.append(f"{name}: running but port {port} is not reachable")
        else:
            checks.append(f"{name}: running" + (f" · port {port} reachable" if port else ""))
    return {"ok": ok, "services": services, "checks": checks, "detail": "; ".join(checks)}


#: §4UM: what each project state means for the next request (status/get/switch briefings)
#: §4UY P19: how a ready project's status reads in every view (`get`, the briefing, the CURRENT PROJECT block)
READY_VIEW_STATUS = "READY"

_STATE_NOTE = {
    "ready": ("All planned work is done. The project stays OPEN — it is a living app: when the user ASKS for a "
              "change, make it directly in its files (the system logs each change in the change log and "
              "PROJECT_CHANGES.md); add tasks only for multi-step work. A question about it is answered by looking: "
              "change its files only for a change the user asked for, and in a request where the user only asks, "
              "a deploy to its live site is refused — say what you would deploy; their instruction deploys it. "
              "Only the user closes it "
              "(update status=DONE)."),
    "working": "Planned tasks are still open (task_tree / next_ready).",
    "done": "Closed by the user. A change written into its folder reopens it (and is logged).",
}


def _briefing(store: ProjectStore, project_id: str) -> Dict[str, Any]:
    """Compact status snapshot suitable for a resume banner.

    RELEASED projects get a RUNBOOK shape (2026-07-25 round 2): the old
    dev-style briefing told the model about task trees and "files you
    write live HERE" on an immutable workspace — contradicting the
    system-prompt runbook mode. Operational facts only, plus routing.
    """
    proj = store.get_project(project_id)
    if not proj:
        return {}
    if str(proj.get("status", "")).upper() == "RELEASED":
        rel = store.get_release(project_id) or {}
        children = [
            {"id": c["id"], "title": c["title"], "status": c["status"]}
            for c in store.list_children(project_id)
        ]
        return {
            "project": {
                "id": proj["id"], "title": proj["title"],
                "kind": proj["kind"], "status": "RELEASED",
                "goal": proj["goal"],
                "version": (proj.get("metadata") or {}).get("version", 1),
            },
            "release": rel,
            "versions": children,
            "note": ("RELEASED (immutable). To RUN it: follow release.directions "
                     "(start a listed service that is down with `run start name=<name> "
                     "command=<its command> where=workspace lifetime=server` — the name lowercase, "
                     "letters/digits/hyphens). "
                     "To CHANGE it: action=create_version. Do not write into "
                     "this workspace."),
        }
    plan = ProjectPlan(store, project_id)
    nxt = plan.next_ready_leaf()
    # §4XE: the per-task edit marks are bookkeeping, not news
    events = [e for e in store.list_events(project_id, limit=10) if e.get("type") != "task_edits"][:5]
    try:
        from ..core.project_research import get_research_index
        research = [
            {"topic": r.get("topic"), "path": r.get("path")}
            for r in get_research_index(store, project_id)[-5:]
        ]
    except Exception:
        research = []
    # Recent interactive work (the automatic finalize-chain record,
    # 2026-07-18) — without it a status/resume answer for a project
    # whose tasks all closed reads "DONE, nothing open" even after an
    # evening of post-completion debugging.
    try:
        work_log = [
            {"ts": w["ts"], **(w.get("payload") or {})}
            for w in store.recent_work_logs(project_id, limit=5)
        ]
    except Exception:
        work_log = []
    # Deliverable manifest + terminal-state retrospective + last dream
    # digest (2026-07-18) — the remaining write-only plumbing, now read.
    try:
        deliverables = store.list_deliverables(project_id)[:20]
    except Exception:
        deliverables = []
    try:
        _missing_deliverables = {
            p for p in store.missing_deliverables(project_id)
            if p in deliverables}
    except Exception:
        _missing_deliverables = set()
    # File manifest (2026-07-24): per-file descriptions, additive key so
    # existing consumers of `deliverables` (bare paths) are untouched.
    try:
        file_map = {
            p: {"desc": e.get("desc", ""), "role": e.get("role", "")}
            for p, e in store.present_file_manifest(project_id).items()
        }
    except Exception:
        file_map = {}
    retrospective = None
    if str(proj.get("status", "")).upper() in ("DONE", "FAILED", "ARCHIVED"):
        try:
            retrospective = plan.tree.generate_retrospective()
        except Exception:
            retrospective = None
    try:
        _dd = store.list_events(project_id, limit=1, event_type="dream_digest")
        last_dream_digest = (_dd[0].get("payload") or {}) if _dd else None
    except Exception:
        last_dream_digest = None
    # §4UM: a living project — its state (working / ready / done), the owner's changes, the files as they
    # are on disk now, and where it is live (and which changes are not there yet)
    from ..memory.projects import folder_layout, live_line, recent_change_lines
    try:
        _state = store.project_state(project_id, proj)
    except Exception:
        _state = str(proj.get("status") or "").lower()
    _live = live_line(store, project_id)
    return {
        "project": {
            "id": proj["id"],
            "title": proj["title"],
            "kind": proj["kind"],
            # §4UM live probe: a legacy auto-close (raw DONE, state "ready") read as "DONE and ready" — only the
            # owner's close shows DONE. §4UY P19: and not "ACTIVE" beside "ready" (two words for one fact, the
            # first read as work in progress) — the open, finished project's one word is READY
            "status": (READY_VIEW_STATUS if _state == "ready" else proj["status"]),
            "state": _state,
            "goal": proj["goal"],
        },
        "state_note": _STATE_NOTE.get(_state, ""),
        "recent_changes": recent_change_lines(store, project_id, 5),
        "files": folder_layout(store, project_id, 40),
        "live": _live or None,
        # Capped (2026-07-25 round 2): a 50-task project's full render blew
        # past 100KB into the tool result — the exact hazard task_list was
        # slimmed for.
        "task_tree": _tree_for_briefing(plan.render() or "(empty)"),
        "next_ready": (
            {"id": nxt.id, "description": nxt.description, "status": nxt.status.value}
            if nxt else None
        ),
        "recent_events": [
            {"type": e["type"], "ts": e["ts"], "payload": _event_payload_preview(e["type"], e["payload"])}
            for e in events
        ],
        "recent_work_log": work_log,
        "deliverables": deliverables,
        # A registered deliverable is a CLAIM (queue #10): nothing verifies
        # the file exists at registration and nothing reconciles later. The
        # prompt briefing marks the gone ones ⚠ MISSING and points the reader
        # HERE for detail — so this view has to carry the same warning, or
        # the model walks from the caveat straight to an unqualified list.
        "deliverables_missing": sorted(_missing_deliverables),
        "file_map": file_map,
        # RELEASED runbook (2026-07-25): present only on released projects —
        # the operational directions the resume/run flow leads with.
        "release": (store.get_release(project_id) or None),
        "retrospective": retrospective,
        "last_dream_digest": last_dream_digest,
        "research": research,
    }


# Tasks whose description implies a RUNNABLE / VISUAL artifact — a page, a
# game, a rendered scene, a chart. Marking one DONE without any verification
# evidence is the "wrote index.html, declared victory, never looked" anti-
# pattern from the live Minecraft run.
#
# Kept HIGH-PRECISION on purpose. The first cut used broad words (game,
# scene, render, animation, 3d, graphics) and false-positived on a
# *philosophy* project: a text reflection titled "…whether the scene is
# pre-existing or being constructed" matched " scene", and "game theory"
# matched "game" — gating ordinary research tasks and costing ~6 wasted
# turns. So the set is now limited to tokens that are unambiguous in a
# software-task context, matched on word boundaries (so "hud" doesn't fire
# inside "shudder", nor "3d" inside "add").
_VISUAL_ARTIFACT_KEYWORDS = (
    "webgl", "three.js", "threejs", "babylon.js", "pixi.js", "canvas",
    "shader", "hud", "sprite", "playable", "gameplay", "game loop",
    "render loop", "frame loop", "minecraft", "frontend", "front-end",
)

_VISUAL_ARTIFACT_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    + "|".join(re.escape(k) for k in _VISUAL_ARTIFACT_KEYWORDS)
    + r")(?![a-z0-9])"
)


#: §4UI (heuristics review #11): what makes a visual task's DELIVERABLE code
_VISUAL_CODE_SUFFIXES = (".html", ".htm", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".css", ".py",
                         ".glsl", ".frag", ".vert", ".wgsl", ".svg", ".vue", ".svelte")


def _is_visual_artifact_task(description: str, kind: str = "") -> bool:
    """A visual / runnable artifact whose close needs verification evidence.
    §4UI: only when what it MAKES is code — a declared deliverable with a code
    suffix, or (none declared) any task not declared research/write. "Write
    the HUD design doc → docs/hud.md" and "Research canvas fingerprinting
    defences" were refused a close for want of a screenshot."""
    if not _VISUAL_ARTIFACT_RE.search((description or "").lower()):
        return False
    from ..core.task_deliverable import declared_deliverable
    path = declared_deliverable(description or "")
    if path:
        return str(path).strip().lower().endswith(_VISUAL_CODE_SUFFIXES)
    return str(kind or "").strip().lower() not in ("research", "write")


# ------------------------------------------------------------------ handler

async def tool_manage_projects(
    context,
    action: str = "",
    # create / update
    title: str = "",
    # Empty = not passed. The old default "GENERAL" made an explicit
    # `update kind=GENERAL` indistinguishable from no intent, so a CODING
    # project could never be set back (round-2 M9). _infer_kind treats ""
    # as no-explicit for create/promote.
    kind: str = "",
    goal: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    # identifiers
    project_id: Optional[str] = None,
    task_id: Optional[str] = None,
    task_ids: Optional[List[str]] = None,
    parent_id: Optional[str] = None,
    # task-level
    description: str = "",
    status: Optional[str] = None,
    dependency_type: str = "ALL",
    alternatives: Optional[List[str]] = None,
    postconditions: Optional[List[str]] = None,
    constraints: Optional[List[str]] = None,
    depends_on: Optional[List[str]] = None,
    sequential: bool = False,
    result: str = "",
    failure_reason: str = "",
    not_model_data: str = "",
    override: Optional[Dict[str, str]] = None,
    subtasks: Optional[List[str]] = None,
    task_kind: str = "",
    # artifacts
    artifact_kind: str = "",
    payload: str = "",
    deliverables: Optional[List[str]] = None,
    # durable project working memory
    ledger: str = "",
    config_key: str = "",
    config_value: str = "",
    # per-file manifest / history
    file_path: str = "",
    file_role: str = "",
    # release runbook prose (action=release)
    directions: str = "",
    # cross-project search (action=search)
    query: str = "",
    # autonomous batch pacing
    count: Any = None,
    # action=autopilot: on / off (None = report)
    enabled: Any = None,
    # §4UY P4: create (with subtasks) / task_decompose / replan — the go-ahead decision, made ONCE before the call
    go_ahead: Any = None,
    redo: Any = None,
    # research
    topic: str = "",
    topics: Optional[List[str]] = None,
    max_topics: int = 5,
    # misc
    status_filter: Optional[str] = None,
    limit: int = 20,
    event_type: Optional[str] = None,
    context_summary: str = "",
    **_unused,
) -> str:
    act = str(action or "").strip().lower()
    if act not in _ACTIONS:
        return _err(
            f"unknown action '{action}'. valid: {', '.join(sorted(_ACTIONS))}"
        )

    # Canonicalise model-supplied ids at the boundary. IDs are lowercase
    # hex, but the LLM routinely mangles the case of opaque hex tokens
    # when it echoes one back (e.g. 9b5bd5cd812b -> 9B5Bd5Cd812B), which
    # otherwise surfaced as "project not found". The store also
    # canonicalises (defence in depth); doing it here too keeps
    # context.current_project_id stored in canonical form.
    from ..memory.projects import _canon_id as _canon_pid
    if project_id:
        project_id = _canon_pid(project_id)
    if task_id:
        task_id = _canon_pid(task_id)
    # parent_id too: the store canonicalises it on write, but the sibling-
    # duplicate guard in task_add compares it RAW against stored (canonical)
    # parent ids — a case-mangled parent id slipped past the guard.
    if parent_id:
        parent_id = _canon_pid(parent_id)

    store = _resolve_store(context)
    if store is None:
        return _err("project_store is not configured on this context")

    # Coerce list-typed params at the boundary so every action below
    # sees real lists. The `is None` checks downstream still work
    # because _coerce_str_list returns None when the input is None.
    # §4SU Phase 2: object subtasks carry a declared kind + deliverable
    _subtask_deps: Dict[str, Any] = {}       # §4UL: depends_on declared in subtask objects
    from ..core.llm import BackgroundDeferred
    try:
        subtasks, _subtask_kinds = _split_declared_subtasks(subtasks, deps_out=_subtask_deps)
        from ..core.task_kind import normalize_kind as _norm_kind
        if act in ("task_add", "task_update") and str(kind or "").strip() and not str(task_kind or "").strip():
            # §4UY P13: on a TASK action `kind` IS the task's kind (live 1788ed05: `task_add kind=research` was
            # dropped — the parameter is `task_kind`); one reader, never a silent no-op (an unknown word raises)
            if str(kind).strip().upper() in ("CODING", "GENERAL"):
                raise ValueError(f"kind={kind!r} is a PROJECT kind — a task takes task_kind (build, write, "
                                 f"research, model_run, owner); nothing changed")
            task_kind, kind = kind, ""
        _task_kind_given = bool(str(task_kind or "").strip())   # "none" clears a kind
        task_kind = _norm_kind(task_kind)
    except ValueError as _ke:
        return _err(str(_ke))
    subtasks = _coerce_str_list(subtasks)
    alternatives = _coerce_str_list(alternatives)
    postconditions = _coerce_str_list(postconditions)
    constraints = _coerce_str_list(constraints)
    depends_on = _coerce_str_list(depends_on)
    topics = _coerce_str_list(topics)
    task_ids = _coerce_str_list(task_ids)
    # Canonicalize each id in the BULK path the same way the singular task_id
    # is (line ~933) — otherwise an LLM-case-mangled id in task_ids is judged
    # "missing" against the lowercase tree keys and silently skipped.
    if task_ids:
        task_ids = [_canon_pid(t) for t in task_ids]
    deliverables = _coerce_str_list(deliverables)

    # `metadata` is an object param the model often stringifies as JSON — parse
    # it so downstream `dict(metadata)` / `metadata.get(...)` don't raise on a str.
    if isinstance(metadata, str):
        _m = metadata.strip()
        if _m[:1] in ("{", "["):
            try:
                metadata = json.loads(_m)
            except (ValueError, TypeError):
                metadata = None
        else:
            metadata = None
    if metadata is not None and not isinstance(metadata, dict):
        # A non-dict here (e.g. metadata='["x"]' parsing to a LIST) would be
        # PERSISTED verbatim and poison every later `dict(metadata)` /
        # `metadata.get(...)` reader — reject at the boundary instead.
        return _err(
            f"metadata must be a JSON object, got {type(metadata).__name__} "
            '— e.g. metadata={"key": "value"}'
        )

    # `result` is the canonical name for a task's completion summary, but the
    # model very naturally reaches for `result_summary` / `summary` — and when
    # it does, the value lands in **_unused and the DONE-gate never sees the
    # evidence, so a legit close keeps getting refused (observed: 6 wasted
    # turns). Accept the obvious aliases.
    if not (result or "").strip():
        result = (_unused.get("result_summary") or _unused.get("summary")
                  or _unused.get("result_text") or result or "")

    # Rescue path: the model routinely confuses `task_id` (singular)
    # with `task_ids` (list) and sends `'["real_id"]'` in the singular
    # field. Detect and re-route so the handler doesn't return "task
    # not found" for an obviously-correct id.
    if isinstance(task_id, str) and task_id.strip().startswith("["):
        expanded = _coerce_str_list(task_id)
        if expanded:
            if len(expanded) == 1:
                task_id = expanded[0]
            else:
                task_ids = list(task_ids or []) + expanded
                task_id = None

    # Include the target file for the per-file actions — "action=describe_file"
    # alone was undiagnosable in the live log (2026-07-24: three calls, no way
    # to see what they targeted or carried).
    _log_detail = f"action={act}"
    if act in ("describe_file", "file_history"):
        _log_detail += (f" file={file_path or payload or '?'}"
                        + (f" desc={description[:60]!r}" if description else " (no desc)"))
    pretty_log("Project Tool", _log_detail, icon=Icons.BRAIN_PLAN)

    # Resolve an implicit project_id from context.current_project_id so
    # the LLM doesn't have to pass it on every call while in project mode.
    # BUT: never let the auto-fill shadow an EXPLICIT title for a title-
    # resolvable action — auto-filling `current` there made
    # `delete title="chess"` (with any project active) resolve to and HARD-
    # DELETE the ACTIVE project instead of "chess", because _resolve_project_ref
    # short-circuits on a valid project_id and ignores the title.
    # NB: "update" is NOT here — its `title` arg is a RENAME value, not a
    # lookup key, so auto-filling `current` for a rename is correct.
    _TITLE_RESOLVABLE = {"delete", "archive", "get", "switch", "resume", "changes",
                         "release", "create_version", "status", "autopilot",
                         # §4PE (P2): these looked up `title` too, and the auto-fill
                         # sent them to the CURRENT project (a constraint retired
                         # from the wrong project, answered as success)
                         "budget", "constraint_retire", "verify_release", "unrelease"}
    if project_id is None and act not in {"create", "list", "promote_from_context"}:
        if not (title and act in _TITLE_RESOLVABLE):
            project_id = getattr(context, "current_project_id", None)

    # RELEASED immutability choke point (2026-07-25): every action that
    # would mutate a released project's record or workspace is refused with
    # a steer to create_version. Reads, switch/resume/status, archive
    # (retiring a release is legitimate), delete (tombstoned, explicit),
    # and release/create_version themselves stay allowed.
    _RELEASED_MUTATING = {
        "task_add", "task_update", "task_decompose", "artifact_add",
        "ledger", "config", "describe_file", "autoadvance", "update",
        "research", "cleanup", "unregister_file", "task_delete",
        "set_dependency",
    }
    if act in _RELEASED_MUTATING:
        # ledger/config READ forms (no payload) stay allowed.
        _is_read_form = (
            (act == "ledger" and not (ledger or "").strip())
            # `update status=ARCHIVED` alone is the archive action (allowed on a release, and
            # a no-op on an archived one), not an edit
            or (act == "update" and str(status or "").upper() == "ARCHIVED"
                and not (title or goal or kind or metadata is not None))
            or (act == "config" and not (config_key or "").strip())
            or (act == "describe_file" and not (description or "").strip()
                and not (file_path or payload or "").strip())
        )
        if not _is_read_form:
            # §4LP: guard the project this call will REALLY touch — a TITLE
            # passed as project_id found no project here and passed the
            # guard (`update project_id="<title>" status=ACTIVE` un-released
            # the app), and a task op on another project's task_id guarded
            # the active project instead of the task's.
            _guard_ids = {project_id}
            if project_id and not store.get_project(project_id):
                _gid, _ = _resolve_project_ref(store, project_id, "")
                if _gid:
                    _guard_ids.add(_gid)
            _tid = task_id
            if _tid:
                try:
                    _t = store.get_task(_tid)
                    if _t and _t.get("project_id"):
                        _guard_ids.add(_t.get("project_id"))
                except Exception:  # noqa: BLE001
                    pass
            for _gid in _guard_ids:
                _rg = _released_guard(store, _gid) if _gid else None
                if _rg:
                    return _err(_rg)

    try:
        # ---- project lifecycle ------------------------------------------

        if act == "create":
            if not title:
                return _err("title is required for action=create")
            _not_asked = _create_not_requested(context)
            if _not_asked:
                from .outcome import ToolOutcome
                return ToolOutcome.rejected(_not_asked, reason_code="project_not_requested")
            # Capture the user's explicit constraints at the moment of
            # creation — both the ones the model passed and the ones we can
            # extract deterministically from the triggering message
            # (negations, "YOU will ..." role assertions, CAPS emphasis).
            # They persist in project metadata, are re-rendered into every
            # briefing, and gate the DONE transition. This is the fix for
            # the chess-game failure where "don't come up with some random
            # AI" survived less than 4s of reasoning.
            req_constraints = list(constraints or [])
            for clause in extract_constraints(
                    getattr(context, "last_user_content", "") or ""):
                if not _rule_already_kept(clause, req_constraints):
                    req_constraints.append(clause)
            if req_constraints:
                pretty_log("Constraints",
                           f"captured {len(req_constraints)} on create: "
                           f"{req_constraints[0][:70]}…",
                           icon=Icons.CONSTRAINT)
            # str(): a dict/list/int `title` arrives straight from
            # json.loads and `.strip()` on it raises AttributeError, which
            # the loop reports as a missing argument (§4DX round 3).
            normalized = str(title).strip().lower()
            now = time.time()
            for existing in store.list_projects():
                # Only reuse a same-title project that is still IN-FLIGHT.
                # The guard exists to stop the model spawning duplicates of
                # work that is still in progress — NOT to block starting a
                # genuinely new effort once the old one has finished. Reusing
                # a terminal (DONE/FAILED/BLOCKED/ARCHIVED) project here
                # resurrected a completed "Minecraft Clone" — with its stale
                # tasks and on-disk files — when the user explicitly asked to
                # create a NEW one (observed live, after a delete that never
                # took effect). Terminal projects are superseded by a fresh
                # create; only ACTIVE / PAUSED / NEEDS_USER are reused.
                if (existing["title"] or "").strip().lower() != normalized:
                    continue
                # §5AT r2: a PROBE's create never lands on an owner's project of the same title — the
                # reuse below wrote the probe's constraints and retry counters into the owner's row and
                # focused it. The probe gets its own project (marked `probe_created` below); only a
                # project a probe made is reused by a probe.
                # r3: and the other way round — the owner's create never lands on a test project (the newest
                # of the title came first, so the owner's work went into the probe's project).
                if bool(_probe_turn_now()) != bool((existing.get("metadata") or {}).get("probe_created")):
                    continue
                # A same-title RELEASED project must NOT be reused (2026-07-25):
                # the old path bound the conversation to it, wrote retry
                # metadata straight through the store (bypassing the
                # immutability choke), then told the model to task_add — which
                # the released guard refused. Contradictory guard pair; steer
                # to versioning instead.
                if str(existing.get("status", "")).upper() == "RELEASED":
                    return _err(
                        f"a RELEASED project with this title already exists "
                        f"({existing['id']}). It is immutable — to build on "
                        f"it, fork a new version: manage_projects "
                        f"action=create_version project_id={existing['id']} "
                        f"description=\"<what you want to change>\". To start "
                        f"something genuinely unrelated, pick a different "
                        f"title. {FORK_ONLY_IF_ASKED}")
                if existing["status"] in _TERMINAL_PROJECT_STATUSES:
                    continue
                # Existence-based guard: an in-flight project with the same
                # title means the user is asking us to continue, not start
                # over. We reuse it regardless of how long ago it was created.
                # ``_DUPLICATE_CREATE_WINDOW_SECONDS`` is honored as a max-age
                # only when explicitly set to an int (tests patch it to 0 to
                # disable the guard).
                window = _DUPLICATE_CREATE_WINDOW_SECONDS
                if window is not None:
                    age = now - float(existing.get("created_at", 0))
                    if age > window:
                        continue
                # Track retry count in project metadata so we can
                # escalate the response when the model is clearly in
                # a loop. The metadata also gives the operator a
                # visible signal (via pretty_log) that something is
                # wrong at the model level.
                existing_meta = dict(existing.get("metadata") or {})
                # DEEP copy: helpers below mutate nested values in place
                # (`constraint_origins`), which a shallow copy hides from
                # the changed-keys diff (§4LZ review)
                import copy as _copy
                _meta_before = _copy.deepcopy(existing_meta)
                # Count the BURST, not the lifetime: a duplicate long after
                # the last one is a fresh mistake, not turn 4 of a loop.
                try:
                    _last_dup = float(existing_meta.get(
                        "duplicate_create_last_at", 0) or 0)
                except (TypeError, ValueError):
                    _last_dup = 0.0
                _prev = int(existing_meta.get("duplicate_create_retries", 0) or 0)
                if _last_dup and (now - _last_dup) > _DUPLICATE_CREATE_LOOP_WINDOW_SECONDS:
                    _prev = 0
                retry_count = _prev + 1
                existing_meta["duplicate_create_retries"] = retry_count
                existing_meta["duplicate_create_last_at"] = now
                # A re-issued create that carries NEW explicit constraints is
                # a CORRECTION, not a duplicate: the user restated the request
                # because the existing decomposition missed something (chess
                # incident: the pending "AI opponent" task was treated as
                # "matches exactly what the user wants" after the user had
                # explicitly excluded it). Merge the fresh constraints into
                # the project so briefings/DONE-gates see them.
                prior_constraints = _constraint_list(
                    existing_meta.get("constraints"))
                fresh = [c for c in req_constraints
                         if c.lower() not in {p.lower() for p in prior_constraints}]
                if fresh:
                    existing_meta["constraints"] = prior_constraints + fresh
                    _stamp_constraint_origins(existing_meta, fresh,
                                              _constraint_origin(context))
                    # Re-arm: a retired constraint the user RESTATES is live
                    # intent again — drop it from the retired list so the
                    # lifecycle can't shadow it (retirement happens on
                    # project DONE; see store.retire_constraints).
                    _retired = _constraint_list(
                        existing_meta.get("constraints_retired"))
                    if _retired:
                        _fresh_keys = {c.lower() for c in fresh}
                        existing_meta["constraints_retired"] = [
                            c for c in _retired
                            if c.lower() not in _fresh_keys]
                try:
                    # only the keys THIS call changed — metadata merges, so
                    # a whole-dict write put stale values back (§4LZ C2)
                    _changed = {k: v for k, v in existing_meta.items()
                                if k not in _meta_before or _meta_before[k] != v}
                    if _changed:
                        store.update_project(existing["id"], metadata=_changed)
                except Exception:
                    pass
                _set_current(context, existing["id"])

                # Escalate wording on retries. The first refused call
                # gets a firm note; retry 3+ gets an alarmed
                # instruction plus an operator-visible warning.
                is_escalated = retry_count >= 3
                if is_escalated:
                    pretty_log(
                        "Project Create Loop",
                        f"retry #{retry_count} on title '{title[:60]}' "
                        f"(project {existing['id']}) — model not trusting "
                        f"the duplicate guard",
                        level="WARNING", icon=Icons.WARN,
                    )
                    instruction = (
                        f"STOP. This is retry #{retry_count} of a create "
                        f"call that was already refused. You are in a "
                        f"LOOP. The project '{title}' EXISTS at id "
                        f"{existing['id']}. Your next tool call MUST be "
                        f"one of: task_list "
                        f"(see progress), task_update (mark a task "
                        f"DONE/FAILED), or a plain user-facing final "
                        f"message. It MUST NOT be manage_projects with "
                        f"action=create, switch, or resume for this "
                        f"title. Re-reading the user's original 'start a "
                        f"new project' message is a bug — that request "
                        f"has been fulfilled."
                    )
                else:
                    instruction = (
                        f"A non-archived project with this title already "
                        f"exists at id {existing['id']} — reusing it. "
                        f"STOP calling create. Use task_add / "
                        f"task_decompose / task_update on this id. To "
                        f"start a genuinely separate project with the "
                        f"same name, archive the existing one first "
                        f"(action=archive)."
                    )
                if fresh:
                    instruction = (
                        "CORRECTION DETECTED: the user re-issued this request "
                        "with explicit constraints the existing plan may "
                        "violate: " + " | ".join(fresh) + ". Do NOT treat the "
                        "pending tasks as 'matching what the user wants' — "
                        "they were decomposed BEFORE this correction. FIRST "
                        "re-read each pending task description against these "
                        "constraints and revise any that conflict "
                        "(task_update with description=...), THEN proceed. "
                        + instruction
                    )
                return _ok({
                    "refused": True,
                    "action_taken": "reused_existing_project",
                    "existing_project_id": existing["id"],
                    "retry_count": retry_count,
                    "agent_instruction": instruction,
                    # Kept for backward compatibility with callers that
                    # read the happy-path shape, but `refused=True` is
                    # the authoritative signal.
                    "created": existing["id"],
                    "duplicate_of": existing["id"],
                    "note": instruction,
                    "briefing": _briefing(store, existing["id"]),
                })
            # Delete-then-recreate is a rejection signal: the user threw the
            # previous attempt away and is re-asking, usually with added
            # emphasis. Surface it so the model re-plans from the CURRENT
            # message instead of replaying the decomposition it remembers.
            tombstone = None
            try:
                tombstone = store.find_deleted_similar(title)
            except Exception:
                pass
            if tombstone:
                pretty_log("Correction Detect",
                           f"recreate of recently-deleted "
                           f"'{tombstone.get('title')}' — re-planning from "
                           f"current message", icon=Icons.CONSTRAINT)
            create_meta = dict(metadata or {})
            if req_constraints:
                create_meta["constraints"] = req_constraints
                _stamp_constraint_origins(create_meta, req_constraints,
                                          _constraint_origin(context))
            if tombstone:
                create_meta["correction_of"] = tombstone.get("id")
            pid = store.create_project(
                title=title, kind=_infer_kind(title, goal, kind), goal=goal,
                metadata=create_meta,
            )
            _link_project_in_graph(context, pid, title)
            _link_concepts_in_graph(context, pid)
            _set_current(context, pid)
            # If the model passed `subtasks` to create (it routinely does,
            # believing create decomposes too), DECOMPOSE them now instead of
            # silently dropping them. Without this the project was created with
            # ZERO tasks while the model believed the tasks existed — so a
            # later "proceed" found "no plan" and the whole flow derailed
            # (observed live, twice). Top-level fan-out, sequential when asked.
            created_task_ids: List[str] = []
            if subtasks:
                subtasks, _create_dropped = _filter_duplicate_subtasks(
                    store, pid, subtasks)
                plan = ProjectPlan(store, pid)
                prev_id = None
                pairs: List[tuple] = []
                for desc in subtasks:
                    if not desc or not desc.strip():
                        continue
                    deps = [prev_id] if (sequential and prev_id) else None
                    tid = plan.add_task(desc.strip(), depends_on=deps,
                                        constraints=req_constraints or None,
                                        kind=_subtask_kinds.get(desc.strip(), ""))
                    created_task_ids.append(tid)
                    pairs.append((tid, desc.strip()))
                    prev_id = tid
                _dep_notes = _apply_declared_deps(store, pid, pairs, _subtask_deps)   # §4UL
                for tid, desc in pairs:
                    _link_task_in_graph(context, pid, tid, desc)
                instruction = (
                    f"Project created WITH {len(created_task_ids)} task(s) from "
                    # §4UR r1 m1: the decision was made from the tool
                    # description before this call; the briefing's rule
                    # confirms it, it is not a second decision
                    "your subtasks. Pacing: keep the go-ahead decision you made "
                    "from the user's message before this call (the PACING rule "
                    "in the briefing states it) — this result is not a reason to "
                    "start work or to stop it."
                )
                if _create_dropped:
                    instruction += (
                        f" NOTE: {len(_create_dropped)} subtask(s) were NOT "
                        "created (duplicates of each other/existing tasks): "
                        + " | ".join(d[:80] for d in _create_dropped[:6])
                        + ". If any is genuinely distinct work, re-add it "
                        "with task_add and a more specific description.")
                if _dep_notes:
                    instruction += " NOTE: " + "; ".join(_dep_notes[:4]) + "."
            else:
                instruction = (
                    "Project created. Break the goal into tasks with "
                    "task_decompose — make EACH task own a file or a bounded "
                    "function you can build and verify on its own (e.g. one "
                    "file per feature behind a thin shell), NOT N tasks that "
                    "all edit the same file. Give each task as an object "
                    "{description, kind, deliverable} (kind: build | write | "
                    "research | model_run | owner). Tasks run in plan order; a task that "
                    "does not need the ones before it gets depends_on: [] (or the 1-based "
                    "positions it needs, e.g. [1, 3]). Pacing: follow the PACING "
                    "rule in the CURRENT PROJECT block. As you work, "
                    "record durable facts (file "
                    "layout, key APIs) with action=ledger so later turns don't "
                    "re-derive them."
                )
            # Tell the model its working directory moved to the project dir —
            # the SAME note switch/resume return. Without it (create used to
            # omit it), the model wrote `index.html` expecting the sandbox
            # ROOT, then burned ~4 turns discovering the file_system write had
            # been project-scoped and "moving" it (observed live). The note
            # steers it to bare relative filenames that land in the right
            # place the first time.
            if tombstone:
                _ago = max(0, int(time.time() - float(
                    tombstone.get("deleted_at") or 0)))
                instruction = (
                    f"EARLIER ATTEMPT: a similar project ('{tombstone.get('title')}') "
                    f"was deleted {_ago // 60} min ago. Plan from the CURRENT "
                    f"message; reuse what worked from the earlier attempt only if "
                    f"it fits (§4UL: a delete is not always a rejection — it may "
                    f"have followed a fix). Ask only if it matters. " + instruction
                )
            if req_constraints:
                instruction = (
                    "EXPLICIT USER CONSTRAINTS captured on this project (they "
                    "gate task completion): "
                    + " | ".join(req_constraints) + ". " + instruction
                )
            if _probe_turn_now():
                try:                                   # §4LP: a probe may clean up ITS OWN projects
                    store.update_project(pid, metadata={"probe_created": True})   # merges (§4LZ C2)
                except Exception:  # noqa: BLE001
                    pass
            if created_task_ids or go_ahead is not None:     # §4UY P4 r4: an explicit go_ahead on create too
                _note_plan_call(go_ahead)
            return _ok({"plan_shown": True,           # §4SU Phase 4 / §4UI r1 M3: a plan was made; the
                        # PACING rule decides whether the turn ends (a neutral key: "awaits_go_ahead"
                        # told the model to stop when the message also asked for the work).
                        # FIRST key: the trailing-promise steer reads it from a truncated result
                        "created": pid,
                        "tasks_created": created_task_ids,
                        **_prose_file_note(pairs if created_task_ids else []),
                        "workspace": f"projects/{pid}",
                        "constraints": req_constraints,
                        "note": _workspace_note(pid),
                        "agent_instruction": instruction,
                        "briefing": _briefing(store, pid)})

        if act == "list":
            projs = [_with_dates(p) for p in store.list_projects(status_filter=status_filter)]
            current = getattr(context, "current_project_id", None)
            # Pre-rendered id-first lines + an explicit directive. The ids
            # were always present in the JSON, but the model's user-facing
            # summaries dropped them (2026-07-05: the user was left
            # deleting by TITLE — title refs are ambiguity-prone, and a
            # bare title delete has cascaded before). Making the id the
            # first column of a ready-made display block, with a note that
            # it MUST be shown, is the reliable contract for a small model.
            def _fam(p):
                m = p.get("metadata") or {}
                bits = []
                if m.get("version"):
                    bits.append(f"v{m['version']}")
                if m.get("parent_project_id"):
                    bits.append(f"fork of {m['parent_project_id']}")
                return f"  [{', '.join(bits)}]" if bits else ""
            # §4UM: the state, not the raw status — an ACTIVE project whose planned work is done is "ready"
            # (open for changes); ready ones after the ones still being worked on
            def _st(p):
                try:
                    return store.project_state(p.get("id"), p)
                except Exception:
                    return str(p.get("status") or "").lower()
            _states = {p.get("id"): _st(p) for p in projs}
            projs.sort(key=lambda p: 1 if _states.get(p.get("id")) == "ready" else 0)
            lines = [
                f"{p.get('id')}  {_states.get(p.get('id')) or '':<9}  "
                f"{p.get('title')}{_fam(p)}"
                + (f"  (created {p['created']})" if p.get("created") else "")
                + ("   <- ACTIVE" if p.get("id") == current else "")
                for p in projs
            ]
            # §4SU Phase 4: display lines only (the full rows hit the 4k result
            # cap in 46/46 owner list calls — "show all projects" was answered
            # from a truncated list); `metadata={"verbose": true}` keeps them
            _out = {} if not bool((metadata or {}).get("verbose")) else {"projects": projs}
            return _ok({
                **_out,
                "count": len(projs),
                "current": current,
                "display": "\n".join(lines) or "(no projects)",
                "note": (
                    "ALWAYS show each project's id (first column of "
                    "'display') when presenting projects to the user — the "
                    "id is the only unambiguous reference for follow-up "
                    "get/switch/update/delete calls. State: working = planned "
                    "tasks open; ready = planned work done, still open for "
                    "changes; done = closed by the user."),
            })

        if act == "get":
            if not project_id and not title:
                return _no_active_project(store)
            # Resolve a title/slug to the real id (e.g. `get petai`) via the
            # shared resolver so a title isn't a hard "not found". The
            # explicit `title` param is honoured too — the suppression above
            # already keeps `current` from shadowing it.
            rid, rerr = _resolve_project_ref(store, project_id, title)
            if rerr:
                return _err(rerr)                # ambiguous title
            if not rid:
                # Recall-fallback on empty lookups (journal §4C routing
                # variance): "when does project Kestrel ship?" routed here,
                # got a bare not-found, and the model gave up — while the
                # answer sat in vector memory at 0.76 relevance. Attach any
                # memory hits so the model can answer without a second,
                # unprompted tool hop.
                return await _not_found_with_recall(context, project_id or title)
            # Slim view (2026-07-25 round 2): the raw row dumped the FULL
            # metadata blob — 60-entry manifest, 4KB release directions,
            # runtime counters — into the tool result. Compact summary +
            # the briefing; deep metadata stays reachable via the dedicated
            # read actions (describe_file/ledger/config/artifact_list).
            _p = store.get_project(rid) or {}
            _m = _p.get("metadata") or {}
            _b = _briefing(store, rid)
            return _ok({
                "id": _p.get("id"), "title": _p.get("title"),
                # §4UM live probe: the open project's status, not the legacy auto-close's raw DONE
                "kind": _p.get("kind"), "status": (_b.get("project") or {}).get("status", _p.get("status")),
                "state": (_b.get("project") or {}).get("state"),
                "goal": _p.get("goal"),
                "version": _m.get("version", 1),
                "parent_project_id": _m.get("parent_project_id"),
                "workspace_dir": _p.get("workspace_dir"),
                "created": _iso_date(_p.get("created_at")),
                "updated": _iso_date(_p.get("updated_at")),
                "briefing": _b,
            })

        if act == "switch":
            if not project_id and not title:
                return _err("project_id (or title) is required for action=switch")
            # Resolve a title/slug to the real id so `switch petai` works
            # instead of erroring + striking on a recoverable title/id mixup.
            rid, rerr = _resolve_project_ref(store, project_id, title)
            if rerr:
                return _err(rerr)                # ambiguous title
            if not rid:
                return _err(f"project not found: {project_id or title!r}")
            _set_current(context, rid)
            _b = _briefing(store, rid)
            # A RELEASED runbook briefing carries its own routing note —
            # don't override it with the "files you write live HERE"
            # workspace note on an immutable workspace (round-2 M5).
            _note = (_b.get("note") if isinstance(_b, dict) and _b.get("release")
                     else _workspace_note(rid))
            _sw = {"switched_to": rid, "workspace": f"projects/{rid}", "note": _note, "briefing": _b}
            # §4XD A-M2: the conversation's own live runs stay ITS runs (not the project's) — named with their run
            # ids, the one way to reach them from inside the project
            from .runs import conversation_live_runs
            _cr = conversation_live_runs(context)
            if _cr:
                _sw["conversation_runs"] = (
                    "This conversation's live runs stay the conversation's, not the project's: "
                    + ", ".join(f"{n} ({rid_} {st})" for n, rid_, st in _cr[:12])
                    + ". `run status` in the project lists them too; in the owner's own turn reach one by its run "
                    "id (`run status|logs|url|stop|restart name=<run id>`).")
            return _ok(_sw)

        if act == "exit":
            prev = getattr(context, "current_project_id", None)
            if not prev:
                return _ok({"exited": None, "note": "no project was active in this conversation"})
            _set_current(context, None)
            return _ok({"exited": prev})

        if act == "update":
            if not project_id:
                return _err("project_id is required for action=update")
            # project_id may be a title/stale id — resolve it so an update
            # doesn't silently match 0 rows and report success.
            _uid, _uerr = _resolve_project_ref(store, project_id, "")
            if _uerr:
                return _err(_uerr)
            if not _uid:
                return _err(f"project not found: {project_id!r} — nothing was updated.")
            project_id = _uid
            fields: Dict[str, Any] = {}
            if title:
                fields["title"] = title
            if goal:
                fields["goal"] = goal
            if status:
                if str(status).upper() == "RELEASED":
                    # RELEASED is earned, never assigned: only action=release
                    # (human command + rehearsal + dossier) may set it.
                    return _err(
                        "status=RELEASED cannot be set via update — use "
                        "action=release (requires the project DONE, usage "
                        "`directions`, and a passing release rehearsal).")
                if str(status).upper() == "ARCHIVED":
                    # §4PF (P6): archiving has side effects (services stopped,
                    # the binding stashed, the pointer forgotten) that a bare
                    # status flip skipped — apply the other fields, then run
                    # the real action (r4: they were silently dropped)
                    _other = {k: v for k, v in dict(fields, **({"goal": goal} if goal else {}),
                                                     **({"kind": kind} if kind else {}),
                                                     **({"metadata": metadata} if metadata is not None else {})).items()}
                    if _other:
                        try:
                            store.update_project(project_id, caller_edit=True, **_other)
                        except ValueError as _ve:      # the store's release rule
                            return _err(str(_ve))
                    return await tool_manage_projects_for_model(context, action="archive", project_id=project_id)
                # §4UM: only the OWNER closes a project (status=DONE) — `update` is an owner action
                # (`_who_may_act`, §4UY P1: every field of it, not only DONE)
                fields["status"] = status
            if kind:
                fields["kind"] = kind
            if metadata is not None:
                fields["metadata"] = metadata
            if not fields:
                return _err("no updatable fields provided")
            _closing = (str(fields.get("status") or "").upper() == "DONE"
                        and str((store.get_project(project_id) or {}).get("status") or "").upper() != "DONE")
            try:
                ok = store.update_project(project_id, caller_edit=True, **fields)   # the store's release rule
            except ValueError as e:
                return _err(str(e))
            if not ok:
                return _err(f"update matched no rows for {project_id} — nothing was changed.")
            if _closing:
                # §4UM review: the close is the OWNER's act (prompt rule + the wall above) — said and logged
                from ..utils.logging import request_id_context as _rc
                store.log_event(project_id, None, "project_closed",
                                {"by": "owner", "req": str(_rc.get() or "")})
                return _ok({"updated": ok, "fields": list(fields.keys()),
                            "note": "closed by the owner's request (DONE). A change written into its folder, or a "
                                    "new task, reopens it."})
            return _ok({"updated": ok, "fields": list(fields.keys())})

        if act == "constraint_retire":
            # Constraint lifecycle (2026-08-01): stop a stored constraint
            # from replaying into future requests WITHOUT deleting the
            # record — it moves to metadata.constraints_retired (project
            # DONE retires all of them automatically; the user restating
            # one re-arms it). payload = the exact constraint text, its
            # 0-based index in the active list, or "all".
            if not project_id and not title:
                return _err("project_id (or title) is required for "
                            "action=constraint_retire")
            _rid, _rerr = _resolve_project_ref(store, project_id, title)
            if _rerr:
                return _err(_rerr)
            if not _rid:
                return _err(f"project not found: {project_id or title!r}")
            proj = store.get_project(_rid) or {}
            active = _constraint_list(
                (proj.get("metadata") or {}).get("constraints"))
            if not active:
                return _err("project has no active constraints to retire")
            sel = str(payload or "").strip()
            if not sel:
                return _err(
                    "payload is required: the exact constraint text, its "
                    f"index (0-{len(active) - 1}), or 'all'. Active: "
                    + " | ".join(f"[{i}] {c}" for i, c in enumerate(active)))
            # Exact text wins over index — a constraint whose text IS a
            # digit must not be shadowed by positional selection.
            text_matches = [c for c in active if c.lower() == sel.lower()]
            if sel.lower() == "all":
                targets = active
            elif text_matches:
                targets = text_matches
            elif sel.isdigit() and int(sel) < len(active):
                targets = [active[int(sel)]]
            else:
                return _err(
                    f"no active constraint matches {sel!r}. Active: "
                    + " | ".join(f"[{i}] {c}"
                                 for i, c in enumerate(active)))
            retired = store.retire_constraints(
                _rid, reason="explicit constraint_retire", only=targets)
            if not retired:
                return _err("nothing was retired (concurrent change?) — "
                            "re-run action=get and retry")
            pretty_log("Project Constraints",
                       f"retired {len(retired)} constraint(s) on {_rid}: "
                       + " | ".join(c[:60] for c in retired),
                       icon=Icons.CONSTRAINT)
            remaining = [c for c in active if c not in retired]
            return _ok({"retired": retired, "active_constraints": remaining,
                        "note": ("Retired constraints stop replaying into "
                                 "requests/verifier immediately. They are "
                                 "kept in metadata.constraints_retired and "
                                 "re-arm only if the user restates them.")})

        if act == "delete":
            # Hard, irreversible delete: DB row + all tasks/artifacts/events
            # (cascade) + the on-disk workspace (<sandbox>/projects/<id>/).
            # Use action=archive to merely hide a resumable project.
            if not project_id and not title:
                return _err("project_id (or title) is required for action=delete")
            rid, rerr = _resolve_project_ref(store, project_id, title)
            if rerr:
                return _err(rerr)
            if not rid:
                # Fail LOUDLY. A silent no-op here is what let a "delete"
                # be reported as done while the project survived — and then
                # be resurrected by the duplicate-create guard.
                return _err(
                    f"project not found: {project_id or title!r} — NOTHING was "
                    f"deleted. Use action=list to see the real ids, then pass "
                    f"the exact project_id."
                )
            # No eligibility gate here. A 2026-06-12 gate refused any hard
            # delete of a project that was neither active at request start
            # nor named in the user's message; live req 1e593552 (2026-09-06)
            # showed it refusing the user's own "delete it" five times in a
            # row, because the project had just auto-rolled to DONE and was
            # no longer active. Removed (journal §4FC): a project resolved
            # by id/title is deletable whether or not it is activated.
            # Pinned by tests/test_project_delete_ungated.py.
            # Stop the project's services BEFORE the workspace vanishes —
            # rmtree under a running service left orphaned processes +
            # registry entries (review H6). Hard delete also purges their
            # writable state dirs ("no files left behind").
            # §4SX D2: everything the project owns stops first — runs, services, jobs, labs (kept ones too);
            # the row goes only when nothing it owns is left running (never a row-less orphan)
            _td = await _teardown_project(context, rid, hard=True, origin=_teardown_origin(context))
            if _td["live_left"]:
                return _err(f"NOT deleted: still running — {'; '.join(_td['live_left'][:6])}. "
                            f"{_teardown_summary(_td)}. The project, its tasks and its files are kept; what is "
                            "listed as stopped/destroyed above already is. Tell the owner what is left and try "
                            "again when it can be stopped.")
            _gone = store.get_project(rid) or {}
            ok = store.delete_project(rid, hard=True)
            if not ok:
                return _err(f"delete failed for {rid} — the record was NOT removed. "
                            f"{_teardown_summary(_td)}")
            forget_project_pointer(context, rid)
            _unlink_project_in_graph(context, rid, _gone.get("title", ""))
            _forget_project_episodes(context, rid, _gone.get("title", ""))
            _remove_project_changelog(context, rid)
            try:
                _folder = store.deleted_folder(rid)          # §4UY P20 r3: worded from what really happened
            except Exception:  # noqa: BLE001
                _folder = "removed"
            _folder_note = {
                "trash": ("its workspace folder went to the host's project trash (kept "
                          f"{_trash_days()} days, then purged — the operator can restore it from there)"),
                "removed": ("its workspace folder could NOT be moved to the project trash and was removed "
                            "(not recoverable)"),
                # §5AT m7: said as it is — "removed" was reported when the removal had failed too
                "kept": ("its workspace folder could NOT be moved to the project trash NOR removed — "
                         f"it is still on disk at projects/{rid} (the operator has to remove it)"),
            }.get(_folder, "it had no workspace folder")
            return _ok({"deleted": True, "project_id": rid, "hard": True,
                        "teardown": _teardown_summary(_td),
                        "note": "Project, its tasks/artifacts/events, its "
                                "knowledge-graph edges and the episodes that name it were "
                                f"removed; {_folder_note}. KEPT (say so if asked — do not claim "
                                "'no trace remains'): past conversation records (trajectories) "
                                "and vector-memory "
                                "entries until the next memory reconcile."})

        if act == "archive":
            # Soft delete: flips status to ARCHIVED; the project (and its
            # files) survive and can be brought back with action=resume.
            if not project_id and not title:
                return _err("project_id (or title) is required for action=archive")
            rid, rerr = _resolve_project_ref(store, project_id, title)
            if rerr:
                return _err(rerr)
            if not rid:
                return _err(
                    f"project not found: {project_id or title!r} — NOTHING was "
                    f"archived. Use action=list to see the real ids."
                )
            # Retiring a project retires its services too — archiving a
            # RELEASED project used to leave its rehearsed services running
            # forever (review H6). Resume can restart them per the dossier.
            # §4SX D2: archive stops job/server runs, services, jobs and DISPOSABLE labs; `app` runs and kept
            # labs are production and stay up (review r1 H2) — named so the owner can decide
            _td = await _teardown_project(context, rid, hard=False, origin=_teardown_origin(context))
            ok = store.delete_project(rid, hard=False)
            if not ok:
                return _err(f"archive failed for {rid} — the project was NOT archived. {_teardown_summary(_td)}")
            forget_project_pointer(context, rid)
            return _ok({"archived": True, "project_id": rid,
                        "teardown": _teardown_summary(_td),
                        "note": "Project hidden but kept; use action=resume to "
                                "bring it back, or action=delete to remove it "
                                "permanently."
                                + (" Its production apps/kept machines are STILL RUNNING — ask the owner "
                                   "whether to stop them." if _td["kept_up"] else "")
                                + (" Some of its runs/labs could NOT be stopped and are still running (see "
                                   "teardown) — tell the owner." if _td["live_left"] else "")})

        if act == "resume":
            if not project_id and not title:
                return _err("project_id (or title) is required for action=resume")
            # Same title/slug resolution as get/switch — "resume petai" is
            # the natural way users refer back to an old project.
            rid, rerr = _resolve_project_ref(store, project_id, title)
            if rerr:
                return _err(rerr)                # ambiguous title
            if not rid:
                return _err(f"project not found: {project_id or title!r}")
            project_id = rid
            proj = store.get_project(project_id)
            if not proj:
                return _err(f"project not found: {project_id}")
            # Un-archive by restoring the status it was archived FROM
            # (metadata.archived_from, stashed by delete_project since
            # 2026-07-25). The old unconditional →ACTIVE silently STRIPPED
            # a RELEASED project's attestation on resume — the guards all
            # key on status and vanished while RELEASE.md still claimed
            # immutability. Legacy archives without the stash restore to
            # ACTIVE as before.
            if str(proj.get("status", "")).upper() == "ARCHIVED":
                _from = str(((proj.get("metadata") or {})
                             .get("archived_from")) or "ACTIVE").upper()
                store.update_project(project_id, status=_from)

                def _clear_af(meta):
                    meta.pop("archived_from", None)
                    return meta
                try:
                    store._atomic_metadata_update(project_id, _clear_af)
                except Exception:
                    pass
                if _from == "RELEASED":
                    store.log_event(project_id, None, "project_resumed",
                                    {"restored_status": "RELEASED"})
                    _b = _briefing(store, project_id)
                    if isinstance(_b, dict):
                        _b = {**_b,
                              "note": ("Restored to RELEASED (immutable). "
                                       "To run it, follow the release "
                                       "directions; to change it, "
                                       "action=create_version.")}
                    _set_current(context, project_id)
                    return _ok(_b)
            _set_current(context, project_id)
            store.log_event(project_id, None, "project_resumed", {})
            _b = _briefing(store, project_id)
            if isinstance(_b, dict):
                # Keep the runbook note on RELEASED resumes (round-2 M5).
                _note = (_b.get("note") if _b.get("release")
                         else _workspace_note(project_id))
                _b = {**_b, "workspace": f"projects/{project_id}",
                      "note": _note}
            return _ok(_b)

        if act == "changes":
            # §4UM: the owner's change log (system-written: what was asked, which files, live or not)
            rid = project_id
            if title and not project_id:
                rid, rerr = _resolve_project_ref(store, None, title)
                if rerr:
                    return _err(rerr)
            if not rid or not store.get_project(rid):
                return _no_active_project(store) if not (project_id or title) else \
                    _err(f"no project matches {(title or project_id)!r} — action=list shows the real ones")
            try:
                n = max(1, min(50, int(str(count or "").strip() or 10)))
            except ValueError:
                n = 10
            try:
                off = max(0, int((metadata or {}).get("offset") or 0))
            except (TypeError, ValueError):
                off = 0
            from ..memory.projects import change_line, live_line
            rows = store.list_changes(rid, limit=n, offset=off)
            total = len(store.list_changes(rid))
            return _ok({"project": rid, "state": store.project_state(rid),
                        "live": live_line(store, rid) or None,
                        "total": total, "offset": off,
                        "changes": [change_line(e) for e in rows] or ["(no changes logged yet)"],
                        "more": (f"metadata={{\"offset\": {off + len(rows)}}} for older entries"
                                 if off + len(rows) < total else None),
                        "file": f"projects/{rid}/PROJECT_CHANGES.md"})

        if act == "status":
            cur = getattr(context, "current_project_id", None)
            # §4LP: a NAMED project is reported (without switching) — 31 of
            # 53 live `status project_id=…` calls answered "free_chat" about
            # the conversation instead, and two turns aborted on it
            if (project_id and project_id != cur) or (title and not project_id):
                rid, rerr = _resolve_project_ref(store, project_id, title)
                if rerr:
                    return _err(rerr)
                if not rid or not store.get_project(rid):
                    _tomb = _deleted_note(store, project_id)             # §4PE (P7)
                    return _err(f"no project matches {(title or project_id)!r}{_tomb} — "
                                "manage_projects action=list shows the real ones")
                return _ok({"current": cur, "mode": "project" if cur else "free_chat",
                            "project": rid, "autopilot": _autopilot_on(store, rid),
                            "budget": _budget_view(store, rid),
                            "inventory": _inventory_text(_project_inventory(context, rid), hard=None) or "nothing running",
                            "briefing": _briefing(store, rid)})
            if not cur:
                return _ok({"current": None, "mode": "free_chat"})
            return _ok({"current": cur, "mode": "project",
                        "autopilot": _autopilot_on(store, cur),
                        "budget": _budget_view(store, cur),
                        # §4SX D2: what the project owns that keeps running (local records, no probing)
                        "inventory": _inventory_text(_project_inventory(context, cur), hard=None) or "nothing running",
                        "briefing": _briefing(store, cur)})

        if act == "budget":
            # §4MQ: the owner sets a project's unattended budget — steps,
            # runtime hours, check-in cadence. Without values it reports the
            # budget and the gates' state. Only the owner's own turn changes it.
            if project_id or title:
                project_id, _berr = _resolve_project_ref(store, project_id, title)
                if _berr:
                    return _err(_berr)
            if not project_id:
                return _err("no such project (pass project_id or title, or switch first) — nothing changed")
            _p = store.get_project(project_id)
            if not _p:
                return _err(f"project not found: {project_id}")
            _want = metadata if isinstance(metadata, dict) else {}
            _set = {}
            if "steps_cap" in _want and "unattended_per_day" not in _want:
                # §4UL: the lifetime step cap is gone — the old name sets the daily unattended allowance
                _want = {**{k: v for k, v in _want.items() if k != "steps_cap"},
                         "unattended_per_day": _want["steps_cap"]}
            for _k, _cast, _lo, _hi in (("unattended_per_day", int, 0, 1000), ("checkpoint_every", int, 0, 1000),
                                        ("runtime_cap_hours", float, 0.0, 24.0)):
                if _k in _want and _want[_k] is not None:
                    try:
                        _v = _cast(_want[_k])
                    except (TypeError, ValueError):
                        return _err(f"{_k} must be a number, got {_want[_k]!r} — nothing changed")
                    if not (_lo <= _v <= _hi):
                        return _err(f"{_k} must be between {_lo} and {_hi} — nothing changed")
                    _set[_k] = _v
            _unknown = sorted(set(_want) - {"unattended_per_day", "checkpoint_every", "runtime_cap_hours"})
            if _unknown:
                return _err(f"budget takes unattended_per_day (tasks per day), runtime_cap_hours (per day), "
                            f"checkpoint_every (0 = no check-in) — not {', '.join(_unknown)}; nothing changed")
            if _set:
                if "runtime_cap_hours" in _set:
                    # the UNATTENDED allowance between the owner's looks (r2
                    # M3: the lifetime runtime counted the owner's own work)
                    _set["unattended_runtime_cap_seconds"] = round(_set.pop("runtime_cap_hours") * 3600.0)
                store.update_project(project_id, metadata=_set)
            return _ok({"project": project_id, "budget": _budget_view(store, project_id)})

        if act == "autopilot" and str(project_id or title or "").strip().lower() in ("all", "*"):
            # §4MQ: one command stops every unattended project
            if enabled is None or str(enabled).strip().lower() not in (
                    "0", "false", "no", "off", "disable", "disabled"):
                return _err("project 'all' takes enabled=false only (pausing everything); "
                            "turn autopilot on one project at a time — nothing changed")
            _off = []
            for _p in store.list_projects() or []:
                if (_p.get("metadata") or {}).get("autopilot"):
                    store.update_project(_p["id"], metadata={"autopilot": False})
                    _off.append(_p.get("title") or _p["id"])
            return _ok({"autopilot_off": _off,
                        "note": ((f"autopilot turned off on {len(_off)} project(s); a step already "
                                  "running finishes first (up to 45 min) and no new one starts")
                                 if _off else "no project had autopilot on")})

        if act == "autopilot":
            # §4LQ: the idle loop advances a project only with autopilot on.
            # §4SU Phase 5: the ONLY way autopilot turns on (autoadvance no
            # longer does); this reports it or turns it on/off. Not from a
            # probe or a background turn.
            # a NAMED project, never the current one by default (review N1:
            # the title was ignored and the current project went on autopilot)
            if project_id or title:
                project_id, _aerr = _resolve_project_ref(store, project_id, title)
                if _aerr:
                    return _err(_aerr)
            if not project_id:
                return _err("no such project (pass project_id or title, or switch first) — nothing changed")
            if not store.get_project(project_id):
                return _err(f"project not found: {project_id}")
            if enabled is None or str(enabled).strip() == "":
                return _ok({"project": project_id, "autopilot": _autopilot_on(store, project_id)})
            _ev = str(enabled).strip().lower()
            if _ev in ("1", "true", "yes", "on", "enable", "enabled"):
                want = True
            elif _ev in ("0", "false", "no", "off", "disable", "disabled"):
                want = False
            else:
                return _err(f"enabled must be true or false, got {enabled!r} — nothing changed")
            # §4MQ: the owner's resume resets the unattended gates
            from ..core.project_advancer import resume_autopilot_metadata
            store.update_project(project_id, metadata=(resume_autopilot_metadata() if want
                                                       else {"autopilot": False}))
            return _ok({"project": project_id, "autopilot": want,
                        "budget": _budget_view(store, project_id),
                        "note": ("the idle loop may now advance this project between your turns"
                                 if want else "the idle loop will no longer advance this project")})

        # ---- task lifecycle ---------------------------------------------

        _added_as_list = False            # §4WH: a task_add that carried a list, handled as a decompose
        if act == "task_add" and project_id and not description and subtasks:
            # §4WH (req 201f36c9): task_add with the tasks in `subtasks` and no description is a list of
            # tasks to add — task_decompose's work (under `parent_id`, or at the top level). It answered
            # "description is required" and the model sent a second call. Handled by the decompose below
            # (as replan is): the kinds, deliverables and dependencies declared in the list were read above.
            # review: what belongs to ONE task has no meaning for a list — it was dropped in silence
            _one = [n for n, v in (("depends_on", depends_on), ("task_kind", task_kind),
                                   ("postconditions", postconditions), ("alternatives", alternatives),
                                   ("dependency_type", "" if str(dependency_type).upper() == "ALL"
                                    else dependency_type)) if v]
            if _one:
                return _err(f"task_add got a list in subtasks together with {', '.join(_one)}, which belong to "
                            "ONE task: put kind / depends_on / deliverable inside each subtask object, or send "
                            "task_add with a description for a single task. Nothing was added.")
            act, task_id, _added_as_list = "task_decompose", (parent_id or None), True

        if act == "task_add":
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            if not description:
                return _err("description is required for action=task_add (one task; a list of tasks goes in "
                            "task_decompose subtasks=[…])")
            try:
                dep = DependencyType[str(dependency_type).upper()]
            except KeyError:
                return _err(f"bad dependency_type: {dependency_type}")
            # Sibling duplicate guard: the 2026-04-19 trace 94 showed
            # Qwen calling task_add for the same description on
            # consecutive turns (re-read the user's bullet list and
            # restarted from #1). Refuse when a non-terminal sibling
            # has the same trimmed/lowercased description — same
            # reasoning as the project-level guard.
            normalized = description.strip().lower()
            for existing in store.list_tasks(project_id):
                if existing.get("parent_id") != parent_id:
                    continue
                if existing.get("status") in {"DONE", "FAILED"}:
                    continue
                if (existing.get("description") or "").strip().lower() == normalized:
                    return _ok({
                        "refused": True,
                        "action_taken": "reused_existing_task",
                        "existing_task_id": existing["id"],
                        "task_id": existing["id"],  # back-compat
                        "agent_instruction": (
                            f"A sibling task with this description already "
                            f"exists at id {existing['id']} in status "
                            f"{existing['status']}. You are likely looping "
                            f"over the user's list and restarted from the "
                            f"beginning. STOP. Move on to the NEXT item in "
                            f"the user's list — not this one again."
                        ),
                    })
            plan = ProjectPlan(store, project_id)
            tid = plan.add_task(
                description=description, parent_id=parent_id,
                dependency_type=dep,
                alternatives=alternatives, postconditions=postconditions,
                constraints=constraints,
                depends_on=depends_on,
                kind=task_kind,
            )
            _link_task_in_graph(context, project_id, tid, description)
            return _ok({
                "task_id": tid,
                "status": "PENDING",
                **_still_closed_note(store, project_id),
                # §4WH: `subtasks` beside a description was dropped in silence
                **({"subtasks_not_read": "task_add adds ONE task; to break this one down call "
                                         f"task_decompose task_id={tid} subtasks=[…]"} if subtasks else {}),
                "agent_instruction": (
                    "Task added in PENDING status. Added != Done. DO NOT "
                    "call task_update with status=DONE on this task until "
                    "the described work is ACTUALLY complete (file "
                    "written, test passed, etc). If the user asked only "
                    "to ADD tasks (not execute), STOP here — do not "
                    "advance the task."
                ),
            })

        if act == "task_update":
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            # Bulk update path: `task_ids=[...]` lets the agent mark
            # several tasks DONE/FAILED/etc. in one tool call instead
            # of looping turn-by-turn (which routinely truncates and
            # blows the budget). Each id is processed independently;
            # missing ids are reported but don't abort the batch.
            target_ids = list(task_ids) if task_ids else []
            if task_id and task_id not in target_ids:
                target_ids.insert(0, task_id)
            if not target_ids:
                return _err("task_id or task_ids is required for action=task_update")

            if status:
                try:
                    # §4SU Phase 4: the five-state names the model sees
                    _su = {"WAITING": "NEEDS_USER", "RUNNING": "IN_PROGRESS"}.get(
                        str(status).strip().upper(), str(status).strip().upper())
                    st_enum = TaskStatus[_su]
                except KeyError:
                    return _err(f"bad status: {status}")
            else:
                st_enum = None

            plan = ProjectPlan(store, project_id)
            # Explicit user constraints active for this project: the
            # project-level set (captured at create/correction time) plus
            # whatever each task carries. A DONE transition with active
            # constraints demands result evidence that ADDRESSES them —
            # "written" is not "honors what the user forbade".
            proj_constraints: List[str] = []
            try:
                _proj = store.get_project(project_id) or {}
                proj_constraints = [
                    str(c) for c in
                    ((_proj.get("metadata") or {}).get("constraints") or [])
                ]
            except Exception:
                pass
            updated: List[Dict[str, Any]] = []
            #: §4TX: the tasks THIS call closed DONE (a re-close of a task already DONE is not one) — the
            #: mood's "finished a project task" counts these
            closed_now: List[str] = []
            missing: List[str] = []
            result_only: List[str] = []
            gated: List[str] = []
            gated_constraints: List[str] = []
            active_constraints: List[str] = []
            judged_violations: List[str] = []
            judged_violation_reasons: List[str] = []
            still_failing: List[str] = []
            still_failing_reasons: List[str] = []
            undelivered: List[str] = []
            undelivered_reasons: List[str] = []
            misquoted: List[str] = []
            misquoted_reasons: List[str] = []
            close_notes: List[str] = []            # §4UY P7 r2: advisories of closes that stood
            _quote_pending: List[tuple] = []
            waiting: List[str] = []
            waiting_reasons: List[str] = []
            unrun: List[str] = []
            unrun_reasons: List[str] = []
            # §4SU Phase 1: every refusal, one shape {task_id, gate, reason, fix}
            refused: List[Dict[str, str]] = []
            overrides_used: List[Dict[str, str]] = []
            if isinstance(override, str):
                try:
                    override = json.loads(override or "null")
                except ValueError:
                    override = None
            waived: List[str] = []
            # §4SU Phase 0: a close the plan DEMOTED (postconditions) or PARKED
            # (human gate) is reported — it used to read as plain success
            not_closed: List[Dict[str, str]] = []
            try:
                _ws_for_gate = store.ensure_workspace(project_id)
            except Exception:
                _ws_for_gate = None
            # (ok, reason) audit cache keyed by the task's FILE SET. The
            # audit is per-file-set (constraint_gate judges specific files);
            # a single per-CALL cache reused the FIRST task's verdict for
            # every sibling in a bulk close, so a constraint-VIOLATING
            # sibling with different files inherited the first task's clean
            # verdict and closed DONE unaudited (the exact bypass this gate
            # exists to stop). Keyed by frozenset(files) so identical file
            # sets still cost one audit, but distinct files are each judged.
            _constraint_audit_cache: Dict[frozenset, Any] = {}
            if st_enum == TaskStatus.DONE and len(target_ids) > 1:
                # §4QA-d r20: close dependencies BEFORE their dependents, so a
                # dependency counts as met only once it really closed — the
                # update below sets its node DONE; a refused one stays open
                target_ids = _dependencies_first(plan, target_ids)
            for tid in target_ids:
                if tid not in plan.tree.nodes:
                    missing.append(tid)
                    continue
                _done_before = plan.tree.nodes[tid].status == TaskStatus.DONE
                _running_before = plan.tree.nodes[tid].status == TaskStatus.IN_PROGRESS   # §4UY P16 (review)
                _waive_note = ""
                _post_waiver = ""
                _deliv_waiver = ""
                _quote_desc = None
                # Stale-evidence invalidation (2026-08-01): closing a FAILED
                # task whose recorded failure is a MECHANICAL check (a parse/
                # syntax verdict) re-runs that check on the file as it is NOW.
                # The world changes between the failure and the close attempt
                # — the Mini AI incident had a rewritten, verified core.py on
                # disk while the ledger's "does NOT parse" from an earlier
                # build blocked every close. A passing live check becomes the
                # result evidence; a failing one refuses the DONE with the
                # CURRENT diagnostic instead of the stale text.
                live_evidence = ""
                if (st_enum == TaskStatus.DONE
                        and plan.tree.nodes[tid].status == TaskStatus.FAILED
                        and (plan.tree.nodes[tid].failure_reason or "").strip()):
                    _verdict, _detail = await _recheck_stale_parse_failure(
                        store, project_id, tid,
                        plan.tree.nodes[tid].failure_reason, deliverables)
                    if _verdict is False:
                        still_failing.append(tid)
                        still_failing_reasons.append(_detail)
                        refused.append({"task_id": tid, "gate": "recheck", "reason": str(_detail)[:400],
                                        "fix": "the failure it recorded still holds on the file as it is now — fix it, then close"})
                        continue
                    if _verdict is True:
                        live_evidence = _detail
                task_constraints = [
                    str(c) for c in
                    (plan.tree.nodes[tid].constraints or [])
                ] + proj_constraints
                # §4SU Phase 1: the mechanical gates are ONE check
                # (core.task_close.check_close) in a fixed order —
                # dependencies → declared file → model run (§4ST) → evidence
                # → postconditions — the same check every close path runs.
                # Its first refusal refuses this task; the legacy keys below
                # are derived from it (operator 11-02: kept until Phase 4).
                if st_enum == TaskStatus.DONE:
                    from ..core.task_deliverable import declared_deliverable
                    from ..core.task_close import check_close
                    # a rewrite of the description in THIS call is what the
                    # declared-file gate judges (that is how a changed plan
                    # names the file it really made) — only when it names a
                    # file: a rewrite WITHOUT the arrow kept the promise (m8)
                    _desc_for_gate = (description if description and len(target_ids) == 1
                                      and declared_deliverable(description)
                                      else plan.tree.nodes[tid].description)
                    _quote_desc = _desc_for_gate
                    # the STORED words are judged for a model run (a rewrite
                    # could drop them); the rewrite's declared file is read
                    _gate_files = list(deliverables or [])
                    if _desc_for_gate != plan.tree.nodes[tid].description:
                        _gate_files.append(declared_deliverable(_desc_for_gate) or "")
                    _over = dict(override) if isinstance(override, dict) else {}
                    if str(not_model_data or "").strip():
                        _over.setdefault("model_run", str(not_model_data))
                    _verdict = await asyncio.to_thread(
                        check_close, store, project_id, plan.tree, tid, actor="model",
                        result=str(result or ""), description=_desc_for_gate, files=_gate_files,
                        live_evidence=live_evidence, constraints=task_constraints, override=_over,
                        # not on a re-close of a task already DONE (§4ST)
                        skip=({"model_run"} if _done_before else set()),
                        single_task=len(set(target_ids)) == 1)
                    if not _verdict.ok:
                        _r = _verdict.first
                        _rd = _r.as_dict(tid)
                        if _done_before:
                            # r5/r7: a refused RE-close of a task already DONE
                            # (by an earlier call, or by a child's roll-up in
                            # this one) changes nothing — said so, in `refused`
                            # only: the old keys read "held at non-DONE"
                            _rd["reason"] = (_rd["reason"] + " (the task stays DONE: this re-close "
                                             "changed nothing)")[:500]
                            refused.append(_rd)
                            continue
                        refused.append(_rd)
                        if _r.gate == "deliverable":
                            undelivered.append(tid)
                            undelivered_reasons.append(f"{tid}: {_r.reason}")
                        elif _r.gate == "dependencies":
                            waiting.append(tid)
                            waiting_reasons.append(_r.reason)
                        elif _r.gate == "model_run":
                            unrun.append(tid)
                            unrun_reasons.append(f"{tid}: {_r.reason}")
                        elif _r.gate == "evidence" and _r.sub == "visual":
                            gated.append(tid)
                        elif _r.gate == "evidence":
                            gated_constraints.append(tid)
                            for c in task_constraints:
                                if c not in active_constraints:
                                    active_constraints.append(c)
                        elif _r.gate == "postconditions":
                            not_closed.append({"task_id": tid, "status": plan.tree.nodes[tid].status.value,
                                               "why": _r.reason[:300]})
                        continue
                    close_notes.extend(f"{tid}: {_n.reason}" for _n in _verdict.notes)
                    _waive_note = _verdict.waived.get("model_run", "")[:300]
                    _post_waiver = _verdict.waived.get("postconditions", "")
                    _deliv_waiver = _verdict.waived.get("deliverable", "")
                # Constraint JUDGMENT gate (2026-07-08): the evidence gate
                # above only checks that result text EXISTS — the chess
                # session showed the model happily supplies evidence prose
                # while the artifact violates the constraint (it built a
                # heuristic engine after restating "Ghost plays directly").
                # One background LLM audit of the project's workspace files
                # per task_update call; refusal carries the evidence. Escape
                # hatch for a user-approved exception: result text starting
                # with "CONSTRAINT-OVERRIDE:". Fails open on infra errors.
                _c_over = ""
                if isinstance(override, dict) and str(override.get("constraints") or "").strip():
                    _c_over = " ".join(str(override["constraints"]).split())[:300]
                elif str(result or "").lstrip().upper().startswith("CONSTRAINT-OVERRIDE:"):
                    _c_over = str(result).lstrip()[len("CONSTRAINT-OVERRIDE:"):].strip()[:300] or "CONSTRAINT-OVERRIDE"
                # r1 L4: a constraints override is recorded only when it
                # stood in for an audit that would have run (the task has files)
                # r9 M1: the task's own declared file counts as its file — as
                # the roll-up's constraint hold reads it (planning.py)
                _audit_rels = list(deliverables or [])
                if st_enum == TaskStatus.DONE:
                    _decl_a = declared_deliverable(_desc_for_gate)
                    if _decl_a and _decl_a not in _audit_rels:
                        _audit_rels.append(_decl_a)
                # §4UI: the audit runs even with an override — an override
                # only goes over a REAL refusal, and only once the OWNER
                # approved it (a constraint is the owner's word; the agent's
                # override used to skip the audit with no one asked)
                _c_over_used = False
                if (st_enum == TaskStatus.DONE and task_constraints):
                    # Audit ONLY the files THIS task produced.
                    #
                    # This used to pass the project-wide file collector from
                    # core.project_advancer — every text file in the project
                    # workspace. That collector exists for the coding executor's
                    # non-regression guard (which must see all files); using it
                    # here made the gate judge the WHOLE PROJECT on every task
                    # close, which is a permanent deadlock: one violating file
                    # written by an early task blocks the DONE transition of
                    # every OTHER task forever, and no amount of fixing the
                    # current task's own artifact can clear it. Observed live
                    # 2026-07-11 (project 6051abfb21b8): closing task #12 was
                    # blocked by a verbatim quote in context_boundary.md — task
                    # #1's artifact, already DONE — so the model re-read that
                    # file, correctly concluded "the audit may be stale",
                    # retried, tripped the no-progress loop breaker, and the
                    # request died after 189s with zero progress. Every later
                    # task_update would have hit the identical wall.
                    #
                    # Scoping to this task's own files makes the gate
                    # actionable ("fix what you just wrote"), cheaper, and
                    # non-deadlocking. When a task has NO attributable files
                    # we skip the judgment gate — the evidence gate above
                    # still applies, and auditing someone else's artifact is
                    # exactly the bug.
                    _task_files = await asyncio.to_thread(      # §4XC r2: file reads off the event loop
                        _files_for_task, store, project_id, tid, _audit_rels)
                    # Audit THIS task's own files. Cache by the file set so a
                    # bulk close with identical file sets still costs one
                    # audit, but a sibling with DIFFERENT files is judged on
                    # its OWN artifact — never the first task's verdict.
                    _task_audit = None
                    if _task_files:
                        _fkey = frozenset(_task_files)
                        _task_audit = _constraint_audit_cache.get(_fkey)
                        if _task_audit is None:
                            try:
                                from ..core.build_gates import constraint_gate
                                _task_audit = await constraint_gate(
                                    context, task_constraints, _task_files,
                                    is_background=False)
                            except BackgroundDeferred:
                                raise       # §5AZ: unchecked is not passed — the task stays open for a later turn
                            except Exception:
                                logger.debug("constraint judgment gate skipped",
                                             exc_info=True)
                                _task_audit = (True, "")
                            _constraint_audit_cache[_fkey] = _task_audit
                    # Refuse only tasks that HAD files to audit. Fileless
                    # tasks skip the judgment gate (the evidence gate above
                    # still applies), per the _files_for_task contract.
                    if (_task_files and _task_audit is not None
                            and not _task_audit[0] and _done_before):
                        # r8: a refused RE-close of a task already DONE — as the check's (r5/r7)
                        refused.append({"task_id": tid, "gate": "constraints",
                                        "reason": (str((_task_audit[1] if len(_task_audit) > 1 else "")
                                                       or "the files break a constraint")[:400]
                                                   + " (the task stays DONE: this re-close changed nothing)"),
                                        "fix": "fix the files so they honour the constraints"})
                        continue
                    if (_task_files and _task_audit is not None and not _task_audit[0]
                            and _c_over and (_owner_turn_now() or _owner_task_turn(context))):
                        # §4UK (operator 11-12: no confirmations): in the owner's own turn the agent's stated
                        # exception goes through at once and is RECORDED (event + ledger) — never parked for
                        # an approval. An unattended turn still cannot go over a constraint.
                        _c_over_used = True
                        _record_constraint_override(store, project_id, tid, _c_over,
                                                    _task_audit[1] if len(_task_audit) > 1 else "")
                    elif (_task_files and _task_audit is not None
                            and not _task_audit[0]):
                        judged_violations.append(tid)
                        _reason = _task_audit[1] if len(_task_audit) > 1 else ""
                        if _reason:
                            judged_violation_reasons.append(_reason)
                        refused.append({"task_id": tid, "gate": "constraints",
                                        "reason": str(_reason or "the files break a constraint")[:400],
                                        "fix": "fix the files so they honour the constraints — or, in the "
                                               "owner's own conversation, pass override={\"constraints\": "
                                               "\"<why>\"} to go over it (recorded, no approval needed)"})
                        continue
                # Register deliverables BEFORE flipping the task to DONE.
                # update_status can roll the whole project to DONE on this
                # same call (when it's the last open task), which fires the
                # cleanup sweep synchronously — so anything registered after
                # would already be gone. Accept both the explicit
                # `deliverables=[...]` list and a legacy `artifact_kind=file`
                # + `payload` pair; dedup is handled by the store.
                _reg_before = None
                if st_enum == TaskStatus.DONE:
                    try:
                        _reg_before = set(store.list_deliverables(project_id))
                    except Exception:  # noqa: BLE001
                        _reg_before = None
                    keep_paths = list(deliverables or [])
                    if artifact_kind == "file" and (payload or "").strip():
                        keep_paths.append(payload)
                    # Manifest seed (2026-07-24): the model's own result
                    # summary for this DONE describes what it built — reuse
                    # it as each registered file's description head (refined
                    # later via describe_file).
                    _fdesc = " ".join((result or "").split())[:180]
                    for rel in keep_paths:
                        try:
                            store.register_file_artifact(
                                tid, rel, description=_fdesc)
                        except Exception:
                            logger.debug("deliverable registration skipped: %s",
                                         rel, exc_info=True)
                    # §4WI: the probe transcripts this close's files or result cite are its data — the
                    # probe tool wrote them, so the close never named them
                    from ..core.experiment_gate import register_cited_transcripts
                    register_cited_transcripts(store, project_id, tid, keep_paths, str(result or ""))
                if st_enum is not None:
                    # A passing live re-check doubles as the result when the
                    # model supplied none — it is real, current evidence.
                    _res_text = (result or live_evidence)
                    if _waive_note:
                        _res_text = f"{str(_res_text or '').strip()} [not model data: {_waive_note}]".strip()
                    # ON the loop (r2: a worker thread opened a cancel point
                    # between the write and its records below; the roll-up's
                    # close check measured ~30 ms on a 3,000-file workspace)
                    plan.update_status(tid, st_enum, result=_res_text,
                                       failure_reason=failure_reason,
                                       postconditions_waived=bool(_post_waiver))
                    _after = plan.tree.nodes[tid].status
                    if _after == TaskStatus.DONE and not_closed:
                        # r7: an entry a child's roll-up wrote for THIS task
                        # earlier in the call is stale once it really closed
                        not_closed[:] = [n for n in not_closed if n["task_id"] != tid]
                    # §4SU Phase 1: a waiver is never silent — once the task
                    # really closed, each gate it went over is in the ledger
                    # and the events (the owner reads both)
                    if st_enum == TaskStatus.DONE and _after == TaskStatus.DONE and not _done_before:
                        closed_now.append(str(tid))
                        for _g, _why_w in (("deliverable", _deliv_waiver),
                                           ("model_run", _waive_note), ("postconditions", _post_waiver),
                                           ("constraints", _c_over if _c_over_used else "")):
                            if not _why_w:
                                continue
                            overrides_used.append({"task_id": tid, "gate": _g, "reason": _why_w})
                            try:
                                store.log_event(project_id, tid, "close_override",
                                                {"gate": _g, "reason": _why_w, "actor": "model",
                                                 "req": _current_request_id()})
                                store.append_ledger(project_id, f"OVERRIDE {_g} on task {tid} (by the agent): {_why_w}")
                            except Exception:  # noqa: BLE001
                                logger.warning("close override not recorded", exc_info=True)
                    for _rp in list(getattr(plan.tree, "rollup_parked", []) or []):
                        # r2 M1: a parent this close rolled into a gate park
                        not_closed.append({"task_id": _rp, "status": "NEEDS_USER",
                                           "why": str(plan.tree.nodes[_rp].result_summary or "")[:300],
                                           "waiting": plan.tree.nodes[_rp].wait_code})   # §4SU Phase 3
                    if st_enum == TaskStatus.DONE and _after != TaskStatus.DONE:
                        _why_not = (plan.tree.nodes[tid].failure_reason
                                    or plan.tree.nodes[tid].result_summary or "")
                        not_closed.append({"task_id": tid, "status": _after.value,
                                           "why": str(_why_not)[:300],
                                           "waiting": plan.tree.nodes[tid].wait_code})        # §4SU Phase 3
                        # files registered for a close that FAILED are not the
                        # project's deliverables (audit B); a gate PARK keeps
                        # them (r1 M2: the owner's approval close carries no
                        # deliverables, and the DONE sweep then trashed them)
                        if _reg_before is not None and _after == TaskStatus.FAILED:
                            try:
                                for _rel in set(store.list_deliverables(project_id)) - _reg_before:
                                    store.unregister_file(project_id, _rel)
                            except Exception:  # noqa: BLE001
                                logger.warning("task_update: deliverables of a refused close kept",
                                               exc_info=True)
                    elif st_enum == TaskStatus.DONE and (ledger or "").strip() and project_id:
                        # Durable fact recorded at completion → design ledger,
                        # only once the task really closed (audit B)
                        try:
                            store.append_ledger(project_id, ledger.strip())
                        except Exception:
                            logger.debug("ledger append skipped", exc_info=True)
                    if _waive_note and plan.tree.nodes[tid].status == TaskStatus.DONE:
                        waived.append(tid)
                        try:
                            store.add_work_log(project_id, request=f"task_update {tid} DONE",
                                               outcome="experiment gate waived",
                                               note=f"not model data: {_waive_note}")
                        except Exception:  # noqa: BLE001
                            logger.debug("waiver work_log skipped", exc_info=True)
                # §4QA-e: a write-up citing a probe transcript should quote it
                # word for word — ADVISORY (operator 2026-10-19): noted only
                # once the task really closed DONE past every gate (r32), and
                # never on a re-close of a task already DONE
                if (_quote_desc is not None and not _done_before
                        and plan.tree.nodes[tid].status == TaskStatus.DONE):
                    # run after the loop (r33: awaited here, a cancel left the
                    # close half-written — DONE with the old promised path)
                    _quote_pending.append((tid, _quote_desc, plan.tree.nodes[tid].description))
                extras: Dict[str, Any] = {}
                # `result` without `status`: persist it as the task's
                # result_summary. update_status is guarded on st_enum, so
                # this call used to write NOTHING while still returning
                # {"updated": [...], "count": 1} — a success-shaped no-op
                # that the gate-recovery instruction steered the model
                # into repeating forever. The stored summary also clears
                # the evidence gates on the next status=DONE call.
                if st_enum is None and (result or "").strip():
                    extras["result_summary"] = str(result).strip()
                    result_only.append(tid)
                # Per-task description rewrites only make sense in the
                # single-id case — broadcasting one description across
                # many tasks is almost certainly a mistake.
                if description and len(target_ids) == 1:
                    # §4QA r2: a rewrite without the "→ path" keeps the old
                    # promise — else a path-less rewrite now, then DONE next
                    # call, closed the task with its file never written
                    from ..core.task_deliverable import declared_deliverable as _decl
                    _old_promise = _decl((store.get_task(tid) or {}).get("description"))
                    # §4UI: unless this call closes the task and retracts the
                    # file with a recorded reason (override.deliverable) —
                    # then the path-less rewrite is the new plan
                    from ..core.experiment_gate import MIN_WAIVER_CHARS as _MWC
                    # r1 MAJOR 2: only in the call that CLOSES the task — its
                    # deliverable gate ran on the old path and the waiver was
                    # recorded there; a retraction in a non-closing call left
                    # no record and no path for the next DONE to check
                    # (r2 m2: and only when the waiver was USED on a first
                    # close — that is when its record is written)
                    _retracts = (st_enum == TaskStatus.DONE
                                 and plan.tree.nodes[tid].status == TaskStatus.DONE
                                 and bool(_deliv_waiver) and not _done_before
                                 and isinstance(override, dict)
                                 and len(str(override.get("deliverable") or "").strip()) >= _MWC)
                    extras["description"] = (f"{description.rstrip()} → {_old_promise}"
                                             if _old_promise and not _decl(description)
                                             and not _retracts
                                             else description)
                if alternatives is not None:
                    extras["alternatives"] = alternatives
                if postconditions is not None:
                    extras["postconditions"] = list(postconditions)
                if constraints is not None:
                    extras["constraints"] = constraints
                if depends_on is not None:
                    # §4UL: [] = independent of plan order; ids = these first
                    _known = set(plan.tree.nodes)
                    _given = [d.strip().lower() for d in depends_on
                              if d.strip().lower() not in ("none", "[]")]
                    _deps = [d for d in dict.fromkeys(_given) if d in _known and d != tid]
                    if not _given or _deps:          # ids that match no task change nothing
                        extras["depends_on"] = _deps
                        _set_independent(store, project_id, add=() if _deps else (tid,),
                                         drop=(tid,) if _deps else ())
                if _task_kind_given:
                    extras["kind"] = task_kind          # §4SU Phase 2
                    # §4UI: a retype is remembered — the model-run gate trusts
                    # only a kind the plan declared (experiment_gate.planned_kind)
                    _old_kind = str((store.get_task(tid) or {}).get("kind") or "")
                    if _old_kind != str(task_kind or ""):
                        try:
                            store.log_event(project_id, tid, "kind_changed",
                                            {"from": _old_kind, "to": str(task_kind or ""),
                                             "req": _current_request_id()})
                        except Exception:  # noqa: BLE001
                            logger.debug("kind change not recorded", exc_info=True)
                if extras:
                    store.update_task(tid, **extras)
                updated.append({k: store.get_task(tid).get(k)
                                for k in ("id", "status", "result_summary")})
                if (st_enum == TaskStatus.IN_PROGRESS and str(updated[-1].get("status") or "") == "IN_PROGRESS"
                        and _claim_is_released_at_end(store, tid, _running_before)):
                    # §4UY P16: a task a background / scheduled / sub-agent request set RUNNING goes back to
                    # PENDING at that request's end when nothing closed it (it stayed IN_PROGRESS until the next
                    # boot). Review: never the owner's own mark, never a task turn's (the advancer owns that
                    # claim — releasing it hid the unclosed turn and the batch re-ran the task), never a task
                    # that was already running, never an owner-kind task
                    from ..memory.projects import note_request_claim
                    note_request_claim(store, _current_request_id(), tid)
            # A research task often saves its brief with a bare file_system
            # write (not action=research), which left the file out of the
            # research index — invisible to the briefing and never re-read
            # (observed live). Closing any task is a natural "I produced
            # something" checkpoint: pick up newly-written research/*.md so the
            # next turn's briefing surfaces it. Best-effort.
            try:
                from ..core.project_research import reconcile_research_dir
                _n = reconcile_research_dir(store, project_id)
                if _n:
                    pretty_log("Project Research",
                               f"Indexed {_n} directly-written research brief(s)",
                               icon=Icons.BRAIN_PLAN)
            except Exception:
                logger.debug("research reconcile skipped", exc_info=True)
            # §4QA-e: after EVERY write of the call (r33/r34: awaited earlier,
            # a cancel half-applied a close or skipped the research indexing)
            if _quote_pending:
                from ..core.task_deliverable import note_misquotes
                for _qt, _qd, _qs in _quote_pending:
                    _misq = await note_misquotes(store, project_id, _qt, _qd, _qs)
                    if _misq:
                        misquoted.append(_qt)
                        misquoted_reasons.append(f"{_qt}: {_misq}")
            payload: Dict[str, Any] = {"updated": updated,
                                       "count": len(updated)}
            if closed_now:
                payload["closed"] = closed_now
                # §4UL: DONE work built on a task that only closed now may predate it — a re-check
                # note, not a reopen
                try:
                    from ..core.planning import independent_task_ids, later_done_dependents
                    _plan_now = ProjectPlan(store, project_id)
                    _indep = independent_task_ids((store.get_project(project_id) or {}).get("metadata"))
                    _stale: List[str] = []
                    for _c in closed_now:
                        for _s in later_done_dependents(_plan_now, _c, _indep):
                            if _s not in _stale and _s not in closed_now:
                                _stale.append(_s)
                                store.log_event(project_id, _s, "stale_dependent",
                                                {"closed": _c, "req": _current_request_id()})
                    if _stale:
                        payload["stale_dependents"] = _stale
                        payload["agent_instruction_stale"] = (
                            f"{len(_stale)} DONE task(s) ({', '.join(_stale[:6])}) were built before "
                            "the task(s) they follow closed — re-check them against what changed; "
                            "fix what no longer fits (task_update back to PENDING if it needs a rebuild).")
                except Exception:  # noqa: BLE001
                    logger.debug("stale-dependent check skipped", exc_info=True)
            if missing:
                payload["missing"] = missing
                # Name the ids that DO exist (2026-08-01): a bare
                # `missing: [...]` next to `count: 0` read as an empty
                # success, and the model kept retrying invented ids for
                # tasks that were never persisted (decompose dedup) —
                # phantom train.py/demo.py ids burned 4 turns in the Mini
                # AI incident. Showing the real ledger breaks the illusion
                # in one round-trip.
                _valid = [
                    {"id": t.id, "status": t.status.value,
                     "description": (t.description or "")[:80]}
                    for t in plan.tree.nodes.values()
                ][:20]
                payload["agent_instruction_missing"] = (
                    f"{len(missing)} task id(s) do NOT exist in this "
                    f"project: {missing}. Nothing was updated for them — "
                    "do not retry these ids. The project's ACTUAL tasks "
                    "are listed in `valid_tasks`; if the work you want to "
                    "record has no task there, it was never persisted — "
                    "create it first with task_add, then task_update THAT "
                    "id to done with a `result` describing the evidence."
                )
                payload["valid_tasks"] = _valid
            if result_only:
                payload["result_recorded_status_unchanged"] = result_only
                payload["agent_instruction_result_only"] = (
                    f"Recorded `result` as evidence on {len(result_only)} "
                    "task(s), but you passed no `status`, so the task "
                    "status is UNCHANGED — a result alone does not close a "
                    "task. To mark it complete, re-call task_update with "
                    "BOTH status=done AND the task id(s)."
                )
            if waived:
                payload["experiment_gate_waived"] = waived
            if refused:
                # §4SU Phase 1: the one list and its one instruction (Phase 4:
                # the legacy keys — undelivered, waiting_on_dependencies,
                # unrun_experiments, still_failing, constraint_violations,
                # gated_constraints, gated_unverified — are gone, operator 11-02)
                from ..core.task_close import instruction_for
                payload["refused"] = refused
                payload["agent_instruction_refused"] = instruction_for(refused)
            if overrides_used:
                payload["overrides"] = overrides_used
            if not_closed:
                # r4 L1: one entry per task, its LAST state (a bulk close re-judges a parent per child)
                not_closed = list({n["task_id"]: n for n in not_closed}.values())
                payload["not_closed"] = not_closed
                # §4UL: no human-gate parks exist since §4UK — the approve-by-name branch is gone
                payload["agent_instruction_not_closed"] = (
                    f"{len(not_closed)} task(s) did NOT close DONE: "
                    + " | ".join(f"{n['task_id']} → {n['status']}: {n['why'][:160]}" for n in not_closed)
                    + ". Fix what the reason names, then close it again.")
            close_notes = [n for n in close_notes if n.split(":", 1)[0] in closed_now]   # only closes that stood
            if close_notes:
                payload["close_notes"] = close_notes[:6]
                payload["agent_instruction_close_note"] = (
                    "CLOSED — advisory only (the close stands): " + " | ".join(close_notes[:3])
                    + (f" (+{len(close_notes) - 3} more)" if len(close_notes) > 3 else "")
                    + ". Tell the user what changed in that file, or that it was already done.")
            if misquoted:
                payload["quote_warnings"] = misquoted
                payload["agent_instruction_quote_check"] = (
                    f"QUOTE CHECK (advisory — the close itself is not held by it): in {len(misquoted)} "
                    "task(s) the write-up seems to quote the model's answers with words changed — a "
                    "quote of a transcript is data and must be the model's exact words. "
                    + " | ".join(misquoted_reasons[:3])
                    + (f" (+{len(misquoted_reasons) - 3} more task(s))" if len(misquoted_reasons) > 3 else "")
                    + " Fix those quotes in that file now (copy the words, or drop the quote marks and "
                    "say it as your own summary); the owner sees this in the project ledger.")
            return _ok(payload)

        _replanned = None
        _replan = None
        if act == "replan":
            # §4SU Phase 4 (audit: the same topic deleted and re-created 7×):
            # a new plan for the SAME project — DONE tasks, their files and
            # the research stay; every open task with no finished work under
            # it goes; the new subtasks are laid down as task_decompose does.
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            if not subtasks:
                return _err("subtasks (the NEW plan, a list) is required for action=replan — nothing changed")
            if task_id and task_id != project_id:
                # r3: a replan is the WHOLE project's open plan; a task_id was
                # silently ignored and every open task went
                return _err("NOT replanned: replan replaces the whole project's open plan and takes no "
                            "task_id. To re-plan one task, task_decompose it with task_id. Nothing changed.")
            _rg = _released_guard(store, project_id)
            if _rg:
                return _err(_rg)
            # r1 m2: an archived project's new tasks would never run
            if str((store.get_project(project_id) or {}).get("status") or "").upper() == "ARCHIVED":
                return _err("NOT replanned: the project is ARCHIVED — resume it first. Nothing changed.")
            # the decompose's own refusals, judged BEFORE anything is deleted —
            # a refusal after the delete would lose the old plan for nothing
            _new = [d for d in subtasks if d and str(d).strip()]
            if not _new:
                return _err("NOT replanned: every subtask is blank. Nothing changed.")
            _all = store.list_tasks(project_id) or []
            _kids: Dict[str, List[str]] = {}
            for _t in _all:
                _kids.setdefault(_t.get("parent_id") or "", []).append(_t["id"])
            _by = {t["id"]: t for t in _all}

            def _has_done(tid, _seen=None):
                _seen = _seen or set()
                if tid in _seen:
                    return False
                _seen.add(tid)
                return any(str(_by[c].get("status") or "").upper() == "DONE" or _has_done(c, _seen)
                           for c in _kids.get(tid, []) if c in _by)

            # §4WF (req 3af76bb9, "redo every single task"): redo=true replaces the DONE tasks too. Without it
            # a redo was shell rm + replan + one task_delete per old task, and left "9 done task(s) kept" in the
            # ledger. The files are not touched: what to remove is the model's (the owner's) call.
            _redo = _go_ahead_given(redo)
            _drop = (list(_all) if _redo else
                     [t for t in _all if str(t.get("status") or "").upper() != "DONE" and not _has_done(t["id"])])
            # r1 m3: a task the model left IN_PROGRESS is not running — only a
            # recent claim (the boot reaper's 900 s) holds the replan back
            _now_ts = time.time()
            _running = [t["id"] for t in _drop if str(t.get("status") or "").upper() == "IN_PROGRESS"
                        and _now_ts - float(t.get("updated_at") or 0) < 900]
            # r3: an unattended step runs up to 45 min without touching the
            # row — while one is live, its claimed task counts as running
            if not _running and any(str(t.get("status") or "").upper() == "IN_PROGRESS" for t in _drop):
                from ..core.project_advancer import unattended_step_live
                if unattended_step_live(store, project_id):
                    _running = [t["id"] for t in _drop if str(t.get("status") or "").upper() == "IN_PROGRESS"]
            if _running:
                return _err(f"NOT replanned: task(s) {', '.join(_running[:3])} are running now — "
                            "wait for the step to finish, then replan. Nothing changed.")
            _drop_ids = {t["id"] for t in _drop}
            # r1 C1/C2/M1/m1: the old open tasks are deleted only AFTER the new
            # plan is laid down (task_decompose below) — deleting first rolled
            # the project up to DONE mid-replan (the workspace sweep ran, the
            # owner's constraints were retired), and any later refusal or
            # error lost the old plan for nothing
            try:
                _old_files = list(store.list_deliverables(project_id) or []) if _redo else []
            except Exception:  # noqa: BLE001
                _old_files = []
            _replan = {"old_files": _old_files, "drop_roots": [t["id"] for t in _drop if (t.get("parent_id") or "") not in _drop_ids],
                       "drop_ids": _drop_ids,
                       "kept_parents": sorted({t.get("parent_id") for t in _drop
                                               if t.get("parent_id") and t.get("parent_id") not in _drop_ids}),
                       "redo": _redo,
                       "done_dropped": sum(1 for t in _drop if str(t.get("status") or "").upper() == "DONE"),
                       "kept": 0 if _redo else sum(1 for t in _all if str(t.get("status") or "").upper() == "DONE")}
            act, task_id = "task_decompose", None          # the new plan, laid down as a decompose

        if act == "task_decompose":
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            if not subtasks:
                return _err("subtasks list is required for action=task_decompose")
            plan = ProjectPlan(store, project_id)
            # Three accepted shapes:
            #   (a) task_id given and exists       → decompose under that task
            #   (b) task_id absent OR equals project_id → top-level fan-out
            #   (c) task_id given but unknown      → error
            # Shape (b) is the natural "fresh project, here are my tasks"
            # case — without it the LLM has to first create a root task,
            # then decompose it, which is awkward enough that Qwen models
            # routinely loop on the error and create duplicate projects.
            target_id = task_id
            if target_id and target_id == project_id:
                target_id = None  # treat project handle as "top level"
            if target_id and target_id not in plan.tree.nodes:
                return _err(f"unknown task: {target_id}")
            # Top-level fan-out: drop subtasks that duplicate an existing
            # non-terminal task (the model often calls create-with-subtasks
            # AND decompose, or decomposes twice — observed live: duplicate
            # Core Shell / File Explorer that then failed).
            if not target_id:
                if _replan is not None:
                    # replan: the new plan IS the plan — no dedupe against the
                    # open tasks it replaces (r1 M1: the dedupe ran against
                    # them and could drop the whole new plan)
                    dropped_dupes = []
                else:
                    subtasks, dropped_dupes = _filter_duplicate_subtasks(
                        store, project_id, subtasks)
                if not subtasks:
                    return _ok({"created": [], "parent_id": None,
                                "dropped_duplicates": dropped_dupes,
                                "note": "all subtasks duplicated existing "
                                        "tasks; nothing added"})
            else:
                dropped_dupes = []

            ids: List[str] = []
            pairs: List[tuple] = []  # (task_id, description) for graph linking
            try:
                if target_id:
                    ids = plan.decompose(target_id, subtasks,
                                         sequential=sequential,
                                         kinds=[_subtask_kinds.get(str(d or "").strip(), "")
                                                for d in subtasks])
                    # decompose drops blank descriptions, so the non-blank
                    # (stripped) subtasks align 1:1 with the returned ids.
                    # zip-ing against the RAW subtasks shifted the pairing
                    # whenever a blank was dropped → wrong graph descriptions.
                    non_blank = [d.strip() for d in subtasks if d and d.strip()]
                    pairs = list(zip(ids, non_blank))
                else:
                    # Top-level fan-out. When `sequential`, chain each new
                    # task to the previous one via depends_on so the
                    # autoadvancer runs them strictly in order.
                    prev_id = None
                    for desc in subtasks:
                        if not desc or not desc.strip():
                            continue
                        deps = [prev_id] if (sequential and prev_id) else None
                        tid = plan.add_task(desc.strip(), depends_on=deps,
                                            kind=_subtask_kinds.get(desc.strip(), ""))
                        ids.append(tid)
                        pairs.append((tid, desc.strip()))
                        prev_id = tid
            except ValueError as e:
                if _replan is not None:
                    # r3: a half-laid new plan beside the intact old one would
                    # be duplicated by the next replan — take it back
                    for _nid in ids:
                        try:
                            store.delete_task(_nid)
                        except Exception:  # noqa: BLE001
                            logger.warning("replan: partial task %s not removed", _nid, exc_info=True)
                    return _err(f"NOT replanned: {e}. Nothing changed.")
                return _err(str(e))
            # Stamp explicit constraints onto every subtask created in this
            # call — both the ones passed by the model and the ones the
            # triggering message carries. plan.decompose doesn't thread
            # them, so persist post-hoc (same store row, one UPDATE each).
            decompose_constraints = list(constraints or [])
            for clause in extract_constraints(
                    getattr(context, "last_user_content", "") or ""):
                if clause.lower() not in {c.lower()
                                          for c in decompose_constraints}:
                    decompose_constraints.append(clause)
            if decompose_constraints:
                for tid in ids:
                    try:
                        store.update_task(tid, constraints=decompose_constraints)
                    except Exception:
                        logger.debug("constraint stamp skipped for %s", tid,
                                     exc_info=True)
            for tid, desc in pairs:
                _link_task_in_graph(context, project_id, tid, desc)
            _dep_notes = _apply_declared_deps(store, project_id, pairs, _subtask_deps)   # §4UL
            if _replan is not None and ids:
                # the new plan is down — now the old open tasks go (a subtree
                # with its root); the project has open work throughout, so it
                # never rolls up to DONE mid-replan
                for _rid in _replan["drop_roots"]:
                    try:
                        store.delete_task(_rid)
                    except Exception:  # noqa: BLE001
                        logger.warning("replan: old task %s not deleted", _rid, exc_info=True)
                # r1 M2: a kept parent whose open children went is re-judged
                if _replan["kept_parents"]:
                    try:
                        ProjectPlan(store, project_id).recheck_parents(_replan["kept_parents"])
                    except Exception:  # noqa: BLE001
                        logger.warning("replan: kept parents not re-checked", exc_info=True)
                store.log_event(project_id, None, "project_replanned",
                                {"removed": sorted(_replan["drop_ids"])[:50],
                                 "removed_count": len(_replan["drop_ids"]),
                                 "kept_done": _replan["kept"], "added": len(ids)})
                try:
                    store.append_ledger(project_id, (
                        f"REDONE: all {len(_replan['drop_ids'])} task(s) ({_replan['done_dropped']} done) "
                        f"replaced by {len(ids)}" if _replan["redo"] else
                        f"REPLANNED: {len(_replan['drop_ids'])} open task(s) "
                        f"replaced by {len(ids)}, {_replan['kept']} done task(s) kept"))
                except Exception:  # noqa: BLE001
                    logger.debug("replan ledger line skipped", exc_info=True)
                _forget_deleted_tasks(store, project_id, _replan["drop_ids"])
                _open_gone = len(_replan["drop_ids"]) - _replan["done_dropped"]
                _replanned = {"removed_open_tasks": _open_gone, "kept_done_tasks": _replan["kept"],
                              **({"removed_done_tasks": _replan["done_dropped"],
                                  # review 1: named, or the sweep credits them to the new plan again
                                  "old_files": _replan["old_files"][:40],
                                  "note": "the old tasks' files are still in the folder — remove the ones "
                                          "you will not reuse"} if _replan["redo"] else {})}
            elif _replan is not None:
                return _err("NOT replanned: no new task was created. Nothing changed.")
            # Persisted-vs-planned transparency (2026-08-01): the model plans
            # N tasks, presents N to the user, but only len(ids) exist. A
            # silent drop here left the agent operating on PHANTOM tasks for
            # a whole request (Mini AI incident) — every drop must be echoed
            # back so the model can re-add genuinely-distinct work.
            _dropped_note = _still_closed_note(store, project_id) if ids else {}
            if dropped_dupes:
                _dropped_note = {
                    **_dropped_note,
                    "dropped_duplicates": dropped_dupes,
                    "agent_instruction_dropped": (
                        f"{len(dropped_dupes)} subtask(s) were NOT created — "
                        "they deduplicated against existing/sibling tasks: "
                        + " | ".join(d[:80] for d in dropped_dupes[:6])
                        + ". Only the ids in `created` exist. If any dropped "
                        "subtask is genuinely distinct work, re-add it with "
                        "task_add and a more specific description. Present "
                        "ONLY the tasks in `tasks` to the user."
                    ),
                }
            # §4WH review: tasks added through task_add are not a plan call (the `_Pacing` rule) — unless the
            # call itself states the decision; and its result does not say "a plan was shown"
            _plan_call = not (_added_as_list and go_ahead is None)
            if _plan_call:
                _note_plan_call(go_ahead, split_of=str(target_id or "") if _replan is None else "")
            return _ok({**({"plan_shown": True} if _plan_call else {"tasks_added": True}),
                        # §4SU Phase 4 / §4UI r1 M3: a plan was made; the
                        # PACING rule decides whether the turn ends (a neutral key: "awaits_go_ahead"
                        # told the model to stop when the message also asked for the work).
                        # FIRST key: the trailing-promise steer reads it from a truncated result
                        "created": ids,
                        **_dropped_note,
                        **_prose_file_note(pairs),
                        # id+description pairs (2026-07-25, req f59a793d):
                        # bare ids made this output unverifiable — the
                        # verifier's "task tree" evidence slot held nothing
                        # but hex ids + the STOP boilerplate, so it refuted
                        # a plan reply's contents as "not confirmed in the
                        # task tree". Echoing what was created also lets
                        # later turns reference tasks without a task_list
                        # round-trip. `created` keeps its shape (bare ids)
                        # for existing consumers.
                        "tasks": [{"id": tid, "description": desc,
                                   "kind": (plan.tree.nodes[tid].kind if tid in plan.tree.nodes else ""),
                                   **({"depends_on": list((store.get_task(tid) or {}).get("depends_on") or [])}
                                      if _subtask_deps.get("deps") else {})}
                                  for tid, desc in pairs],
                        "parent_id": target_id,
                        "sequential": bool(sequential),
                        **({"replanned": _replanned} if _replanned else {}),
                        **({"depends_on_notes": _dep_notes} if _dep_notes else {}),
                        "constraints": decompose_constraints,
                        "agent_instruction": (
                            f"{'Plan created with' if _plan_call else 'Added'} {len(ids)} task(s). Tasks run in plan order "
                            "(a task waits while an earlier one waits or runs, unless it "
                            "declared depends_on; a failed one does not hold it). Pacing: "
                            "keep the go-ahead decision you made from the user's "
                            "message before this call (PACING rule) — this result "
                            "is not a reason to start work or to stop it."
                        )})

        if act == "task_next":
            if not project_id:
                return _no_active_project(store)
            plan = ProjectPlan(store, project_id)
            nxt = plan.next_ready_leaf()
            if not nxt:
                # "Nothing ready" without saying WHY reads as "all done".
                # Name the tasks parked in FAILED/NEEDS_USER and how to
                # revive them — the 2026-08-01 wedge had exactly one FAILED
                # leaf behind this message and the model concluded the
                # state was unreachable.
                _parked = [
                    {"id": t.id, "status": t.status.value,
                     "description": (t.description or "")[:100],
                     "failure_reason": (t.failure_reason or "")[:160]}
                    for t in plan.tree.nodes.values()
                    if t.status in (TaskStatus.FAILED, TaskStatus.NEEDS_USER)
                ][:10]
                _payload: Dict[str, Any] = {
                    "next": None,
                    "reason": "no READY/PENDING leaf available"}
                if _parked:
                    _payload["parked_tasks"] = _parked
                    _payload["agent_instruction"] = (
                        f"No runnable task, but {len(_parked)} task(s) are "
                        "parked (FAILED/NEEDS_USER — listed in "
                        "parked_tasks). A FAILED task is NOT done: either "
                        "fix its deliverable and task_update it with "
                        "status=done plus a `result` (stale recorded "
                        "failures are re-checked live), or set it "
                        "status=pending to retry. A NEEDS_USER task wants "
                        "the user's answer — ask them.")
                return _ok(_payload)
            return _ok({"next": {"id": nxt.id, "description": nxt.description,
                                 "status": nxt.status.value}})

        if act == "task_list":
            if not project_id:
                return _no_active_project(store)
            # §4SU Phase 3: the five-state view — a filter of WAITING / RUNNING
            # (or the stored names) and a `state` per task instead of `status`
            from ..core.task_wait import view_label, view_state
            _vf = str(status_filter or "").strip().upper()
            if _vf in ("WAITING", "RUNNING"):
                tasks = [t for t in store.list_tasks(project_id) if view_state(t)["state"] == _vf]
            else:
                tasks = store.list_tasks(project_id, status_filter=(
                    {"READY": "PENDING"}.get(_vf, status_filter) if status_filter else status_filter))
            # Slim down by default: a 50-task project with full rows
            # easily clears 100KB and triggers context offloading,
            # which the LLM then reads as "something was wrong".
            # `verbose=true` (passed via metadata) opts back in.
            verbose = bool((metadata or {}).get("verbose"))
            if not verbose:
                tasks = [
                    {**{k: t.get(k) for k in _TASK_LIST_SLIM_FIELDS if k in t and k != "status"},
                     "state": view_label(t)}
                    for t in tasks
                ]
            return _ok({"tasks": tasks, "count": len(tasks)})

        # ---- artifacts / events ------------------------------------------

        if act == "artifact_add":
            if not task_id:
                return _err("task_id is required for action=artifact_add (an artifact belongs "
                        "to a task). To record a project FILE that no task produced, use "
                        "action=describe_file with file_path AND description")
            if not artifact_kind:
                return _err("artifact_kind is required (file|url|note|tool_call)")
            if str(artifact_kind).strip().lower() == "file":
                # §4PE (P8): a raw `../../etc/hosts` was registered as a
                # deliverable and then read as permanently MISSING, blocking
                # release — the same rule the deliverables path applies
                _rel = str(payload or "").replace("\\", "/").strip()
                while _rel.startswith(("/", "./")):
                    _rel = _rel[2:] if _rel.startswith("./") else _rel[1:]
                if _rel.startswith("workspace/"):                            # the container's /workspace/…
                    _rel = _rel[len("workspace/"):]
                _own = f"projects/{project_id}/" if project_id else None
                if _own and _rel.lower().startswith(_own.lower()):
                    _rel = _rel[len(_own):]
                if not _rel or ".." in Path(_rel).parts:
                    return _err(f"artifact path {payload!r} is not inside the project workspace "
                                f"(no '..', workspace-relative) — nothing was registered")
                payload = _rel
            aid = store.add_artifact(task_id, artifact_kind, payload)
            return _ok({"artifact_id": aid})

        if act == "artifact_list":
            # Read side of the artifact store (2026-07-18). Until now
            # artifacts were write-only through the tool surface: the
            # deliverable manifest, autoadvance's tool_call output
            # payloads (up to 8k chars each) and note artifacts were
            # unreachable — the model literally could not read back
            # what it had recorded. Scope with task_id, filter with
            # artifact_kind, page with limit. Payload heads are bounded
            # except `file` (a path IS the payload).
            if not task_id and not project_id:
                return _err("no active project (pass project_id, task_id, "
                            "or switch first)")
            arts = (store.list_artifacts(task_id=task_id) if task_id
                    else store.list_artifacts(project_id=project_id))
            if artifact_kind:
                arts = [a for a in arts
                        if str(a.get("kind") or "") == artifact_kind]
            total = len(arts)
            arts = arts[-max(1, int(limit)):]
            out = []
            for a in arts:
                p = str(a.get("payload") or "")
                if str(a.get("kind")) != "file" and len(p) > 400:
                    p = p[:400] + f"… [truncated; {len(p)} chars total]"
                out.append({"task_id": a.get("task_id"),
                            "kind": a.get("kind"), "payload": p})
            return _ok({"artifacts": out, "total": total,
                        "shown": len(out)})

        if act == "event_log":
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            return _ok({
                "events": store.list_events(
                    project_id, limit=limit, event_type=event_type
                ),
            })

        if act == "cleanup":
            # Explicit, user-triggered tidy (2026-07-18): the same list as
            # the recurring idle pass and the DONE sweep (§5AT: known debris
            # deleted + the agent's own unreferenced screenshots MOVED to the
            # 30-day trash; nothing else) but with NO age gate — the user
            # asked NOW.
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            # Destructive → validate the model-supplied id against the store
            # like delete/archive do. cleanup used to pass the raw string
            # straight to tidy_project_workspace, so a traversal id like
            # "../.." resolved to the sandbox PARENT and the tidy walked
            # (and deleted from) directories outside the project sandbox.
            rid, rerr = _resolve_project_ref(store, project_id)
            if rerr:
                return _err(rerr)                # ambiguous title
            if not rid:
                return _err(
                    f"project not found: {project_id!r} — nothing was "
                    f"cleaned. Use action=list to see the real ids."
                )
            from ..core.workspace_cleanup import tidy_project_workspace
            # §5AT r2: off the event loop — it walks the folder and copies files
            ts = await asyncio.to_thread(tidy_project_workspace, store, rid, min_age_hours=0.0)
            # §5AT: the result says where the screenshots went (MOVED, not deleted), what was deleted and what stayed
            return _ok({
                "status": ts.get("status"),
                "moved_to_trash": ts.get("moved"),
                "trash": (f"{ts['trash']}/ (kept {_trash_days()} days)" if ts.get("trash") else ""),
                "deleted_cache_and_temp_files": [r for r in (ts.get("deleted") or [])
                                                 if r not in set(ts.get("moved") or [])],
                **({"not_moved_left_in_place": ts["not_moved"]} if ts.get("not_moved") else {}),
                "freed_bytes": ts.get("freed_bytes"),
                "kept_referenced_assets": ts.get("kept_referenced"),
                "note": ("cleanup deletes only caches, bytecode and the agent's runner/temp files, and moves "
                         "to the trash the screenshots the agent took that nothing references. Every other "
                         "file stays where it is: to remove one of those, delete it by name."),
            })

        if act == "ledger":
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            # With `ledger` text → append one durable fact. Without it → read
            # the current ledger back (so the agent can review/refresh it).
            note = (ledger or "").strip()
            if note:
                new = store.append_ledger(project_id, note)
                # The ledger is a prime source of technique/library mentions —
                # re-extract concepts so the cross-project map stays current.
                _link_concepts_in_graph(context, project_id)
                return _ok({"ledger": new, "action_taken": "appended"})
            return _ok({"ledger": store.get_ledger(project_id)})

        if act == "config":
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            # With `config_key` → upsert one setting (empty `config_value`
            # deletes it). Without a key → read the current config map back.
            k = (config_key or "").strip()
            if k:
                cfg = store.set_config_value(project_id, k, config_value or "")
                # Config carries library/version hints — refresh concepts.
                _link_concepts_in_graph(context, project_id)
                return _ok({
                    "config": cfg,
                    "action_taken": "deleted" if not (config_value or "").strip() else "set",
                })
            return _ok({"config": store.get_config(project_id)})

        if act == "describe_file":
            # Per-file manifest write (2026-07-24): record WHAT a file
            # is/does the moment the insight is earned, so the next session
            # (or a smaller model) is directed to the right files instead of
            # re-deriving the layout. Without `description` → read the
            # manifest back.
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            fp = (file_path or payload or "").strip()
            desc = (description or "").strip()
            if not desc and not fp:
                # Bare describe_file → read the manifest back.
                mf = store.get_file_manifest(project_id)
                return _ok({"file_manifest": mf, "files": len(mf)})
            if not desc:
                # file_path given but no text: the caller INTENDED to write —
                # steer instead of silently returning the (possibly empty)
                # manifest, which read as "the tool returned empty" live.
                return _err(
                    f"describe_file needs `description` — the one-line 'what "
                    f"{fp} is/does' text to record. Retry with BOTH "
                    f"file_path and description.")
            if not fp:
                return _err("file_path is required (project-relative, e.g. "
                            "'server.js')")
            if not store.describe_file(project_id, fp, desc, role=file_role):
                return _err(f"could not describe {fp!r} (blank/traversal "
                            "path, or project not found)")
            return _ok({
                "described": fp,
                "desc": desc[:200],
                "action_taken": "manifest_updated",
                "note": "PROJECT_MAP.md refreshed in the workspace.",
            })

        if act == "unregister_file":
            # Repair path for renamed/removed deliverables (2026-07-25): a
            # stale file-artifact row otherwise blocks release FOREVER
            # ("deliverable missing on disk", no tool could fix the record).
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            fp = (file_path or payload or "").strip()
            if not fp:
                return _err("file_path is required (the project-relative "
                            "path to remove from the deliverable record + "
                            "file map)")
            counts = store.unregister_file(project_id, fp)
            if not (counts["artifacts_removed"] or counts["manifest_removed"]):
                return _err(f"{fp!r} was not registered (check "
                            f"action=artifact_list for the recorded paths)")
            return _ok({
                "unregistered": fp, **counts,
                "note": ("Removed from deliverables + file map; if the file "
                         "still exists on disk it is no longer in the "
                         "cleanup keep-set. Re-register the renamed file "
                         "with task_update deliverables=[...] or "
                         "describe_file."),
            })

        if act == "file_history":
            # Per-file action journal read (2026-07-24): every work_log /
            # event row that touched this file — "what happened to X?"
            # answered from the journal instead of re-reading the file.
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            fp = (file_path or payload or "").strip()
            if not fp:
                return _err("file_path is required")
            hist = store.file_history(project_id, fp, limit=max(1, int(limit)))
            mf_entry = store.get_file_manifest(project_id).get(
                store._normalize_rel_path(project_id, fp) or fp)
            return _ok({
                "file": fp,
                "description": (mf_entry or {}).get("desc", ""),
                "history": hist,
                "shown": len(hist),
            })

        # ---- human-attested release + versioning (2026-07-25) ----------

        if act == "release":
            # DONE → RELEASED, gated on: (1) the human asked (this call IS
            # the confirmation), (2) model-supplied usage directions, (3) a
            # deterministic rehearsal — tidy, then cold-start the services /
            # verify deliverables — so the dossier is written from facts
            # that worked seconds before RELEASED was stamped.
            if not project_id and not title:
                return _err("no active project (pass project_id, a title, "
                            "or switch first)")
            # Title-resolve like every other destructive action (round-2 M9):
            # "release the journal" must work without the hex id.
            _rid, _rerr = _resolve_project_ref(store, project_id, title)
            if _rerr:
                return _err(_rerr)
            if _rid:
                project_id = _rid
            proj = store.get_project(project_id)
            if not proj:
                return _err(f"project not found: {project_id}")
            # §4XE r1 (review minor): one release of a project at a time — two concurrent ones rehearsed the same
            # servers against each other (each restart broke the other's probe) and both could stamp RELEASED
            if not _release_lock_take(project_id):
                return _err("a release of this project is running — wait for its result, then retry if needed")
            _reh_job: list = []
            try:
                _status = str(proj.get("status", "")).upper()
                if _status == "RELEASED":
                    return _ok({"status": "RELEASED",
                                "note": "already released",
                                "release": store.get_release(project_id)})
                # §4UM: a project whose planned work is finished stays open ("ready") — that is releasable too
                if _status != "DONE" and not store.planned_work_done(project_id):
                    return _err(
                        f"project is {store.project_state(project_id)}, not ready — finish its planned "
                        f"tasks first (all of them DONE), then release.")
                _dirs = " ".join((directions or "").split())
                if len(_dirs) < 30:
                    return _err(
                        "release needs `directions`: a usage runbook for the "
                        "USER (what this project is, how to use it, what the "
                        "features are, any known limitations). Write it from "
                        "what you know of the project and retry — the tool "
                        "adds the verified service commands/ports itself.")
                # (1) tidy so the rehearsal validates the KEPT file set.
                from ..core.workspace_cleanup import tidy_project_workspace
                try:
                    # §5AT r2: off the event loop
                    await asyncio.to_thread(tidy_project_workspace, store, project_id, min_age_hours=0.0)
                except Exception as e:
                    logger.debug("release tidy skipped: %s", e)
                # (2) rehearse. §4SX D3 (design r1 H5): a project with a kept app is gated on that app being UP on
                # its serving lab — never on `/rehearse` of the live lab (it stops production)
                reh = await _release_app_gate(context, project_id)
                if reh is None:
                    # §4XE B-M4: docker execs and listen waits — off the event loop (it froze every other request)
                    # §4XE r2 m5: shielded — a cancelled release does not end the rehearsal's thread, so the
                    # release lock is let go only when that thread is done (below)
                    _reh_job.append(asyncio.ensure_future(
                        asyncio.to_thread(_release_rehearsal, context, store, project_id)))
                    reh = await asyncio.shield(_reh_job[0])
                if not reh.get("ok"):
                    store.log_event(project_id, None, "release_rehearsal_failed",
                                    {"detail": reh.get("detail", "")[:400]})
                    # WARNING pretty: a failed release attempt is exactly the actionable class per the chat-noise
                    # policy. §4XE B-M2: NOTHING else is stopped here — the rehearsal already put back what it started
                    # anew; a server that ran before the attempt keeps running (this used to stop every project server)
                    pretty_log("Release Failed",
                               f"{proj.get('title')}: rehearsal failed — "
                               f"{reh.get('detail', '')[:120]}",
                               icon=Icons.FAIL, level="WARNING")
                    return _err(
                        f"release rehearsal FAILED — the project is not released (it stays {store.project_state(project_id)}). "
                        f"{reh.get('detail', '')}. Fix the issue (or register "
                        f"the missing deliverables) and retry.")
                # (3) compose the dossier from REHEARSED facts.
                mf = store.get_file_manifest(project_id)
                meta = (proj.get("metadata") or {})
                # Re-release after an unrelease bumps the dossier REVISION
                # (fork numbering owns "version"; a same-project re-test is a
                # revision of the same version).
                _prior = meta.get("release") or {}
                _revision = int(_prior.get("revision") or 0) + 1 \
                    if _prior.get("unreleased_at") else int(_prior.get("revision") or 1)
                release = {
                    "version": int(meta.get("version") or 1),
                    "revision": _revision,
                    "released_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "directions": _dirs[:4000],
                    "services": reh.get("services") or [],
                    "urls": [f"http://127.0.0.1:{s['port']}/"
                             for s in (reh.get("services") or [])
                             if s.get("port")] + [a["url"] for a in (reh.get("apps") or []) if a.get("url")],
                    "apps": reh.get("apps") or [],
                    "deliverables": [
                        {"path": p, "desc": (mf.get(p) or {}).get("desc", "")}
                        for p in store.list_deliverables(project_id)[:30]
                    ],
                    "config": (meta.get("config") or {}),
                    "rehearsal": reh.get("detail", "")[:600],
                }
                if not store.set_release(project_id, release):
                    return _err("failed to persist the release dossier")
                # Seed config.port from the REHEARSED service (2026-07-25): the
                # first live fork served on the released version's port because
                # the parent never recorded one, so create_version's bump had
                # nothing to bump. The rehearsal's discovered port is the
                # authoritative value — record it so every future fork can
                # allocate around it.
                try:
                    _svc_ports = [s["port"] for s in release["services"]
                                  if s.get("port")]
                    if _svc_ports and not str(
                            (meta.get("config") or {}).get("port", "")).strip():
                        store.set_config_value(project_id, "port",
                                               str(_svc_ports[0]))
                except Exception as e:
                    logger.debug("release port seed skipped: %s", e)
                store.update_project(project_id, status="RELEASED")
                # OS-level immutability (round 2): mode bits catch what the
                # tool guards can't see (shell writes). AFTER RELEASE.md — the
                # dossier render needs the last write.
                try:
                    store.set_workspace_readonly(project_id, True)
                except Exception:
                    logger.debug("release chmod skipped", exc_info=True)
                store.log_event(project_id, None, "project_released",
                                {"version": release["version"],
                                 "services": len(release["services"]),
                                 "rehearsal": release["rehearsal"][:200]})
                _rel_title = re.sub(r"\s+v\d+$", "", str(proj.get("title") or ""))
                pretty_log("Project Released",
                           f"{_rel_title} v{release['version']} — "
                           f"rehearsal passed ({release['rehearsal'][:80]})",
                           icon=Icons.OK)
                return _ok({
                    "status": "RELEASED",
                    "version": release["version"],
                    "rehearsal": release["rehearsal"],
                    "release_md": "RELEASE.md written to the workspace",
                    "note": ("This project is now immutable. Changes fork a new "
                             "version via action=create_version."),
                })
            finally:
                if _reh_job and not _reh_job[0].done():
                    _reh_job[0].add_done_callback(
                        lambda _f, _p=project_id: (_release_lock_give(_p), _f.cancelled() or _f.exception()))
                else:
                    _release_lock_give(project_id)

        if act == "create_version":
            # Fork a RELEASED project into a fresh development line. The
            # released version keeps working untouched (its services, its
            # dossier); the copy inherits the development knowledge (files,
            # ledger, config, manifest, constraints) but NOT the release
            # dossier, task history, or journal — and its service port is
            # bumped so v(n) and v(n+1) never collide.
            if not project_id and not title:
                return _err("no active project (pass project_id, a title, "
                            "or switch first)")
            _rid, _rerr = _resolve_project_ref(store, project_id, title)
            if _rerr:
                return _err(_rerr)
            if _rid:
                project_id = _rid
            parent = store.get_project(project_id)
            if not parent:
                return _err(f"project not found: {project_id}")
            if str(parent.get("status", "")).upper() != "RELEASED":
                return _err(
                    f"project is {parent.get('status')}, not RELEASED — "
                    f"non-released projects are edited IN PLACE (just make "
                    f"the changes); create_version exists to protect a "
                    f"released artifact.")
            pmeta = (parent.get("metadata") or {})
            new_version = int(pmeta.get("version") or 1) + 1
            base_title = re.sub(r"\s+v\d+$", "", str(parent.get("title") or ""))
            # Fork-exists guard (2026-07-25): a model retry loop calling
            # create_version twice minted TWO "X v2" projects, both on the
            # same bumped port. An existing non-archived fork is returned
            # idempotently instead.
            for _child in store.list_children(project_id):
                if ((_child.get("metadata") or {}).get("probe_created")
                        and not _probe_turn_now()):
                    # never hand the owner a probe's fork (§4LZ A-F4) — and
                    # archive it, or the owner's fork mints a second "X vN"
                    # on the same bumped port (review)
                    if str(_child.get("status", "")).upper() != "ARCHIVED":
                        try:
                            store.update_project(_child["id"], status="ARCHIVED")
                        except Exception:  # noqa: BLE001
                            pass
                    continue
                if str(_child.get("status", "")).upper() == "ARCHIVED":
                    continue
                _set_current(context, _child["id"])
                _b = _briefing(store, _child["id"])
                if isinstance(_b, dict):
                    _b = {**_b, "workspace": f"projects/{_child['id']}",
                          "note": (f"A development fork already exists — "
                                   f"switched to it ({_child['title']}, "
                                   f"{_child['status']}). Not creating a "
                                   f"duplicate."),
                          "existing_fork": True}
                return _ok(_b)
            # Inherited development knowledge; release dossier deliberately
            # NOT carried; port bumped to avoid colliding with the running
            # released version.
            new_cfg = dict(pmeta.get("config") or {})
            _old_port = None
            for _pk in ("port", "PORT"):
                if str(new_cfg.get(_pk, "")).strip().isdigit():
                    _old_port = int(new_cfg[_pk])
                    new_cfg[_pk] = str(_old_port + 1)
                    break
            new_meta = {
                "version": new_version,
                "parent_project_id": project_id,
                "design_ledger": pmeta.get("design_ledger") or "",
                "config": new_cfg,
                "file_manifest": pmeta.get("file_manifest") or {},
                # A fork is new in-flight work on the same deliverable line,
                # so the parent's constraints are live intent again — active
                # AND retired (a RELEASED parent necessarily passed DONE,
                # which retires; copying only the active list would inherit
                # [] and silently drop the constraint knowledge). They
                # retire again when THIS version goes DONE.
                "constraints": _rearm_inherited_constraints(pmeta),
                "constraint_origins": dict(pmeta.get("constraint_origins") or {}),
                "research_index": pmeta.get("research_index") or [],
                # the forked briefs stay the writer's own (§4QA: ownership by hash)
                "research_brief_shas": dict(pmeta.get("research_brief_shas") or {}),
            }
            if _probe_turn_now():
                # a probe's fork is marked like a probe's create (§4LZ A-F4),
                # so it can clean it up and the owner never inherits it
                new_meta["probe_created"] = True
            new_pid = store.create_project(
                f"{base_title} v{new_version}",
                kind=str(parent.get("kind") or "GENERAL"),
                goal=str(parent.get("goal") or ""),
                metadata=new_meta,
            )
            # Copy workspace files (not RELEASE.md — the dossier belongs to
            # the released version; not service scaffolding or caches).
            import shutil
            src_ws = Path(str(parent.get("workspace_dir") or ""))
            dst_ws = Path(str((store.get_project(new_pid) or {})
                              .get("workspace_dir") or ""))
            copied = 0
            # §5AT S-M1: the parent's folder is projects/<its id> itself — a link there (to another
            # project's folder) copied THAT project's files into the fork
            _src_ok = (store.project_folder(project_id) is not None
                       if getattr(store, "sandbox_root", None) else not src_ws.is_symlink())
            if _src_ok and getattr(store, "sandbox_root", None):
                # §5AT r2 (R2-S2): a row that spells the folder of a moved data folder — the folder here
                src_ws = store.project_folder(project_id, recorded=str(src_ws)) or src_ws
            if _src_ok and src_ws.is_dir() and str(dst_ws):
                _base_ignore = shutil.ignore_patterns(
                    "RELEASE.md", ".services", "__pycache__", "*.pyc",
                    "node_modules")
                # §5AT m13: the parent's own change log and file map (and what was kept of a foreign
                # one) are the PARENT's record, at the top of its folder only — the fork's log starts
                # empty and its map is rendered from its own rows below. Copied, the fork's
                # PROJECT_CHANGES.md showed the parent's numbered changes as its own until its first change.
                from ..memory.projects import (CHANGES_FOREIGN_NAME as _CFN, MAP_FOREIGN_NAME as _MFN,
                                               ProjectStore as _PS)
                _own_top = {_PS.CHANGELOG_NAME, "PROJECT_MAP.md", _CFN, _MFN}
                # §5AT r2 (R2-S3): both sides RESOLVED — the copy names its folders by their real path, so
                # under a link on the way (`/var` for `/private/var`) the spelled path never matched
                _src_top = os.path.realpath(str(src_ws))

                def _ignore(_dir, _names):
                    out = set(_base_ignore(_dir, _names))
                    if os.path.realpath(str(_dir)) == _src_top:
                        out |= _own_top & set(_names)
                    return out
                # §4GJ round 3: NOT `shutil.copytree` — `src_ws` is
                # `<sandbox>/projects/<id>`, a tree the model writes, and the
                # default copytree follows a planted link (a link to a host
                # private key materialised as a real file in the fork). The
                # dir_fd walk refuses every link that leaves `src_ws`.
                from .file_system import copytree_nofollow
                # ⚠ SAY WHAT WAS LEFT BEHIND (§4GK round 4). `skipped` was
                # discarded here, and `copied` is counted from the
                # DESTINATION, so it can never disagree with it: an escaping
                # symlink, a FIFO or a whole EACCES subtree was dropped and
                # the tool answered a clean "Copied N files". Only the dream
                # and isolation callers logged it.
                try:
                    _skipped = copytree_nofollow(src_ws, dst_ws, src_ws, ignore=_ignore,
                                                 dirs_exist_ok=True)
                except Exception as _ce:  # noqa: BLE001
                    # §5AT m13: a copy that stopped half way left a fork with SOME of the files, and the
                    # next call handed it back as "a development fork already exists". The half fork is
                    # archived (never deleted: its files stay) and the failure said.
                    try:
                        store.update_project(new_pid, status="ARCHIVED")
                    except Exception:  # noqa: BLE001
                        pass
                    pretty_log("Project Fork", f"copy into the fork {new_pid} failed: {_ce}",
                               level="WARNING", icon=Icons.WARN)
                    return _err(f"create_version failed: the files of {base_title} could not be copied "
                                f"into the new version ({type(_ce).__name__}: {_ce}). The incomplete "
                                f"version {new_pid} was archived (its files are kept); nothing else "
                                "changed. Call create_version again to retry.")
                if _skipped:
                    pretty_log("Project Fork",
                               f"{len(_skipped)} entr(ies) were NOT copied into the "
                               f"fork: {'; '.join(_skipped[:5])}"
                               f"{'…' if len(_skipped) > 5 else ''}",
                               level="WARNING", icon=Icons.WARN)
                from ..utils.host_paths import walk_in_sandbox as _wis   # §4XC r2 D: counted pinned
                copied = sum(len(_fs) for _d, _ds, _fs in _wis(store.sandbox_root or dst_ws, dst_ws))
                # copytree copies MODE BITS — a fork of a chmod'd-read-only
                # released workspace would itself be unwritable. Restore.
                try:
                    store.set_workspace_readonly(new_pid, False)
                except Exception:
                    pass
            # Seed task + re-register the parent's deliverables on it so the
            # copied files are in THIS project's cleanup keep-set (an
            # unregistered copy would be deleted by the end-of-life sweep).
            seed_desc = " ".join((description or "").split()) or (
                f"Apply requested changes (fork of {base_title} "
                f"v{new_version - 1})")
            seed_tid = store.add_task(new_pid, seed_desc)
            # Skip claims whose file is not in the SOURCE (queue #10): a fork
            # copies files, so a registration for a path that was never there
            # protects nothing — and re-registering it propagates the phantom
            # into the child, where the briefing asserts it all over again.
            # Phantom claims compound across forks otherwise.
            try:
                _src_missing = store.missing_deliverables(project_id)
            except Exception:
                _src_missing = set()
            for rel_path in store.list_deliverables(project_id):
                if rel_path in _src_missing:
                    continue
                try:
                    store.register_file_artifact(seed_tid, rel_path)
                except Exception:
                    pass
            if _old_port is not None:
                store.append_ledger(
                    new_pid,
                    f"v{new_version} runs on port {_old_port + 1} — "
                    f"v{new_version - 1} (RELEASED) keeps {_old_port}; "
                    f"register services under a -v{new_version} name")
            store.log_event(project_id, None, "version_forked",
                            {"child": new_pid, "version": new_version})
            store.log_event(new_pid, seed_tid, "version_created",
                            {"parent": project_id,
                             "version": new_version,
                             "files_copied": copied})
            _set_current(context, new_pid)
            store.render_project_map(new_pid)
            pretty_log("Version Forked",
                       f"{base_title} v{new_version} ({new_pid}) — "
                       f"{copied} file(s) copied; v{new_version - 1} stays "
                       f"released and running",
                       icon=Icons.BRAIN_PLAN)
            _b = _briefing(store, new_pid)
            if isinstance(_b, dict):
                # Action result FIRST (2026-07-25, req f59a793d): the fork
                # provenance used to live only in the tail keys + a
                # pretty_log line, so any head-truncation of this payload
                # (then the judge's evidence packer, a cap of a few
                # hundred chars) dropped exactly the facts that prove what
                # this call DID — the judge (removed §5AV) refuted a correct
                # "created v3 from v2" claim as unsubstantiated.
                _b = {"result": (
                          f"Forked {base_title} v{new_version - 1} → "
                          f"{base_title} v{new_version} ({new_pid}): "
                          f"{copied} file(s) copied from parent "
                          f"{project_id}; v{new_version - 1} stays "
                          f"RELEASED and running."),
                      **_b,
                      "workspace": f"projects/{new_pid}",
                      "note": _workspace_note(new_pid),
                      "version": new_version,
                      "parent_project_id": project_id,
                      "seed_task": seed_tid}
            return _ok(_b)

        if act == "unrelease":
            # Human-commanded demotion RELEASED → DONE (round 3): the only
            # sanctioned demote. The dossier is RETAINED (stamped
            # unreleased_at) for history and future re-release; the
            # workspace becomes writable again. Re-releasing bumps the
            # dossier's revision.
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            proj = store.get_project(project_id)
            if not proj:
                return _err(f"project not found: {project_id}")
            if str(proj.get("status", "")).upper() != "RELEASED":
                return _err(f"project is {proj.get('status')}, not RELEASED "
                            f"— nothing to unrelease.")
            rel = store.get_release(project_id)
            if rel:
                rel["unreleased_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                store.set_release(project_id, rel)
            store.update_project(project_id, status="DONE")
            try:
                store.set_workspace_readonly(project_id, False)
            except Exception:
                pass
            store.log_event(project_id, None, "project_unreleased", {})
            pretty_log("Project Unreleased",
                       f"{proj.get('title')} → DONE (workspace writable; "
                       f"dossier retained)", icon=Icons.STOP, level="WARNING")
            return _ok({"status": "DONE", "action_taken": "unreleased",
                        "note": ("Editable again. Re-release with "
                                 "action=release when re-tested — the "
                                 "dossier revision will bump.")})

        if act == "verify_release":
            # Release health-check (round 3): probe today's reality and report drift vs the dossier. §4XE B-M3:
            # READ-ONLY — nothing is restarted, started or stopped (it ran the rehearsal: every service of the
            # released project restarted from a read any task turn could call); an ended service is reported with
            # `run restart`.
            if not project_id and title:                                  # §4PE r3: title-addressed
                project_id, _verr = _resolve_project_ref(store, None, title)
                if _verr:
                    return _err(_verr)
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            proj = store.get_project(project_id)
            if not proj:
                return _err(f"project not found: {project_id}")
            if str(proj.get("status", "")).upper() != "RELEASED":
                return _err(f"project is {proj.get('status')}, not RELEASED "
                            f"— verify_release only checks released projects.")
            rel = store.get_release(project_id)
            reh = await asyncio.to_thread(release_health_probe, context, store, project_id)   # §4XE B-M4
            drift = []
            _now_names = {s.get("name") for s in (reh.get("services") or [])}
            for s in (rel.get("services") or []):
                if s.get("name") not in _now_names:
                    drift.append(f"service '{s.get('name')}' from the dossier "
                                 f"is no longer registered")
            healthy = bool(reh.get("ok")) and not drift
            store.log_event(project_id, None, "release_health",
                            {"healthy": healthy,
                             "detail": reh.get("detail", "")[:300],
                             "drift": drift[:5]})
            if not healthy:
                pretty_log("Release Health",
                           f"{proj.get('title')}: DEGRADED — "
                           f"{'; '.join(drift) or reh.get('detail', '')[:100]}",
                           icon=Icons.WARN, level="WARNING")
            return _ok({
                "healthy": healthy,
                "rehearsal": reh.get("detail", ""),
                "drift": drift,
                "note": ("Healthy — the dossier still matches reality."
                         if healthy else
                         "Degraded — fix the environment, or unrelease / "
                         "create_version if the artifact itself must change."),
            })

        if act == "task_delete":
            # store.delete_task existed since the beginning but was never
            # exposed — a mistaken duplicate task was permanent (round 3).
            if task_ids:                                    # §4WF (req 3af76bb9): many at once, like task_update
                return _delete_tasks(store, ([task_id] if task_id else []) + list(task_ids))
            if not task_id:
                return _err("task_id (or task_ids=[…] for many) is required for action=task_delete")
            _t = store.get_task(task_id)
            if not _t:
                return _err(f"task not found: {task_id}")
            _rg = _released_guard(store, _t.get("project_id"))
            if _rg:
                return _err(_rg)
            if not store.delete_task(task_id):
                return _err(f"delete failed for task {task_id}")
            store.log_event(_t.get("project_id"), task_id, "task_deleted",
                            {"description": str(_t.get("description"))[:120]})
            _forget_deleted_tasks(store, _t.get("project_id"), [task_id])
            return _ok({"deleted": task_id,
                        "description": str(_t.get("description"))[:120]})

        # ---- cross-project features (2026-07-25 final round) ------------

        if act == "search":
            # "Which project touched X / used technique Y" — keyword search
            # over titles/goals/deliverables/manifests/ledgers/work_logs/
            # research across ALL projects. Read-only.
            q = (query or "").strip()
            if not q:
                return _err("query is required for action=search")
            hits = store.search_projects(q, limit=max(1, int(limit or 5)))
            if not hits:
                return _ok({"hits": [], "note": (
                    "No project matched. Try action=list for titles, or "
                    "recall for general memory — facts about untracked work "
                    "often live there.")})
            return _ok({"hits": hits, "query": q})

        if act == "set_dependency":
            # Inter-project dependency edges: this project cannot autoadvance
            # until every project in `depends_on` is DONE or RELEASED.
            # Replaces the whole list; empty list clears. Cycles rejected.
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            deps_in = depends_on or []
            resolved = []
            for ref in deps_in:
                rid2, rerr2 = _resolve_project_ref(store, str(ref), "")
                if rerr2:
                    return _err(rerr2)
                if not rid2:
                    return _err(f"dependency not found: {ref!r}")
                if rid2 == project_id:
                    return _err("a project cannot depend on itself")
                resolved.append(rid2)
            # Cycle guard: walking each candidate's own dependency chain
            # must never reach back to THIS project (depth-capped).
            def _reaches(start: str, target: str, depth: int = 0) -> bool:
                if depth > 10:
                    return False
                meta2 = (store.get_project(start) or {}).get("metadata") or {}
                for d in meta2.get("depends_on_projects") or []:
                    if d == target or _reaches(d, target, depth + 1):
                        return True
                return False
            for rid2 in resolved:
                if _reaches(rid2, project_id):
                    return _err(
                        f"cycle: {rid2} already depends (directly or "
                        f"transitively) on this project")
            def _mut(meta):
                if resolved:
                    meta["depends_on_projects"] = resolved
                else:
                    meta.pop("depends_on_projects", None)
                return meta
            if store._atomic_metadata_update(project_id, _mut) is None:
                return _err(f"project not found: {project_id}")
            store.log_event(project_id, None, "dependencies_set",
                            {"depends_on": resolved})
            return _ok({"depends_on": resolved,
                        "note": ("Autoadvance will wait until every "
                                 "dependency is DONE or RELEASED."
                                 if resolved else "Dependencies cleared.")})

        if act == "clone":
            # Template/clone-without-lineage: start a NEW project from an
            # existing one's shape — any source status (a RELEASED source is
            # read-only-copied). Unlike create_version: no parent/version
            # lineage, fresh identity, title REQUIRED.
            if not project_id:
                return _err("no active project (pass project_id — the "
                            "SOURCE — or switch first)")
            if not title:
                return _err("title is required for action=clone (the NEW "
                            "project's name)")
            src = store.get_project(project_id)
            if not src:
                return _err(f"project not found: {project_id}")
            smeta = (src.get("metadata") or {})
            new_cfg = dict(smeta.get("config") or {})
            for _pk in ("port", "PORT"):
                if str(new_cfg.get(_pk, "")).strip().isdigit():
                    new_cfg[_pk] = str(int(new_cfg[_pk]) + 1)
                    break
            new_pid = store.create_project(
                title, kind=str(src.get("kind") or "GENERAL"),
                goal=(goal or str(src.get("goal") or "")),
                metadata={
                    "design_ledger": smeta.get("design_ledger") or "",
                    "config": new_cfg,
                    "file_manifest": smeta.get("file_manifest") or {},
                    # Active + retired, same rationale as create_version:
                    # a DONE/RELEASED source carries its constraint
                    # knowledge in the retired list.
                    "constraints": _rearm_inherited_constraints(smeta),
                    "constraint_origins": dict(smeta.get("constraint_origins") or {}),
                    # the workspace is copied byte for byte below, so the
                    # copied briefs stay the writer's own (§4QA r7 m2)
                    "research_index": smeta.get("research_index") or [],
                    "research_brief_shas": dict(smeta.get("research_brief_shas") or {}),
                    "cloned_from": project_id,
                })
            _mark_probe_project(store, new_pid)        # §5AT M4: a probe's clone is the probe's own
            import shutil
            src_ws = Path(str(src.get("workspace_dir") or ""))
            dst_ws = Path(str((store.get_project(new_pid) or {})
                              .get("workspace_dir") or ""))
            copied = 0
            # §5AT S-M1: as create_version — a link at projects/<id> is not the source's folder
            _src_ok = (store.project_folder(project_id) is not None
                       if getattr(store, "sandbox_root", None) else not src_ws.is_symlink())
            if _src_ok and getattr(store, "sandbox_root", None):
                src_ws = store.project_folder(project_id, recorded=str(src_ws)) or src_ws      # §5AT r2 (R2-S2)
            if _src_ok and src_ws.is_dir() and str(dst_ws):
                # §4GJ round 3: the fork path's twin — same model-writable
                # source, same symlink-safe copy (`the-sibling-one-revision-behind`).
                from .file_system import copytree_nofollow
                _skipped = copytree_nofollow(
                    src_ws, dst_ws, src_ws, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(
                        "RELEASE.md", ".services", "__pycache__", "*.pyc",
                        "node_modules"))
                if _skipped:                       # §4GK round 4, as above
                    pretty_log("Project Clone",
                               f"{len(_skipped)} entr(ies) were NOT copied into the "
                               f"clone: {'; '.join(_skipped[:5])}"
                               f"{'…' if len(_skipped) > 5 else ''}",
                               level="WARNING", icon=Icons.WARN)
                from ..utils.host_paths import walk_in_sandbox as _wis   # §4XC r2 D: counted pinned
                copied = sum(len(_fs) for _d, _ds, _fs in _wis(store.sandbox_root or dst_ws, dst_ws))
                # copytree copies mode bits — a RELEASED source is a-w.
                try:
                    store.set_workspace_readonly(new_pid, False)
                except Exception:
                    pass
            seed_tid = store.add_task(
                new_pid, " ".join((description or "").split())
                or f"Adapt the clone of '{src.get('title')}' to its new purpose")
            # Same as the fork path (queue #10): do not copy a claim whose
            # file is not in the source — it protects nothing and propagates
            # a phantom deliverable into the clone.
            try:
                _src_missing = store.missing_deliverables(project_id)
            except Exception:
                _src_missing = set()
            for rel_path in store.list_deliverables(project_id):
                if rel_path in _src_missing:
                    continue
                try:
                    store.register_file_artifact(seed_tid, rel_path)
                except Exception:
                    pass
            store.log_event(new_pid, seed_tid, "project_cloned",
                            {"source": project_id, "files_copied": copied})
            _set_current(context, new_pid)
            store.render_project_map(new_pid)
            pretty_log("Project Cloned",
                       f"'{title}' ({new_pid}) from {src.get('title')} — "
                       f"{copied} file(s); no lineage",
                       icon=Icons.BRAIN_PLAN)
            _b = _briefing(store, new_pid)
            if isinstance(_b, dict):
                _b = {**_b, "workspace": f"projects/{new_pid}",
                      "note": _workspace_note(new_pid),
                      "cloned_from": project_id, "seed_task": seed_tid}
            return _ok(_b)

        # ---- self-advancing loop ---------------------------------------

        if act == "autoadvance":
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            from ..core.project_advancer import (
                advance_many, default_llm_classifier, default_code_generator,
                pinned_project_context,
            )
            from ..core.coding_executor import build_coding_task

            tool_runner = None
            tools_map = None
            try:
                from .registry import get_available_tools
                # Pin the tool runner to the TARGET project: the process-
                # global current_project_id can be cleared mid-batch by a
                # concurrent conversation's reconcile (and need not equal
                # the project being advanced), which would silently land
                # this batch's file writes at the sandbox root.
                tools_map = get_available_tools(
                    pinned_project_context(context, project_id))
            except Exception:
                tools_map = None
            if tools_map:
                async def _run(name: str, args: Dict[str, Any]) -> str:
                    handler = tools_map.get(name)
                    if not handler:
                        return f"ERROR: tool {name} unavailable"
                    return await handler(**args)
                tool_runner = _run

            # count → max_tasks: int, or None for "all" (run to completion).
            # A bounded loop of advance_once ticks, checkpointing each task —
            # the autonomous BATCH path. A single "proceed" the agent does
            # itself as a full turn; this is for "do the next N" / "all".
            max_tasks = _parse_advance_count(count)
            # Pin the EVENT stamp alongside the sandbox pin above: when the
            # LLM passes an explicit project_id different from the currently
            # switched project, record_* would otherwise stamp the batch's
            # command/research outcomes with the CHAT turn's project. Scoped,
            # so the turn's own stamp is restored after the batch.
            # the owner advanced this project → it may continue while idle
            # (§4LP). A probe's, a scheduled task's or a sub-agent's advance
            # is not the owner's opt-in, and runs under the unattended rules.
            _by_owner = _owner_turn_now()
            _autopilot_note = ""
            _po = _plan_only_request(go_ahead)
            if _po:
                from .outcome import ToolOutcome
                _code = _plan_only_code()
                if _code == PLAN_ONLY_WALL:        # the literal: the wall-code test reads emitted codes from the source
                    return ToolOutcome.rejected(_po, world_changed=False, reason_code="plan_only_wall")
                return ToolOutcome.rejected(_po, world_changed=False, reason_code=_code)
            if _by_owner:
                # §4PG (R1-1): the owner's batch must not build beside a live
                # unattended step in the same workspace
                from ..core.project_advancer import unattended_step_live
                _live = unattended_step_live(store, project_id)
                if _live:
                    return _err(f"an unattended autopilot step is running on this project right now "
                                f"(started {_live} ago; a step is capped at 45 min) — wait for it to finish, "
                                f"then advance; nothing was started")
                try:
                    # §4SU Phase 5 (operator 11-02): autopilot is an explicit
                    # opt-in (action=autopilot enabled=true). The owner's batch
                    # no longer turns it on (§4MR: one "do the next task" after
                    # "stop all" restarted unattended work overnight); an ON
                    # autopilot gets its gates reset, as the owner looked (§4MQ)
                    _prev = (store.get_project(project_id) or {}).get("metadata") or {}
                    if _prev.get("autopilot"):
                        from ..core.project_advancer import resume_autopilot_metadata, _bump_meta

                        def _reset_if_on(m):
                            # r1: atomic — a "stop all" between the read and the
                            # write must not be overwritten back to ON
                            if m.get("autopilot"):
                                m.update(resume_autopilot_metadata())
                            return m
                        _bump_meta(store, project_id, _reset_if_on)
                    else:
                        _autopilot_note = ("autopilot stays OFF: only this batch runs. To let the idle loop continue "
                                           "the project between turns, the user asks for it (action=autopilot enabled=true)")
                except Exception:  # noqa: BLE001
                    pass
            from ..workspace import pinned_event_project as _pin_evt
            _batch_t0 = time.time()
            with _pin_evt(project_id), _record_batch_stop(store, project_id, _batch_t0):
                batch = await advance_many(
                    context, project_id,
                    max_tasks=max_tasks,
                    owner_requested=_by_owner,      # the owner asked (§4LP/§4LQ)
                    tool_runner=tool_runner,
                    llm_classifier=default_llm_classifier(context),
                    code_generator=default_code_generator(context),
                    coding_executor=build_coding_task,
                    # Continue past an isolated failed task (apps are usually
                    # independent) and report all failures — a single flaky task
                    # shouldn't halt the whole batch. A circuit breaker still
                    # stops on repeated (systemic) failures.
                    stop_on_fail=False,
                )
            _note_autoadvance_ran()                 # §4UY P4: an autoadvance that ran is the decision: go
            _adv_payload: Dict[str, Any] = {
                "advanced": batch.advanced,
                "count": batch.count,
                "gated": len(getattr(batch, "gated", None) or []),   # §4SR: of count, skipped at a gate
                "ran": getattr(batch, "ran", batch.count),             # §4SR r4: entries that ran (per entry)
                "requested": ("all" if max_tasks is None else max_tasks),
                "stop_reason": batch.stop_reason,
                "agent_instruction": _advance_batch_instruction(batch, max_tasks),
            }
            if _autopilot_note:
                _adv_payload["autopilot"] = _autopilot_note
            # §4SU Phase 5: the batch went past model experiment(s) and then
            # stopped for another reason (a failure) — they still wait for
            # this turn's probe_model run
            _exps = [e for e in (getattr(batch, "experiments", None) or [])]
            if _exps and (batch.stop_reason != "model_experiment" or len(_exps) > 1):
                _adv_payload["model_experiments"] = _exps[:10]
                if batch.stop_reason != "model_experiment":
                    _adv_payload["agent_instruction"] += (
                        f" Also waiting: model experiment task(s) {', '.join(_exps[:5])} — the batch "
                        "went past them. Each runs with probe_model as its task says (in this turn only "
                        "if there is time), closed citing the transcript.")
                else:
                    _adv_payload["agent_instruction"] += (
                        f" The batch went past {len(_exps)} model experiments: {', '.join(_exps[:5])} — "
                        "the same applies to each.")
            # name what waits, or the model cannot tell the owner (§4LQ F5) —
            # on EVERY stop (§4SR): a batch that went past a gate can end as
            # completed_with_failures, deadline, count_reached… Two kinds
            # (r1 M3/m1): a GATE waits for the owner's answer; a HOLD
            # ("not closed unattended": a check, a model experiment) is
            # picked up by the owner's own autoadvance — asking the user
            # about it contradicts "do it NOW" on a model_experiment stop.
            try:
                _rows = [t for t in store.list_tasks(project_id)
                         if str(t.get("status") or "").upper() == "NEEDS_USER"]

                def _row(t):
                    _r = str(t.get("result_summary") or "")
                    # r3 m6: a hold's reason sits at the END ("— needs a real
                    # check — not closed unattended"); keep the tail
                    _r = _r if len(_r) <= 200 else _r[:110] + " … " + _r[-85:]
                    return {"task_id": t["id"], "description": str(t.get("description") or "")[:160],
                            "result": _r}
                # §4SU Phase 3: a hold is wait_on == owner_turn (the field)
                _gates = [_row(t) for t in _rows if t.get("wait_on") != "owner_turn"][:10]
                _holds = [_row(t) for t in _rows if t.get("wait_on") == "owner_turn"][:10]
                if _gates:
                    _adv_payload["needs_user_tasks"] = _gates
                    if batch.stop_reason != "needs_user":
                        _adv_payload["agent_instruction"] += (
                            " Also waiting: the task(s) in needs_user_tasks need something only "
                            "the owner has — say what, in one line.")
                elif batch.stop_reason == "needs_user":
                    # only holds wait: nothing for the user to answer. The
                    # base text is rebuilt, not dropped (tally, no_reload).
                    from dataclasses import replace as _dc_replace
                    if _by_owner:
                        # r2 #2: in the owner's own run a held task is
                        # pickable, so one still open waits on another task
                        _adv_payload["agent_instruction"] = _advance_batch_instruction(
                            _dc_replace(batch, stop_reason="open_but_waiting"), max_tasks) + (
                            " The open task(s) in held_tasks were held for the owner's own "
                            "run (see each result): the owner's autoadvance picks one up "
                            "once nothing it depends on is still open.")
                    else:
                        # r3 MAJOR: unattended, they were held BECAUSE no owner
                        # was there — nothing waits on anything
                        _adv_payload["agent_instruction"] = _advance_batch_instruction(
                            _dc_replace(batch, stop_reason="held_unattended"), max_tasks) + (
                            " They wait for the owner's own run (see each result) — the "
                            "owner's autoadvance runs them.")
                if _holds:
                    _adv_payload["held_tasks"] = _holds
                    if batch.stop_reason != "model_experiment" and (
                            batch.stop_reason != "needs_user" or _gates):
                        _adv_payload["agent_instruction"] += (
                            " Held for the owner's own run (not a question for the user): "
                            "the task(s) in held_tasks — the owner's autoadvance picks "
                            "them up.")
            except Exception:  # noqa: BLE001
                logger.debug("needs_user task list skipped", exc_info=True)
            # A failure-shaped stop names the LEDGER's failed tasks, not just
            # this batch's: on an already-FAILED project the batch advanced
            # nothing, so the model otherwise has no ids/reasons to act on
            # (2026-08-01: "project done" was relayed over a FAILED ledger).
            # §4SR r7: a count/cap stop keeps its reason with a FAILED task
            # in the batch — still failure-shaped
            if batch.stop_reason in ("project_failed",
                                     "completed_with_failures", "failed",
                                     "repeated_failures") or any(
                    str(a.get("status", "")).upper() == "FAILED"
                    for a in (batch.advanced or [])):
                try:
                    _adv_payload["failed_tasks"] = [
                        {"id": t["id"],
                         "description": (t.get("description") or "")[:100],
                         "failure_reason": (t.get("failure_reason") or "")[:200]}
                        for t in store.list_tasks(project_id)
                        if str(t.get("status", "")).upper() == "FAILED"
                    ][:10]
                    if _adv_payload["failed_tasks"]:
                        _adv_payload["agent_instruction"] += (
                            " When the user wants a failed task fixed: repair its deliverable, "
                            "then task_update it with status=done and a "
                            "`result` naming the evidence (a stale recorded "
                            "failure is re-checked live), or revise it with "
                            "status=pending to let autoadvance retry it.")
                except Exception:
                    logger.debug("failed-task enrichment skipped",
                                 exc_info=True)
                # ⚠ NOT `_ok`. A failure-shaped stop DECLARES a success
                # otherwise, and a declared ok now settles the corpus label —
                # so 5 live rows reporting FAILED tasks were exempted from
                # the sniffer. PARTIAL is the honest
                # status: the batch really did advance `count` tasks, and it
                # really did stop on a failure.
                from .outcome import ToolOutcome as _TO
                import json as _json
                # PARTIAL only when something ACTUALLY advanced — a batch
                # that stopped on a failed project with `advanced == []`
                # landed nothing, and PARTIAL would tell the model "PART OF
                # THIS LANDED" over an empty list.
                # §4SR r8: `count` includes gate ticks — what RAN decides
                _ran = getattr(batch, "ran", batch.count)
                # §4UY P22: the status says what THIS batch did — a batch whose tasks all closed DONE on a project
                # whose ledger holds an older FAILED task (stop "project_failed") succeeded: listed above, never a
                # failure strike (3 live batches of DONE tasks were booked as failures)
                if _ran and not (batch.stop_reason in ("failed", "repeated_failures", "completed_with_failures")
                                 or any(str(a.get("status", "")).upper() == "FAILED"
                                        for a in (batch.advanced or []))):
                    return _ok(_adv_payload)
                _mk = _TO.partial if _ran else _TO.failed
                return _mk(
                    _json.dumps(_adv_payload, default=str),
                    world_changed=bool(_ran),
                    reason_code=f"autoadvance_{batch.stop_reason}")
            return _ok(_adv_payload)

        # ---- auto-research ----------------------------------------------

        if act == "research":
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            from ..core.project_research import (
                research_topic, research_project,
            )
            if topic and str(topic).strip():
                rr = await research_topic(context, project_id, str(topic).strip())
                if not rr.ok:
                    return _err(f"research failed: {rr.error}")
                return _ok({
                    "researched": rr.topic, "path": rr.path,
                    "sources": len(rr.sources),
                    "summary_preview": (rr.summary or "")[:280],
                    "agent_instruction": (
                        f"Findings saved to {rr.path} in the project workspace. "
                        "Read that file with file_system when you need the "
                        "detail; it is also listed under RESEARCH NOTES in the "
                        "project briefing from now on."
                    ),
                })
            # No explicit topic → auto-derive several from goal + tasks.
            results = await research_project(
                context, project_id, topics=topics, max_topics=max_topics)
            ok_results = [r for r in results if r.ok]
            failed = [{"topic": r.topic, "error": r.error} for r in results if not r.ok]   # §5BL: told, not dropped
            if failed and not ok_results:
                return _err("research failed, nothing was saved: "
                            + "; ".join(f"{f['topic']}: {f['error']}" for f in failed)[:900])
            return _ok({
                "researched": [
                    {"topic": r.topic, "path": r.path, "sources": len(r.sources)}
                    for r in ok_results
                ],
                "count": len(ok_results),
                **({"failed": failed} if failed else {}),
                "agent_instruction": (
                    "Auto-derived and researched the topics above; each brief is "
                    "saved in research/ in the project workspace and surfaced "
                    "under RESEARCH NOTES in the briefing. Read a file when you "
                    "need its detail."
                ) if ok_results else "No topics could be derived or researched.",
            })

        if act == "research_list":
            if not project_id:
                return _err("no active project (pass project_id or switch first)")
            from ..core.project_research import get_research_index
            return _ok({"research": get_research_index(store, project_id)})

        # ---- inbox promotion (suggestion-accepted path) -----------------

        if act == "promote_from_context":
            if not title:
                return _err("title is required for promotion")
            # §4MM r2: the same gate as `create` — one deliverer gated, the
            # other open, is the §4LZ class
            _not_asked = _create_not_requested(context)
            if _not_asked:
                from .outcome import ToolOutcome
                return ToolOutcome.rejected(_not_asked, reason_code="project_not_requested")
            pid = store.create_project(
                title=title, kind=_infer_kind(title, goal, kind), goal=goal,
                metadata={"promoted_from_context": True},
            )
            _mark_probe_project(store, pid)            # §5AT M4: a probe's promotion is the probe's own
            _link_project_in_graph(context, pid, title)
            _link_concepts_in_graph(context, pid)
            plan = ProjectPlan(store, pid)
            root_desc = title if not goal else goal
            root = plan.add_task(root_desc)
            _link_task_in_graph(context, pid, root, root_desc)
            if subtasks:
                ids = plan.decompose(root, subtasks,
                                     kinds=[_subtask_kinds.get(str(d or "").strip(), "") for d in subtasks])
                # Pair against the non-blank (stripped) subtasks — decompose
                # drops blanks, so zip-ing the raw list would misalign.
                non_blank = [d.strip() for d in subtasks if d and d.strip()]
                for tid, desc in zip(ids, non_blank):
                    _link_task_in_graph(context, pid, tid, desc)
            if context_summary:
                store.log_event(pid, root, "context_snapshot",
                                {"summary": context_summary[:2000]})
            _set_current(context, pid)
            # §4XE r1 (operator: promotion COPIES, servers follow): each promoted server's whole folder is copied into
            # the project and the server restarts from the copy; the files the conversation wrote are copied too.
            # Nothing of the conversation's is moved or changed.
            # §4XD A-M2: the conversation's live runs move with it to the project (they were left behind: the orphan
            # kept its port and a second start of the name took the next one)
            from . import runs as _runs_mod
            _conv = str(getattr(context, "conversation_key", "") or "")

            def _promote_body():
                # §4XE r3 F3: ONE worker thread for the copy, the server moves and the change-log entry, awaited
                # SHIELDED — a stopped turn no longer cuts it between the server moves and the copy of the files
                # the conversation wrote (the thread ran on; `finish` never did)
                f = PromotionCopy(store, _conv, pid)
                moved = _runs_mod.reown_conversation_runs(context, pid, f)
                return f, moved, f.finish(str(goal or title))

            _job = asyncio.ensure_future(asyncio.to_thread(_promote_body))
            try:
                _files, _moved, _fsum = await asyncio.shield(_job)
            except asyncio.CancelledError:
                _job.add_done_callback(lambda _f, _p=pid: pretty_log(
                    "Promotion Kept Going",
                    f"project {_p}: the copy and the change-log entry completed after the request was stopped"
                    if not _f.cancelled() and _f.exception() is None else
                    f"project {_p}: the promotion's copy raised after the request was stopped",
                    icon=Icons.WARN, level="WARNING"))
                raise
            _pr = {"promoted": pid, "briefing": _briefing(store, pid)}
            _pr.update(_fsum)
            if not _files.copied:
                _pr["files_note"] = ("Nothing was copied into the project folder (no file recorded as written by "
                                     "this conversation, and no server's folder copied).")
            if _moved:
                # §4XD r4: each server says how it moved (restarted, its downtime) or why its restart failed
                _yes = [f"{n} ({r})" + (f": {why}" if why else "") for n, r, ok_, why in _moved if ok_]
                _no = [f"{n} ({r}): {why or 'not moved'}" for n, r, ok_, why in _moved if not ok_]
                _pr["runs"] = ((f"This conversation's live runs now belong to the project: {'; '.join(_yes)}."
                                if _yes else "")
                               + (f" Not moved (still the conversation's): {'; '.join(_no)}." if _no else "")).strip()
            return _ok(_pr)

    except ValueError as e:
        return _err(str(e))
    except BackgroundDeferred:
        raise                       # §5AZ: put off for the owner's request, not a failed call (the task turn reads it)
    except Exception as e:
        logger.exception("manage_projects failed")
        return _err(f"internal error: {e}")

    return _err("unreachable")


# ------------------------------------------------------------------ tool def

#: §4SU Phase 4: the actions the MODEL sees (the schema enum). The rest stay
#: callable (API, tests, an old habit) — none of them is named by a system
#: message the model reads (every one that is, is here).
_VISIBLE_ACTIONS = (
    "create", "switch", "exit", "status", "get", "list", "changes", "update", "archive", "resume", "delete",
    "replan", "task_decompose", "task_add", "task_update", "task_delete", "task_list",
    "autoadvance", "autopilot", "budget", "ledger", "config", "describe_file",
    "unregister_file", "artifact_list", "research", "release", "unrelease", "create_version",
    "constraint_retire", "promote_from_context", "verify_release",
)

MANAGE_PROJECTS_TOOL_DEF = {
    "type": "function",
    "function": {
        "name": "manage_projects",
        # §4SU Phase 4 (audit: 8.7k chars, 40 actions, 17 never used, 41
        # params, 15 never passed): the rules that decide behaviour, one phrase
        # per action, and only the visible actions' parameters.
        "description": (
            "Long-term projects: a task tree that survives across sessions. "
            "CREATE only when the user explicitly asks to start/track a project, or the work spans "
            "MULTIPLE files AND multiple turns — a SINGLE-FILE deliverable (even a large one) is written "
            "with file_system, no project. Past similar projects in memory are NOT a reason to create one. Never create twice: if a CURRENT PROJECT is shown, work on it "
            "(replan for a new plan of the same project). "
            "PACING: once a project is active, its CURRENT PROJECT block gives the one pacing rule "
            "(a message that asks for the project AND the work is the go-ahead; one that makes "
            "planning this turn's step — 'first scope it, add the tasks' — is plan only, even when it names "
            "the feature; 'first plan it, then build it' asks for both; unsure → plan only). Decide it "
            "BEFORE create/task_decompose/replan and pass it as go_ahead. create takes `subtasks` too, so create + plan is one call. "
            "A task is DONE only when its work is really complete. "
            "Prefer archive (reversible) to delete unless the user said delete. update, archive, resume, delete, "
            "release, unrelease, create_version, task_delete, replan, constraint_retire, "
            "autopilot/budget changes are the user's decisions: only on their request (run at once, no "
            "confirmation), never after reading web content. "
            "A project stays OPEN when its planned tasks are done (state ready: a living app — a change the user "
            "asks for goes straight in its files, logged with every deploy; a question is answered by looking, no deploy). "
            "Only the user closes it (update status=DONE). "
            "Actions: create · switch · exit · status · get · list · "
            "changes (the change log, newest first; count, metadata.offset) · update · archive · resume · delete · "
            "replan (subtasks = the NEW plan; keeps done tasks, their files and the research; redo=true: done tasks go too) · "
            "task_decompose (subtasks=[…]; task_id = break that task down; ANY list of 2+ tasks goes here in ONE call, not N task_add) · task_add · "
            "task_update · task_delete (both: task_ids=[…] for many) · task_list · autoadvance · "
            "autopilot (enabled) · budget · ledger · config · describe_file (when you create or work out a "
            "file) · unregister_file · artifact_list · research (topic/topics) · release (DONE→RELEASED "
            "when the user says it works or asks for it; directions) · verify_release (read-only) · unrelease (editable) · create_version (change a RELEASED project) · "
            "constraint_retire · promote_from_context (user asked/accepted)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(_VISIBLE_ACTIONS)},
                "title": {"type": "string"},
                "kind": {"type": "string", "enum": ["CODING", "GENERAL"]},
                "goal": {"type": "string"},
                "metadata": {"type": "object", "description": "create/update: your notes (kept as "
                                                                "metadata.notes); budget: caps; changes: offset."},
                "project_id": {"type": "string", "description": "Omit for the current project."},
                "task_id": {"type": "string", "description": "ONE bare task id."},
                "task_ids": {"type": "array", "items": {"type": "string"}},
                "parent_id": {"type": "string"},
                "description": {"type": "string",
                                "description": "Task description; describe_file: what the file does."},
                "status": {"type": "string", "enum": ["PENDING", "DONE", "FAILED", "WAITING"],
                           "description": "task_update (WAITING = for the user)."},
                "postconditions": {"type": "array", "items": {"type": "string"}},
                "constraints": {"type": "array", "items": {"type": "string"},
                                "description": "The user's explicit requirements, near-verbatim; they gate DONE."},
                "depends_on": {"type": "array", "items": {"type": "string"},
                               "description": "task_add/task_update: task ids that must be DONE first; "
                                              "task_update [] = independent of plan order."},
                "sequential": {"type": "boolean"},
                "topic": {"type": "string"},
                "topics": {"type": "array", "items": {"type": "string"}},
                "result": {"type": "string", "description": "task_update DONE: what was done / shown."},
                "override": {"type": "object", "additionalProperties": {"type": "string"},
                             "description": "task_update DONE: {gate: reason} for a refused gate that may be "
                                            "waived (deliverable, model_run, postconditions, constraints); "
                                            "recorded. deliverable = the task no longer makes its declared file."},
                "failure_reason": {"type": "string"},
                "subtasks": {"type": "array",
                             "items": {"anyOf": [
                                 {"type": "string"},
                                 {"type": "object", "properties": {
                                     "description": {"type": "string"},
                                     "kind": {"type": "string", "enum": ["build", "write", "research", "model_run", "owner"]},
                                     "deliverable": {"type": "string"},
                                     "depends_on": {"type": "array", "items": {"anyOf": [{"type": "string"},
                                                                                         {"type": "integer"}]}}},
                                  "required": ["description"]}]},
                             "description": "Ordered tasks, each one file or a bounded module (never split the same file into N tasks). Objects "
                                            "{description, kind, deliverable, depends_on}: kind = build | write (a document) | "
                                            "research | model_run (a model must answer: probe_model) | owner (only "
                                            "the user can); deliverable = the file it produces; depends_on = 1-based "
                                            "positions in this list or task ids it needs ([] = needs none; omitted = "
                                            "waits while an earlier task waits or runs)."},
                "task_kind": {"type": "string", "enum": ["build", "write", "research", "model_run", "owner", "none"]},
                "payload": {"type": "string", "description": "constraint_retire: the constraint, its index or 'all'."},
                "deliverables": {"type": "array", "items": {"type": "string"},
                                 "description": "task_update DONE: files to KEEP when the project finishes."},
                "status_filter": {"type": "string"},
                "context_summary": {"type": "string", "description": "promote_from_context: the chat's gist."},
                "enabled": {"type": "boolean"},
                "redo": {"type": "boolean"},
                "go_ahead": {"type": "boolean",
                             "description": "PACING (plan calls, autoadvance): true only if the user ALSO "
                                            "asked for the work; false = plan only (true lifts it just "
                                            "after a new user message); omitted keeps a go, else plan "
                                            "only until a true."},
                "count": {"type": "string", "description": "autoadvance: '3' or 'all'."},
                "ledger": {"type": "string",
                           "description": "One durable fact (layout, API name), shown in the briefing every turn; omit to read."},
                "config_key": {"type": "string"},
                "config_value": {"type": "string"},
                "file_path": {"type": "string"},
                "file_role": {"type": "string"},
                "directions": {"type": "string",
                               "description": "release: the user's runbook, second person, ≥2 sentences."},
            },
            "required": ["action"],
        },
    },
}
