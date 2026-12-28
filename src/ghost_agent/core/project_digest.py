"""Start-of-turn digest of autonomous project progress.

Closes the user-facing half of the autonomy loop. Phase 2.95 (and the
``manage_projects`` / HTTP advance paths) advance projects in the
background, durably updating the project event log — but nothing told the
*user*. This builds a concise "while you were away" digest from the
project events since the last digest, flagging the items that now need
the user's input, and is surfaced as a header on the next chat turn.

Watermark-gated on the monotonic event id (clock-free), so each batch of
progress is shown exactly once; the first run baselines silently so no
historical backlog is dumped. Pure-ish + fail-safe: a digest failure must
never break a turn.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger("GhostAgent")

# Event types written by core.project_advancer.advance_once.
_ADVANCE_EVENTS = ("autoadvance_step",)
# §4SU Phase 1 r1 M3: a parent the close check refused at roll-up waits for the owner too
_NEEDS_USER_EVENTS = ("autoadvance_needs_user", "human_gate_triggered", "rollup_refused")
# Written by ProjectStore._maybe_rollup_project_status when task updates
# settle the whole project's status.
_ROLLUP_EVENTS = ("project_auto_rollup",)
# Milestones the operator should hear about (2026-07-25 review: all of
# these were invisible in "While you were away" — a failed autonomous
# build only surfaced if the whole project rolled FAILED, and nothing
# release/version-related ever surfaced).
_MILESTONE_EVENTS = ("project_released", "version_forked",
                     "release_rehearsal_failed",
                     "budget_exhausted", "project_reopened",
                     # §4MR: an unattended pause was only a push (held in
                     # quiet hours) and `status` — never in chat
                     "autopilot_paused")
_RELEVANT = frozenset(_ADVANCE_EVENTS + _NEEDS_USER_EVENTS + _ROLLUP_EVENTS
                      + _MILESTONE_EVENTS + ("autoadvance_failed",))

#: §5AZ: the types that say how ONE task ended. The newest of a task wins, so a task has one line however many steps
#: worked on it — and none for an end a later run of the owner's own replaced
_TASK_OUTCOMES = frozenset(_ADVANCE_EVENTS + _NEEDS_USER_EVENTS + ("autoadvance_failed",))

# Human phrasings for the milestone lines, keyed by event type.
_MILESTONE_PHRASES = {
    "project_released": "was RELEASED (v{version})",
    "version_forked": "forked a new development version",
    "release_rehearsal_failed": "FAILED its release rehearsal",
    "budget_exhausted": "exhausted its step budget",
    "project_reopened": "was reopened ({reason})",
    "autopilot_paused": "PAUSED its autopilot — {reason} (say 'resume autopilot' to continue)",
}

# DONE/FAILED project lists grow without bound, and only the most recently
# updated few can hold events newer than the watermark — cap the terminal
# scan (``list_projects`` orders by ``updated_at DESC``).
_RECENT_TERMINAL_LIMIT = 10


@dataclass
class DigestResult:
    advanced: int = 0
    projects_touched: int = 0
    needs_user: List[Tuple[str, str]] = field(default_factory=list)  # (project_title, task_desc[ — what it needs])
    done: List[Tuple[str, str, str]] = field(default_factory=list)  # §5AZ (project_title, task_desc, project id)
    failed: List[Tuple[str, str, str]] = field(default_factory=list)  # §5AZ (…, task_desc — cause, project id)
    ended_ids: List[str] = field(default_factory=list)  # §5AZ the project ids of ``finished``, in its order
    finished: List[Tuple[str, str]] = field(default_factory=list)  # (project_title, new_status)
    milestones: List[str] = field(default_factory=list)  # rendered lines
    new_event_id: int = 0

    @property
    def has_content(self) -> bool:
        return (self.advanced > 0 or bool(self.needs_user)
                or bool(self.finished) or bool(self.milestones) or bool(self.failed))


def summarize_since(store, last_event_id: int, *, per_project_limit: int = 50,
                    baseline_paused: bool = False) -> DigestResult:
    """Scan projects' events newer than ``last_event_id`` and tally
    autonomous progress. The scan covers NEEDS_USER and recent DONE/FAILED
    projects alongside ACTIVE ones: the advancer's tick rolls the project's
    status in the same batch that logs its digest-worthy events, so an
    ACTIVE-only scan hid exactly the batch where the user's input became
    needed (§5AZ: PAUSED and BLOCKED too — a project the owner paused while
    a step ran keeps that step's outcome). ``new_event_id`` advances past every event scanned (so the next
    call doesn't re-show them), even types we don't surface. ``baseline_paused``
    (`needs_baseline`): what PAUSED and BLOCKED projects hold so far is
    passed over in silence."""
    res = DigestResult(new_event_id=int(last_event_id))
    candidates: List[dict] = []
    for status, cap in (("ACTIVE", None), ("NEEDS_USER", None),
                        ("PAUSED", None), ("BLOCKED", None),
                        ("DONE", _RECENT_TERMINAL_LIMIT),
                        ("FAILED", _RECENT_TERMINAL_LIMIT),
                        # RELEASED joined 2026-07-25: version_forked logs on
                        # the RELEASED parent, so an ACTIVE-only scan could
                        # never surface it.
                        ("RELEASED", _RECENT_TERMINAL_LIMIT)):
        try:
            projs = store.list_projects(status) or []
        except Exception as e:
            logger.debug("digest list_projects(%s) failed: %s", status, e)
            continue
        if baseline_paused and status in ("PAUSED", "BLOCKED"):
            for p in projs:
                last = store.list_events(p.get("id"), limit=1)
                res.new_event_id = max([res.new_event_id, *(int(e.get("id") or 0) for e in last)])
            continue
        candidates.extend(projs if cap is None else projs[:cap])
    touched = set()
    _told: set = set()                           # (project, task) whose newest outcome was read
    _reopened: List[Tuple[tuple, str]] = []      # ((project, task), line)
    finished_pids = set()
    for p in candidates:
        pid = p.get("id")
        title = str(p.get("title") or pid or "project")[:40]
        # §4MM: a project a probe created is a test fixture, not the agent's work
        _probe_project = bool((p.get("metadata") or {}).get("probe_created"))
        try:
            # §4PG (R3-3): everything since the watermark, newest first — a
            # window of the newest 50 dropped an overnight run's failure and
            # moved the watermark past it; r3: paged, so >500 events since
            # the watermark are still all seen
            events = []
            _before = None
            for _page in range(20):
                _chunk = store.list_events(pid, limit=500, since_id=int(last_event_id), before_id=_before)
                events.extend(_chunk)
                if len(_chunk) < 500:
                    break
                _before = int(_chunk[-1].get("id") or 0)
        except TypeError:
            events = store.list_events(pid, limit=per_project_limit)
        except Exception:
            continue
        def _task_line(ev, limit: int = 160) -> str:
            """The task's text, and — for an end that has one — its cause or what it needs."""
            pl = ev.get("payload") or {}
            desc = str(pl.get("description") or "")
            if not desc and ev.get("task_id"):
                try:
                    desc = str((store.get_task(ev["task_id"]) or {}).get("description") or "")
                except Exception:  # noqa: BLE001
                    desc = ""
            desc = " ".join((desc or "(task)").split())[:80]
            why = "" if ev.get("type") in _ADVANCE_EVENTS else " ".join(str(pl.get("reason") or "").split())
            return desc + (f" — {why[:limit]}{'…' if len(why) > limit else ''}" if why else "")

        def _done_now(ev) -> bool:
            """The event's task has closed DONE since."""
            try:
                return bool(ev.get("task_id")) and (store.get_task(ev["task_id"]) or {}).get("status") == "DONE"
            except Exception:  # noqa: BLE001
                return False

        for ev in events:
            try:
                eid = int(ev.get("id") or 0)
            except Exception:
                eid = 0
            if eid <= last_event_id:
                continue
            res.new_event_id = max(res.new_event_id, eid)
            etype = ev.get("type")
            if etype not in _RELEVANT:
                continue
            _tk = (pid, ev.get("task_id")) if ev.get("task_id") and etype in _TASK_OUTCOMES else None
            if _tk is not None:
                if _tk in _told:
                    continue                     # §5AZ: an older end of a task already read (events are newest first)
                _told.add(_tk)
            if _probe_project or (ev.get("payload") or {}).get("origin") in ("probe", "owner"):
                continue                         # a probe's side effect (§4MM) or the owner's own turn (§4PF): nothing shown
            if etype in _ADVANCE_EVENTS:
                if (ev.get("payload") or {}).get("owner_requested"):
                    continue                     # the owner's own run, not "on my own" (§4LP)
                touched.add(pid)
                res.advanced += 1
                res.done.append((title, _task_line(ev), pid))
            elif etype == "autoadvance_failed":
                if _done_now(ev):
                    continue                     # it was done after all (the owner's run, or by hand)
                touched.add(pid)
                res.failed.append((title, _task_line(ev, 300), pid))
            elif etype in _ROLLUP_EVENTS:
                # Only terminal rollups are digest-worthy; a NEEDS_USER
                # rollup already surfaces via its needs-user event.
                # ONE line per project — the FINAL state. Events arrive
                # newest-first (list_events ORDER BY id DESC), so the first
                # terminal rollup seen is the state the project ended in;
                # a project that FAILED mid-batch and then recovered to DONE
                # used to show BOTH ("→ DONE" and "→ FAILED" for the same
                # project, observed live req 92a968fc 2026-07-25).
                new_status = str(
                    (ev.get("payload") or {}).get("new_status") or ""
                ).upper()
                # §4UM: READY = every planned task done, the project stays open
                if new_status in ("DONE", "FAILED", "READY") \
                        and pid not in finished_pids:
                    finished_pids.add(pid)
                    touched.add(pid)
                    res.finished.append((title, new_status))
                    res.ended_ids.append(pid)
            elif etype in _MILESTONE_EVENTS:
                touched.add(pid)
                payload = ev.get("payload") or {}
                try:
                    phrase = _MILESTONE_PHRASES[etype].format(
                        version=payload.get("version", "?"),
                        reason=str(payload.get("reason") or "new work")[:60],
                    )
                except Exception:
                    phrase = etype.replace("_", " ")
                if etype == "project_reopened":
                    _reopened.append(((pid, ev.get("task_id")), f"[{title}] {phrase}"))
                    continue
                res.milestones.append(f"[{title}] {phrase}")
            else:  # needs-user
                if _done_now(ev):
                    continue                     # §4SU Phase 1 r7: it no longer waits for the owner
                touched.add(pid)                 # r8: after the skip — a hidden row touches nothing
                res.needs_user.append((title, _task_line(ev, 300)))
    # §5AZ: "reopened (new task added)" beside that same task's own line says one thing twice
    res.milestones.extend(line for key, line in _reopened if key not in _told)
    res.projects_touched = len(touched)
    return res


def render_digest(res: DigestResult, *, max_needs_user: int = 10) -> str:
    """Render the digest as a short markdown header. Empty when there's
    nothing new worth surfacing. §5AZ: one line per project for what got
    done, one per task that failed or waits for the owner."""
    if not res.has_content:
        return ""
    lines = [
        (f"**While you were away** — I advanced {res.advanced} task(s) "
         f"on {len({p for _, _, p in res.done}) or res.projects_touched} project(s) on my own.") if res.advanced
        else "**While you were away** — project updates:"      # never "advanced 0" (§4LP)
    ]
    by_project: dict = {}
    for title, desc, pid in reversed(res.done):                # oldest first: the order it was done in
        by_project.setdefault(pid, (title, []))[1].append(desc)
    ids = res.ended_ids or [""] * len(res.finished)
    ended = dict(zip(ids, (st for _, st in res.finished)))
    _all_done = "all planned work done (stays open for changes)"
    if by_project:
        lines.append("Done:")
        for pid, (title, descs) in by_project.items():
            more = f"; and {len(descs) - 5} more" if len(descs) > 5 else ""
            lines.append(f"  - [{title}] " + "; ".join(descs[-5:]) + more
                         + (f" → {_all_done}" if ended.get(pid) == "READY" else ""))

    def _section(head: str, rows) -> None:
        lines.append(head)
        lines.extend(f"  - [{title}] {desc}" for title, desc in rows[:max_needs_user])
        if len(rows) > max_needs_user:
            lines.append(f"  - …and {len(rows) - max_needs_user} more")
    if res.failed:
        _section(f"{len(res.failed)} task(s) FAILED:", [(t, d) for t, d, _ in res.failed])
    # a project whose end is already in a line above is not said again
    told = {p for _, _, p in res.failed}
    rest = [(t, _all_done if st == "READY" else st) for p, (t, st) in zip(ids, res.finished)
            if not (st == "READY" and p in by_project) and not (st == "FAILED" and p in told)]
    if rest:
        lines.append(f"{len(rest)} project(s) finished their planned work or stopped:")
        lines.extend(f"  - [{t}] → {st}" for t, st in rest[:max_needs_user])
        if len(rest) > max_needs_user:
            lines.append(f"  - …and {len(rest) - max_needs_user} more")
    if res.milestones:
        lines.append("Milestones:")
        lines.extend(f"  - {m}" for m in res.milestones[:4])
        if len(res.milestones) > 4:
            lines.append(f"  - …and {len(res.milestones) - 4} more")
    if res.needs_user:
        _section(f"{len(res.needs_user)} now need your input:", res.needs_user)
    lines.append("(Ask me, or run `manage_projects action=status`, for details.)")
    return "\n".join(lines)


def load_watermark(path) -> Optional[int]:
    """Return the saved last-seen event id, or ``None`` when the file is
    absent (first run) so the caller can baseline silently."""
    try:
        p = Path(path)
        if not p.exists():
            return None
        return int(json.loads(p.read_text()).get("last_event_id", 0))
    except Exception:
        return None


#: written with the watermark: what the scan covers (2: PAUSED and BLOCKED projects too)
_SCAN = 2


def needs_baseline(path) -> bool:
    """§5AZ: the saved watermark is from a version that never read PAUSED and BLOCKED projects — their old events
    are not news of the owner's absence."""
    try:
        return Path(path).exists() and int(json.loads(Path(path).read_text()).get("scan") or 0) < _SCAN
    except Exception:  # noqa: BLE001
        return False


def save_watermark(path, last_event_id: int) -> None:
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"last_event_id": int(last_event_id), "scan": _SCAN}))
        os.replace(tmp, p)
    except Exception as e:
        logger.debug("digest watermark save failed: %s", e)


__all__ = [
    "DigestResult",
    "summarize_since",
    "render_digest",
    "load_watermark",
    "needs_baseline",
    "save_watermark",
]
