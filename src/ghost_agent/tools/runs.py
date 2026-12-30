"""§4SX Phase C: the `run` tool — everything that keeps running, anywhere (UNIFIED_DESIGN §3.2/§4,
docs/reference/labs/PHASE_C.md).

It IS the advertised tool for anything that keeps running (since the Phase D5 switch: `RUN_TOOL_DEFINITION` is in
the registry's TOOL_DEFINITIONS). `manage_services` / `jobs` are no longer advertised; a model that remembers them
is mapped here by the aliases at the end of this module.

Where a run lives decides who runs it — no third launcher (design C1):

* ``server`` @ ``workspace`` → the services supervisor (same lease, token, project scoping);
* ``job``    @ ``workspace`` → the jobs supervisor's ``start_detached`` (same script, TTL, cap);
* ``job`` @ ``lab_<id>/<member>`` → the labs host's detached job (``exec detach``), wrapped in
  ``timeout --foreground`` (45 min, the workspace job TTL — design r1 M4);
* ``server`` @ ``lab_<id>/<member>`` → the same detached job with NO time limit of its own (§4UD G1): it
  runs until `run stop` or until its lab goes (the lab's own expiry bounds it); it gets ``$PORT``;
* ``app`` → Phase D (kept machines, ``/keep``; design r1 M1).

The run registry (``memory/run_registry.py``) is a host-side POINTER; every state shown is probed from
the backend at the time it is shown.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import logging
import os
import re
import shlex
import time
from typing import Any, Dict, Optional, Tuple

from ..utils.logging import Icons, pretty_log
from .outcome import OutcomeStatus, ToolOutcome

logger = logging.getLogger("GhostAgent")

ACTIONS = ("start", "status", "logs", "stop", "restart", "collect", "url")
LIFETIMES = ("job", "server", "app")
#: §4SX D5: the actions that only READ — open on a status question, never a mutation, never a dropped change
READ_ACTIONS = frozenset({"status", "logs", "url", "collect"})
_NAME_RE = re.compile(r"^[a-z][a-z0-9-]{0,30}$")
_LAB_WHERE_RE = re.compile(r"^(lab_[0-9a-f]{8})/([a-z][a-z0-9-]{0,30})$")
#: a lab JOB is killed after this (the workspace job TTL, design r1 M4). A lab SERVER has no limit of its own
LAB_JOB_TTL_S = 2700
#: §4UD F3: how long a just-started lab server gets before its port is asked ONCE
LAB_SERVER_SETTLE_S = 1.5
#: §4UD F4: in the owner's all-owners view a CONVERSATION's workspace server older than this carries its age and how
#: to stop it. Text only: nothing automatic ends an owner's server (a sweep by age stopped servers in use — removed).
OLD_CONV_SERVER_S = 24 * 3600
_RUN_ID_RE = re.compile(r"^run_[0-9a-f]{8}$")
LOG_LINES_DEFAULT = 60
LOG_LINES_MAX = 400
OUT_CAP = 6 * 1024
#: states a run cannot leave (stop/restart/logs report them instead of acting)
_ENDED = frozenset({"stopped", "exited", "failed", "lost", "replaced", "expired"})
#: one start at a time per (owner, name) (review r1 M4)
_START_LOCKS: Dict[Tuple[str, str], asyncio.Lock] = {}


def _stop_asked() -> bool:
    """The user's stop for this call (§4RZ) — read INSIDE the shielded start (r4 minor 2): the
    shield keeps a started backend step whole, but nothing may START after the user said stop."""
    try:
        from ..utils import tool_stop
        return tool_stop.requested()
    except Exception:  # noqa: BLE001
        return False


def is_read_call(args: Any) -> bool:
    """True for a `run` call that only reads (by its action)."""
    if isinstance(args, str):
        try:
            import json as _json
            args = _json.loads(args, strict=False)
        except ValueError:
            return False
    return isinstance(args, dict) and str(args.get("action") or "").strip().lower() in READ_ACTIONS


_NOT_STARTED = "RUN: not started — stopped by the user before it began."


async def _svc_undo(svc, key: str) -> bool:
    """Stop a service a start/restart could not record; True only when it is verifiably gone or dead
    (r4: `svc.stop` returns a failure — it does not raise — when the process survives TERM+KILL)."""
    try:
        await asyncio.to_thread(svc.stop, key)
        e = {x.get("key"): x for x in await asyncio.to_thread(svc.list_entries)}.get(key)
        return e is None or await asyncio.to_thread(svc._entry_state, e) is False
    except Exception:  # noqa: BLE001
        return False


def _start_lock(owner: str, name: str) -> asyncio.Lock:
    lk = _START_LOCKS.get((owner, name))
    if lk is None:
        lk = _START_LOCKS[(owner, name)] = asyncio.Lock()
    return lk


def _out(text: str, status: OutcomeStatus, *, changed: Optional[bool], code: str = None) -> ToolOutcome:
    # §4XD r1 M2: EVERY answered result (nothing ran: not found / already ended / already running) carries the one
    # head a stored row is read by (`outcome_heuristics.run_ran_nothing`) — here, the one constructor, not per site
    if code is not None and RUN_REASON_CLASS.get(code) == "answered" and not str(text).startswith(_ANSWER_HEAD):
        text = f"{_ANSWER_HEAD}: {text}"
    return ToolOutcome(text, status=status, reason_code=code, world_changed=changed)


#: §4XD A-M4: EVERY reason code a `run` result carries → its class, ONE table (a test enumerates every code in this
#: module and fails on one missing here). The class decides the status:
#:   answered    — the call truthfully answered (nothing by that name here, it already ended, it is already
#:                 running): OK, nothing changed; a turn that ends on it is not a failed turn
#:   refused     — the arguments or the route are wrong / the action cannot be done to that run: REJECTED
#:   wall        — who may act (outcome.WHO_MAY_ACT_REASONS): REJECTED
#:   failed      — the backend did not do it: FAILED
#:   unresolved  — no verdict yet (still running, no answer to the check): UNRESOLVED
#:   no_answer   — a host/sandbox that did not answer: FAILED before anything was sent, UNRESOLVED after
RUN_REASON_CLASS: Dict[str, str] = {
    "run_unknown": "answered", "run_ended": "answered", "run_exists": "answered",
    "run_bad_request": "refused", "run_name_required": "refused", "run_no_owner": "refused",
    "run_app_via_keep": "refused", "run_app_staged": "refused", "run_alias_refused": "refused",
    "labs_unconfigured": "refused", "run_shell_blocked": "refused", "run_released_blocked": "refused",
    "run_youtube_blocked": "refused", "run_daemon_blocked": "refused", "run_supervisor_files_blocked": "refused", "run_agent_port": "refused",
    "run_stopped_by_user": "refused", "run_replaced": "refused", "run_name_taken": "refused",
    "run_being_moved": "refused",
    "run_not_restartable": "refused", "run_all_unsupported": "refused",
    "run_not_allowed": "wall",
    "run_start_failed": "failed", "run_stop_failed": "failed", "run_restart_failed": "failed",
    "run_registry_unavailable": "failed", "run_internal": "failed", "run_job_failed": "failed",
    "run_app_not_up": "failed", "sandbox_unavailable": "failed", "egress_unavailable": "failed",
    "run_service_failed": "failed",
    "run_still_running": "unresolved", "run_unverified": "unresolved", "run_exit_unknown": "unresolved",
    "run_not_listening_yet": "unresolved",
    "run_unreachable": "no_answer", "run_no_answer": "no_answer",
}
#: the statuses each class may carry (the enumeration test checks every constant-status site against it)
RUN_CLASS_STATUSES = {
    "answered": {OutcomeStatus.OK}, "refused": {OutcomeStatus.REJECTED}, "wall": {OutcomeStatus.REJECTED},
    "failed": {OutcomeStatus.FAILED}, "unresolved": {OutcomeStatus.UNRESOLVED},
    "no_answer": {OutcomeStatus.FAILED, OutcomeStatus.UNRESOLVED},
}
#: the head of an answered result (never `RUN ERROR`: a stored row is graded from its head)
_ANSWER_HEAD = "RUN NOTE"
#: §4XD r1 M2: the codes of a result that RAN NOTHING — OK, but never a run, a check or evidence
#: (`outcome_heuristics.run_ran_nothing` is the one reader every consumer asks)
RUN_NOTHING_RAN_CODES = frozenset(c for c, k in RUN_REASON_CLASS.items() if k == "answered")


def _refuse(text: str, code: str = "run_bad_request") -> ToolOutcome:
    """A result that did not do what was asked: REJECTED — unless its code's class is ``answered`` (§4XD A-M4: a
    read that truthfully finds nothing, a stop of a run that already ended, a start of one already running), which
    is an OK answer that changed nothing. An unknown code fails closed as a refusal."""
    if RUN_REASON_CLASS.get(code) == "answered":
        return _out(f"{_ANSWER_HEAD}: {text}", OutcomeStatus.OK, changed=False, code=code)
    return _out(f"RUN ERROR: {text}", OutcomeStatus.REJECTED, changed=False, code=code)


def _cap(text: str) -> str:
    text = text or ""
    return text if len(text) <= OUT_CAP else f"[… {len(text) - OUT_CAP} chars cut …]\n" + text[-OUT_CAP:]


def services_key_half(owner: str) -> Optional[str]:
    """The services registry's ``<project>`` key half for a run owner (design r1 H3): a project owner
    is its id; a conversation owner is ``c-<sha1[:12]>`` (the registry only takes safe ids — a bare
    name would let one conversation's `web` replace another's, or a legacy one)."""
    kind, _, ident = str(owner or "").partition(":")
    if not ident:
        return None
    if kind == "project":
        return ident if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", ident) else None
    if kind == "conversation":
        return "c-" + hashlib.sha1(ident.encode("utf-8")).hexdigest()[:12]
    return None


def _project_of(owner: str) -> Optional[str]:
    kind, _, ident = str(owner or "").partition(":")
    return ident if kind == "project" and ident else None


def _caller(context) -> Tuple[Optional[str], str, str]:
    """(origin, owner, refusal) — the lab tool's rule: members and replays are refused."""
    from .labs import _caller as _lab_caller
    origin, owner, refusal = _lab_caller(context)
    if refusal:
        return None, "", "runs are the owner's — not available on this channel"
    return origin, owner, ""


def _supervisors(context):
    sm = getattr(context, "sandbox_manager", None)
    svc = jobs = None
    try:
        from ..sandbox.services import get_service_supervisor
        svc = get_service_supervisor(sm) if sm is not None else None
    except Exception:  # noqa: BLE001
        svc = None
    try:
        from ..sandbox.jobs import get_job_supervisor
        jobs = get_job_supervisor(sm) if sm is not None else None
    except Exception:  # noqa: BLE001
        jobs = None
    return svc, jobs


# ------------------------------------------------------------------ probes

async def _probe(context, row: Dict[str, Any], origin: str) -> Tuple[str, str, Dict[str, Any]]:
    """(state, note, detail) of a run, asked of its backend now. ``detail`` carries backend data
    (exit_code, output_tail, port) for the caller."""
    be, ref = row["backend"], row["backend_ref"]
    svc, jobs = _supervisors(context)
    if be == "services":
        if svc is None:
            return "unknown", "the sandbox is not running", {}
        ents = {e.get("key"): e for e in await asyncio.to_thread(svc.list_entries)}
        e = ents.get(ref)
        if e is None:
            return "lost", "its service row is gone (stopped outside `run`)", {}
        if e.get("moving") and callable(getattr(svc, "is_moving", None)) and svc.is_moving(ref):
            # §4XE r3 F1: stopped for a promotion's copy, between its stop and its start under the project — the
            # run row is left as it is (unknown never writes a state)
            return "unknown", "it is being moved to a project — try again shortly", {"port": e.get("port"),
                                                                                    "moving": True}
        if row["backend_token"] and str(e.get("token") or "") != row["backend_token"]:
            return "replaced", "another start reused the name (manage_services?)", {"port": e.get("port")}
        alive = await asyncio.to_thread(svc._entry_state, e)
        if alive is True:
            pend = _listen_pending(row)
            if pend is not None and e.get("port"):
                # §4XD r3 M2b: started alive but not listening — one TCP check until its port answers
                if await asyncio.to_thread(svc._port_listening, e.get("port")):
                    return "running", "", {"port": e.get("port"), "listen_ok": True}
                return "running", _not_listening_note(row, e.get("port"), pend), \
                    {"port": e.get("port"), "not_listening": True}
            return "running", "", {"port": e.get("port")}
        if alive is None:
            return "unknown", "the sandbox did not answer the probe", {"port": e.get("port")}
        return "exited", await asyncio.to_thread(_dead_service_note, svc, e), {"port": e.get("port")}
    if be == "jobs":
        if jobs is None:
            return "unknown", "the sandbox is not running", {}
        await asyncio.to_thread(jobs.reap)
        e = next((x for x in await asyncio.to_thread(jobs.list_entries) if x.get("id") == ref), None)
        if e is None:
            return "lost", "its job row is gone", {}
        st = str(e.get("state") or "")
        code = e.get("exit_code")
        mapped = {"running": "running", "done": "exited", "expired": "expired",
                  "cancelled": "stopped", "lost": "lost"}.get(st, "unknown")
        return mapped, (f"exit {code}" if code is not None else ""), {"exit_code": code}
    if be == "labs_job":
        from .labs import LabsNoAnswer, LabsUnreachable, _call
        lab_id, _, job_id = ref.partition("/")
        try:
            st, body = await _call(context, "GET", f"/v1/labs/{lab_id}/jobs/{job_id}", origin=origin,
                                   params={"tail_bytes": OUT_CAP})
        except (LabsUnreachable, LabsNoAnswer) as e:
            return "unknown", f"the labs host did not answer ({e})", {}
        body = body if isinstance(body, dict) else {}
        if st == 404 and body.get("error") == "unknown_lab":
            from .labs import lab_on_other_host
            other = await lab_on_other_host(context, lab_id, origin)
            if other:                                            # review 11-05 M3: not ours to call destroyed
                from .labs import other_host_phrase
                return "unknown", f"its lab was made on {other_host_phrase(other)}", {}
            # ``gone``: the STATUS CODE said the lab is gone (§4UD F11) — `logs`/`collect` read this, never the note
            return "lost", "its lab was destroyed", {"gone": "lab"}           # design r1 L1
        if st == 404 and body.get("error") == "unknown_job":
            return "lost", "the lab no longer knows the job", {}  # review r1 minor 3
        if st == 403 and body.get("error") == "owner_only":
            # §4UD F12 (r2): the host refuses a job's answer (it carries the output) on a KEPT lab to a caller
            # that may not touch it. ``refused``: `logs`/`collect` answer with the kept rule, never an empty OK
            return "unknown", "its lab is kept (production): its jobs are read by the owner", {"refused": "owner_only"}
        if st == 409 and body.get("error") == "not_ready":
            # §5BK: a paused member keeps its jobs — not lost, only not readable now
            return "unknown", ("its machine is paused or not answering, so its state cannot be read now; the run is NOT "
                               "lost (`lab member op=unpause` wakes a paused machine)"), {}
        if st >= 300:
            return "unknown", f"labs host answered {st} {body.get('error') or ''}".strip(), {}
        state = str(body.get("state") or "")
        _tail = body.get("output_tail") or ""
        detail = {"exit_code": body.get("exit_code"), "output_tail": _tail,
                  # §4UD F11: was the tail cut, and where the whole log is (a host from before the fields: the
                  # tail filling the cap says it was cut; the path is the host's fixed one)
                  "output_truncated": (bool(body["output_truncated"]) if "output_truncated" in body
                                       else len(str(_tail).encode("utf-8", "replace")) >= OUT_CAP),
                  "log_path": str(body.get("log_path") or f"/var/log/lab/jobs/{job_id}.log")}
        if state == "running":
            return "running", "", detail
        if body.get("killed"):
            return "stopped", "killed", detail
        if state == "exited":
            code = body.get("exit_code")
            return "exited", (f"exit {code}" if code is not None else ""), detail
        return "lost", "the lab lost track of it", detail
    if be == "labs_app":
        return await _probe_app(context, row, origin)
    return "unknown", f"unknown backend {be}", {}


#: §4XD r1 minor 6: one status call's memo — the supervisor's `dead_entries()` is read ONCE per status (it was read
#: per dead row: each read checks every row's process)
_STATUS_MEMO: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar("runs_status_memo", default=None)


def _dead_reasons(svc) -> Dict[str, str]:
    """``{key: reason}`` from the supervisor's `dead_entries()` — once per status call (the memo), else read now."""
    memo = _STATUS_MEMO.get()
    if memo is not None and "dead" in memo:
        return memo["dead"]
    out: Dict[str, str] = {}
    dead = getattr(svc, "dead_entries", None)
    if callable(dead):
        for d in dead() or []:
            if isinstance(d, dict) and d.get("key") and d.get("reason"):
                out[str(d["key"])] = str(d["reason"])[:160]
    if memo is not None:
        memo["dead"] = out
    return out


def _dead_service_note(svc, entry) -> str:
    """Why a service row's process is gone (§4XD, operator: a server ended by a sandbox REBUILD stays visible with
    that reason): the supervisor's own reason when it has one (`dead_entries`), else a container-generation
    mismatch = the sandbox was rebuilt, else "its process is not running". Never raises."""
    try:
        why = _dead_reasons(svc).get(str(entry.get("key") or ""))
        if why:
            return why
        stamped = str(entry.get("container_id") or "")
        gen = svc._container_generation()
        if stamped and gen and stamped != gen:
            return SANDBOX_REBUILT_NOTE
    except Exception:  # noqa: BLE001
        pass
    return "its process is not running"


#: the end reason of a server whose process went with a rebuilt sandbox container
SANDBOX_REBUILT_NOTE = "the sandbox was rebuilt — its process went with the old container"


#: a kept app's host state → the run state (§4SX D3 r1 H4: none of these END the row while its lab lives)
_APP_STATE = {"up": "running", "starting": "running", "restarting": "running", "stopped": "app_stopped",
              "crashloop": "crashloop", "staged": "staged"}


async def _app_serving(context, owner: str, lineage: str, app: str, origin: str) -> Tuple[str, Dict[str, Any]]:
    """("ok"|"none"|"unknown:<why>", {serving: detail-or-None, staged: [lab ids]}) — the owner's kept labs that
    carry this (lineage, app); the SERVING one is the version whose app is mounted (design r1 M6: resolved at probe
    time, so a switch/rollback never needs the row repointed)."""
    from .labs import LabsNoAnswer, LabsUnreachable, _call
    try:
        st, body = await _call(context, "GET", "/v1/labs", origin=origin, params={"owner": owner})
        if st != 200 or not isinstance(body, dict):
            return f"unknown:labs host answered {st}", {}
        serving, staged = None, []
        for lab in body.get("labs") or []:
            if not isinstance(lab, dict) or str(lab.get("lifetime") or "") != "kept":
                continue
            if lab.get("lineage") and str(lab.get("lineage")) != lineage:
                continue
            st2, det = await _call(context, "GET", f"/v1/labs/{lab.get('lab_id')}", origin=origin)
            if st2 != 200 or not isinstance(det, dict):
                if st2 == 404:
                    continue
                return f"unknown:labs host answered {st2} for {lab.get('lab_id')}", {}
            a = det.get("app") if isinstance(det.get("app"), dict) else {}
            if str(a.get("name") or "") != app or str(a.get("lineage") or lineage) != lineage:
                continue
            if a.get("mounted"):
                serving = dict(det, app=a)
            else:
                staged.append(str(det.get("lab_id")))
    except (LabsUnreachable, LabsNoAnswer) as e:
        return f"unknown:the labs host did not answer ({e})", {}
    if serving is None and not staged:
        return "none", {}
    return "ok", {"serving": serving, "staged": staged}


async def _probe_app(context, row, origin) -> Tuple[str, str, Dict[str, Any]]:
    lineage, _, app = str(row["backend_ref"]).partition("/")
    how, found = await _app_serving(context, row["owner"], lineage, app, origin)
    if how.startswith("unknown:"):
        return "unknown", how.split(":", 1)[1], {}
    if how == "none":
        return "lost", "its kept lab was destroyed", {}
    srv = found.get("serving")
    staged = found.get("staged") or []
    if srv is None:
        return "staged", (f"no version serves; a second version is left staged in {', '.join(staged)} — it can no longer be "
                          "switched in: keep and deploy the app again, then `lab destroy` the staged lab"), {"staged": staged}
    a = srv["app"]
    state = _APP_STATE.get(str(a.get("state") or ""), "unknown")
    bits = []
    if a.get("last_error") and str(a.get("state") or "") != "up":      # code r1 #9: a `restarting` app's error too
        bits.append(str(a.get("last_error"))[:160])
    if a.get("stopped_by_owner") and state == "app_stopped":
        bits.append("stopped by the owner")
    if staged:
        bits.append(f"a second version is left staged in {', '.join(staged)} (it can no longer be switched "
                    "in: `lab destroy` it)")
    # §4UL: a TCP app (a kept database) has a host:port `address` instead of an https url
    detail = {"lab_id": srv.get("lab_id"), "url": a.get("url") or "", "address": a.get("address") or "",
              "port": a.get("port"),
              "member": a.get("member"), "restarts": a.get("restarts"), "app_state": a.get("state"),
              "last_error": a.get("last_error"), "stopped_by_owner": bool(a.get("stopped_by_owner")),
              "staged": staged}
    return state, "; ".join(bits), detail


def _leaf_started(leaf: str, row) -> bool:
    """True when the build running as ``leaf`` started this run. §4XL L1: a task turn's leaf id is new per ATTEMPT
    (``ptask-<task>-a<hex>``), so a later attempt of the SAME task is the same build: it may stop the job its
    earlier attempt left detached (the stable id allowed that; nothing else stops such a job before it expires)."""
    mine = (_row_leaf(row), _row_started_leaf(row))
    if leaf in mine:
        return True
    base = leaf.rsplit("-a", 1)[0]
    return leaf.startswith("ptask-") and any(str(x).startswith("ptask-") and str(x).rsplit("-a", 1)[0] == base
                                             for x in mine if x)


async def _app_op(context, reg, row, origin, op: str) -> ToolOutcome:
    """`run start|stop|restart` of an `app` run = POST /app/{op} on the SERVING lab (owner-only host-side; a probe
    only on its own probe lab)."""
    from .labs import LabsNoAnswer, LabsUnreachable, _call
    state, note, detail = await _probe(context, row, origin)
    if state == "unknown":
        return _out(f"RUN ERROR: could not find {row['name']!r}'s serving lab — {note}.", OutcomeStatus.UNRESOLVED,
                    changed=False, code="run_unreachable")
    if state in _ENDED:
        reg.set_state(row["run_id"], state, note)
        _app_gone(context, row, state)                    # §4XL L6: this path probes without `_probed`
        return _refuse(f"{row['name']!r} is {state} ({note}) — keep a lab again to bring it back",
                       "run_ended" if op == "stop" else "run_not_restartable")
    if state == "staged":
        return _refuse(f"{row['name']!r}: {note}", "run_app_staged")
    lab_id = detail["lab_id"]
    try:
        st, body = await _call(context, "POST", f"/v1/labs/{lab_id}/app/{op}", origin=origin, timeout=120)
    except LabsUnreachable as e:
        return _out(f"RUN ERROR (labs_unreachable): the labs host did not answer ({e}) — nothing was changed; "
                    "try again later.", OutcomeStatus.FAILED, changed=False, code="run_unreachable")   # code r1 #12
    except LabsNoAnswer as e:
        return _out(f"RUN ERROR (no_answer): the labs host did not answer the {op} ({e}) — `run status "
                    f"name={row['name']}` shows what happened.", OutcomeStatus.UNRESOLVED, changed=None,
                    code="run_no_answer")
    body = body if isinstance(body, dict) else {}
    if st == 403:
        return _refuse(f"{op} of the app {row['name']!r} is the owner's ({body.get('message') or 'owner_only'})",
                       "run_not_allowed")
    if st >= 300:
        return _out(f"RUN ERROR: the labs host refused the {op} ({st} {body.get('error')}: "
                    f"{str(body.get('message') or '')[:200]}).", OutcomeStatus.FAILED, changed=False,
                    code="run_stop_failed" if op == "stop" else "run_start_failed")
    a = body.get("app") if isinstance(body.get("app"), dict) else {}
    new = _APP_STATE.get(str(a.get("state") or ""), "unknown")
    probe = body.get("probe") if isinstance(body.get("probe"), dict) else {}
    reg.set_state(row["run_id"], new if new != "unknown" else state, f"{op} by {origin}")
    pretty_log("Run App", f"{row['name']} {op} on {lab_id} → {a.get('state')} by {origin}", icon=Icons.STOP)
    ok = (new == "app_stopped") if op == "stop" else (new == "running" and probe.get("ok") is not False)
    url = a.get("url") or detail.get("url") or ""
    if not url and (a.get("address") or detail.get("address")):
        url = f"TCP {a.get('address') or detail.get('address')}"
    return _out(("" if ok else "RUN ERROR (app_not_up): ") + f"[run {row['name']} app {op}] {a.get('state') or '?'}"
                + (f" — {url}" if url and op != "stop" else "")
                + ("" if ok else f" — the check did not pass: "
                   f"{str(probe.get('why') or a.get('last_error') or probe or '')[:200]}"),
                OutcomeStatus.OK if ok else OutcomeStatus.FAILED, changed=True,
                code=None if ok else "run_app_not_up")


#: §4XD r3 M2b: how long a running server may stay not-listening before its status says to look and act
LISTEN_PENDING_BOUND_S = 600


def _listen_pending(row) -> Optional[float]:
    """When a live server row was started (or restarted) alive but not listening on its port — None when it is not
    marked (or the mark is unreadable)."""
    try:
        v = _meta(row).get("listen_pending_since")
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _not_listening_note(row, port, since: float) -> str:
    age = max(0, int(time.time() - since))
    if age >= LISTEN_PENDING_BOUND_S:
        return (f"still not listening on :{port} after {age // 60} min — `run logs name={row['name']}`, then fix it "
                f"or `run stop` it")
    return f"NOT listening on :{port} yet ({age} s)"


async def _probed(context, reg, row, origin) -> Tuple[str, str, Dict[str, Any]]:
    state, note, detail = await _probe(context, row, origin)
    if detail.get("listen_ok"):
        reg.set_meta(row["run_id"], listen_pending_since=None)     # §4XD r3 M2b: its port answers now
    if state != "unknown":
        reg.set_state(row["run_id"], state, note)
        _app_gone(context, row, state)
    _keep_app_address(reg, row, detail)
    return state, note, detail


def _app_gone(context, row, state: str) -> None:
    """§4XL L6: an `app` run the labs host answered "lost" for (no kept lab of that app is left) — the project's
    "Live at <url>" record goes with it. The one place both probes of an app run pass (`_probed`, the down
    sweep). Never raises."""
    try:
        owner = str(row.get("owner") or "")
        if state != "lost" or row.get("backend") != "labs_app" or not owner.startswith("project:"):
            return
        clear = getattr(getattr(context, "project_store", None), "clear_live", None)
        if callable(clear) and clear(owner[len("project:"):], lab_id=str(row.get("place") or "")):
            pretty_log("Runs", f"kept app {row.get('name')} of {owner} is gone from the labs host — its "
                               "\"Live at\" record was removed", icon=Icons.SANDBOX_BOX)
    except Exception:  # noqa: BLE001
        logger.warning("live record not cleared for %s", row.get("run_id"), exc_info=True)


def _keep_app_address(reg, row, detail) -> None:
    """§4XD minor: an `app` run's tailnet address (or a kept database's host:port) as last probed, kept on the row —
    `status all=true` reads local records only and showed none."""
    try:
        if row.get("backend") != "labs_app" or not (detail.get("url") or detail.get("address")):
            return
        m = _meta(row)
        url, addr = str(detail.get("url") or ""), str(detail.get("address") or "")
        if m.get("url") != url or m.get("address") != addr:
            reg.set_meta(row["run_id"], url=url or None, address=addr or None)
    except Exception:  # noqa: BLE001
        logger.debug("app address not kept", exc_info=True)


def _meta(row) -> Dict[str, Any]:
    from ..memory.run_registry import RunRegistry
    return RunRegistry.meta_of(row)


def _launch_meta(entry) -> Dict[str, Any]:
    """§4XD r1 M1: how the services supervisor launched the run — workdir and the portless opt-out — kept on the run
    row for a restart after the service row is gone. Never its COMMAND (r2 m2: the registry is sandbox-writable;
    the command that runs again is rebuilt from the run's own `command`, the one the guards check)."""
    e = entry or {}
    return {"svc_workdir": e.get("workdir") or None, "svc_portless": bool(e.get("portless")) or None}


def _relaunch_args(row) -> Tuple[str, Any, Dict[str, Any]]:
    """§4XD r1 M1 / r2 m2: ``(command, port, kwargs)`` to start a gone service row's server again — REBUILT from the
    run's own command (as asked — what the shell guard checks), on its granted port: a hardcoded port that differs
    is rewritten to it (the supervisor rewrote it so at the start; re-sending the literal with the new port bound
    the old one). The original ask goes with it (`_asked`), as the supervisor's own restart keeps it."""
    from ..sandbox.services import extract_command_port, substitute_command_port
    m = _meta(row)
    port = 0 if m.get("svc_portless") else row["port"]
    asked = str(row["command"] or "")
    lit = extract_command_port(asked)
    cmd = asked
    if lit is not None and port and int(lit) != int(port):
        cmd = substitute_command_port(asked, lit, port)
    kw: Dict[str, Any] = {"_asked": (asked, lit)} if asked else {}
    if m.get("svc_workdir"):
        kw["workdir"] = m["svc_workdir"]
    return cmd, port, kw


def _line(row, state, note, detail) -> str:
    port = detail.get("port") or row.get("port")
    bits = [f"{row['name']}", row["lifetime"], row["place"], state + (f" ({note})" if note else "")]
    if detail.get("url"):
        bits.append(str(detail["url"]))               # an `app` run's stable address
    elif detail.get("address"):
        bits.append(f"TCP {detail['address']}")       # §4UL: a kept database
    elif port:
        bits.append(f":{port}")
    return "  " + "  ".join(bits) + f"  [{row['run_id']}]"



# ------------------------------------------------------------------ the tool

_FAILED_HEAD = "RUN ERROR"
_UNRESOLVED_HEAD = "RUN UNRESOLVED"
#: the collect head — the same pattern the stored grader reads (outcome_heuristics._RUN_COLLECT_RE; pinned equal)
_COLLECT_HEAD_RE = re.compile(r"\[run [a-z][a-z0-9-]{0,30} (?!logs\b|app\b)([a-z_]+)[^\]\n]*\]\s*\nEXIT CODE: (-?\d+|none)\b")


def _headed(out):
    """review r7: ONE head rule for every `run` result, applied where it leaves the tool (`tool_run`, and the
    aliases' `_with_hint`) — `RUN ERROR` heads a result exactly when its status is FAILED/REJECTED. A stored row
    is re-graded from its text alone, and the pass-through refusals (`LAB ERROR (…)`, `SANDBOX EGRESS BLOCKED`,
    a failed restart's "The old server…") and the UNRESOLVED `RUN ERROR (no_answer)` results each read wrong
    there. A collect keeps its own head (`[run x exited …]` + `EXIT CODE:` decides it)."""
    if not isinstance(out, ToolOutcome):
        return out
    text = str(out)
    failed = out.status in (OutcomeStatus.FAILED, OutcomeStatus.REJECTED)
    if failed and not (text.startswith(_FAILED_HEAD) or _COLLECT_HEAD_RE.match(text)):
        # ON the first line (review r8 M1: a head line of its own became every failure's "error line" — the
        # digest and the task state named "RUN ERROR — not done:" ×3 and lost each reason)
        text = f"{_FAILED_HEAD} — {text}"
    elif not failed and text.startswith(_FAILED_HEAD):
        text = _UNRESOLVED_HEAD + text[len(_FAILED_HEAD):]
    elif (out.status is OutcomeStatus.UNRESOLVED and not text.startswith(_UNRESOLVED_HEAD)
          and not _COLLECT_HEAD_RE.match(text)):
        # review r9: every UNRESOLVED result says so in its head too ("stop sent, but the backend did not answer
        # the check", "no result yet", …) — a stored row has only its text, and each shape read as a success
        text = f"{_UNRESOLVED_HEAD} — {text}"
    else:
        return out
    return ToolOutcome(text, status=out.status, world_changed=out.world_changed, reason_code=out.reason_code,
                       declared=out.declared, call_args=out.call_args, duration_s=out.duration_s)


async def tool_run(context=None, action: str = None, name: str = None, command: str = None,
                   where: str = None, lifetime: str = None, port=None, lines=None, **kwargs) -> ToolOutcome:
    return _headed(await _tool_run(context, action, name, command, where, lifetime, port, lines, **kwargs))


_JOB_ID_RE = re.compile(r"job-[0-9a-f]{6,16}")


def _job_refs(context, job_id: str) -> set:
    """Every id a background job is known by: the one given plus, for a REGISTRY id, its sandbox id — the id its run
    row is filed under (`backend_ref`). Review 11-05 r15 M1: the run-row ownership walls matched the sandbox id only,
    so project B stopped/collected project A's job by its registry id (what `run status` prints)."""
    out = {str(job_id or "")}
    try:
        from ..core.jobs import get_job_registry
        j = get_job_registry(context).get(str(job_id or ""))
        sid = str(((j.meta or {}) if j is not None else {}).get("sandbox_job_id") or "")
        if sid:
            out.add(sid)
    except Exception:  # noqa: BLE001
        logger.debug("job refs of %s not read", job_id, exc_info=True)
    return out


async def _job_by_id(context, action: str, job_id: str) -> ToolOutcome:
    """`run status|collect|stop name=<job id>` (and a bare `run collect`, owner-less turns only) on a background job
    with no run row of this caller, under the jobs tool's own rules (§4NS: the owner's turn, or the job's starter /
    its wake).

    Review 11-05 r14: ONE record decides — the jobs registry's row, found by EITHER id (`_resolve_job`: the registry
    id `run status` prints, or the sandbox id the promotion banner quotes) and judged by its OWN status (the landing
    already normalised the exit code: `… | head` SIGPIPE is DONE, exit≠0 is FAILED, expired/lost are FAILED). The r11–r13
    layers read the supervisor (one id namespace only) and parsed the result text (a command could print the line)."""
    from ..core.jobs import STATUS_DONE, STATUS_RUNNING, get_job_registry
    from .delegate import _resolve_job, _sync_sandbox_jobs, job_visible_to_caller, tool_jobs
    if not job_id:
        return await tool_jobs(action="collect", context=context)
    if action == "stop" and _leaf_meta().get("leaf"):
        # r13 m4: a build stops only the runs IT started — a job with no run row is not one of them
        return _refuse(f"{job_id} was not started by this build — a build reads it, never stops it", "run_not_allowed")
    try:
        reg = get_job_registry(context)
        await asyncio.to_thread(_sync_sandbox_jobs, reg, context)
        job = _resolve_job(reg, job_id)
    except Exception:  # noqa: BLE001
        logger.debug("job %s not resolved", job_id, exc_info=True)
        job = None
    if job is None:
        return _refuse(f"no background job {job_id} (finished jobs are kept for a while only)", "run_unknown")
    if not job_visible_to_caller(job):
        return _refuse(f"job {job_id} was started by another request — it is not yours to read or stop",
                       "run_not_allowed")
    if action == "status":
        sid = str((job.meta or {}).get("sandbox_job_id") or "")
        return _out(f"[job {job.id}{f' (sandbox {sid})' if sid and sid != job.id else ''} {job.status}]: "
                    f"{str(job.label or '')[:80]}"
                    + (" — still running; collect it when it has ended" if job.status == STATUS_RUNNING else
                       f" — `run collect name={job_id}` reads its result"), OutcomeStatus.OK, changed=False)
    out = await tool_jobs(action={"stop": "cancel"}.get(action, action), job_id=job_id, context=context)
    if action == "stop":
        # review r2: a cancel stamps no report, so the reaper never ends the job's run row — end it here
        try:
            _, _jobs = _supervisors(context)
            sid = str((job.meta or {}).get("sandbox_job_id") or job_id)
            _e = await asyncio.to_thread(_jobs.get, sid) if _jobs is not None else None
            if _e:
                await asyncio.to_thread(end_landed_job_runs, context, [_e])
        except Exception:  # noqa: BLE001
            logger.debug("stop by id: run row not ended", exc_info=True)
        return out
    if getattr(out, "status", None) is not OutcomeStatus.OK:
        return out
    now = reg.get(job.id) or job
    if now.status == STATUS_RUNNING:
        return ToolOutcome(str(out), status=OutcomeStatus.UNRESOLVED, world_changed=False,
                           reason_code="run_still_running")
    if now.status != STATUS_DONE:
        # failed, cancelled (r15 m2: the owned collect books anything but a clean exit as failed), or unknown
        return ToolOutcome(str(out), status=OutcomeStatus.FAILED, world_changed=False, reason_code="run_job_failed")
    return out


async def _tool_run(context=None, action: str = None, name: str = None, command: str = None,
                    where: str = None, lifetime: str = None, port=None, lines=None, **kwargs) -> ToolOutcome:
    action = str(action or "").strip().lower()
    if action not in ACTIONS:
        return _refuse(f"unknown action {action!r}. Valid: {', '.join(ACTIONS)}.")
    origin, owner, refusal = _caller(context)
    if refusal:
        return _refuse(refusal, "run_not_allowed")
    _jn = str(name or "").strip()
    from .labs import _truthy
    _all = _truthy(kwargs.get("all"))
    if _all and action not in ("status", "stop"):
        # §4XD minor: `all` was silently ignored on every other action
        return _refuse(f"`all=true` works with `status` (every conversation's and project's runs) and `stop` (every "
                       f"live run of THIS conversation/project) only — `run {action}` takes one run by `name`",
                       "run_all_unsupported")
    _by_id = bool(_RUN_ID_RE.match(_jn)) and action != "start"
    if _all or _by_id:
        # §4UD F4 / §4XD A-M3: what reaches ACROSS conversations and projects (`status all=true`, a run id) and the
        # stop of everything here — the owner's own turn only (a member is refused above; an autopilot build, a
        # probe and scheduled work are refused here)
        if not _owner_turn(origin):
            return _refuse("`all=true` and a run id (`run_…`) are the owner's own turn only — reach a run of this "
                           "conversation/project by its name", "run_not_allowed")
        from ..memory.run_registry import registry_for as _rf
        _reg = _rf(context)
        if _reg is None:
            return _out("RUN ERROR: the run registry is unavailable — nothing was read or changed.",
                        OutcomeStatus.FAILED, changed=False, code="run_registry_unavailable")
        if _all and action == "status":
            return _status_all(_reg, context)
        if _all:
            return await _stop_all_here(context, _reg, owner, origin)
        return await _by_run_id(context, _reg, owner, origin, action, _jn, lines)
    if not owner:
        # review: a job's wake turn and a scheduled task run with no project and no conversation — they still read,
        # collect and cancel the workspace jobs THEY may reach (the jobs tool's own §4NS rule: the owner's turn, or
        # the job's starter / its wake), as `run status/collect/stop name=<job id>`
        from ..memory.run_registry import registry_for as _rf0
        _reg0 = _rf0(context)
        if action == "status" and not _jn:
            from .delegate import tool_jobs
            _jobs = await tool_jobs(action="status", context=context)
            _apps = await apps_elsewhere_line(context, _reg0, "", origin)
            return ToolOutcome(f"{_jobs}{_apps}", status=getattr(_jobs, "status", OutcomeStatus.OK),
                               reason_code=getattr(_jobs, "reason_code", None), world_changed=False) if _apps else _jobs
        if _reg0 is not None:
            _app = await _app_elsewhere(context, _reg0, "", origin, action, _jn)
            if _app is not None:
                return _app
        if (action == "collect" and not _jn) or (action in ("status", "collect", "stop") and _JOB_ID_RE.fullmatch(_jn)):
            return await _job_by_id(context, action, _jn)
        return _refuse("this request has no project and no conversation — runs are filed under one. A background "
                       "job's own result: `run collect name=<job id>`; a project's runs: switch to the project "
                       "first (manage_projects action=switch).", "run_no_owner")
    from ..memory.run_registry import registry_for
    reg = registry_for(context)
    if reg is None:
        return _out("RUN ERROR: the run registry is unavailable — nothing was started or changed.",
                    OutcomeStatus.FAILED, changed=False, code="run_registry_unavailable")
    _by_ref = None
    if (action in ("status", "collect", "stop", "logs") and _JOB_ID_RE.fullmatch(_jn)
            and reg.latest_by_name(owner, _jn) is None):
        _ids = _job_refs(context, _jn)
        _refs = [r for r in reg.rows(None) if r["backend"] == "jobs" and r["backend_ref"] in _ids]
        _mine = [r for r in _refs if r["owner"] == owner]
        if _mine:
            # review 11-05 r12 F1: a job THIS owner started with `run` (the jobs tool never adopts those — `stop` by
            # id answered "not running" while it ran) is handled on its own run row, whatever its run name now is
            _by_ref = _mine[-1]
        elif _refs:
            # review 11-05 r12 F4: filed under another owner — reached by id it was stopped / collected from here.
            # §4XD minor: the wall names the one route that does reach it (the run id, in the owner's own turn)
            return _refuse(_other_owner_wall(_jn, _refs[-1], origin), "run_not_allowed")
        elif action != "logs":
            # review 11-05 W-M2: a background job with no run row (promoted before the switch) is read and stopped by
            # its job id through `run` — the one route the results name (never `jobs`)
            return await _job_by_id(context, action, _jn)
    if action == "collect" and not _jn:
        # review 11-05 r12 F6: a bare collect in an owned turn names nothing — it was every project's unread jobs
        # (each marked collected and its wake suppressed)
        return _refuse("name the run to collect (`run status` lists this conversation's/project's runs; a background "
                       "job by its id: `run collect name=job-…`)", "run_name_required")
    if _by_ref is not None:
        return await _job_row_op(context, reg, _by_ref, origin, action, lines)
    if action == "status":
        return await _status(context, reg, owner, origin, name)
    name = str(name or "").strip()
    if not _NAME_RE.match(name):
        return _refuse("`name` must match ^[a-z][a-z0-9-]{0,30}$ (e.g. `api`, `bench-1`)")
    if action == "start":
        _app_row = reg.live_by_name(owner, name)
        if _app_row is not None and _app_row["lifetime"] == "app":
            # §4SX D3 r1 H4: an app run is started again on its kept lab, never re-created here
            if origin == "probe" and _app_row["origin"] != "probe":
                return _refuse(f"{name!r} was kept by {_app_row['origin'] or 'the owner'} — a probe changes only "
                               "its own runs", "run_not_allowed")
            if origin == "autopilot":
                return _refuse(_AUTOPILOT_APP, "run_not_allowed")
            return await _locked(owner, name, _app_op(context, reg, _app_row, origin, "start"))
        return await _locked(owner, name, _start(context, reg, owner, origin, name, command, where, lifetime, port))
    if action == "stop":
        # review 11-05 R-m9: a start of this name still in flight records its row AFTER this read — wait it out
        # (the start lock), so the stop finds the run instead of answering "no run named" while it comes up
        async with _start_lock(owner, name):
            pass
    row = reg.live_by_name(owner, name) if action in ("stop", "restart", "url") else reg.latest_by_name(owner, name)
    if row is None and action == "restart":
        # review r2 minor 5: a crashed server restarts whether or not a status probed it first; §4XD: a STOPPED one
        # too (a sandbox rebuild, a `run stop`, a failed start) — with its stored command
        last = reg.latest_by_name(owner, name)
        if last is not None and last["lifetime"] == "server" and last["state"] in _RESTARTABLE_ENDED:
            _why = _restart_block(context, last)
            if _why:
                return _refuse(f"{name!r} is {last['state']} — it cannot be restarted: {_why}",
                               "run_not_restartable")
            row = last
    if row is None:
        last = reg.latest_by_name(owner, name)
        if last is not None:
            if last["state"] == "replaced":
                return _refuse(f"{name!r} is not running — it is replaced"
                               + (f" ({last['state_note']})" if last["state_note"] else "")
                               + ". A start outside `run` took its name; that one is not stopped or restarted here",
                               "run_replaced")
            if action == "stop":
                # §4XD r1 minor 1: the who-may-change wall FIRST — the stop of an ended run removes its dead
                # service entry (a probe / a build removed the owner's)
                _wall = _change_wall(last, origin, action)
                return _wall if _wall is not None else await _stop_ended(context, last)
            if action == "restart":
                return _refuse((f"{name!r} is a job — a job is not restarted; `run start` it again (a job runs once)"
                                if last["lifetime"] == "job" else
                                f"{name!r} is {last['state']}"
                                + (f" ({last['state_note']})" if last["state_note"] else "")
                                + " — it is not restarted here"), "run_not_restartable")
            return _refuse(f"{name!r} is not running — it is {last['state']}"
                           + (f" ({last['state_note']})" if last["state_note"] else "")
                           + (" — it has no address now" if action == "url" else "")
                           + (f"; {_restart_hint(context, last, name)}" if _restart_hint(context, last, name)
                              else ""), "run_ended")
        _app = await _app_elsewhere(context, reg, owner, origin, action, name)
        return _app if _app is not None else _refuse(_no_run_here(reg, owner, origin, name, action), "run_unknown")
    _wall = _change_wall(row, origin, action)
    if _wall is not None:
        return _wall
    if row["lifetime"] == "app":
        if action == "url":
            return await _app_url(context, reg, row, origin)
        if action == "logs":
            return await _app_logs(context, row, origin, lines)
        if action in ("stop", "restart"):
            return await _locked(owner, name, _app_op(context, reg, row, origin, action))
    if action == "logs":
        return await _logs(context, row, origin, lines)
    if action == "collect":
        return await _collect(context, reg, row, origin)
    if action == "url":
        return await _url(context, row, origin)
    if action == "stop":
        # shielded (review 11-05 R-m9): a cancelled turn still records what the backend stop did — unshielded, the row
        # stayed "running" and the next probe booked "stopped outside `run`"
        return await asyncio.shield(_stop(context, reg, row, origin))
    return await _locked(owner, name, _restart(context, reg, row, origin))


def _change_wall(row, origin, action) -> Optional[ToolOutcome]:
    """Who may CHANGE (stop / restart) a run of this owner — ONE check for live and ended rows (§4XD r1 minor 1: the
    ended-row stop returned before it): a probe only its own runs; an autopilot never an app; a build (leaf) only
    the runs it started. None when the change is allowed."""
    if action not in ("stop", "restart"):
        return None
    name = row["name"]
    if origin == "probe" and row["origin"] != "probe":
        return _refuse(f"{name!r} was started by {row['origin'] or 'the owner'} — a probe changes only its own runs",
                       "run_not_allowed")
    if row["lifetime"] == "app" and origin == "autopilot":
        return _refuse(_AUTOPILOT_APP, "run_not_allowed")
    _leaf = str(_leaf_meta().get("leaf") or "")
    if _leaf and not _leaf_started(_leaf, row):
        # review: an autopilot build (leaf) stops/restarts only the runs IT started — the owner's servers and jobs,
        # and another build's, are read (`status/logs/collect/url`), never changed
        return _refuse(f"{name!r} was not started by this build — a build reads it, never stops or restarts it",
                       "run_not_allowed")
    return None


def _owner_turn(origin: Optional[str]) -> bool:
    """Is this the OWNER's own turn? (`_caller`'s origin: "owner" only for an owner request; a probe is "probe";
    unattended work — an autopilot build, a wake, a scheduled task, no request scope — is "autopilot"; a member
    never gets past `_caller`.) The one test for the owner-only `run` actions."""
    return origin == "owner"


def _past_limit(row, now: Optional[float] = None) -> bool:
    """§4UD F10: a live LAB run past the time its record says it can last (a job's 45 minutes, a server's lab's
    maximum lifetime) — told from the local record, with no host call."""
    try:
        from ..memory.run_registry import RunRegistry
        exp = RunRegistry.meta_of(row).get("expires_at")
        return bool(row.get("backend") == "labs_job" and row.get("ended_at") is None and exp
                    and (time.time() if now is None else now) > float(exp))
    except (TypeError, ValueError):
        return False


_PAST_LIMIT_NOTE = "past its time limit — not checked; `run status` settles it"


def _old_conv_server_note(row, now: Optional[float] = None) -> str:
    """The all-owners view's line for a conversation's workspace server that has run a long time (text only)."""
    try:
        age = (time.time() if now is None else now) - float(row.get("started_at") or 0)
    except (TypeError, ValueError):
        return ""
    if not (str(row.get("owner") or "").startswith("conversation:") and row.get("backend") == "services"
            and row.get("lifetime") == "server" and age > OLD_CONV_SERVER_S):
        return ""
    return (f"\n      running for {int(age // 3600)} h — stop it with `run stop name={row['run_id']}` if it is no "
            "longer needed")


def _status_all(reg, context=None) -> ToolOutcome:
    """`run status all=true` (owner only): every owner's LIVE rows from the local registry — the state each had
    when last checked — and (§4XD, operator) the servers that ended in the last 7 days. Nothing is probed (one call
    must not touch every lab and the sandbox N times)."""
    rows = reg.rows(live_only=True)
    ended = _recent_ended_servers(reg, None)
    if not rows and not ended:
        return _out("No live runs in any conversation or project.", OutcomeStatus.OK, changed=False)
    from .labs import _when
    by_owner: Dict[str, list] = {}
    for r in rows:
        by_owner.setdefault(str(r.get("owner") or "(no owner)"), []).append(r)
    out = [f"RUNS of every conversation and project: {len(rows)} live (local records — the state each had when "
           "last checked, NOT probed now). Any run by its id: `run status|logs|url|stop|restart|collect name=<run "
           "id>`:"]
    for o in sorted(by_owner):
        out.append(f"{o}:")
        for r in by_owner[o]:
            note = "; ".join(x for x in (r["state_note"], _PAST_LIMIT_NOTE if _past_limit(r) else "") if x)
            m = _meta(r) if r["lifetime"] == "app" else {}
            out.append(_line(r, r["state"], note, {"url": m.get("url"), "address": m.get("address")})
                       + f"  started {_when(r.get('started_at'))}"
                       + (f", checked {_when(r['last_probe_at'])}" if r.get("last_probe_at") else "")
                       + _old_conv_server_note(r))
    if ended:
        out.append("ENDED servers (last 7 days — not running):")
        out.extend(f"{_ended_server_line(r, r['run_id'], context)}  ({r['owner']})" for r in ended)
    return _out("\n".join(out), OutcomeStatus.OK, changed=False)


#: ended server states `run restart` brings back with the stored command (§4XD: `stopped` too — a sandbox rebuild,
#: a `run stop`, a failed start; never `replaced`: another start holds the name)
_RESTARTABLE_ENDED = frozenset({"stopped", "exited", "failed", "lost", "expired"})
#: §4XD (operator): ended SERVER runs stay visible in `run status`, `status all=true` and the briefing this long
ENDED_SERVER_SHOWN_S = 7 * 86400


def _already_ended(row) -> ToolOutcome:
    """§4XD minor: a stop of a run that already ended — ONE answer by name, by run id and by job id: OK, nothing
    changed (it was "already stopped" by one route and a refusal by another)."""
    return _out(f"[run {row['name']}] already {row['state']}"
                + (f" ({row['state_note']})" if row["state_note"] else "") + " — nothing to stop.",
                OutcomeStatus.OK, changed=False, code="run_ended")


async def _forget_dead_service(context, row) -> str:
    """§4XD (X2's `forget`): the stop of a SERVICES server that is dead or already ended removes its dead row from
    the supervisor — by the row's exact key, only while that registry row is still THIS run's (same token): its
    token stops authenticating and its port is nobody's. Returns the sentence for the answer ("" when there was
    no row of this run to remove). Never raises."""
    if row.get("backend") != "services":
        return ""
    svc, _ = _supervisors(context)
    key = str(row.get("backend_ref") or "")
    if svc is None or ":" not in key or not callable(getattr(svc, "forget", None)):
        return ""
    try:
        e = {x.get("key"): x for x in await asyncio.to_thread(svc.list_entries)}.get(key)
        if e is None:
            return ""
        tok = str(row.get("backend_token") or "")
        if not tok or str(e.get("token") or "") != tok:
            return ""                                     # another start holds the key — not this run's row
        # r1 minor 2: the token goes WITH the removal — the supervisor checks it under its lock (a start between
        # the read above and this call is never removed)
        if await asyncio.to_thread(svc.forget, key, token=tok):
            return f" Its dead service entry {key} was removed (its port and token are released)."
        e = {x.get("key"): x for x in await asyncio.to_thread(svc.list_entries)}.get(key)
        if e is None or str(e.get("token") or "") != tok:
            return ""                                     # gone, or taken by another start meanwhile
        st = await asyncio.to_thread(svc._entry_state, e)
        why = "its process is running" if st is True else "the sandbox did not answer the check"
        return f" Its service entry {key} was NOT removed: {why}."
    except Exception as ex:  # noqa: BLE001
        return f" Its service entry {key} was NOT removed ({type(ex).__name__})."


async def _stop_ended(context, row) -> ToolOutcome:
    """`_already_ended` plus the dead service entry's removal (by name, by run id)."""
    out = _already_ended(row)
    note = await _forget_dead_service(context, row)
    return _out(str(out) + note, out.status, changed=bool(note and "was removed" in note), code=out.reason_code) \
        if note else out


def _owner_word(owner: str) -> str:
    return "project" if str(owner or "").startswith("project:") else "conversation"


def _other_owner_wall(ref: str, row, origin) -> str:
    """The wall for a run (or job) filed under ANOTHER owner, naming the route that does reach it (§4XD minor: the
    text said runs are reached "only from the conversation or project that started them" — false: the owner's own
    turn reaches any run by its run id)."""
    rid = row["run_id"]
    if not _owner_turn(origin):
        # r1 minor 6: never another owner's key or run id to a probe / build / scheduled turn
        return (f"{ref} is a run of another conversation or project — it is reached from there, or in the owner's "
                "own turn")
    return (f"{ref} is a run of {row['owner']} ({rid}) — from here it is reached only by its run id, in the owner's "
            f"own turn (`run stop name={rid}`, or status/logs/collect with `name={rid}`); otherwise from that "
            f"{_owner_word(row['owner'])}")


def _elsewhere(reg, owner: str, name: str, action: str, origin) -> str:
    """§4XD A-M3: a name that misses here but is a run of another owner — say whose, its run id and the exact call
    (never a listing that will not show it)."""
    try:
        others = [r for r in reg.rows(None) if r["name"] == name and r["owner"] != owner]
    except Exception:  # noqa: BLE001
        others = []
    if not others:
        return ""
    live = [r for r in others if r["ended_at"] is None]
    r = (live or others)[-1]
    if not _owner_turn(origin):
        # r1 minor 6: a probe / build / scheduled turn is never told another owner's key or run id (those are the
        # owner's to reach)
        return " (Runs of other conversations and projects are reached from there, or in the owner's own turn.)"
    what = f"{r['owner']} ({r['run_id']}, {r['state']})"
    return (f" A run of that name belongs to {what} — in your own turn reach it by its run id: "
            f"`run {action} name={r['run_id']}`.")


def _no_run_here(reg, owner: str, origin, name: str, action: str) -> str:
    """The text of a name that is not a run of this owner: what this owner DOES have (inline — `run status` would
    not list another owner's run) and where that name lives, if anywhere."""
    try:
        mine = sorted({r["name"] for r in reg.rows(owner, live_only=True)})
    except Exception:  # noqa: BLE001
        mine = []
    here = f"this {_owner_word(owner)}"
    have = (f" ({here}'s live runs: {', '.join(mine[:12])})" if mine else f" ({here} has no live runs)")
    return f"no run named {name!r} in {here}{have}." + _elsewhere(reg, owner, name, action, origin)


async def _by_run_id(context, reg, owner, origin, action, run_id, lines) -> ToolOutcome:
    """`run <action> name=run_xxxxxxxx` (owner's own turn only — checked by the caller; §4XD A-M3: status, logs, url,
    restart and collect too, as `stop` already was): that row, whichever conversation or project started it."""
    row = reg.get(run_id)
    if row is None:
        return _refuse(f"no run {run_id} — a run id is the `[run_…]` a `run status` line ends with", "run_unknown")
    whose = f" a run of {row['owner']}" if str(row.get("owner") or "") != owner else ""
    ended = row["ended_at"] is not None
    if action == "stop":
        if ended:
            out = await _stop_ended(context, row)
            newer = reg.live_by_name(str(row["owner"]), str(row["name"]))
            if newer is not None and newer["run_id"] != run_id:
                out = _out(f"{out}\nA newer run of that name is live: {newer['run_id']} — `run stop "
                           f"name={newer['run_id']}` stops it.", out.status, changed=False, code=out.reason_code)
        else:
            async with _start_lock(str(row["owner"]), str(row["name"])):
                pass                                   # a start of that name still in flight (review 11-05 R-m9)
            if row["lifetime"] == "app":           # an app's ops run under its name lock, as the named path's do
                out = await _locked(str(row["owner"]), str(row["name"]), _stop(context, reg, row, origin))
            else:
                out = await asyncio.shield(_stop(context, reg, row, origin))
    elif action == "status":
        out = await _status_rows(context, reg, origin, [row], one=True, by_id=True)
    elif action == "restart":
        newer = reg.live_by_name(str(row["owner"]), str(row["name"]))
        if ended and newer is not None and newer["run_id"] != run_id:
            out = _refuse(f"{run_id} ({row['name']}) ended; a newer run of that name is live: {newer['run_id']} — "
                          f"`run restart name={newer['run_id']}` restarts that one", "run_not_restartable")
        elif ended and not (row["lifetime"] == "server" and row["state"] in _RESTARTABLE_ENDED):
            out = _refuse(f"{run_id} ({row['name']}) is {row['state']} — "
                          + ("a job is not restarted; `run start` it again" if row["lifetime"] == "job"
                             else "it is not restarted here"), "run_not_restartable")
        elif ended and _restart_block(context, row):
            # r1 minor 4: its lab is gone / its project archived or deleted — nothing to start it on
            out = _refuse(f"{run_id} ({row['name']}) is {row['state']} — it cannot be restarted: "
                          f"{_restart_block(context, row)}", "run_not_restartable")
        elif row["lifetime"] == "app":
            out = await _locked(str(row["owner"]), str(row["name"]), _app_op(context, reg, row, origin, "restart"))
        else:
            out = await _locked(str(row["owner"]), str(row["name"]), _restart(context, reg, row, origin))
    elif row["lifetime"] == "app":
        out = (await _app_url(context, reg, row, origin) if action == "url"
               else await _app_logs(context, row, origin, lines) if action == "logs"
               else _refuse(f"{run_id} ({row['name']}) is an app — `collect` reads a finished job; use `logs`"))
    elif action == "logs":
        out = await _logs(context, row, origin, lines)
    elif action == "collect":
        out = await _collect(context, reg, row, origin)
    elif ended:                                   # url of an ended run
        out = _refuse(f"{run_id} ({row['name']}) is not running — it is {row['state']}"
                      + (f" ({row['state_note']})" if row["state_note"] else "") + " — it has no address now"
                      + (f"; {_restart_hint(context, row, run_id)}" if _restart_hint(context, row, run_id) else ""),
                      "run_ended")
    else:
        out = await _url(context, row, origin)
    if not whose:
        return out
    return ToolOutcome(f"{out}\n{run_id} is{whose}.", status=out.status, world_changed=out.world_changed,
                       reason_code=out.reason_code)


async def _stop_all_here(context, reg, owner, origin) -> ToolOutcome:
    """§4XD minor ("stop everything"): `run stop all=true` (owner's own turn) stops every live run of THIS
    conversation/project — never another owner's, never a kept app (production: stopped by name)."""
    if not owner:
        return _refuse("this request has no project and no conversation — `stop all=true` stops the runs of one",
                       "run_no_owner")
    rows = [r for r in reg.rows(owner, live_only=True)]
    apps = [r["name"] for r in rows if r["lifetime"] == "app"]
    rows = [r for r in rows if r["lifetime"] != "app"]
    here = f"this {_owner_word(owner)} ({owner})"
    tail = (" Other conversations' and projects' runs were NOT touched (`run status all=true` lists them)."
            + (f" Kept apps are production and are stopped only by name: {', '.join(apps)}." if apps else ""))
    if not rows:
        return _out(f"[run stop all] {here} has no live runs — nothing to stop.{tail}", OutcomeStatus.OK,
                    changed=False)
    done, already, unsure, bad = [], [], [], []
    for r in rows:
        async with _start_lock(owner, str(r["name"])):
            pass
        out = await asyncio.shield(_stop(context, reg, r, origin))
        # r1 minor 5: by the outcome's KIND (the class table), never one code — an answered stop (already ended,
        # nothing ran) of any code, an unconfirmed one reported as such, per run
        _first = str(out).splitlines()[0][:160] if str(out) else ""
        if out.status is OutcomeStatus.OK:
            (already if RUN_REASON_CLASS.get(str(out.reason_code or "")) == "answered" else done).append(r["name"])
        elif out.status is OutcomeStatus.UNRESOLVED:
            unsure.append(f"{r['name']}: {_first}")
        else:
            bad.append(f"{r['name']}: {_first}")
    text = (f"[run stop all — {here} only] stopped: {', '.join(done) or 'none'}"
            + (f"; already ended: {', '.join(already)}" if already else "")
            + ("\nNOT CONFIRMED (sent, no answer to the check — `run status` settles it): " + "; ".join(unsure)
               if unsure else "")
            + ("\nNOT stopped: " + "; ".join(bad) if bad else "") + f"\n{tail.strip()}")
    if bad:
        return _out(f"RUN ERROR: {text}", OutcomeStatus.FAILED, changed=bool(done) or None, code="run_stop_failed")
    if unsure:
        return _out(f"RUN UNRESOLVED — {text}", OutcomeStatus.UNRESOLVED, changed=None, code="run_unverified")
    return _out(text, OutcomeStatus.OK, changed=bool(done))


async def _job_row_op(context, reg, row, origin, action, lines) -> ToolOutcome:
    """`run status|collect|stop|logs name=<job id>` on the caller's own workspace-job row (r12 F1) — the named-row
    rules (probe / build may stop only their own), whatever name the row has now."""
    if action == "status":
        if row["ended_at"] is not None:
            return _out("RUNS:\n" + _line(row, row["state"], row["state_note"], {}), OutcomeStatus.OK, changed=False)
        state, note, detail = await _probed(context, reg, row, origin)
        return _out("RUNS (probed now):\n" + _line(row, state, note, detail), OutcomeStatus.OK, changed=False)
    if action == "logs":
        return await _logs(context, row, origin, lines)
    if action == "collect":
        return await _collect(context, reg, row, origin)
    # stop
    if row["ended_at"] is not None:
        return _already_ended(row)
    if origin == "probe" and row["origin"] != "probe":
        return _refuse(f"{row['backend_ref']} was started by {row['origin'] or 'the owner'} — a probe changes only "
                       "its own runs", "run_not_allowed")
    _leaf = str(_leaf_meta().get("leaf") or "")
    if _leaf and not _leaf_started(_leaf, row):
        return _refuse(f"{row['backend_ref']} was not started by this build — a build reads it, never stops it",
                       "run_not_allowed")
    return await asyncio.shield(_stop(context, reg, row, origin))


#: §4SX D5: kept apps are production — unattended work reads their status and address, never starts/stops them
#: (§4UD F12: nor reads their logs — `labs.kept_touch_refusal` is the one rule for `lab logs` and `run logs`)
_AUTOPILOT_APP = ("a kept app is production (the owner's) — unattended work reads its status and address (`run "
                  "status` / `run url`), never its logs, and never starts, stops or restarts it")


def _row_leaf(row) -> str:
    from ..memory.run_registry import RunRegistry
    return str(RunRegistry.meta_of(row).get("leaf") or "")


def _restart_leaf(row) -> Optional[str]:
    """The leaf tag a restarted run carries: the old row's ONLY when the restarter is that same leaf, running now
    (it restarts its own run: still its run, ended with it). Anyone else who restarts it — the owner bringing back
    a server a build left, a scheduled turn, another build — takes the run over: no tag, so no leaf's end, no leaf
    sweep and no boot pass stops it (§4UD r2: an owner's restart kept the dead leaf's tag and the sweep stopped
    the server again within five minutes)."""
    old, cur = _row_leaf(row), str(_leaf_meta().get("leaf") or "")
    if not (old and cur):
        return None
    if old == cur:
        return old
    # §4XL L1 (second review): a LATER ATTEMPT of the same task may restart it (`_leaf_started`) — the restarted
    # run is then THAT attempt's, so its end stops it. (It got no tag: no end, sweep or boot pass ever stopped
    # the server, and every later attempt was refused on it.)
    if (old.startswith("ptask-") and cur.startswith("ptask-")
            and old.rsplit("-a", 1)[0] == cur.rsplit("-a", 1)[0]):
        return cur
    return None


def _row_started_leaf(row) -> str:
    """The leaf whose `execute` detached this job (review r2: it may stop it — the leaf's END does not, that reads
    ``leaf`` only)."""
    from ..memory.run_registry import RunRegistry
    return str(RunRegistry.meta_of(row).get("started_leaf") or "")


def _leaf_meta() -> Dict[str, Any]:
    """§4SX D5: a run an autopilot leaf starts carries the leaf id IN its insert (review: tagging after the shielded
    start was skipped when the leaf was cancelled mid-start) — the leaf's end stops it (stop_leaf_runs)."""
    try:
        from ..core.lab_waits import LEAF_ID
        return {"leaf": LEAF_ID.get() or None}
    except Exception:  # noqa: BLE001
        return {}


async def stop_leaf_runs(context, owner: str, leaf_id: str) -> list:
    """§4SX D5: stop the job/server runs THIS leaf started (meta leaf == leaf_id) and left running — never
    another leaf's, a turn's or the owner's. Returns the names stopped. Never raises."""
    gone: list = []
    if not leaf_id:
        return gone
    pending = [t for t in (_LEAF_INFLIGHT.get(str(leaf_id)) or ()) if not t.done()]
    if pending:
        # review r2 M1: a start the leaf's cancel left running records its row after this read — wait for it
        try:
            await asyncio.wait(pending, timeout=LEAF_INFLIGHT_WAIT_S)
        except Exception:  # noqa: BLE001
            logger.warning("leaf starts not awaited", exc_info=True)
    # AFTER the wait (a start that finished inside it is read below, not stopped twice): one still going stops
    # its own row when it lands (_inflight_done)
    _LEAF_ENDED[str(leaf_id)] = (context, owner)
    while len(_LEAF_ENDED) > 64:
        _old = next(iter(_LEAF_ENDED))
        _LEAF_ENDED.pop(_old, None)
        for _k in [k for k in _LEAF_STOP_LOCKS if k[1] == _old]:
            _LEAF_STOP_LOCKS.pop(_k, None)
    # keyed by the running loop too (review r5: an asyncio.Lock binds to the first loop that contends on it)
    lock = _LEAF_STOP_LOCKS.setdefault((id(asyncio.get_running_loop()), str(leaf_id)), asyncio.Lock())
    async with lock:
        return await _stop_leaf_rows(context, owner, leaf_id, gone)


async def _stop_leaf_rows(context, owner: str, leaf_id: str, gone: list) -> list:
    """The row pass of `stop_leaf_runs`, one at a time per leaf (it reads the rows AFTER the previous pass ended
    them, so a row is stopped once)."""
    try:
        from ..memory.run_registry import RunRegistry, registry_for
        reg = registry_for(context)
        for row in (reg.rows(owner, live_only=True) if reg is not None else []):
            if row["lifetime"] == "app" or str(RunRegistry.meta_of(row).get("leaf") or "") != str(leaf_id):
                continue
            if row.get("origin") != "autopilot":
                continue        # a leaf's run is origin autopilot; a tagged row of any other origin is not its
            try:
                out = await _stop(context, reg, row, "autopilot")
                if getattr(out, "status", None) is OutcomeStatus.OK:
                    gone.append(row["name"])
                else:
                    # INFO while the labs host is in a known outage (said once there), else a WARNING
                    from .labs import _LEAF_OUTAGE, config_refusal
                    logger.log(logging.INFO if (_LEAF_OUTAGE["on"] or config_refusal(context)) else logging.WARNING,
                               "leaf run %s not stopped: %s", row["name"], str(out)[:200])
            except Exception:  # noqa: BLE001
                logger.warning("leaf run %s not stopped", row["name"], exc_info=True)
    except Exception:  # noqa: BLE001
        logger.warning("leaf runs not read", exc_info=True)
    if gone:
        pretty_log("Run Stop", f"leaf ended: stopped its run(s) {', '.join(gone)}", icon=Icons.SANDBOX_BOX)
    return gone


async def _locked(owner: str, name: str, coro) -> ToolOutcome:
    """Run a start/restart under its (owner, name) lock as ONE shielded task (review r3 minor 3): a
    cancelled turn released the lock while the shielded backend step still ran, and a quick second
    start of the name raced it into two live rows. The task finishes (and records) on its own; it
    catches its own errors, so nothing ends unretrieved."""
    async def _task():
        async with _start_lock(owner, name):
            if _stop_asked():
                coro.close()
                return _out(_NOT_STARTED, OutcomeStatus.REJECTED, changed=False, code="run_stopped_by_user")
            try:
                return await coro
            except Exception as e:  # noqa: BLE001
                return _out(f"RUN ERROR: {type(e).__name__}: {e}", OutcomeStatus.FAILED, changed=None,
                            code="run_internal")
    t = asyncio.ensure_future(_task())
    leaf = str(_leaf_meta().get("leaf") or "")
    if leaf:
        # review r2 M1: a leaf cancelled mid-start ends (stop_leaf_runs) while this shielded start is still going —
        # its row lands after the leaf's end read the rows. The end waits for these first.
        _LEAF_INFLIGHT.setdefault(leaf, set()).add(t)
        t.add_done_callback(lambda _t, _l=leaf: _inflight_done(_l, _t))
    return await asyncio.shield(t)


#: leaf id → its start/restart tasks still running (review r2 M1)
_LEAF_INFLIGHT: Dict[str, set] = {}
#: how long a leaf's end waits for its in-flight starts (inside coding_loop's 120 s cleanup bound)
LEAF_INFLIGHT_WAIT_S = 40.0          # review r3: leaves the run stops + lab destroys room in the 120 s bound
#: leaf id → (context, owner) of a leaf whose end already ran: a start that lands after it stops its own row
_LEAF_ENDED: Dict[str, tuple] = {}
#: the late stops in flight (a reference, so none is collected while it runs)
_LATE_STOPS: set = set()
#: leaf id → the lock its stops run under (review r4: two late starts landing together stopped the first row twice)
_LEAF_STOP_LOCKS: Dict[tuple, asyncio.Lock] = {}


def _inflight_done(leaf: str, t) -> None:
    s = _LEAF_INFLIGHT.get(leaf)
    if s is not None:
        s.discard(t)
        if not s:
            _LEAF_INFLIGHT.pop(leaf, None)
    ended = _LEAF_ENDED.get(leaf)
    if ended is not None and not t.cancelled():
        # review r3: this start outlived the leaf's wait — its row landed after the end read the rows; stop it now
        try:
            _bg = asyncio.ensure_future(stop_leaf_runs(ended[0], ended[1], leaf))
            _LATE_STOPS.add(_bg)                          # review r4: held until done (never collected mid-run)
            _bg.add_done_callback(_LATE_STOPS.discard)
        except Exception:  # noqa: BLE001
            logger.warning("late leaf run not stopped", exc_info=True)


async def _start(context, reg, owner, origin, name, command, where, lifetime, port) -> ToolOutcome:
    command = str(command or "").strip()
    where = str(where or "").strip()
    lifetime = str(lifetime or "").strip().lower()
    if not command:
        return _refuse("`command` is required")
    if not where:
        return _refuse("`where` is required: `workspace` or `lab_<id>/<member>` — there is no default")
    if lifetime not in LIFETIMES:
        return _refuse(f"`lifetime` must be one of {', '.join(LIFETIMES)}")
    if lifetime == "app":
        return _refuse("an `app` run is made by `lab keep` on a project's lab (a kept machine) — `run` then starts, "
                       "stops and restarts it by name; for anything else use `server`", "run_app_via_keep")
    try:
        port = int(port) if port not in (None, "") else None
    except (TypeError, ValueError):
        return _refuse("`port` must be a number")
    if port is not None and not 1 <= port <= 65535:
        return _refuse("`port` must be 1–65535")
    existing = reg.live_by_name(owner, name)
    if existing is not None:
        state, _note, _ = await _probed(context, reg, existing, origin)
        if state == "running":
            return _refuse(f"a run named {name!r} is already running ({existing['place']}) — stop or restart it",
                           "run_exists")
        if state == "unknown":
            # §4XD r2 m1: no answer about the run of that name — not "already running" (an OK answer that ran
            # nothing); nothing was started, and whether that name runs is not known
            return _out(f"RUN UNRESOLVED — a run named {name!r} exists but its state is unknown ({_note}) — "
                        f"nothing was started. `run status name={name}` checks it again.", OutcomeStatus.UNRESOLVED,
                        changed=False, code="run_no_answer")
    if where == "workspace":
        # review: the guards `execute` runs first — a workspace command naming the labs HOST (its address or
        # name in a network shape; `lab_reach_refusal` matches the host only, it does not look for the key) and
        # one probing the agent's own ports are refused here too
        from .labs import lab_reach_refusal
        _refused = lab_reach_refusal(context, {"command": command}, "run")
        if _refused is not None:
            return _refused
        from .execute import _AGENT_PORT_PROBE_MSG, _command_probes_agent_port
        if _command_probes_agent_port(command):
            return _out(_AGENT_PORT_PROBE_MSG, OutcomeStatus.REJECTED, changed=False, code="run_agent_port")
        _blocked = _shell_guard_refusal(context, owner, command) or await _egress_refusal(context)
        if _blocked is not None:
            return _blocked
        if lifetime == "server":
            return await _start_ws_server(context, reg, owner, origin, name, command, port)
        return await _start_ws_job(context, reg, owner, origin, name, command)
    m = _LAB_WHERE_RE.match(where)
    if not m:
        return _refuse("`where` must be `workspace` or `lab_<8 hex>/<member>` (e.g. lab_0123abcd/db)")
    if lifetime == "server" and port is None:
        return _refuse("a `server` on a lab needs its `port` (what `lab http` probes)")
    return await _start_lab(context, reg, owner, origin, name, command, m.group(1), m.group(2), lifetime, port)


async def _start_ws_server(context, reg, owner, origin, name, command, port) -> ToolOutcome:
    svc, _ = _supervisors(context)
    if svc is None:
        return _out("RUN ERROR: the sandbox is not running — nothing was started.", OutcomeStatus.FAILED,
                    changed=False, code="sandbox_unavailable")
    half = services_key_half(owner)
    if half is None:
        return _refuse("this owner has no safe services key", "run_no_owner")
    from ..sandbox.services import entry_key
    key = entry_key(half, name)
    ents = {e.get("key"): e for e in await asyncio.to_thread(svc.list_entries)}
    before = ents.get(key)
    if before is not None and await asyncio.to_thread(svc._entry_state, before) is not False:
        # design r1 H3: never replace a service `run` did not start
        return _refuse(f"a service {name!r} is already registered here (started outside `run`) — pick another name",
                       "run_name_taken")
    if name in ents:
        # review r1 minor 4: a start would re-key the legacy unscoped row into ours (deleting it)
        return _refuse(f"a legacy service {name!r} is registered (manage_services, no project) — pick another name",
                       "run_name_taken")

    async def _go():
        # shielded (review r1 M3): a cancelled turn still records what it started;
        # it catches its own errors (r2 minor 1: none may end unretrieved)
        try:
            return await _go_inner()
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}", None, None, False

    async def _go_inner():
        if _stop_asked():
            return _NOT_STARTED, None, None, False
        text = await asyncio.to_thread(svc.start, name, command, port=port, project_id=half)
        row = {e.get("key"): e for e in await asyncio.to_thread(svc.list_entries)}.get(key)
        launched = (row is not None and row.get("pid") and row.get("token")
                    and (before is None or row.get("token") != before.get("token")))
        verdict = _supervisor_failure(text)
        if launched and verdict == "service_failed_to_bind" \
                and await asyncio.to_thread(svc._entry_state, row) is True:
            # §4XD r2 M1: nothing answered the port YET but OUR process is alive — a slow start (an install, a
            # compile, a JVM, a model load). Nothing is killed: the run is recorded running, the answer UNRESOLVED
            verdict = ""
            _slow.append(True)
        if launched and verdict:
            # §4XD B-A (CRIT): the supervisor said it FAILED (nothing listens on the port / another process answers
            # it) — a live pid is not a started server. Recorded, then ended with that reason; the process is
            # stopped (nothing is left running that no live run points at)
            return text, row, await _record_failed_start(reg, svc, key, name, command, owner, origin, row, verdict,
                                                         meta=_leaf_meta()), False
        ok = launched and await asyncio.to_thread(svc._entry_state, row) is not False
        if not ok:
            return text, row, None, False
        _where = await asyncio.to_thread(_reach, svc, row)
        rid = reg.add(name=name, place="workspace", lifetime="server", command=command, port=row.get("port"),
                      owner=owner, origin=origin, backend="services", backend_ref=key,
                      backend_token=str(row.get("token")),
                      meta=dict(_leaf_meta(), reach=_where or None, **_launch_meta(row),
                                **({"listen_pending_since": time.time()} if _slow else {})))
        if rid is None:                     # not recorded → not left running untracked
            return text, row, ("undone" if await _svc_undo(svc, key) else "kept"), True
        return text, row, rid, True
    _slow: list = []
    text, row, rid, ok = await asyncio.shield(_go())
    if not ok and isinstance(rid, dict):
        return _failed_start_result(name, text, rid, "start")
    if not ok:
        return _out(f"RUN ERROR: the server did not start.\n{_cap(str(text))}", OutcomeStatus.FAILED,
                    changed=None, code="run_start_failed")
    if rid in ("undone", "kept"):
        what = ("so it was stopped again" if rid == "undone" else
                f"and stopping it again FAILED — it may still run as service {key}")
        return _out(f"RUN ERROR: the run registry did not record the start, {what}.",
                    OutcomeStatus.FAILED, changed=None, code="run_registry_unavailable")
    pretty_log("Run Start", f"{name} server workspace :{row.get('port')} [{rid}] by {origin} {owner}"
               + (" — not listening yet" if _slow else ""), icon=Icons.SANDBOX_BOX)
    if _slow:
        return _not_listening_yet(name, row.get("port"), rid, text, "started")
    return _out(f"[run {name} started — server in the workspace, port {row.get('port')}, {rid}]\n"
                f"Still running: this is not a result. `run status`/`run logs name={name}` show it.\n"
                f"{_cap(str(text))}", OutcomeStatus.OK, changed=True)


def _not_listening_yet(name, port, rid, text, how: str) -> ToolOutcome:
    """§4XD r2 M1 (coordinator's decision): a server whose process RUNS but whose port did not answer within the
    supervisor's check — kept running, UNRESOLVED (not FAILED: a slow start is not a failed one; killing it made
    every `npm install && node` / JVM / compile start fail, and every restart repeat it)."""
    body = re.sub(r"action='(\w+)' name='[^']*'", lambda m: f"`run {m.group(1)} name={name}`", str(text))
    other = _ports_elsewhere(text)
    # live probe 12-10: the supervisor's failure advice ("It likely FAILED to bind … Fix the cause … then restart")
    # under this UNRESOLVED head invited a restart of a server that is only slow — keep only its log tail
    _tail = re.search(r"--- [^\n]* log tail ---\n.*?(?=\nFix the cause|\Z)", body, re.S)
    if _tail and not other:
        body = _tail.group(0).rstrip()
    what = (f"listening on {other} but not on :{port} yet — if {other} is the app, make it bind $PORT, then "
            f"`run restart name={name}`" if other else f"NOT listening on :{port} yet after ~6 s")
    return _out(f"[run {name} {how} — server in the workspace, port {port}, {rid}] {what}; its process is running "
                f"(still starting?). Nothing was stopped. `run logs name={name}` once, then `run status name={name}` "
                f"— not a result yet.\n{_cap(body)}", OutcomeStatus.UNRESOLVED,
                changed=True, code="run_not_listening_yet")


def _supervisor_failure(text) -> str:
    """The services supervisor's own FAILURE verdict on a start/restart ("" when none): a declared failed/rejected
    outcome (`service_failed_to_bind`, `service_port_hijacked`, …) or its `Error:` head. §4XD B-A: `run` booked a
    start from "the row has a pid and the process is alive" and ignored this."""
    st = getattr(text, "status", None)
    if st in (OutcomeStatus.FAILED, OutcomeStatus.REJECTED):
        return str(getattr(text, "reason_code", "") or "service_failed")
    if str(text or "").lstrip().startswith(("Error:", "ERROR:")):
        return "service_failed"
    return ""


def _ports_elsewhere(text) -> str:
    """§4XD r4: the ports the supervisor saw the process listening on INSTEAD of its own ("" when none). Not a
    failure on its own — a helper port (a debugger, a live-reload, a side redis) is no proof the app bound the wrong
    one — so the start stays UNRESOLVED with the ports named, never killed for it."""
    m = re.search(r"\bIS listening on port ([\d, ]+?) instead", str(text or ""))
    return m.group(1).strip() if m else ""


_VERDICT_NOTE = {"service_failed_to_bind": "nothing listened on its port after the start",
                 "service_port_hijacked": "another process answers its port — it did not bind it"}


async def _record_failed_start(reg, svc, key, name, command, owner, origin, entry, verdict, *, meta) -> Dict[str, Any]:
    """§4XD B-A: a start the supervisor declared FAILED while its process exists — recorded as a run (so `run status`
    shows why and `run restart` runs the stored command again), the process stopped, the row ENDED `failed` with the
    supervisor's reason. When the stop fails the row stays live (the process runs: `run stop` reaches it)."""
    why = f"{verdict}: {_VERDICT_NOTE.get(verdict, 'the supervisor reported the start failed')}"
    rid = reg.add(name=name, place="workspace", lifetime="server", command=command, port=entry.get("port"),
                  owner=owner, origin=origin, backend="services", backend_ref=key,
                  backend_token=str(entry.get("token") or ""), meta=dict(meta or {}, **_launch_meta(entry)))
    gone = await _svc_undo(svc, key)
    if rid is not None:
        if gone:
            reg.set_state(rid, "failed", why)
        else:
            reg.set_state(rid, "running", f"{why}; stopping it FAILED — it may still run")
    return {"rid": rid, "gone": gone, "why": why, "port": entry.get("port"), "verdict": verdict}


def _failed_start_result(name, text, info, how: str) -> ToolOutcome:
    """The model-facing result of a start/restart the supervisor declared failed (§4XD B-A): the real cause first,
    what was done about it, the supervisor's own report (its old `action=` advice rewritten to the `run` calls)."""
    port = info.get("port")
    rid = info.get("rid")
    if info.get("gone"):
        done = (f"Its process was stopped and the run {rid or '(not recorded)'} is recorded as FAILED — `run status "
                f"name={name}` shows why. Fix the cause, then `run restart name={name}` runs the stored command "
                f"again (or `run start` it with a corrected command).")
    else:
        done = (f"Stopping its process FAILED — it may still run (run {rid or '(not recorded)'}); `run stop "
                f"name={name}` before anything else.")
    body = re.sub(r"action='(\w+)' name='[^']*'", lambda m: f"`run {m.group(1)} name={name}`", str(text))
    return _out(f"RUN ERROR: the server {name} did not come up ({how}) — {info.get('why')}"
                + (f" (port {port})" if port else "") + f".\n{done}\n{_cap(body)}", OutcomeStatus.FAILED,
                changed=True, code="run_service_failed")


def _reach(svc, entry) -> str:
    """Where a just-started workspace server is reachable, as its start said (§4XD minor: `run url` said "not
    published" for a server the start reported published to the host): "host" (the host network, or a port docker
    publishes) or "sandbox". "" when unknown."""
    try:
        port = entry.get("port")
        if not port:
            return ""
        from ..sandbox.services import is_published_port
        if svc._binds_host_netns() or is_published_port(int(port), published_ports=svc._published_ports()):
            return "host"
        return "sandbox"
    except Exception:  # noqa: BLE001
        return ""


async def _egress_refusal(context) -> Optional[ToolOutcome]:
    """`execute`'s first gate (§4GI): the sandbox egress must be Tor-only or cut off (review 11-05 r12 F3: a `run`
    job launches through the raw exec, which skips the check `sandbox.execute` makes — with egress neither enforced
    nor blocked it left with the host's address). Enforcement not attempted yet (a fresh sandbox) is run now; still
    not attempted = refused (fail closed)."""
    from ..sandbox.egress_gate import network_refusal
    sm = getattr(context, "sandbox_manager", None)
    if sm is None or not getattr(sm, "tor_proxy", None):
        return None
    attempted = getattr(sm, "egress_enforcement_attempted", None)
    try:
        if callable(attempted) and not attempted():
            await asyncio.to_thread(sm.ensure_running)
            if not attempted():
                return _out("RUN ERROR: SANDBOX EGRESS UNVERIFIED — the sandbox's Tor-only egress has not been set up "
                            "yet, so nothing was started. Try again in a moment.", OutcomeStatus.FAILED,
                            changed=False, code="egress_unavailable")
    except Exception as e:  # noqa: BLE001
        return _out(f"RUN ERROR: the sandbox could not be started ({type(e).__name__}) — nothing was started.",
                    OutcomeStatus.FAILED, changed=False, code="sandbox_unavailable")
    blk = network_refusal(sm)
    if blk is not None:
        return _out(f"RUN ERROR: {blk}", OutcomeStatus.FAILED, changed=False, code="egress_unavailable")
    return None


def _shell_guard_refusal(context, owner: str, command: str) -> Optional[ToolOutcome]:
    """The guards `execute` runs on a sandbox shell command, for a workspace `run` (review 11-05 R-M3: a command
    `execute` refused — the destructive deny-list, a write into a RELEASED project, a YouTube download, a detached
    `… &` server — ran unrefused as a `run` job or server). None = allowed. Fail CLOSED on the deny-list (a crashing
    validator never lets the command through)."""
    from .execute import _daemonized_server_block, _released_shell_block, _youtube_download_block
    from .validators import validate_shell
    try:
        ok, why = validate_shell(command)
    except Exception as e:  # noqa: BLE001
        ok, why = False, f"the shell validator failed ({type(e).__name__})"
    if not ok:
        return _out(f"RUN ERROR: SYSTEM BLOCK: the command was refused by the pre-execution validator: {why}. "
                    "It was NOT started.", OutcomeStatus.REJECTED, changed=False, code="run_shell_blocked")
    proj = _project_of(owner)
    rb = _released_shell_block(getattr(context, "project_store", None), command,
                               workdir=f"/workspace/projects/{proj}" if proj else "")
    if rb:
        return _out(f"RUN ERROR: {str(rb)}", OutcomeStatus.REJECTED, changed=False, code="run_released_blocked")
    from .execute import _supervisor_files_block
    sb = _supervisor_files_block(command, workdir=f"/workspace/projects/{proj}" if proj else "")   # §4XO run 7 r1
    if sb:
        return _out(f"RUN ERROR: {sb}", OutcomeStatus.REJECTED, changed=False, code="run_supervisor_files_blocked")
    for blk, code in ((_youtube_download_block, "run_youtube_blocked"), (_daemonized_server_block, "run_daemon_blocked")):
        m = blk(command)
        if m:
            return _out(f"RUN ERROR: {m}", OutcomeStatus.REJECTED, changed=False, code=code)
    return None


async def _start_ws_job(context, reg, owner, origin, name, command) -> ToolOutcome:
    _, jobs = _supervisors(context)
    if jobs is None:
        return _out("RUN ERROR: the sandbox is not running (or background jobs are off) — nothing was started.",
                    OutcomeStatus.FAILED, changed=False, code="sandbox_unavailable")
    proj = _project_of(owner)
    wd = f"/workspace/projects/{proj}" if proj else None
    async def _go():
        if _stop_asked():
            return None, "stopped by the user before it began", None
        try:
            # through bash -c with pipefail, as a promoted `execute` job is (review 11-05 R-M1: the runner script is
            # `#!/bin/sh` + `timeout … <cmd>`, so `cd app && pytest`, `FOO=1 x`, `source …`, loops ran as
            # `timeout cd …` → exit 127, and only the first command of `a && b` was under the ceiling)
            from .execute import _bash_c
            entry, reason = await asyncio.to_thread(jobs.start_detached, _bash_c(command), workdir=wd, label=name,
                                                    project_id=proj)
        except Exception as e:  # noqa: BLE001 — e.g. a missing project folder (review r1 minor 7)
            return None, f"{type(e).__name__}: {e}", None
        if entry is None or entry.get("duplicate"):
            return entry, reason, None
        rid = reg.add(name=name, place="workspace", lifetime="job", command=command, port=None, owner=owner,
                      origin=origin, backend="jobs", backend_ref=str(entry["id"]), meta=_leaf_meta())
        if rid is None:
            try:
                await asyncio.to_thread(jobs.cancel, entry["id"])
            except Exception:  # noqa: BLE001
                pass
        return entry, reason, rid
    entry, reason, rid = await asyncio.shield(_go())
    if entry is None:
        return _out(f"RUN ERROR: the job did not start: {reason}", OutcomeStatus.FAILED, changed=False,
                    code="run_start_failed")
    if entry.get("duplicate"):
        # (no id: the twin may be another conversation's — review r1 minor 7)
        return _refuse("this exact command is already running in the workspace — not starting a second copy",
                       "run_exists")
    if rid is None:
        return _out("RUN ERROR: the run registry did not record the start, so the job was cancelled again.",
                    OutcomeStatus.FAILED, changed=None, code="run_registry_unavailable")
    pretty_log("Run Start", f"{name} job workspace {entry['id']} [{rid}] by {origin} {owner}",
               icon=Icons.JOB_PROMOTE)
    return _out(f"[run {name} started — job in the workspace, {entry['id']}, {rid}]\n"
                f"Still running: this is not a result. `run collect name={name}` reads it once it has ended — "
                f"collect does not wait for it (`run status` shows whether it still runs); it is killed after "
                f"{int(entry.get('deadline_at', 0) - entry.get('promoted_at', 0)) // 60} min.",
                OutcomeStatus.OK, changed=True)


def _lab_start_refusal(det: Dict[str, Any], origin: str, owner: str, lab_id: str) -> Optional[ToolOutcome]:
    """Who may start a run on this lab (its host detail ``det``): a probe only on a probe's lab; unattended work
    only on ITS OWN project's disposable labs (review 11-05 R-M2: the lab tool's rule — the host gets no owner, so it
    cannot tell; a kept lab is production). None = allowed. Read BEFORE a restart's stop too (r12 F5)."""
    theirs = str(det.get("owner") or "")
    if origin == "probe" and str(det.get("origin") or "") != "probe":
        return _refuse(f"{lab_id} is not a probe's lab — a probe starts runs only on its own labs", "run_not_allowed")
    if origin == "autopilot":
        if not owner or theirs != owner:
            return _refuse(f"{lab_id} belongs to {theirs or 'someone else'} — unattended work runs only on its own "
                           f"project's labs ({owner or 'no project'}); create one", "run_not_allowed")
        if str(det.get("lifetime") or "") == "kept":
            return _refuse(f"{lab_id} is KEPT (production) — unattended work never runs commands on a production "
                           "machine; use a disposable lab of the project", "run_not_allowed")
    return None


async def _start_lab(context, reg, owner, origin, name, command, lab_id, member, lifetime, port,
                     meta: Optional[Dict[str, Any]] = None) -> ToolOutcome:
    from .labs import LabsNoAnswer, LabsUnreachable, _call, _service_reply, _unreachable, labs_configured
    if not labs_configured(context):
        return _refuse("no labs host is configured — a run can only go to the workspace", "labs_unconfigured")
    # --foreground (live acceptance 11-04): plain `timeout` makes its OWN process group, so the host's
    # group kill on `run stop` missed the server — it kept running (and its port) while the stop said
    # "stopped". In the foreground it stays in the job's group; the TTL still kills the command.
    # §4UD G1: a SERVER has no time limit of its own (it was killed after 45 min like a job, on a lab that lives
    # 4–72 h): it runs until `run stop` or until its lab goes. A JOB keeps its bound.
    wrapped = (f"bash -c {shlex.quote(command)}" if lifetime == "server" else
               f"timeout --foreground -k 30 {LAB_JOB_TTL_S} bash -c {shlex.quote(command)}")
    # whose lab (review r1 minor 5, the lab tool's rule): a probe changes only a probe's lab;
    # another owner's lab is named in the result
    try:
        st, det = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin)
    except LabsUnreachable as e:
        return _unreachable(context, str(e))
    except LabsNoAnswer as e:
        return _out(f"RUN ERROR (no_answer): the labs host did not answer ({e}) — nothing was started.",
                    OutcomeStatus.FAILED, changed=False, code="run_no_answer")
    if st >= 300:
        return _service_reply(st, det, context, lab_id)
    det = det if isinstance(det, dict) else {}
    theirs = str(det.get("owner") or "")
    _no = _lab_start_refusal(det, origin, owner, lab_id)
    if _no is not None:
        return _no
    other = f" (this lab belongs to {theirs})" if theirs and theirs != owner else ""
    place = f"{lab_id}/{member}"
    # §4UD F3: the command reads $PORT, as a workspace server's does (the services supervisor sets it there; here
    # it was never set, so the schema's own example bound another port and the result still named this one)
    post: Dict[str, Any] = {"member": member, "cmd": wrapped, "detach": True}
    if port is not None:
        post["env"] = {"PORT": str(port)}
    # §4UD F10: when this run is over AT THE LATEST, from records alone — a job's own limit, never past its lab's
    # maximum lifetime; a server's is its lab's (none on a kept machine)
    from .labs import _hard_expiry
    _lab_end = _hard_expiry(det)
    _run_end = _lab_end if lifetime == "server" else min(
        x for x in (time.time() + LAB_JOB_TTL_S + 60, _lab_end) if x is not None)
    _meta = dict(_leaf_meta() if meta is None else meta)
    _meta["expires_at"] = _run_end

    async def _go():
        # shielded (review r2 M2): POST → record → (rollback) completes even if the turn is cancelled
        if _stop_asked():
            return "error", "stopped by the user before it began", None, None
        try:
            st, body = await _call(context, "POST", f"/v1/labs/{lab_id}/exec", origin=origin, json_body=post)
        except LabsUnreachable as e:
            return "unreachable", str(e), None, None
        except LabsNoAnswer as e:
            return "no_answer", str(e), None, None
        except Exception as e:  # noqa: BLE001
            return "error", f"{type(e).__name__}: {e}", None, None
        if st >= 300:
            return "refused", (st, body), None, None
        job_id = str((body or {}).get("job_id") or "")
        if not job_id:
            return "no_id", "", None, None
        rid = reg.add(name=name, place=place, lifetime=lifetime, command=command, port=port, owner=owner,
                      origin=origin, backend="labs_job", backend_ref=f"{lab_id}/{job_id}", meta=_meta)
        if rid is not None:
            return "ok", "", job_id, rid
        try:
            dst, dbody = await _call(context, "DELETE", f"/v1/labs/{lab_id}/jobs/{job_id}", origin=origin)
            killed = dst < 300 and isinstance(dbody, dict) and dbody.get("state") != "running"
        except Exception:  # noqa: BLE001
            killed = False
        return "unrecorded", killed, job_id, None
    kind, info, job_id, rid = await asyncio.shield(_go())
    if kind == "unreachable":
        return _unreachable(context, info)
    if kind == "no_answer":
        return _out(f"RUN ERROR (no_answer): the labs host did not answer ({info}) — the run may have started; "
                    f"check with `lab status {lab_id}` before starting it again.", OutcomeStatus.UNRESOLVED,
                    changed=None, code="run_no_answer")
    if kind == "error":
        return _out(f"RUN ERROR: the start failed: {info}", OutcomeStatus.FAILED, changed=None,
                    code="run_start_failed")
    if kind == "refused":
        return _service_reply(info[0], info[1], context, lab_id)
    if kind == "no_id":
        return _out("RUN ERROR: the labs host started nothing it could name (no job id).", OutcomeStatus.FAILED,
                    changed=None, code="run_start_failed")
    if kind == "unrecorded":
        what = (f"so {job_id} was killed again" if info else
                f"and killing {job_id} again was NOT confirmed — it may still run ("
                + ("until its lab goes" if lifetime == "server" else f"killed after {LAB_JOB_TTL_S // 60} min")
                + f"); check `lab status {lab_id}`")
        return _out(f"RUN ERROR: the run registry did not record the start, {what}.", OutcomeStatus.FAILED,
                    changed=None, code="run_registry_unavailable")
    pretty_log("Run Start", f"{name} {lifetime} {place} {job_id} [{rid}] by {origin} {owner}", icon=Icons.LAB_EXEC)
    if lifetime != "server":
        return _out(f"[run {name} started — {lifetime} on {place}{other}, {job_id}, {rid}]\n"
                    f"Still running: this is not a result. Killed after {LAB_JOB_TTL_S // 60} min. `run collect "
                    f"name={name}` reads it once it has ended — collect does not wait for it.",
                    OutcomeStatus.OK, changed=True)
    from .labs import _when
    life = ("It has no time limit of its own: it runs until `run stop name=" + name + "` or until its lab goes"
            + (f" (the lab is removed when unused — now due {_when(det['expires_at'])}; any lab call or `lab extend` "
               "moves that)" if det.get("expires_at") else " (a kept machine: no expiry)") + ".")
    return await _lab_server_started(context, reg, origin, name, lab_id, member, port, job_id, rid, other, life)


async def _lab_server_started(context, reg, origin, name, lab_id, member, port, job_id, rid, other, life) -> ToolOutcome:
    """The result of a lab SERVER start (§4UD F3): the port is asked ONCE, and the result says what answered. It
    said "started … Reach port N" for a command that had bound another port (or none), and the "no answer yet" of
    the `lab http` that followed is booked as in flux — the repeat guard never stopped that polling."""
    from .labs import LabsNoAnswer, LabsUnreachable, _call, http_no_answer_hint
    place = f"{lab_id}/{member}"
    head = f"server on {place}{other}, {job_id}, {rid}"
    await asyncio.sleep(LAB_SERVER_SETTLE_S)
    try:
        st, body = await _call(context, "POST", f"/v1/labs/{lab_id}/http", origin=origin, timeout=40,
                               json_body={"member": member, "port": int(port), "path": "/", "method": "GET"})
    except (LabsUnreachable, LabsNoAnswer) as e:
        st, body = 0, {"error": str(e)}
    body = body if isinstance(body, dict) else {}
    if st == 200 and body.get("status") is not None:
        return _out(f"[run {name} started — {head}]\n"
                    f"Port {port} answers (HTTP {body.get('status')}); $PORT was set to {port} for the command. "
                    f"{life} `run url name={name}` gives its address; `run logs name={name}` its output.",
                    OutcomeStatus.OK, changed=True)
    if st != 200:
        return _out(f"[run {name} started — {head}]\n"
                    f"Its port {port} was NOT checked (the labs host answered {st or 'nothing'}: "
                    f"{str(body.get('error') or body.get('message') or '')[:160]}). {life} Check it once with "
                    f"`lab http lab_id={lab_id} member={member} port={port}`.", OutcomeStatus.OK, changed=True)
    # nothing answers on the port: is the process still there?
    row = reg.get(rid)
    state, note, detail = await _probed(context, reg, row, origin) if row is not None else ("unknown", "", {})
    if state in _ENDED:
        return _out(f"RUN ERROR: the server {name} ended right after its start ({state}"
                    + (f", {note}" if note else "") + f") — nothing listens on port {port}.\n"
                    + _cap(str(detail.get("output_tail") or "")), OutcomeStatus.FAILED, changed=True,
                    code="run_start_failed")
    return _out(f"[run {name} launched — {head}]\n"
                f"NOT ANSWERING YET: the process is {state}, but nothing answers on port {port} "
                f"({str(body.get('error') or '')[:160]}). $PORT was set to {port} for the command."
                + http_no_answer_hint(body) + f"\nRead `run logs name={name}` ONCE to see where it listens or why "
                f"it failed, then fix the command — do not poll `lab http` or `run status` in a loop. {life}",
                OutcomeStatus.OK, changed=True)


def _when_s(t, now=None) -> str:
    try:
        from .labs import _when
        return _when(t, now) if now is not None else _when(t)
    except Exception:  # noqa: BLE001
        return "recently"


def _recent_ended_servers(reg, owner: Optional[str], now: Optional[float] = None) -> list:
    """§4XD (operator): the ended SERVER runs still shown — ended within ENDED_SERVER_SHOWN_S, the newest row of
    each (owner, name), none whose name has a live run, never `replaced` (another start holds the name). Local
    records only. Nothing restarts them: the listing says how."""
    now = time.time() if now is None else now
    try:
        rows = reg.rows(owner)
    except Exception:  # noqa: BLE001
        return []
    latest: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        latest[(str(r["owner"]), str(r["name"]))] = r          # rows() is oldest-first: the last one wins
    out = [r for r in latest.values()
           if r["ended_at"] is not None and r["lifetime"] == "server" and r["state"] in _RESTARTABLE_ENDED
           and now - float(r["ended_at"] or 0) <= ENDED_SERVER_SHOWN_S]
    return sorted(out, key=lambda r: float(r["ended_at"] or 0), reverse=True)[:12]


def _restart_block(context, row) -> str:
    """§4XD r1 minor 4: why an ENDED server cannot be started again from its record ("" when it can): its lab is
    gone (destroyed, or past its lifetime), or its project is archived or deleted. Local records only. The listing
    then gives no `run restart` hint, and a restart of it is refused."""
    if row.get("ended_at") is None:
        return ""
    _mv = _meta(row).get("moved_to")
    if isinstance(_mv, dict) and _mv.get("project"):
        # §4XD r3 minor: the conversation was promoted and this name's server went with it
        return f"this server moved to project {_mv['project']} as {_mv.get('run_id') or 'a run there'}"
    if str(row.get("backend") or "").startswith("labs"):
        lab = str(row.get("place") or "").partition("/")[0]
        m = _meta(row)
        if ("lab was destroyed" in str(row.get("state_note") or "")
                or row.get("state") == "expired"):
            return f"its lab {lab} is gone"
        try:
            if m.get("expires_at") and time.time() > float(m["expires_at"]):
                return f"its lab {lab} is past its lifetime"
        except (TypeError, ValueError):
            pass
    owner = str(row.get("owner") or "")
    if owner.startswith("project:"):
        known = _project_known(context, owner)
        if known is False:
            return "its project was deleted"
        if known:
            try:
                p = context.project_store.get_project(owner[len("project:"):]) or {}
                st = str(getattr(p.get("status"), "value", p.get("status")) or "").upper()
            except Exception:  # noqa: BLE001
                st = ""
            if st == "ARCHIVED":
                return "its project is archived (`manage_projects action=resume` brings it back first)"
    return ""


def _restart_hint(context, row, ref: str) -> str:
    """The `run restart` sentence for an ended server — or why it cannot be (§4XD r1 minor 4)."""
    if not (row.get("lifetime") == "server" and row.get("state") in _RESTARTABLE_ENDED):
        return ""
    why = _restart_block(context, row)
    if why:
        return f"it cannot be restarted: {why}"
    return f"`run restart name={ref}` starts it again with its stored command"


def _ended_server_line(r, ref: str, context=None) -> str:
    from .labs import _when
    return (_line(r, r["state"], r["state_note"], {}) + f"  ended {_when(r['ended_at'])} — NOT running; "
            f"{_restart_hint(context, r, ref)} (nothing restarts it on its own)")


async def _status_rows(context, reg, origin, rows, *, one: bool = False, by_id: bool = False) -> ToolOutcome:
    tok = _STATUS_MEMO.set({})                # r1 minor 6: the supervisor's dead rows read once for all of them
    try:
        return await _status_rows_in(context, reg, origin, rows, one=one, by_id=by_id)
    finally:
        _STATUS_MEMO.reset(tok)


async def _status_rows_in(context, reg, origin, rows, *, one: bool, by_id: bool) -> ToolOutcome:
    out = []
    for r in rows:
        if r["ended_at"] is not None:
            if r["lifetime"] == "server" and r["state"] in _RESTARTABLE_ENDED:
                out.append(_ended_server_line(r, r["run_id"] if by_id else r["name"], context))
            else:
                out.append(_line(r, r["state"], r["state_note"], {}))
        else:
            state, note, detail = await _probed(context, reg, r, origin)
            out.append(_line(r, state, note, detail))
        if one and r.get("command"):
            # §4XD: one run's status shows its stored command (what `run restart` runs again)
            out.append(f"      command: {_cap(str(r['command']))[:400]}")
    return _out("RUNS (probed now):\n" + "\n".join(out), OutcomeStatus.OK, changed=False)


def _conversation_runs_note(context, reg, owner: str, origin) -> str:
    """§4XD A-M2 (switch): in a project, the live runs of the conversation it was switched into from stay that
    conversation's — say they exist, with their run ids (they are not this project's and `run status` here would
    otherwise never show them)."""
    conv = str(getattr(context, "conversation_key", "") or "")
    if not owner.startswith("project:") or not conv:
        return ""
    try:
        rows = reg.rows(f"conversation:{conv}", live_only=True)
    except Exception:  # noqa: BLE001
        rows = []
    if not rows:
        return ""
    how = ("in your own turn reach one by its run id (`run status|logs|url|stop|restart name=<run id>`)"
           if _owner_turn(origin) else "they are reached from the conversation (exit the project) or by run id in "
           "the owner's own turn")
    _own = _owner_turn(origin)
    return ("\nThis conversation also has live runs of its OWN (started before it switched to this project — they "
            f"stay the conversation's, not the project's; {how}):\n"
            + "\n".join((lambda ln: ln if _own else ln.rsplit("  [", 1)[0])(_line(r, r["state"], r["state_note"], {}))
                        for r in rows[:12]))


def _apps_elsewhere(context, reg, owner: str, origin, name: str = "") -> list:
    """The live kept-app rows of the owner's OTHER projects (§5BK: in a new conversation "is my app up?" got "No runs
    here" and "Labs of conversation:…: 0" while the shop was up). For the owner's turn and for the owner's unattended
    work, which reads their state only; never for a member, a probe or an unattended build."""
    try:
        from ..core.lab_waits import BUILD_KEY
        from ..utils.logging import requester_is_member
        if origin not in ("owner", "autopilot") or requester_is_member() or (origin == "autopilot" and BUILD_KEY.get()):
            return []
        return [r for r in reg.rows(None, live_only=True)
                if r["backend"] == "labs_app" and r["owner"] != owner and r.get("origin") != "probe"
                and (not name or r["name"] == name) and _is_own_project(context, str(r["owner"]))]
    except Exception:  # noqa: BLE001
        logger.debug("apps elsewhere not read", exc_info=True)
        return []


async def apps_elsewhere_line(context, reg, owner: str, origin) -> str:
    """One line naming them, asked of the labs host now (at most 3, 8 s in all); '' when there is none."""
    rows = _apps_elsewhere(context, reg, owner, origin) if reg is not None else []
    if not rows:
        return ""

    async def one(row) -> str:
        from ..utils.aio import wait_for
        try:
            state, _note, d = await wait_for(_probed(context, reg, row, origin), 8.0)
        except Exception:  # noqa: BLE001 — a hint: the call it stands under has its answer
            state, d = "state not known now", {}
        title = str((context.project_store.get_project(str(row["owner"]).partition(":")[2]) or {}).get("title") or "")
        where = d.get("url") or d.get("address") or _meta(row).get("url") or _meta(row).get("address") or ""
        return f"{row['name']} (project {title[:40]!r}): {state}" + (f", {where}" if where else "")
    got = await asyncio.gather(*(one(r) for r in rows[-3:]))
    return ("\nThe owner's kept apps in other projects: " + "; ".join(got)
            + (f" (+{len(rows) - 3} more)" if len(rows) > 3 else "") + ". `run status name=<app>` shows one.")


async def _app_elsewhere(context, reg, owner: str, origin, action: str, name: str) -> Optional[ToolOutcome]:
    """`run status|url name=<app>` for a kept app of another project of the owner: its state, read only. None when that
    name is not exactly one such app."""
    rows = _apps_elsewhere(context, reg, owner, origin, name) if action in ("status", "url") and name else []
    if len(rows) != 1:
        return None
    if action == "url":
        return await _app_url(context, reg, rows[0], origin)
    # (its command and its run id are the owner's own turn's)
    out = await _status_rows(context, reg, origin, rows, one=_owner_turn(origin))
    return out if _owner_turn(origin) else _out(re.sub(r"  \[run_[0-9a-f]{8}\]", "", str(out)), out.status, changed=False)


async def _status(context, reg, owner, origin, name) -> ToolOutcome:
    rows = reg.rows(owner)
    if name:
        name = str(name).strip()
        rows = [r for r in rows if r["name"] == name]
        if not rows:
            app = await _app_elsewhere(context, reg, owner, origin, "status", name)
            return app if app is not None else _refuse(_no_run_here(reg, owner, origin, name, "status"), "run_unknown")
        return await _status_rows(context, reg, origin, rows[-1:], one=True)
    live = [r for r in rows if r["ended_at"] is None]
    ended = _recent_ended_servers(reg, owner)
    conv = _conversation_runs_note(context, reg, owner, origin)
    if not any(r["backend"] == "labs_app" for r in live):
        conv += await apps_elsewhere_line(context, reg, owner, origin)
    if not live and not ended:
        return _out("No runs here. (`run start name=… command=… where=workspace|lab_<id>/<member> "
                    "lifetime=job|server`)" + conv, OutcomeStatus.OK, changed=False)
    out = await _status_rows(context, reg, origin, live) if live else None
    text = str(out) if out is not None else "RUNS: none live."
    if ended:
        text += ("\nENDED servers (last 7 days — not running):\n"
                 + "\n".join(_ended_server_line(r, r["name"], context) for r in ended))
    return _out(text + conv, OutcomeStatus.OK, changed=False)


def _lines(lines) -> int:
    try:
        n = int(lines)
    except (TypeError, ValueError):
        n = LOG_LINES_DEFAULT
    return max(1, min(LOG_LINES_MAX, n))


async def _logs(context, row, origin, lines) -> ToolOutcome:
    n = _lines(lines)
    svc, jobs = _supervisors(context)
    if row["backend"] == "services":
        if svc is None:
            return _out("RUN ERROR: the sandbox is not running.", OutcomeStatus.FAILED, changed=False,
                        code="sandbox_unavailable")
        if row["ended_at"] is not None:
            # r2 minor 4: an ended run is shown as it ended (a `run stop` removed its service row —
            # that is not "stopped outside run"); the full key never falls back to another service
            state, note = row["state"], row["state_note"]
        else:
            state, note, _ = await _probe(context, row, origin)
        if state == "replaced" or (state == "lost" and row["ended_at"] is None):
            # review r1 M1: by name the services lookup falls back to ANOTHER project's service
            return _refuse(f"{row['name']!r} is {state} ({note}) — its log is not this run's", "run_ended")
        text = await asyncio.to_thread(svc.logs, row["backend_ref"], n)
        head = f"[run {row['name']} logs" + (f" — {state}" if row["ended_at"] is not None else "") + "]"
        return _out(f"{head}\n{_cap(str(text))}", OutcomeStatus.OK, changed=False)
    if row["backend"] == "jobs":
        if jobs is None:
            return _out("RUN ERROR: the sandbox is not running.", OutcomeStatus.FAILED, changed=False,
                        code="sandbox_unavailable")
        text = await asyncio.to_thread(jobs.log_tail, row["backend_ref"], n)
        try:
            from .execute import _take_status
            text = _take_status(str(text or ""))[0]      # §4UY C9: our marker lines are never the job's log
        except Exception:  # noqa: BLE001
            pass
        return _out(f"[run {row['name']} logs]\n{_cap(str(text))}", OutcomeStatus.OK, changed=False)
    state, note, detail = await _probe(context, row, origin)
    if detail.get("refused"):
        return _kept_job_refusal(row)
    if detail.get("gone"):
        # §4UD F11: the host's 404 unknown_lab (the probe's status-code path) — this was an EMPTY OK
        return _refuse(f"{row['name']!r}: its lab was destroyed — the log went with the lab"
                       + (f" (the run had ended: {row['state']}"
                          + (f", {row['state_note']}" if row["state_note"] else "") + ")"
                          if row["ended_at"] is not None else ""), "run_ended")
    if row["ended_at"] is not None and state != "unknown":
        state = row["state"]                       # r2 minor 4: its recorded end, not a re-probe's guess
    if state == "unknown":
        return _out(f"RUN ERROR: could not read the logs — {note}.", OutcomeStatus.FAILED, changed=False,
                    code="run_unreachable")
    got = str(detail.get("output_tail") or "").splitlines()
    tail = "\n".join(got[-n:])
    cut = _lab_log_cut_note(row, detail) if (detail.get("output_truncated") and len(got) <= n) else ""
    return _out(f"[run {row['name']} logs — {state}]\n{_cap(tail)}{cut}", OutcomeStatus.OK, changed=False)


def _kept_job_refusal(row) -> ToolOutcome:
    """`logs`/`collect` of a job on a kept lab the host refused to read out (403 owner_only)."""
    from .labs import kept_touch_refusal
    return _refuse(f"{row['name']!r} runs on a kept machine (production) — "
                   f"{kept_touch_refusal('autopilot', 'logs')}", "run_not_allowed")


def _lab_log_cut_note(row, detail) -> str:
    """§4UD F11: a lab run's output is read as the LAST 6 KB of its log file — said when that cut it, with the
    file's path (it was cut silently and the path was never named)."""
    lab_id, _, member = str(row["place"]).partition("/")
    path = str(detail.get("log_path") or "")
    return (f"\n[only the last {OUT_CAP // 1024} KB of the log are shown. The full log is {path} on {row['place']}: "
            f"`lab exec lab_id={lab_id} member={member} cmd=\"grep -n … {path}\"` reads parts of it, `lab get` "
            "copies it to the workspace]")


def _delivers(jobs, job_id: str) -> bool:
    """Is THIS turn the one a job's result is delivered to — the owner's turn (or internal code), or the request
    that started the job (the jobs tool's §4NS rule)? Never raises (False)."""
    try:
        from ..utils.logging import request_id_context, request_kind
        caller = str(request_id_context.get() or "")
        if not caller or request_kind(caller) in ("owner", "system"):
            return True
        if request_kind(caller) in ("job", "background") and caller.endswith(str(job_id)):
            return True                       # review r3: the job's own wake (`job-<id>`, `sub-job-<id>`) — §4NS _mine
        rec = (jobs._load_launches() or {}).get(str(job_id))
        return isinstance(rec, dict) and str(rec.get("started_by") or "") == caller
    except Exception:  # noqa: BLE001
        return False


_JOB_LOG_PATH_RE = re.compile(r"(?:^|/)\.jobs/(job-[0-9a-f]{8})\.log$")


_READ_HEAD_RE = re.compile(r"(?m)^--- .*? (?:(CONTENTS)|\(lines (\d+)-(\d+)\)) ---$")


def _read_shows_the_end(shown: str, n_lines: int, last: str) -> bool:
    """Did this `file_system read` result show the log through its final line? Judged from the read's OWN
    header, never by finding the last line somewhere in the text — review: a last line `done` that also
    ends line 1 (or `1`, matching the `(lines 1-1)` header) made a one-line read count as the whole log.
    A whole read (`--- x CONTENTS ---`) returns the entire file or an error; a ranged one must reach the
    last line, uncapped and uncut, and its final shown line must be that line."""
    _h = _READ_HEAD_RE.search(shown[:800])
    if not _h:
        return False                                  # SAMPLE ONLY, refusals, anything unrecognised
    body = shown[_h.end():]
    if _h.group(1):
        return last in body
    if int(_h.group(3)) < n_lines or "[... range capped" in body or "-line cap;" in body \
            or "[... line truncated: " in body:
        return False
    # the `N\t` prefix comes off BEFORE blank lines are dropped — `"5\t".strip()` is "5", so a log ending in
    # blank lines never matched (review r2)
    _shown = [t for t in (ln.split("\t", 1)[-1].strip() for ln in body.split("\n")) if t]
    return bool(_shown) and _shown[-1] == last


def finished_job_logs(sandbox_manager, text: str) -> frozenset:
    """§4UO review r3: the job logs named in ``text`` (a path or a command) whose job had ALREADY FINISHED —
    called BEFORE the read or the command runs. A view taken while a job still ran shows a log that may yet
    change, or end in an OOM kill or a TTL with an exit code no log line carries; judging that view against the
    finished log afterwards cancelled the wake that would have said so. Finished = the registry says terminal,
    or the job's exit sentinel has landed (the registry lags until the 60 s sweep). Never raises."""
    try:
        ids = set(_JOB_LOG_IN_TEXT_RE.findall(str(text or "").replace("\\", "/")))
        if not ids:
            return frozenset()
        from ..sandbox.jobs import STATE_RUNNING, get_job_supervisor
        sup = get_job_supervisor(sandbox_manager)
        if sup is None:
            return frozenset()
        out = set()
        for jid in ids:
            e = sup.get(jid)
            if isinstance(e, dict) and str(e.get("state") or STATE_RUNNING) != STATE_RUNNING:
                out.add(jid)
            elif isinstance(e, dict) and sup._read_exit(jid) is not None:
                out.add(jid)
        return frozenset(out)
    except Exception:  # noqa: BLE001
        return frozenset()


def _deliver_if_seen(sandbox_manager, jid: str, seen, finished_before=frozenset()) -> Optional[str]:
    """§4UO: stamp job ``jid`` delivered when ``seen(lines, last)`` says the model saw its log through the end.
    The shared rules, whatever the reading tool: the host tracks the job and has not woken it; the job is
    terminal (a read mid-run saw partial output, and the wake must still carry the end; a job that exited a
    moment ago is landed first: the registry turns terminal only when `reap()` runs, every 60 s, and landing it
    here is safe because reporting and waking drain durable markers, not reap's return value); the log is not
    empty (the wake still carries the exit code); and this turn is the one the result belongs to (`_delivers`:
    owner, or the job's starter). Returns the job id it stamped, else None. Never raises."""
    try:
        from ..sandbox.jobs import STATE_RUNNING, get_job_supervisor, valid_job_id
        if not valid_job_id(jid) or jid not in (finished_before or ()):
            return None                       # review r3: it was still running when the model looked
        sup = get_job_supervisor(sandbox_manager)
        if sup is None:
            return None
        entry = sup.get(jid)
        if isinstance(entry, dict) and str(entry.get("state") or STATE_RUNNING) == STATE_RUNNING:
            try:
                sup.reap()
            except Exception:  # noqa: BLE001
                pass
            entry = sup.get(jid)
        if not isinstance(entry, dict) or str(entry.get("state") or STATE_RUNNING) == STATE_RUNNING:
            return None
        rec = (sup._load_launches() or {}).get(jid)
        if not isinstance(rec, dict) or rec.get("woken"):
            return None                       # never launched by this host, or already delivered
        try:
            # counted the way the reader numbers them (text-mode iteration), not `splitlines()`, which also
            # breaks on \f, \x1c, \x85, \u2028 and so out-counts the read's `(lines a-b)` (review r2 nit)
            # §4XC M2: bounded and never through a link — a plain `open()`
            # followed `<jid>.log` -> /dev/zero (one endless line, host memory
            # without limit). A log over the jobs read cap is not stamped
            # delivered from here (the wake carries it instead).
            import io as _io
            from ..sandbox.jobs import _LOG_READ_CAP
            from ..utils.host_paths import read_capped
            # §4XC r1: walked from the RESOLVED workspace with O_NOFOLLOW at
            # every component (rootless, a `.jobs` swapped for a link was followed)
            from pathlib import Path
            from ..sandbox.jobs import _host_path_under
            _ws_root = Path(sup.sandbox.host_workspace).resolve()
            _raw = read_capped(_host_path_under(_ws_root, sup.host_dir / f"{jid}.log",
                                                sup.sandbox.host_workspace),
                               _LOG_READ_CAP + 1, root=_ws_root)
            if len(_raw) > _LOG_READ_CAP:
                return None
            _lines = [ln.rstrip("\n") for ln in _io.TextIOWrapper(_io.BytesIO(_raw), encoding="utf-8", errors="replace")]
        except (OSError, ValueError):
            return None
        last = next((ln.strip() for ln in reversed(_lines) if ln.strip()), "")
        if not last or not seen(_lines, last):
            return None
        if not _delivers(sup, jid):
            return None
        sup.mark_woken(jid)
        return jid
    except Exception:  # noqa: BLE001
        logger.debug("job log read: wake not marked", exc_info=True)
        return None


def mark_job_log_read(sandbox_manager, requested_path: str, shown_text: str,
                      finished_before=frozenset()) -> Optional[str]:
    """§4UO: a `file_system read` of a FINISHED job's log delivers it, like `run collect` does.

    The promotion banner itself points the model at `.jobs/<id>.log` (file_system read). A model that read it
    there got the result, but the wake was never stamped — so a second, autonomous turn re-reported the same
    output as "the user has not seen this" (req 671eea0c, job-d36bc23e, 2026-11-14). Seen = the read's own
    header shows the end (`_read_shows_the_end`); the rest is `_deliver_if_seen`."""
    _m = _JOB_LOG_PATH_RE.search(str(requested_path or "").replace("\\", "/").strip())
    if not _m:
        return None
    _shown = str(shown_text or "")
    return _deliver_if_seen(sandbox_manager, _m.group(1),
                            lambda lines, last: _read_shows_the_end(_shown, len(lines), last), finished_before)


#: §4UO: how many of the log's last non-empty lines an output must carry, in order, to have shown its end
JOB_TAIL_SEEN_LINES = 20
_JOB_LOG_IN_TEXT_RE = re.compile(r"\.jobs/(job-[0-9a-f]{8})\.log\b")


def _output_shows_the_tail(output: str, lines, k: int = JOB_TAIL_SEEN_LINES) -> bool:
    """The log's last ``k`` non-empty lines (all of them, for a shorter log) appear in ``output`` as consecutive
    non-empty lines, in order, compared stripped. A `tail -n 50`, a `cat` or the last page of a chunked read
    passes; a `head`, a `grep` or a `tail -n 5` of a longer log does not (the wake still carries the end)."""
    want = [ln.strip() for ln in lines if ln.strip()][-k:]
    have = [ln.strip() for ln in str(output or "").splitlines() if ln.strip()]
    if not want or len(have) < len(want):
        return False
    n = len(want)
    return any(have[i:i + n] == want for i in range(len(have) - n + 1) if have[i] == want[0])


def mark_job_log_output(sandbox_manager, command: str, output: str,
                        finished_before=frozenset()) -> Optional[str]:
    """§4UO (open item): an `execute` that printed a finished job's log — `tail -n 60 .jobs/<id>.log`, `cat …` —
    delivers it like a `file_system read` does. The command must name exactly one job log; the output must show
    the log's tail (`_output_shows_the_tail`). Returns the stamped job id, else None. Never raises."""
    try:
        ids = set(_JOB_LOG_IN_TEXT_RE.findall(str(command or "")))
        if len(ids) != 1:
            return None
        _out = str(output or "")
        return _deliver_if_seen(sandbox_manager, ids.pop(), lambda lines, last: _output_shows_the_tail(_out, lines),
                                finished_before)
    except Exception:  # noqa: BLE001
        return None


def mark_job_log_chunk(sandbox_manager, requested_path: str, chunk_text: str,
                       finished_before=frozenset()) -> Optional[str]:
    """§4UO (open item): the page of a `file_system read_chunked` that holds the log's tail delivers it."""
    _m = _JOB_LOG_PATH_RE.search(str(requested_path or "").replace("\\", "/").strip())
    if not _m:
        return None
    _txt = str(chunk_text or "")
    return _deliver_if_seen(sandbox_manager, _m.group(1), lambda lines, last: _output_shows_the_tail(_txt, lines),
                            finished_before)


async def _collect(context, reg, row, origin) -> ToolOutcome:
    if row["lifetime"] != "job":
        return _refuse(f"{row['name']!r} is a {row['lifetime']} — `collect` reads a finished job; use `logs`")
    if row["ended_at"] is not None:
        # r2 minor 4: an ended run keeps its recorded end (a stopped lab job re-probes as `lost`);
        # the probe only fetches its output
        _s, _n, detail = await _probe(context, row, origin)
        if detail.get("refused"):
            return _kept_job_refusal(row)
        if _s == "unknown":
            return _out(f"[run {row['name']} {row['state']}] could not read its result now ({_n}).",
                        OutcomeStatus.UNRESOLVED, changed=False, code="run_unreachable")
        state, note = row["state"], row["state_note"]
        if detail.get("exit_code") is None:
            # r3 minor 1: the recorded end ("exit N") when the backend no longer has the code
            import re as _re
            _m = _re.fullmatch(r"exit (-?\d+)", str(note or "").strip())
            if _m:
                detail = {**detail, "exit_code": int(_m.group(1))}
    else:
        state, note, detail = await _probed(context, reg, row, origin)
        if detail.get("refused"):
            return _kept_job_refusal(row)
    if state in ("running", "unknown"):
        return _out(f"[run {row['name']} — {state}{(': ' + note) if note else ''}] no result yet; collect it "
                    "when it has ended (collect does not wait — `run status` shows when it has).",
                    OutcomeStatus.UNRESOLVED, changed=False, code="run_still_running")
    code = detail.get("exit_code")
    cut_note = ""
    if row["backend"] == "jobs":
        _, jobs = _supervisors(context)
        tail = await asyncio.to_thread(jobs.log_tail, row["backend_ref"], 80) if jobs is not None else ""
        # review (§4NS): the SAME exit reading as the wake and the old `jobs collect` — the stage-status marker is
        # ours, and a `| head` / `find … 2>/dev/null` that exited 1/141 with output is not a failure
        try:
            from .execute import _normalise_exit, _take_status, status_failures_of_job
            tail, _, _ = _take_status(str(tail or ""))
            # §4UY C9: the failures the job's ERR trap recorded in its status file
            _entry = jobs.get(row["backend_ref"]) if jobs is not None else None
            _fails = await asyncio.to_thread(status_failures_of_job, (_entry or {}).get("command"),
                                             getattr(getattr(jobs, "sandbox", None), "host_workspace", None))
            if isinstance(code, int):
                code = _normalise_exit(row["command"] or "", code, tail, _fails)
        except Exception:  # noqa: BLE001
            logger.debug("collect: exit not normalised", exc_info=True)
        if jobs is not None and _delivers(jobs, row["backend_ref"]):
            # review (§4NS probe-d28bd3a4): a job its owner or its starter collected is delivered — its wake must
            # not report it again. review r2: anyone else's collect (a leaf, a scheduled task reading the owner's
            # job) leaves the wake, which carries the owner's waiting work on
            try:
                await asyncio.to_thread(jobs.mark_woken, row["backend_ref"])
            except Exception:  # noqa: BLE001
                logger.debug("collect: wake not marked", exc_info=True)
    elif detail.get("gone"):
        # §4UD F11: the lab went (the probe's 404) — say it; an empty result read as "no output"
        tail = "[its lab was destroyed — the job's output went with the lab]"
    else:
        tail = str(detail.get("output_tail") or "")
        if detail.get("output_truncated"):
            cut_note = _lab_log_cut_note(row, detail)
    head = (f"[run {row['name']} {state}" + (f" exit={code}" if code is not None else "")
            + (" — the exit code was not recorded: judge it by the output" if state == "exited" and code is None
               else "") + "]")
    ok = state == "exited" and code == 0
    # review r3: an `exited` job whose exit nobody knows is unresolved, not failed (the stored verdict agrees)
    unknown = state == "exited" and code is None
    return _out(f"{head}\nEXIT CODE: {code if code is not None else 'none'}\n{_cap(str(tail))}{cut_note}",
                OutcomeStatus.OK if ok else OutcomeStatus.UNRESOLVED if unknown else OutcomeStatus.FAILED,
                changed=False, code=None if ok else "run_exit_unknown" if unknown else "run_job_failed")


async def _app_url(context, reg, row, origin) -> ToolOutcome:
    state, note, detail = await _probed(context, reg, row, origin)
    if state == "unknown":
        return _out(f"RUN ERROR: could not read {row['name']!r}'s address — {note}.", OutcomeStatus.UNRESOLVED,
                    changed=False, code="run_unreachable")
    if not detail.get("url") and detail.get("address"):
        from .labs import tcp_example
        return _out(f"{row['name']}: TCP {detail['address']} (stable tailnet host:port, not a web URL — "
                    f"{tcp_example(detail['address'])}; "
                    f"{state}" + (f", {note}" if note else "") + ")", OutcomeStatus.OK, changed=False)
    if not detail.get("url"):
        return _out(f"{row['name']}: {state}" + (f" ({note})" if note else "") + " — no published address.",
                    OutcomeStatus.OK, changed=False)
    return _out(f"{row['name']}: {detail['url']} (stable address on the tailnet; {state}"
                + (f", {note}" if note else "") + ")", OutcomeStatus.OK, changed=False)


async def _app_logs(context, row, origin, lines) -> ToolOutcome:
    from .labs import LabsNoAnswer, LabsUnreachable, _call, kept_touch_refusal
    _why = kept_touch_refusal(origin, "logs")           # §4UD F12: BEFORE any host call, as `lab logs` does
    if _why:
        return _refuse(f"{row['name']!r} is a kept app (production) — {_why}", "run_not_allowed")
    state, note, detail = await _probe(context, row, origin)
    if not detail.get("lab_id"):
        return _out(f"RUN ERROR: {row['name']!r} has no serving lab ({state}{': ' + note if note else ''}).",
                    OutcomeStatus.FAILED, changed=False, code="run_unreachable")
    try:
        st, body = await _call(context, "GET", f"/v1/labs/{detail['lab_id']}/logs", origin=origin,
                               params={"member": detail.get("member"), "tail": _lines(lines)})
    except (LabsUnreachable, LabsNoAnswer) as e:
        return _out(f"RUN ERROR: could not read the logs — {e}.", OutcomeStatus.FAILED, changed=False,
                    code="run_unreachable")
    if st != 200 or not isinstance(body, dict):
        return _out(f"RUN ERROR: the labs host answered {st} for the logs.", OutcomeStatus.FAILED, changed=False,
                    code="run_unreachable")
    return _out(f"[run {row['name']} logs — {state} on {detail['lab_id']}/{detail.get('member')}]\n"
                + _cap(str(body.get("logs") or "")), OutcomeStatus.OK, changed=False)


async def _ws_server_state(svc, row) -> Optional[bool]:
    """§4XD r5 m6: a workspace server's process — True running, False exited or its service row gone (or another
    start's), None unknown (no sandbox, no answer)."""
    if svc is None:
        return None
    try:
        e = {x.get("key"): x for x in await asyncio.to_thread(svc.list_entries)}.get(row["backend_ref"])
        if e is None or (row["backend_token"] and str(e.get("token") or "") != row["backend_token"]):
            return False
        # r6: never resume or create the sandbox for a url (no container running → unknown)
        return await asyncio.to_thread(lambda: svc._entry_state(e, provision=False))
    except Exception:  # noqa: BLE001
        return None


async def _listening_or_unknown(svc, row) -> Optional[bool]:
    """§4XD r4: does a workspace server's port answer? None when it cannot be told (no sandbox, the process's state
    unknown, the check itself failed)."""
    if svc is None:
        return None
    try:
        e = {x.get("key"): x for x in await asyncio.to_thread(svc.list_entries)}.get(row["backend_ref"])
        if e is not None and await asyncio.to_thread(lambda: svc._entry_state(e, provision=False)) is None:
            return None
        return bool(await asyncio.to_thread(svc._port_listening, row["port"]))
    except Exception:  # noqa: BLE001
        return None


async def _url(context, row, origin) -> ToolOutcome:
    if row["lifetime"] != "server":
        return _refuse(f"{row['name']!r} is a {row['lifetime']} — only a server has an address")
    if not row["port"]:
        return _out(f"{row['name']}: a portless server — it has no address.", OutcomeStatus.OK, changed=False)
    if row["place"] == "workspace":
        svc, _ = _supervisors(context)
        live = await _ws_server_state(svc, row)
        if live is None:
            return _out(f"{row['name']}: whether it runs is UNKNOWN (the sandbox did not answer) — `run status "
                        f"name={row['name']}` checks again.", OutcomeStatus.UNRESOLVED, changed=False,
                        code="run_unreachable")
        if live is False:
            # r5 m6: no port probe — the port may be someone else's now; the mark is kept
            return _refuse(f"{row['name']!r} is not running (its process exited or its service row is gone) — it "
                           f"has no address now; `run restart name={row['name']}` starts it again", "run_ended")
        pend = _listen_pending(row)
        if pend is not None:
            # §4XD r3 M2b: never an address that does not answer, without saying so
            ok = await _listening_or_unknown(svc, row)
            if ok is None:
                return _out(f"{row['name']}: http://127.0.0.1:{row['port']}/ — whether it answers is UNKNOWN (the "
                            f"sandbox did not answer the check); it was not listening when last seen. `run status "
                            f"name={row['name']}` checks again.", OutcomeStatus.UNRESOLVED, changed=False,
                            code="run_unreachable")
            if ok:
                from ..memory.run_registry import registry_for
                _rg = registry_for(context)
                if _rg is not None:
                    _rg.set_meta(row["run_id"], listen_pending_since=None)
            else:
                return _out(f"{row['name']}: http://127.0.0.1:{row['port']}/ is NOT answering — "
                            f"{_not_listening_note(row, row['port'], pend)}; its process runs. Do not hand this "
                            f"address on yet: `run status name={row['name']}` says when it answers.",
                            OutcomeStatus.UNRESOLVED, changed=False, code="run_not_listening_yet")
        reach = str(_meta(row).get("reach") or "")
        if not reach:
            svc, _ = _supervisors(context)
            reach = await asyncio.to_thread(_reach, svc, {"port": row["port"]}) if svc is not None else ""
        if reach == "host":
            # §4XD minor: the address the START gave (published to the host), not "not published"
            from ..sandbox.services import REMOTE_SERVE_SCRIPT, STATIC_PUBLISH_ROUTE
            return _out(f"{row['name']}: http://127.0.0.1:{row['port']}/ — inside the workspace (the browser tool "
                        f"reaches it) and on the host at the same address (published). From another device on the "
                        f"tailnet: the owner runs `{REMOTE_SERVE_SCRIPT} {row['port']}` ON THE HOST (not in the "
                        f"sandbox). " + STATIC_PUBLISH_ROUTE,
                        OutcomeStatus.OK, changed=False)
        return _out(f"{row['name']}: http://127.0.0.1:{row['port']}/ inside the workspace (the browser tool "
                    "reaches it; it is not published to the host or the tailnet).", OutcomeStatus.OK, changed=False)
    # §4UD F5: a lab port its template publishes HAS a tailnet URL (the lab's own detail lists it) — this said
    # "not exposed" for every lab server
    from .labs import LabsNoAnswer, LabsUnreachable, _call
    lab_id, _, member = row["place"].partition("/")
    probe = f"`lab http lab_id={lab_id} member={member} port={row['port']}`"
    try:
        st, det = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin)
    except (LabsUnreachable, LabsNoAnswer) as e:
        return _out(f"RUN ERROR: could not read {row['name']!r}'s address — the labs host did not answer ({e}).",
                    OutcomeStatus.UNRESOLVED, changed=False, code="run_unreachable")
    det = det if isinstance(det, dict) else {}
    if st == 404 and det.get("error") == "unknown_lab":
        return _refuse(f"{row['name']!r}: its lab {lab_id} is gone — it has no address", "run_ended")
    if st != 200:
        return _out(f"RUN ERROR: the labs host answered {st} for {lab_id} — {row['name']!r}'s address was not read.",
                    OutcomeStatus.FAILED, changed=False, code="run_unreachable")
    for m in det.get("members") or []:
        if not isinstance(m, dict) or str(m.get("name") or "") != member:
            continue
        for p in m.get("ports") or []:
            try:
                same = isinstance(p, dict) and int(p.get("container")) == int(row["port"])
            except (TypeError, ValueError):
                same = False
            if same and p.get("url"):
                return _out(f"{row['name']}: {p['url']} (published on the tailnet by the lab"
                            + (f"; home network: {p['lan_url']}" if p.get("lan_url") else "")
                            + f"; the address goes when the lab does). From here, probe it with {probe}.",
                            OutcomeStatus.OK, changed=False)
    return _out(f"{row['name']}: not published — the lab's template publishes no port {row['port']} of {member} "
                f"(`lab status lab_id={lab_id}` lists the published ports). Probe it with {probe}.",
                OutcomeStatus.OK, changed=False)


async def _stop(context, reg, row, origin) -> ToolOutcome:
    svc, jobs = _supervisors(context)
    be = row["backend"]
    # probe FIRST (review r1 M1, minor 1): a run that already ended is reported as it is,
    # never "stopped" over its real end, and nothing is sent by name to a backend
    state, note, _pd = await _probe(context, row, origin)
    if _pd.get("moving"):
        return _refuse(f"{row['name']!r}: {note}", "run_being_moved")
    if state == "replaced":
        reg.set_state(row["run_id"], "replaced", note)
        return _refuse(f"{row['name']!r} was replaced by a start outside `run` — not stopping that one",
                       "run_replaced")
    if state in _ENDED:
        reg.set_state(row["run_id"], state, note)
        gone = await _forget_dead_service(context, row) if be == "services" else ""
        return _out(f"[run {row['name']}] already {state}" + (f" ({note})" if note else "") + " — nothing to stop."
                    + gone, OutcomeStatus.OK, changed=bool(gone and "was removed" in gone), code="run_ended")
    if be == "labs_app":
        if state in ("app_stopped", "staged"):
            return _out(f"[run {row['name']}] already {state} — nothing to stop.", OutcomeStatus.OK, changed=False)
        return await _app_op(context, reg, row, origin, "stop")
    if be == "services":
        if svc is None:
            return _out("RUN ERROR: the sandbox is not running.", OutcomeStatus.FAILED, changed=False,
                        code="sandbox_unavailable")
        text = await asyncio.to_thread(svc.stop, row["backend_ref"])
    elif be == "jobs":
        if jobs is None:
            return _out("RUN ERROR: the sandbox is not running.", OutcomeStatus.FAILED, changed=False,
                        code="sandbox_unavailable")
        _ok, text = await asyncio.to_thread(jobs.cancel, row["backend_ref"])
        if not _ok:
            # r2 minor 3: it may have ended on its own between the probe and the cancel — record
            # THAT end; but a refused kill ("could not kill … left RUNNING", r3 MAJOR 1) is a failure
            st2, n2, _ = await _probe(context, row, origin)
            if st2 in _ENDED:
                reg.set_state(row["run_id"], st2, n2)
                return _out(f"[run {row['name']}] already {st2}" + (f" ({n2})" if n2 else "") + f" — {text}",
                            OutcomeStatus.OK, changed=False)
            if st2 == "running":
                return _out(f"RUN ERROR: {row['name']!r} is still running — the stop failed: {text}",
                            OutcomeStatus.FAILED, changed=False, code="run_stop_failed")
            return _out(f"[run {row['name']}] the stop was refused ({text}) and the check got no answer "
                        f"({n2}) — `run status name={row['name']}` shows it.", OutcomeStatus.UNRESOLVED,
                        changed=None, code="run_unverified")
    else:
        from .labs import LabsNoAnswer, LabsUnreachable, _call, _unreachable
        lab_id, _, job_id = row["backend_ref"].partition("/")
        try:
            st, body = await _call(context, "DELETE", f"/v1/labs/{lab_id}/jobs/{job_id}", origin=origin)
        except LabsUnreachable as e:
            return _unreachable(context, str(e))
        except LabsNoAnswer as e:
            return _out(f"RUN ERROR (no_answer): the labs host did not answer ({e}) — it may have stopped; "
                        "check with `run status`.", OutcomeStatus.UNRESOLVED, changed=None, code="run_no_answer")
        body = body if isinstance(body, dict) else {}
        if st == 404 and body.get("error") == "unknown_lab":
            from .labs import lab_on_other_host
            other = await lab_on_other_host(context, lab_id, origin)
            if other:                                            # review 11-05 M3
                from .labs import other_host_phrase
                return _out(f"RUN ERROR: run {row['name']} is on a lab made on {other_host_phrase(other)} — it was "
                            "NOT stopped.", OutcomeStatus.FAILED, changed=False,
                            code="run_stop_failed")
            reg.set_state(row["run_id"], "lost", "its lab was destroyed")
            return _out(f"[run {row['name']}] already gone: its lab was destroyed.", OutcomeStatus.OK, changed=False)
        if st >= 300:
            return _out(f"RUN ERROR: the labs host refused the stop ({st} {body.get('error')}).",
                        OutcomeStatus.FAILED, changed=False, code="run_stop_failed")
        # the DELETE's own answer decides (review r1 minor 2: a later GET never says `killed`)
        if body.get("state") == "running":
            return _out(f"RUN ERROR: {row['name']!r} is still running after the stop.", OutcomeStatus.FAILED,
                        changed=None, code="run_stop_failed")
        reg.set_state(row["run_id"], "stopped", "killed" if body.get("killed") else "")
        pretty_log("Run Stop", f"{row['name']} {row['lifetime']} {row['place']} [{row['run_id']}] by {origin}",
                   icon=Icons.STOP)
        return _out(f"[run {row['name']} stopped]\n{job_id} {body.get('state')}", OutcomeStatus.OK, changed=True)
    state, note, _ = await _probe(context, row, origin)
    if state in ("running",):
        return _out(f"RUN ERROR: {row['name']!r} is still running after the stop.\n{_cap(str(text))}",
                    OutcomeStatus.FAILED, changed=None, code="run_stop_failed")
    if state == "unknown":
        return _out(f"[run {row['name']}] stop sent, but the backend did not answer the check ({note}) — "
                    f"`run status name={row['name']}` shows it.\n{_cap(str(text))}", OutcomeStatus.UNRESOLVED,
                    changed=None, code="run_unverified")
    # r4 minor 1: `svc.stop` removes the service row, so the check reads `lost` — that is THIS stop
    reg.set_state(row["run_id"], "stopped", "stopped by run" if state == "lost" else note)
    pretty_log("Run Stop", f"{row['name']} {row['lifetime']} {row['place']} [{row['run_id']}] by {origin}",
               icon=Icons.STOP)
    return _out(f"[run {row['name']} stopped]\n{_cap(str(text))}", OutcomeStatus.OK, changed=True)


async def _restart(context, reg, row, origin) -> ToolOutcome:
    # §4XD r1 minor 6: read the row AGAIN under the name lock — a second restart queued behind the first got the
    # row as it was before (then probed it `replaced` by its own restart: "not restarting by name — it could reach
    # another project's service")
    cur = reg.get(row["run_id"]) or row
    if cur["ended_at"] is not None:
        newer = reg.live_by_name(str(cur["owner"]), str(cur["name"]))
        if newer is not None and newer["run_id"] != cur["run_id"]:
            return _refuse(f"{cur['name']!r} is already running again as {newer['run_id']} (started after this "
                           f"run ended) — nothing was restarted; `run restart name={cur['name']}` restarts that one",
                           "run_exists")
    if row["backend"] == "labs_app":
        return await _app_op(context, reg, row, origin, "restart")
    if row["lifetime"] == "job":
        return _refuse("a job is not restarted — `run start` it again (a job runs once)")
    if row["backend"] == "services":
        svc, _ = _supervisors(context)
        if svc is None:
            return _out("RUN ERROR: the sandbox is not running.", OutcomeStatus.FAILED, changed=False,
                        code="sandbox_unavailable")
        # r12: a restart runs the stored command again — under the start's guards as they are NOW (a project
        # released since the start, a deny-list rule added)
        _blocked = _shell_guard_refusal(context, row["owner"], row["command"] or "") or await _egress_refusal(context)
        if _blocked is not None:
            return _blocked
        from ..sandbox.services import split_key
        state, note, _pd = await _probe(context, row, origin)
        if _pd.get("moving"):
            return _refuse(f"{row['name']!r}: {note}", "run_being_moved")
        key = str(row["backend_ref"] or "")
        if state == "replaced" or (state == "lost" and ":" not in key):
            # a `lost` run is started again only under its own FULL key (a bare name could reach another
            # project's service); `replaced`: another start holds the key
            if row["ended_at"] is None:
                reg.set_state(row["run_id"], state, note)
            return _refuse(f"{row['name']!r} is {state} ({note}) — not restarting by name (it could reach "
                           "another project's service)", "run_replaced")
        if state == "lost" and row["ended_at"] is None:
            reg.set_state(row["run_id"], state, note)

        async def _go():
            # shielded (review r2 M2): restart → record completes even if the turn is cancelled
            if _stop_asked():
                return "not_started", _NOT_STARTED, None
            try:
                ents = {x.get("key"): x for x in await asyncio.to_thread(svc.list_entries)}
                if key in ents:
                    # r2 m2: the supervisor re-runs ITS stored command (a sandbox-writable registry) — the guard
                    # checks that command too, not only the run's own
                    _ec = str(ents[key].get("command") or "")
                    _b2 = _shell_guard_refusal(context, row["owner"], _ec) if _ec.strip() else None
                    if _b2 is not None:
                        return "blocked", _b2, None
                    text = await asyncio.to_thread(svc.restart, key)
                else:
                    # §4XD: the service row is gone (a `run stop`, a failed start, the supervisor forgot a dead
                    # row): start the STORED command again under the run's own key, on its old port if free
                    # r1 M1: the command the supervisor LAUNCHED (its hardcoded port rewritten to the granted
                    # one), never the command as asked — that bound the old literal while the lease moved
                    half, nm = split_key(key)
                    _cmd, _port, _kw = _relaunch_args(row)
                    text = await asyncio.to_thread(svc.start, nm, _cmd, port=_port, project_id=half, **_kw)
                e = {x.get("key"): x for x in await asyncio.to_thread(svc.list_entries)}.get(key)
                alive = await asyncio.to_thread(svc._entry_state, e) if e is not None else False
            except Exception as ex:  # noqa: BLE001
                return "error", f"{type(ex).__name__}: {ex}", None
            live_row = row["ended_at"] is None          # r4 minor 3: never rewrite a recorded end
            new_token = bool(e and e.get("token") and str(e.get("token")) != row["backend_token"])
            verdict = _supervisor_failure(text)
            slow = bool(new_token and verdict == "service_failed_to_bind" and alive is True)
            if slow:
                verdict = ""                         # r2 M1: alive, not listening yet — kept, never killed
            if new_token and verdict:
                # §4XD B-A (CRIT): the supervisor declared the relaunch FAILED — never "restarted"
                info = await _record_failed_start(reg, svc, key, row["name"], row["command"], row["owner"], origin,
                                                  e, verdict, meta={"leaf": _restart_leaf(row)})
                if live_row:
                    reg.set_state(row["run_id"], "stopped", f"restarted as {info.get('rid')}; that start failed")
                return "verdict", text, info
            if new_token and alive is not False:
                _where = await asyncio.to_thread(_reach, svc, e)
                rid = reg.add(name=row["name"], place="workspace", lifetime="server", command=row["command"],
                              port=e.get("port"), owner=row["owner"], origin=origin, backend="services",
                              backend_ref=key, backend_token=str(e.get("token")),
                              # review: a leaf's server keeps its leaf tag across a restart (else its end
                              # skipped it — a workspace server has no TTL)
                              meta={"leaf": _restart_leaf(row), "reach": _where or None, **_launch_meta(e),
                                    **({"listen_pending_since": time.time()} if slow else {})})
                if rid is None:
                    # r3 minor 2: never left running untracked
                    gone = await _svc_undo(svc, key)
                    if live_row:
                        reg.set_state(row["run_id"], "stopped" if gone else "lost",
                                      "restarted, then stopped: not recorded" if gone
                                      else "restarted but not recorded, and the stop failed")
                    return "unrecorded", text, gone
                if live_row:
                    reg.set_state(row["run_id"], "stopped", f"restarted as {rid}")
                return ("slow" if slow else "ok"), text, (e, rid)
            if not new_token and alive is True:
                # r2 M1: the old process survived the kill — the run is still RUNNING, nothing changed
                if row["ended_at"] is None:
                    reg.set_state(row["run_id"], "running", "a restart could not stop it", revive=True)
                return "survived", text, None
            if alive is None:
                return "unverified", text, None          # r4 minor 3: no answer is not "failed"
            if live_row:
                reg.set_state(row["run_id"], "failed", "the restart did not come up")
            return "failed", text, None
        kind, text, extra = await asyncio.shield(_go())
        if kind == "blocked":
            return text
        if kind == "slow":
            e, rid = extra
            return _not_listening_yet(row["name"], e.get("port"), rid, text, "restarted")
        if kind == "ok":
            e, rid = extra
            return _out(f"[run {row['name']} restarted — port {e.get('port')}, {rid}]\n{_cap(str(text))}",
                        OutcomeStatus.OK, changed=True)
        if kind == "verdict":
            return _failed_start_result(row["name"], text, extra, "restart")
        if kind == "survived":
            return _out(f"RUN ERROR: the restart could not stop the running server — it is still running as "
                        f"before.\n{_cap(str(text))}", OutcomeStatus.FAILED, changed=False, code="run_restart_failed")
        if kind == "not_started":
            return _out(text, OutcomeStatus.REJECTED, changed=False, code="run_stopped_by_user")
        if kind == "unverified":
            return _out(f"[run {row['name']}] restart sent, but the sandbox did not answer the check — "
                        f"`run status name={row['name']}` shows it.\n{_cap(str(text))}", OutcomeStatus.UNRESOLVED,
                        changed=None, code="run_unverified")
        if kind == "unrecorded":
            what = ("so the server was stopped again" if extra else
                    f"and stopping it again FAILED — it may still run as service {row['backend_ref']}")
            return _out(f"RUN ERROR: the run registry did not record the restart, {what}.",
                        OutcomeStatus.FAILED, changed=True, code="run_registry_unavailable")
        return _out(f"RUN ERROR: the restart did not come up.\n{_cap(str(text))}", OutcomeStatus.FAILED,
                    changed=None, code="run_start_failed")
    # a lab server: stop, then start the same command again
    if origin in ("autopilot", "probe"):
        # r12 F5: the start's own rule is checked BEFORE the stop — it was after, so a refused start left the
        # server stopped ("The old server WAS stopped; starting it again failed: … KEPT")
        from .labs import LabsNoAnswer, LabsUnreachable, _call
        _lid = row["place"].partition("/")[0]
        try:
            _st, _det = await _call(context, "GET", f"/v1/labs/{_lid}", origin=origin)
        except (LabsUnreachable, LabsNoAnswer) as e:
            return _out(f"RUN ERROR (no_answer): the labs host did not answer ({e}) — nothing was stopped or "
                        "started.", OutcomeStatus.FAILED, changed=False, code="run_no_answer")
        if _st == 200 and isinstance(_det, dict):
            _no = _lab_start_refusal(_det, origin, row["owner"], _lid)
            if _no is not None:
                return _no
    stopped = await _stop(context, reg, row, origin)
    if stopped.status is not OutcomeStatus.OK:
        return stopped
    lab_id, _, member = row["place"].partition("/")
    # review r2: a restart is the same run — it keeps the old row's leaf on both paths (workspace and lab)
    started = await _start_lab(context, reg, row["owner"], origin, row["name"], row["command"], lab_id, member,
                               row["lifetime"], row["port"], meta={"leaf": _restart_leaf(row)})
    if started.status is not OutcomeStatus.OK:
        was = bool(getattr(stopped, "world_changed", False))
        lead = ("The old server WAS stopped; starting it again failed:" if was
                else "The old server had already ended; starting it again failed:")
        return ToolOutcome(f"{lead}\n{started}", status=started.status, reason_code=started.reason_code,
                           world_changed=True if was else started.world_changed)
    return started


# ------------------------------------------------------------------ rows that follow their backend (§4XD A-M1/A-M2)

def follow_service_change(context, key: str, old_token: str, verdict=None, how: str = "") -> int:
    """§4XD A-M1: the services supervisor restarted (or stopped) ``key`` OUTSIDE `run` (the release rehearsal) — the
    run row that pointed at the old process follows it: the new token and port (live again: the process runs), or
    ended when the service row is gone. Without this the row probed `replaced` and the server became unreachable from
    every `run` action. ``verdict``: the supervisor's result (a declared failure is written into the note). Sync (the
    rehearsal is); returns rows updated. Never raises."""
    n = 0
    try:
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        svc, _ = _supervisors(context)
        if reg is None or svc is None or not key or not old_token:
            return 0
        rows = [r for r in reg.rows(None) if r["backend"] == "services" and r["backend_ref"] == key
                and r["backend_token"] == old_token]
        if not rows:
            return 0
        row = rows[-1]
        e = {x.get("key"): x for x in svc.list_entries()}.get(key)
        bad = _supervisor_failure(verdict) if verdict is not None else ""
        if e is None:
            reg.set_state(row["run_id"], "stopped", f"stopped by {how or 'a call outside `run`'}")
            return 1
        tok = str(e.get("token") or "")
        if tok and tok != old_token:
            note = f"restarted by {how or 'a call outside `run`'}" + (f"; its check failed ({bad})" if bad else "")
            n += int(reg.retarget(row["run_id"], token=tok, port=e.get("port"), note=note))
            # r1 M1: what now runs under the row; r4: a new process — the old not-listening mark is not its
            reg.set_meta(row["run_id"], listen_pending_since=None, **_launch_meta(e))
    except Exception:  # noqa: BLE001
        logger.warning("run row did not follow its service", exc_info=True)
    return n


def reown_conversation_runs(context, project_id: str, files=None) -> list:
    """§4XD A-M2: a conversation PROMOTED to a project — its live runs move with it (owner computed per call, so the
    rows were left behind: the orphan kept its port and a second start of the name took the next port). Workspace
    runs and lab jobs move; a kept app stays (its host owner decides where it is probed). A name the project already
    runs stays the conversation's. Returns ``[(name, run_id, moved: bool, why)]``. Never raises.

    §4XE r1 (operator: promotion COPIES, servers follow): ``files`` — the promotion's `tools.projects.PromotionCopy`.
    A server's WHOLE folder is copied into the project (same relative path) and the server follows the copy: stopped
    (verified), the copy made, started from it on the same port; a start from the copy that fails restarts the
    ORIGINAL under the conversation. A server running from the workspace root, outside it, over the copy bound,
    refused or in an unknown state stays with the conversation, untouched. Servers that ENDED (a sandbox rebuild above
    all) are listed with how to start them again — from the copy when their folder was copied. ``files=None``: the
    §4XD behaviour (moved keeping their folder)."""
    out: list = []
    try:
        conv = str(getattr(context, "conversation_key", "") or "")
        if not conv or not project_id:
            return out
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        if reg is None:
            return out
        dest = f"project:{project_id}"
        plans: list = []
        live = list(reg.rows(f"conversation:{conv}", live_only=True))
        if files is not None:
            _note_job_folders(context, files, live)
        for r in live:
            if files is not None and r["backend"] == "jobs":
                # §4XE r4 F2: a live job keeps writing the conversation's folder — it never follows a copy
                out.append((r["name"], r["run_id"], False,
                            f"job {r['name']} is still running in the conversation; collect it there"))
                continue
            if r["lifetime"] == "app":
                out.append((r["name"], r["run_id"], False, "a kept app stays where it was kept"))
            elif reg.live_by_name(dest, r["name"]) is not None:
                out.append((r["name"], r["run_id"], False, "the project already has a live run of that name"))
            elif r["backend"] == "services" and files is not None:
                p = _plan_follow(context, r, files)          # §4XE: servers follow a copy — planned, then by folder
                if isinstance(p, dict):
                    plans.append(p)
                else:
                    out.append(p)
            elif r["backend"] == "services":
                out.append(_reown_service_run(context, reg, r, dest, project_id))
            else:
                out.append((r["name"], r["run_id"], reg.set_owner(r["run_id"], dest), ""))
        if plans:
            out.extend(_follow_groups(context, reg, dest, project_id, files, plans))
        for name, rid, moved, _why in list(out):
            if moved:
                # §4XD r3 minor: the conversation's ENDED rows of a moved name never offer to start it again here
                for old in reg.rows(f"conversation:{conv}"):
                    if old["name"] == name and old["ended_at"] is not None and old["run_id"] != rid:
                        reg.set_meta(old["run_id"], moved_to={"project": project_id, "run_id": rid})
        if files is not None:
            said = {o[1] for o in out}                          # (a rolled-back server is said once, above)
            out.extend(x for x in _ended_conversation_servers(context, reg, conv, files) if x[1] not in said)
    except Exception:  # noqa: BLE001
        logger.warning("conversation runs not moved to the project", exc_info=True)
    return out


def _note_job_folders(context, files, live: list) -> None:
    """§4XE r4 F2: the workspace folder each live conversation job runs in (its workdir moved by its leading `cd`s,
    the same reader as a server's) — the promotion copies none of them. A job from the workspace root names no
    folder. Never raises."""
    _svc, jobs = _supervisors(context)
    try:
        ents = {str(e.get("id")): e for e in (jobs.list_entries() if jobs is not None else [])}
    except Exception:  # noqa: BLE001
        ents = {}
    for r in live:
        if r["backend"] != "jobs":
            continue
        try:
            e = ents.get(str(r["backend_ref"] or "")) or {}
            jf = _server_folder(files, str(e.get("workdir") or "") or None, str(r["command"] or e.get("command") or ""))
        except Exception:  # noqa: BLE001
            jf = None
        if jf:
            files.job_folders.setdefault(jf, f"job {r['name']}")


def _ended_conversation_servers(context, reg, conv: str, files) -> list:
    """§4XE (review m2): the conversation's servers that ENDED in the last days (a sandbox rebuild above all — they
    are kept for `run restart`) and run nowhere now: listed by a promotion with how to start them again — from the
    project's copy when their folder was copied (by another server's follow), else in the conversation.
    ``[(name, run_id, False, hint)]``."""
    out: list = []
    now = time.time()
    live = {r["name"] for r in reg.rows(f"conversation:{conv}", live_only=True)}
    seen: set = set()
    svc, _ = _supervisors(context)
    ents = {}
    try:
        ents = {x.get("key"): x for x in (svc.list_entries() if svc is not None else [])}
    except Exception:  # noqa: BLE001
        ents = {}
    for r in sorted(reg.rows(f"conversation:{conv}"), key=lambda x: float(x["ended_at"] or 0), reverse=True):
        if (r["backend"] != "services" or r["lifetime"] != "server" or r["ended_at"] is None
                or r["name"] in live or r["name"] in seen or r["state"] not in _RESTARTABLE_ENDED
                or now - float(r["ended_at"] or 0) > ENDED_SERVER_SHOWN_S or _meta(r).get("moved_to")):
            continue
        seen.add(r["name"])
        e = ents.get(str(r["backend_ref"] or ""))
        wd = (e or {}).get("workdir") or _meta(r).get("svc_workdir") or files.CONTAINER_ROOT
        cmd = str(r["command"] or "")
        srel = _server_folder(files, wd, cmd)
        why = f"ended ({r['state_note'] or r['state']})"
        if srel and files.copied_folder(srel):
            out.append((r["name"], r["run_id"], False,
                        f"{why}; its folder was copied to the project — start it there: `run start name={r['name']} "
                        f"lifetime=server command={files.rewrite(cmd, srel)!r}` (from "
                        f"{_follow_workdir(files, wd, srel)}); `run restart name={r['name']}` here starts the "
                        f"original"))
        else:
            out.append((r["name"], r["run_id"], False,
                        f"{why}; it stays with the conversation — `run restart name={r['name']}` there"))
    return out


def _server_folder(files, wd: Optional[str], cmd: str) -> Optional[str]:
    """§4XE r1: the workspace folder a promoted server follows (copied whole): the folder it RUNS in — its workdir
    moved by its leading `cd`s. "" = the root (it stays), None = outside the workspace's own files."""
    from ..sandbox.services import run_dir
    return files.workspace_rel(run_dir({"workdir": wd or files.CONTAINER_ROOT, "command": cmd}))


def _follow_workdir(files, wd: Optional[str], srel: str) -> Optional[str]:
    """Where a server whose folder ``srel`` was copied starts: its workdir's copy when the workdir is the root (a
    relative `cd` then reaches the copy) or inside the copied folder; else its workdir as it was (its command reaches
    the copy by an absolute path, rewritten)."""
    wrel = files.workspace_rel(wd or files.CONTAINER_ROOT)
    if wrel == "" or (wrel is not None and files._under(wrel, srel)):
        return files.container_dir(wrel)
    return wd


def _reown_service_run(context, reg, r, dest: str, project_id: str) -> tuple:
    """§4XD r2 M3 / r4: a workspace server moves WITH its service entry — or not at all (a row moved without its
    entry was invisible to every project services reader, and its old key blocked the name in the conversation).
    A DEAD server's entry is re-keyed. A RUNNING one moves by a restart under the project's key (stopped, started
    with its stored command on the same port): its state folder is in the running process's environment and its
    log is the file it writes, so they cannot move under it. UNKNOWN state: not touched, it stays with the
    conversation. (A promotion — §4XE — goes through `_plan_follow` / `_follow_groups`: its servers follow a COPY.)
    Returns ``(name, run_id, moved, note)``."""
    name, rid = r["name"], r["run_id"]
    svc, _ = _supervisors(context)
    key = str(r["backend_ref"] or "")
    tok = str(r["backend_token"] or "")
    if svc is None or ":" not in key or not callable(getattr(svc, "move_by_restart", None)):
        return (name, rid, False, "its service entry could not be moved (no sandbox)")
    try:
        e = next((x for x in svc.list_entries() if x.get("key") == key), None)
        if e is None or str(e.get("token") or "") != tok:
            return (name, rid, False, "its service entry is gone or another start's")
        # A-MINOR 1: an old row with no `svc_workdir` keeps its RECORDED folder (never the empty project folder)
        _wd_now = str(e.get("workdir") or "") or None
        _cmd, _port, _kw = _relaunch_args(r)
        new_wd = _kw.get("workdir") or _wd_now
        if svc._entry_state(e) is False:
            new_key = svc.rekey(key, project_id, tok)
            if not new_key:
                return (name, rid, False, "its service entry could not be moved (the project already has a service "
                                          "of that name, or both hold saved data)")
            if reg.set_owner(rid, dest, backend_ref=new_key):
                reg.set_meta(rid, svc_workdir=new_wd)
                return (name, rid, True, "moved (it was not running)")
            try:                                           # the row did not move: put the entry back
                svc.rekey(new_key, key.partition(":")[0], tok)
            except Exception:  # noqa: BLE001
                pass
            return (name, rid, False, "the run row could not be moved")
        # r5 m4: the command rebuilt from the run's own (the one the guard checked), never the registry's copy
        res = svc.move_by_restart(key, project_id, tok, command=_cmd, port=_port, workdir=new_wd,
                                  asked=_kw.get("_asked"))
    except Exception as ex:  # noqa: BLE001
        return (name, rid, False, f"its service entry could not be moved ({type(ex).__name__})")
    return _after_move(context, reg, r, dest, res, tok, svc)


def _plan_follow(context, r, files):
    """§4XE (operator: promotion copies, servers follow): how the live server row ``r`` would follow a copy of its
    folder — a plan dict — or why it stays with the conversation, untouched (a result tuple). Nothing is stopped or
    copied here.

    r2 M1: after the rewrite the folders its NEW command (in its new workdir) resolves to — the folder it runs in
    and the folder it serves (`run_dir`, `served_dir`) — must all lie inside the copy; a command that still reaches
    another folder (`cd /workspace && cd app`, `--directory ../static`) does not follow."""
    name, rid = r["name"], r["run_id"]
    svc, _ = _supervisors(context)
    key = str(r["backend_ref"] or "")
    tok = str(r["backend_token"] or "")
    if svc is None or ":" not in key or not callable(getattr(svc, "move_stop", None)):
        return (name, rid, False, "its service entry could not be moved (no sandbox)")
    try:
        e = next((x for x in svc.list_entries() if x.get("key") == key), None)
        if e is None or str(e.get("token") or "") != tok:
            return (name, rid, False, "its service entry is gone or another start's")
        _wd_now = str(e.get("workdir") or "") or None
        _cmd, _port, _kw = _relaunch_args(r)
        wd = _kw.get("workdir") or _wd_now          # A-MINOR 1: an old row keeps its RECORDED folder
        srel = _server_folder(files, wd, _cmd)
        stay = files.plan_folder(srel)
        alive = svc._entry_state(e, provision=False) if stay is None else None
        if stay is None and alive is None:
            stay = "its state is unknown (the sandbox did not answer) — not touched"
        if stay is None:
            new_wd = _follow_workdir(files, wd, srel)
            new_cmd = files.rewrite(_cmd, srel)
            outside = _reaches_outside(files, new_wd, new_cmd, srel)
            if outside:
                stay = f"its command also reaches {outside} outside the copy"
    except Exception as ex:  # noqa: BLE001
        return (name, rid, False, f"its service entry could not be moved ({type(ex).__name__})")
    if stay is not None:
        files.servers.append(f"{name} stayed ({stay})")
        return (name, rid, False, f"stays with the conversation ({stay}); its files are untouched")
    asked = _kw.get("_asked")
    if asked:
        asked = (files.rewrite(asked[0], srel), asked[1])
    files.reserve(srel)                              # r3 F5: the next folder is planned against what is left
    return {"r": r, "name": name, "rid": rid, "key": key, "tok": tok, "entry": dict(e), "srel": srel,
            "alive": alive, "new_wd": new_wd, "new_cmd": new_cmd, "port": _port, "asked": asked,
            "row_cmd": files.rewrite(str(r["command"] or ""), srel),
            "orig": {"command": _cmd, "port": _port, "workdir": wd, "asked": _kw.get("_asked")}}


def _reaches_outside(files, new_wd, new_cmd, srel: str) -> Optional[str]:
    """§4XE r2 M1: the first folder the rewritten command resolves to (where it runs, what it serves) that is NOT
    inside the copy of ``srel``; None when every one is."""
    from ..sandbox.services import run_dir, served_dir
    copy = files.container_dir(srel).rstrip("/")
    e = {"workdir": new_wd or files.CONTAINER_ROOT, "command": new_cmd}
    for d in (run_dir(e), served_dir(e)):
        d = os.path.normpath(str(d))
        if d != copy and not d.startswith(copy + "/"):
            return d
    return None


def _follow_groups(context, reg, dest: str, project_id: str, files, plans: list) -> list:
    """§4XE r2 M2: the planned servers, by folder — outermost first. Every promoted server whose folder lies inside
    (or is) the folder to copy is stopped first (verified), THEN the folder is copied once, then each starts from
    the copy (each with its own rollback to its original). A server that cannot be stopped: nothing of that folder
    is copied and the ones already stopped start again from their originals — all stay, said so. A dead server is
    re-keyed onto the copy once it exists.

    r3 F4: every server `move_stop` stopped ends started from the copy or rolled back to its original — an error
    while finishing one rolls that one back (`move_abort`) and the others go on."""
    out: list = []
    svc, _ = _supervisors(context)
    done: set = set()
    for p in sorted(plans, key=lambda x: (x["srel"].count("/"), len(x["srel"]))):
        if p["rid"] in done:
            continue
        folder = p["srel"]
        members = [q for q in plans if q["rid"] not in done and files._under(q["srel"], folder)]
        done.update(q["rid"] for q in members)
        handles: dict = {}
        try:
            out.extend(_follow_one_folder(context, reg, dest, project_id, files, svc, folder, members, handles))
        finally:
            for q in members:                       # r3 F4: never left stopped, never left "being moved"
                h = handles.pop(q["rid"], None)
                if h is not None:
                    out.append(_abort_one(context, reg, svc, files, q, h, "an error while it was moved"))
    return out


def _follow_one_folder(context, reg, dest, project_id, files, svc, folder, members, handles) -> list:
    """One folder of `_follow_groups`. ``handles``: the stopped servers not finished yet (run_id → `move_stop`
    handle) — an entry is taken out the moment its finish begins; what is left on an error is rolled back by the
    caller."""
    out: list = []
    blocked = None
    for q in members:
        if q["alive"] is not True:
            continue
        try:
            h = svc.move_stop(q["key"], project_id, q["tok"])
        except Exception as ex:  # noqa: BLE001
            h = {"ok": False, "why": f"its stop raised {type(ex).__name__}"}
        if not h.get("ok"):
            blocked = (q, str(h.get("why") or "it could not be stopped"))
            break
        handles[q["rid"]] = h
    if blocked is not None:
        bq, bwhy = blocked
        for q in members:
            if q["rid"] == bq["rid"]:
                files.servers.append(f"{q['name']} stayed ({bwhy})")
                out.append((q["name"], q["rid"], False, f"stays with the conversation ({bwhy})"))
                continue
            why = f"{bq['name']} in the same folder could not be moved ({bwhy}) — nothing of {folder}/ copied"
            if q["rid"] in handles:
                out.append(_finish_one(context, reg, dest, files, svc, q, handles, why, ready=False))
            else:
                files.servers.append(f"{q['name']} stayed ({why})")
                out.append((q["name"], q["rid"], False, f"stays with the conversation ({why})"))
        return out
    try:
        why = files.copy_folder(folder)               # (no supervisor lock held: other keys never wait)
    except Exception as ex:  # noqa: BLE001
        why = f"the copy raised {type(ex).__name__}"
    for q in members:
        if q["rid"] in handles:
            out.append(_finish_one(context, reg, dest, files, svc, q, handles, why, ready=why is None))
        elif why is not None:
            files.servers.append(f"{q['name']} stayed ({why})")
            out.append((q["name"], q["rid"], False, f"stays with the conversation ({why}); its files are "
                                                    f"untouched"))
        else:
            out.append(_follow_dead(reg, q, dest, project_id, files, svc))
    return out


def _finish_one(context, reg, dest, files, svc, q, handles, why, *, ready: bool) -> tuple:
    """Start one stopped server from the copy (``ready``) or back from its original — an error anywhere in it rolls
    it back (`_abort_one`)."""
    h = handles.pop(q["rid"])
    try:
        if ready:
            res = svc.move_finish(h, command=q["new_cmd"], port=q["port"], workdir=q["new_wd"], asked=q["asked"],
                                  rollback=True, original=q["orig"])
        else:
            res = svc.move_finish(h, ready=False, rollback=True, original=q["orig"])
        return _after_move(context, reg, q["r"], dest, res, q["tok"], svc, files=files, new_wd=q["new_wd"],
                           copy_why=why, row_cmd=q.get("row_cmd"))
    except Exception as ex:  # noqa: BLE001
        logger.warning("promotion: finishing the move of %s raised", q["key"], exc_info=True)
        return _abort_one(context, reg, svc, files, q, h, f"an error while it was moved ({type(ex).__name__})")


def _abort_one(context, reg, svc, files, q, h, why: str) -> tuple:
    """r3 F4: a stopped server whose move broke off — what the start under the project launched is stopped and the
    ORIGINAL starts again under the conversation. Never raises."""
    try:
        res = svc.move_abort(h, original=q["orig"], why=why)
    except Exception as ex:  # noqa: BLE001
        res = {"restored": False, "restore_text": f"Error: the rollback raised {type(ex).__name__}"}
    try:
        follow_service_change(context, q["key"], q["tok"], None if res.get("restored") else res.get("restore_text"),
                              "a promotion's rollback")
    except Exception:  # noqa: BLE001
        logger.warning("promotion: the run row of %s did not follow the rollback", q["key"], exc_info=True)
    back = _restored_text(q["name"], q["port"], res, svc, q["key"])
    if not res.get("restored"):
        try:                                       # r4: as `_after_move` does — the run says it is down
            reg.set_state(q["rid"], "failed", f"stopped for a promotion; the original's restart failed: "
                                              f"{str(res.get('restore_text') or '')[:120]} — `run restart "
                                              f"name={q['name']}`")
        except Exception:  # noqa: BLE001
            logger.warning("promotion: the run row of %s not marked failed", q["key"], exc_info=True)
    files.servers.append(f"{q['name']} rolled back ({why}; {back})")
    return (q["name"], q["rid"], False, f"rolled back: {why} — {back}")


def _restored_text(name, port, res, svc, key) -> str:
    """r3: what the rollback left — the original running again (on WHICH port: "same port" only when it is), or not
    restarted."""
    if not res.get("restored"):
        return (f"the original could NOT be restarted ({str(res.get('restore_text') or '')[:160]}) — "
                f"`run restart name={name}`")
    try:
        now = next((x.get("port") for x in svc.list_entries() if x.get("key") == key), None)
    except Exception:  # noqa: BLE001
        now = None
    if port and now and int(now) != int(port):
        return f"the original runs again under the conversation — NOW ON PORT {now}, was {port}"
    return "the original runs again under the conversation (same port)"


def _follow_dead(reg, q, dest: str, project_id: str, files, svc) -> tuple:
    """§4XE: a DEAD server whose folder was copied — its entry is re-keyed into the project, pointing at the copy
    (its next `run restart` starts it there). r2 m4: a re-key or a row move that fails leaves the original entry as
    it was (its own workdir and command, from the snapshot), and the result says the copy was made but it stays."""
    name, rid, key, tok, e = q["name"], q["rid"], q["key"], q["tok"], q["entry"]
    try:
        new_key = svc.rekey(key, project_id, tok, workdir=q["new_wd"], command=q["new_cmd"])
    except Exception:  # noqa: BLE001
        new_key = None
    if not new_key:
        files.servers.append(f"{name} stayed (its folder was copied; its entry could not be moved)")
        return (name, rid, False, "its folder was copied, but it stays with the conversation: its service entry "
                                  "could not be moved (the project already has a service of that name, or both "
                                  "hold saved data)")
    if reg.set_owner(rid, dest, backend_ref=new_key, command=q.get("row_cmd")):
        reg.set_meta(rid, svc_workdir=q["new_wd"])
        files.servers.append(f"{name} follows the copy (not running; starts from {q['new_wd']})")
        return (name, rid, True, f"moved (it was not running) — its folder was copied; `run restart name={name}` "
                                 f"starts it from the copy in {q['new_wd']}")
    try:                                           # the row did not move: the entry goes back exactly as it was
        svc.rekey(new_key, key.partition(":")[0], tok, snapshot=e)
    except Exception:  # noqa: BLE001
        pass
    files.servers.append(f"{name} stayed (its folder was copied; its run row could not be moved)")
    return (name, rid, False, "its folder was copied, but it stays with the conversation: the run row could not "
                              "be moved")


def _after_move(context, reg, r, dest: str, res: dict, tok: str, svc, *, files=None, new_wd=None,
                copy_why=None, row_cmd=None) -> tuple:
    """What a move's supervisor result means for the run row ``r`` (and the promotion's summary): moved and
    running from the copy, slow, rolled back to the original, or failed. ``(name, run_id, moved, note)``."""
    name, rid = r["name"], r["run_id"]
    key = str(r["backend_ref"] or "")
    if not res.get("moved") and "restored" in res and not res.get("rolled_back"):
        # the start from the copy failed and what it launched could not be stopped: the row follows it (tracked)
        nk = str(res.get("new_key") or "")
        if nk and reg.set_owner(rid, dest, backend_ref=nk, command=row_cmd):
            follow_service_change(context, nk, tok, res.get("text"), "a promotion")
        if files is not None:
            files.servers.append(f"{name} failed from the copy ({res.get('why')})")
        return (name, rid, True, f"{res.get('why')} — `run status name={name}` in the project")
    if res.get("rolled_back"):
        # §4XE r1: the start from the copy failed (or the copy was not made) — the ORIGINAL started again under the
        # conversation
        follow_service_change(context, key, tok, None if res.get("restored") else res.get("restore_text"),
                              "a promotion's rollback")
        back = _restored_text(name, r["port"], res, svc, key)
        if not res.get("restored"):
            reg.set_state(rid, "failed", f"stopped for a promotion; the original's restart failed: "
                                         f"{str(res.get('restore_text') or '')[:120]} — `run restart name={name}`")
        _why = (f"its folder was not copied: {copy_why}" if copy_why else res.get("why"))
        if files is not None:
            files.servers.append(f"{name} rolled back ({_why}; {back})")
        return (name, rid, False, f"rolled back: {_why} — {back}")
    if not res.get("moved"):
        if files is not None:
            files.servers.append(f"{name} stayed ({res.get('why') or 'not moved'})")
        return (name, rid, False, str(res.get("why") or "not moved"))
    new_key, text = res["new_key"], res.get("text")
    if not reg.set_owner(rid, dest, backend_ref=new_key, command=row_cmd):
        return (name, rid, False, f"the run row could not be moved — the server now runs as service {new_key}")
    if res.get("raised"):
        # r5 m1: stopped for the move, then the start raised — registered DEAD under the project (old token)
        why = f"stopped for the move but the restart raised {res['raised']}"
        reg.set_state(rid, "failed", why)
        return (name, rid, True, f"{why} — `run restart name={name}` in the project")
    try:
        e2 = next((x for x in svc.list_entries() if x.get("key") == new_key), None)
        alive = svc._entry_state(e2) if e2 is not None else False
    except Exception:  # noqa: BLE001
        e2, alive = None, None
    verdict = _supervisor_failure(text)
    new_tok = bool(e2 and e2.get("token") and str(e2.get("token")) != tok)
    slow = new_tok and verdict == "service_failed_to_bind" and alive is True
    if new_tok and (not verdict or slow) and alive is not False:
        reg.retarget(rid, token=str(e2.get("token")), port=e2.get("port"), note="moved to the project (restarted)")
        reg.set_meta(rid, **_launch_meta(e2), listen_pending_since=(time.time() if slow else None))
        _moved_port = (f" — NOW ON PORT {e2.get('port')}, was {r['port']}"      # r5 m3: a port the lease moved
                       if r["port"] and e2.get("port") and int(e2["port"]) != int(r["port"]) else "")
        if files is not None:
            files.servers.append(f"{name} follows the copy (restarted from {new_wd}"
                                 + (", not listening yet" if slow else "") + ")")
            _moved_port += f" — it runs from the project's copy ({new_wd}); the original folder is unchanged"
        return (name, rid, True, f"moved (restarted, ~{max(1, round(float(res.get('downtime_s') or 0)))} s downtime"
                + (", not listening yet — `run status`" if slow else "") + ")" + _moved_port)
    if new_tok and alive is not False:
        try:
            svc.stop(new_key)                                  # a failed start leaves nothing running untracked
        except Exception:  # noqa: BLE001
            pass
    why = verdict or "it did not start"
    reg.set_state(rid, "failed", f"restart under the project failed: {why}")
    return (name, rid, True, f"restart under the project failed: {why} — `run restart name={name}` in the project")


def conversation_live_runs(context) -> list:
    """The live runs of this request's conversation (``[(name, run_id, state)]``) — for the switch result (§4XD
    A-M2: they stay the conversation's when it switches into a project). Never raises."""
    try:
        conv = str(getattr(context, "conversation_key", "") or "")
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        if not conv or reg is None:
            return []
        return [(r["name"], r["run_id"], r["state"]) for r in reg.rows(f"conversation:{conv}", live_only=True)]
    except Exception:  # noqa: BLE001
        return []


# ------------------------------------------------------------------ reconcile + boot line (design C3/C5)

async def reconcile(context) -> Dict[str, Any]:
    """Check the run registry against the workspace supervisors (design C3): every live WORKSPACE row is
    probed now and the probe written back (a backend row that vanished → `lost`); lab rows are only counted —
    nothing reads a lab in the background (design r1 M4: a read touches the lab and keeps it alive).
    Rows of the old tools are REPORTED, never adopted: services with no run pointing at them, and
    `run`-started jobs (``started_via="run"``) no live run points at."""
    from ..memory.run_registry import registry_for
    out: Dict[str, Any] = {"live": 0, "probed": 0, "unknown": 0, "ended": {}, "labs": 0,
                           "untracked_services": [], "orphan_run_jobs": [], "running_after_end": []}
    reg = registry_for(context)
    if reg is None:
        out["error"] = "the run registry is unavailable"
        return out
    rows = reg.rows(live_only=True)
    out["live"] = len(rows)
    for r in rows:
        if r["backend"] not in ("services", "jobs"):
            out["labs"] += 1
            continue
        try:
            state, note, _ = await _probed(context, reg, r, "autopilot")
        except Exception as e:  # noqa: BLE001 — review: one raising probe must not end the whole pass
            state, note = "unknown", f"{type(e).__name__}: {e}"
        out["probed"] += 1
        if state == "unknown":
            out["unknown"] += 1
        elif state in _ENDED:
            out["ended"][r["run_id"]] = state + (f" ({note})" if note else "")
    svc, jobs = _supervisors(context)
    # the rows live at the START of this pass (review: a run server that just read `exited` still has its
    # service row — that row is the run's own, not one "outside run")
    # (r2: plus the rows live NOW — a `run start` that landed during this pass is its own run, not a stray)
    live_refs = {(r["backend"], r["backend_ref"]) for r in rows + reg.rows(live_only=True)}
    # §4XD minor: "outside run" = a service NO run row points at — an ENDED run's own (dead) service row is the
    # run's (it was counted as outside run on every boot after a sandbox rebuild). Same key and same token; a
    # different token is a start outside `run` that took the key
    run_svc = {(r["backend_ref"], r["backend_token"]) for r in reg.rows(None) if r["backend"] == "services"}
    if svc is not None:
        try:
            # running or unknown only (X2's `entry_states`, the supervisor line's own reading): a dead row outside
            # run is the supervisor's to age out, not a service "outside run"
            _states = (await asyncio.to_thread(svc.entry_states)
                       if callable(getattr(svc, "entry_states", None)) else {})
            for e in await asyncio.to_thread(svc.list_entries):
                k = str(e.get("key") or "")
                if _states.get(k, None) is False:
                    continue
                if not k or ("services", k) in live_refs:
                    continue
                if (k, str(e.get("token") or "")) not in run_svc:
                    out["untracked_services"].append(k)
                elif _states.get(k, None) is True:
                    # r2 m3: an ENDED run's own row whose process RUNS — never hidden behind the ended run
                    out["running_after_end"].append(k)
        except Exception as e:  # noqa: BLE001
            out["error"] = f"services: {type(e).__name__}: {e}"
    if jobs is not None:
        try:
            for e in await asyncio.to_thread(jobs.list_entries):
                if (e.get("started_via") == "run" and e.get("state") == "running"
                        and ("jobs", str(e.get("id"))) not in live_refs):
                    out["orphan_run_jobs"].append(str(e.get("id")))
        except Exception as e:  # noqa: BLE001
            out["error"] = f"jobs: {type(e).__name__}: {e}"
    return out


def reconcile_line(rep: Dict[str, Any]) -> str:
    if rep.get("error") == "the run registry is unavailable":
        return "run registry unavailable"
    ended = rep["ended"]
    bits = [f"{rep['live']} live run(s)",
            f"workspace {rep['probed']} re-probed"
            + (f" ({len(ended)} ended: " + ", ".join(f"{k} {v}" for k, v in list(ended.items())[:4]) + ")"
               if ended else "")
            + (f", {rep['unknown']} unanswered" if rep["unknown"] else ""),
            f"lab {rep['labs']} not probed"]
    if rep["untracked_services"]:
        bits.append(f"{len(rep['untracked_services'])} service(s) outside run")
    if rep.get("running_after_end"):
        bits.append(f"{len(rep['running_after_end'])} service(s) running although their run ended: "
                    + ", ".join(rep["running_after_end"][:4]))
    if rep["orphan_run_jobs"]:
        bits.append(f"run job(s) with no run row: {', '.join(rep['orphan_run_jobs'][:4])}")
    if rep.get("error"):
        bits.append(f"partial: {rep['error']}")
    return " · ".join(bits)


_BOOT_TASKS: set = set()


def start_runs_boot_line(context) -> None:
    """Schedule the one startup line (design C5: a boot line, no boot adoption) on the running loop."""
    t = asyncio.get_running_loop().create_task(runs_boot_line(context))
    _BOOT_TASKS.add(t)
    t.add_done_callback(_BOOT_TASKS.discard)


async def runs_boot_line(context) -> None:
    try:
        rep = await reconcile(context)
        warn = bool(rep["ended"] or rep["orphan_run_jobs"] or rep.get("error"))
        pretty_log("Runs", reconcile_line(rep), level="WARNING" if warn else "INFO",
                   icon=Icons.WARN if warn else Icons.SANDBOX_BOX)
    except Exception as e:  # noqa: BLE001 — a background boot task never raises
        pretty_log("Runs", f"reconcile failed: {type(e).__name__}: {e}", level="WARNING", icon=Icons.WARN)


# ------------------------------------------------------------------ kept-app down notice (§4SX D3 D, design r1 M8)

#: seconds between sweeps of the kept apps
APP_WATCH_EVERY_S = 300


def _app_is_down(state: str, detail: Dict[str, Any]) -> bool:
    """crashloop; no version serving (code r1 #9: a failed recovery left only staged versions); a host
    `restarting` (crashed, in backoff — two polls in a row is a slow crash loop, r1 #9); stopped with an error
    the owner did not cause."""
    if state in ("crashloop", "staged") or detail.get("app_state") == "restarting":
        return True
    return state == "app_stopped" and bool(detail.get("last_error")) and not detail.get("stopped_by_owner")


#: kept labs already looked at by the adopt step (lab_id) — a lab is read once per process
_ADOPT_SEEN: set = set()
#: the error kinds the adopt step already logged in this outage (cleared by its next clean pass)
_ADOPT_QUIET: set = set()


def _project_known(context, owner: str) -> Optional[bool]:
    """True: the store has ``project:<id>``; False: the store POSITIVELY has no such row; None: cannot tell (no store,
    an error, not a project owner)."""
    pid = owner[len("project:"):] if owner.startswith("project:") else ""
    get = getattr(getattr(context, "project_store", None), "get_project", None)
    if not pid or not callable(get):
        return None
    try:
        return bool(get(pid))
    except Exception:  # noqa: BLE001
        return None


def _is_own_project(context, owner: str) -> bool:
    """True only when ``project:<id>`` is a project in THIS agent's store (fails closed: no store, an error or no row
    → False). Review 11-05 r17: the labs host is shared (its own integration tests make kept `project:itest…` labs);
    the adopt step filed them as the owner's app runs, and the down sweep would notify the owner about them."""
    return _project_known(context, owner) is True


async def _adopt_app_rows(context, reg) -> int:
    """code r1 #3: a keep the agent never heard back from (or whose row was not written) leaves the host's app
    unknown to `run`, the release gate and this sweep — record a row for each kept project lab whose app has no
    live row. One host list per sweep; a lab's detail is read once per process. Never raises."""
    from .labs import _call, _record_app_run
    n = 0
    try:
        st, body = await _call(context, "GET", "/v1/labs", origin="autopilot")
        if st != 200 or not isinstance(body, dict):
            return 0
        for lab in body.get("labs") or []:
            if not isinstance(lab, dict) or str(lab.get("lifetime") or "") != "kept":
                continue
            lid, owner = str(lab.get("lab_id") or ""), str(lab.get("owner") or "")
            if not lid or lid in _ADOPT_SEEN or not owner.startswith("project:"):
                continue
            if not await asyncio.to_thread(_is_own_project, context, owner):
                continue                      # r17: not a project of this agent (another client of the host)
            st2, det = await _call(context, "GET", f"/v1/labs/{lid}", origin="autopilot")
            if st2 != 200 or not isinstance(det, dict):
                continue
            _ADOPT_SEEN.add(lid)
            a = det.get("app") if isinstance(det.get("app"), dict) else {}
            if not a.get("name"):
                continue
            have = reg.live_by_name(owner, str(a["name"]))
            if have is not None:
                continue                      # a row exists (this app's, or a clash `lab keep` already refused)
            await _record_app_run(context, str(det.get("origin") or "owner"), det)
            n += 1
            pretty_log("Runs", f"adopted kept app {a['name']} of {owner} ({lid}) — the keep's answer was lost",
                       icon=Icons.SANDBOX_BOX)
        _ADOPT_QUIET.clear()
    except Exception as e:  # noqa: BLE001
        # §4XL L4: once per outage (it was one WARNING per sweep, 288 a day, while the host was off)
        if type(e).__name__ not in _ADOPT_QUIET:
            _ADOPT_QUIET.add(type(e).__name__)
            logger.warning("kept-app adopt skipped: %s: %s (logged once until it works again)", type(e).__name__, e)
    return n


async def app_down_sweep(context) -> Dict[str, Any]:
    """Probe every live `app` run once. An app down on TWO polls in a row (a host restart heals in one tick) opens a
    down period; ONE owner notice per sweep names every app newly down; a period is marked notified only when the
    notice was written; the period closes when the app is up again. A host that does not answer changes nothing."""
    from ..memory.run_registry import RunRegistry, registry_for
    reg = registry_for(context)
    out = {"probed": 0, "down": [], "notified": False, "unknown": 0}
    if reg is None:
        return out
    await _adopt_app_rows(context, reg)
    # code r1 #10: a probe's test app never pages the owner
    rows = [r for r in reg.rows(live_only=True) if r["backend"] == "labs_app" and r.get("origin") != "probe"]
    # r17 (review): a row adopted before the adopt step checked the project (a shared host's test app filed as the
    # owner's) is ended here, never probed or paged about
    _known: Dict[str, Optional[bool]] = {}
    keep = []
    for r in rows:
        o = str(r.get("owner") or "")
        if o.startswith("project:"):
            if o not in _known:
                _known[o] = await asyncio.to_thread(_project_known, context, o)
            if _known[o] is False:          # the store POSITIVELY has no such project: never ours — end the row
                reg.set_state(r["run_id"], "lost", "not a project of this agent — its kept lab is another client's "
                              "of the labs host")
                continue
        keep.append(r)                      # ours, or cannot tell (no store / store error): probed as before
    rows = keep
    fresh = []
    unseen: list = []                       # §4XL L4: (row, why) of apps the labs host did not answer for, twice
    back: list = []                         # … and of apps it answers for again after a told outage
    first_unseen = False                    # the outage opened in THIS sweep (the log line is written once)
    now = time.time()
    for row in rows:
        state, note, detail = await _probe(context, row, "autopilot")      # reads only
        out["probed"] += 1
        m = RunRegistry.meta_of(row)
        if state == "unknown":
            # §4XL L4: the labs host did not answer for this app. The row is not touched (unknown is not down),
            # but TWO sweeps in a row open an outage the owner is told about once — a host that is off was the
            # one outage with no notice at all, while every row went on saying "running"
            out["unknown"] += 1
            polls = int(m.get("unknown_polls") or 0) + 1
            reg.set_meta(row["run_id"], unknown_polls=polls, unknown_since=m.get("unknown_since") or now)
            if polls >= 2 and not m.get("unknown_notified"):
                unseen.append((row, note))
                first_unseen = first_unseen or polls == 2
            continue
        if m.get("unknown_polls") or m.get("unknown_notified"):
            if m.get("unknown_notified"):
                back.append(row["name"])
            reg.set_meta(row["run_id"], unknown_polls=None, unknown_since=None, unknown_notified=None)
        reg.set_state(row["run_id"], state, note)
        _app_gone(context, row, state)
        _keep_app_address(reg, row, detail)
        if _app_is_down(state, detail):
            polls = int(m.get("down_polls") or 0) + 1
            reg.set_meta(row["run_id"], down_polls=polls, down_since=m.get("down_since") or now)
            out["down"].append(row["name"])
            if polls >= 2 and not m.get("down_notified"):
                fresh.append((row, state, note, detail))
        elif m.get("down_polls") or m.get("down_notified"):
            reg.set_meta(row["run_id"], down_polls=None, down_since=None, down_notified=None)
    if fresh:
        lines = [f"{r['name']} ({r['owner'].partition(':')[2] or r['owner']}): {st}"
                 + (f" — {n}" if n else "") + (f" {d.get('url')}" if d.get("url") else "") for r, st, n, d in fresh]
        msg = "Kept app DOWN — " + "; ".join(lines)
        if _notify_owner(context, msg[:500], [r["run_id"] for r, *_ in fresh]):
            out["notified"] = True
            for r, *_ in fresh:
                reg.set_meta(r["run_id"], down_notified=now)
        pretty_log("Kept App Down", msg[:300], icon=Icons.FAIL, level="WARNING")
    if unseen:
        names = ", ".join(f"{r['name']} ({r['owner'].partition(':')[2] or r['owner']})" for r, _ in unseen)
        # "or answers with an error": the probe is also unknown for an HTTP error (a changed key, a 500)
        msg = (f"Labs host NOT ANSWERING (or answering with an error) — cannot check kept app(s): {names}. "
               f"They may be down with it. Reason: {str(unseen[0][1])[:160]}")
        _told = _notify_owner(context, msg[:500], [r["run_id"] for r, _ in unseen], auto="labs host not answering")
        if _told:
            out["notified"] = True
            for r, _ in unseen:
                reg.set_meta(r["run_id"], unknown_notified=now)
        if first_unseen or _told:                         # not once per sweep while the notice cannot be written
            pretty_log("Labs Host Silent", msg[:300], icon=Icons.FAIL, level="WARNING")
    if back:
        pretty_log("Labs Host Back", "the labs host answers again for: " + ", ".join(back[:8]),
                   icon=Icons.SANDBOX_BOX)
    return out


def _notify_owner(context, msg: str, run_ids, auto: str = "kept app down") -> bool:
    try:
        from ..core.autonomous_activity import SEVERITY_NOTIFY, get_activity_log
        from .notify_tool import PHASE as _PHASE, _note_sent, _rate_limited
        log = get_activity_log(context)
        if log is None or _rate_limited():
            return False
        ok = log.record(_PHASE, msg, severity=SEVERITY_NOTIFY, auto=auto, run_ids=list(run_ids))
        if ok:
            _note_sent()
        return bool(ok)
    except Exception:  # noqa: BLE001
        logger.warning("kept-app down notice not recorded", exc_info=True)
        return False


async def background_sweep(context) -> None:
    """One tick of the runs/labs background loop. Each step stands alone; none raises."""
    try:
        from .labs import labs_configured
        if labs_configured(context):
            await app_down_sweep(context)
    except Exception:  # noqa: BLE001
        logger.warning("kept-app sweep failed", exc_info=True)
    try:
        from ..core.leaf_reaper import sweep_ended_leaves      # §4UD F1: a refused leaf-end destroy is asked again
        await sweep_ended_leaves(context)
    except Exception:  # noqa: BLE001
        logger.warning("leaf sweep failed", exc_info=True)


async def watch_kept_apps(context) -> None:
    """The background loop (main.py): one `background_sweep` every APP_WATCH_EVERY_S; never raises."""
    while True:
        await asyncio.sleep(APP_WATCH_EVERY_S)
        try:
            await background_sweep(context)
        except Exception:  # noqa: BLE001
            logger.warning("runs/labs background sweep failed", exc_info=True)


# ------------------------------------------------------------------ the schema (§4SX D5: advertised; replaces
# manage_services + jobs, which stay as aliases for one release cycle)

RUN_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "run",
        "description": (
            "Everything that KEEPS RUNNING after this call returns — a web server or daemon (`server`), a long "
            "command (`job`), or a kept app (`app`). Each run has a NAME, unique in this project (or "
            "conversation), and lives WHERE you say: `workspace` (the sandbox) or `lab_<id>/<member>` (a lab "
            "machine from the `lab` tool). NEVER background a process in execute ('cmd &') — start it here. "
            "start: a `server` gets a port (the command reads $PORT — in the workspace and on a lab; it must "
            "listen on 0.0.0.0, not 127.0.0.1); a `job` runs to its end (45 min at most) and `collect` reads its "
            "result; a server on a lab runs until stopped or its lab goes. An `app` is made by `lab keep` and is "
            "started/stopped/restarted here by name; status/url name=<app> work from any conversation. status: the live "
            "runs here, probed now, plus servers that ended in the last 7 days (by `name`: also its "
            "command). logs: the run's recent output (a workspace server's log keeps its newest 200 MB). url: where a server/app answers. restart: a server again "
            "with its stored command — also one that ended (stopped, exited, failed), unless its lab is gone or its "
            "project is archived. A start is NOT proof the "
            "work is done — check its logs/collect/url before saying it works; a workspace server that died without "
            "listening on its port is a failed start; one still starting (alive, not listening yet — or listening "
            "only on other ports: the app must bind $PORT) is kept and reported unresolved — read its logs, then "
            "its status, which says when its port answers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(ACTIONS)},
                "name": {"type": "string",
                         "description": "The run's name, ^[a-z][a-z0-9-]{0,30}$ (e.g. `api`, `bench-1`). Required "
                                        "except for status. In the owner's own turn every action but start also "
                                        "takes a run id (run_xxxxxxxx, the `[run_…]` a status line ends with) — "
                                        "it reaches a run of any conversation or project."},
                "command": {"type": "string",
                            "description": "start: the foreground shell command, e.g. 'python3 -m http.server "
                                           "$PORT' or 'cd app && node server.js'."},
                "where": {"type": "string",
                          "description": "start: `workspace`, or `lab_<id>/<member>` for a lab machine. "
                                         "Required — there is no default."},
                "lifetime": {"type": "string", "enum": ["job", "server"],
                             "description": "start: `server` (keeps running, has a port) or `job` (runs to its "
                                            "end; read it with collect)."},
                "port": {"type": "integer",
                         "description": "start a workspace server: OPTIONAL preferred port (a free one is given "
                                        "and reported if it is taken); the command reads $PORT. A server on a "
                                        "lab: REQUIRED — $PORT is set to it."},
                "all": {"type": "boolean",
                        "description": "The owner's own turn only. status: the live runs of EVERY conversation and "
                                       "project (and servers ended in the last 7 days), from local records. stop: "
                                       "every live run of THIS conversation/project (never another's; kept apps "
                                       "are stopped by name). Refused on other actions."},
                "lines": {"type": "integer", "description": "logs: how many recent lines (default 60)."},
            },
            "required": ["action"],
        },
    },
}


# ------------------------------------------------------------------ §4SX D5: promotion + the old names

def record_promoted_job(context, job: Optional[Dict[str, Any]]) -> str:
    """An `execute` command promoted to a background job is a `job` run named after its job id, so `run
    status/collect/stop name=<id>` read and stop it (D5-design). Returns the run name, or '' when no row was
    recorded (the banner then names the `jobs` way, which still works). Never raises."""
    try:
        jid = str((job or {}).get("id") or "")
        if not jid or not _NAME_RE.match(jid) or context is None:
            return ""
        origin, owner, refusal = _caller(context)
        if refusal or not owner:
            return ""
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        if reg is None:
            return ""
        if any(r["backend"] == "jobs" and r["backend_ref"] == jid for r in reg.rows(owner, live_only=True)):
            return jid                                  # a duplicate promotion of a job already recorded
        if job.get("duplicate"):
            return ""
        # review: NO leaf tag — a long `pip install`/`pytest` a leaf's execute detached must finish after the leaf
        # (its wake carries on), never be cancelled by the leaf's end
        rid = reg.add(name=jid, place="workspace", lifetime="job", command=str(job.get("command") or ""),
                      port=None, owner=owner, origin=origin or "autopilot", backend="jobs", backend_ref=jid,
                      meta={"started_leaf": _leaf_meta().get("leaf")})
        if rid is None:
            return ""
        return jid
    except Exception:  # noqa: BLE001
        logger.warning("promoted job not recorded as a run", exc_info=True)
        return ""


def run_name_for_job(context, job_id: str, owner: Optional[str] = None) -> str:
    """The run row's name for a workspace job id, live or ended ('' when none; review r2: the reaper ends the row
    before it writes the hint). ``owner`` given → only that owner's rows (review: another owner's row made `jobs
    collect` map to a `run` this caller cannot reach)."""
    try:
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        for r in reversed(reg.rows(owner) if reg is not None else []):
            if r["backend"] == "jobs" and r["backend_ref"] == str(job_id):
                # review r3: a REUSED name resolves (latest_by_name) to the newer job — then the name is not this
                # job's, and the caller falls back to the job id (`jobs collect` would have stopped the wrong job)
                cur = reg.latest_by_name(r["owner"], r["name"])
                return str(r["name"]) if cur is not None and cur["run_id"] == r["run_id"] else ""
    except Exception:  # noqa: BLE001
        pass
    return ""


def _with_hint(out, hint: str) -> ToolOutcome:
    """The alias's one-line hint BELOW the `run` result (review r2: above it, the hint moved the result's own head
    — `RUN ERROR`, `[run x exited]` — off the start every head reader anchors on); the status is kept."""
    out = _headed(out)
    # review r8 minor 3: every field kept (call_args/duration_s/declared were dropped here)
    return ToolOutcome(f"{out}\n{hint}", status=getattr(out, "status", OutcomeStatus.OK),
                       reason_code=getattr(out, "reason_code", None),
                       world_changed=getattr(out, "world_changed", None),
                       declared=getattr(out, "declared", True), call_args=getattr(out, "call_args", None),
                       duration_s=getattr(out, "duration_s", None))


def _alias_name(name: Any) -> str:
    n = re.sub(r"[^a-z0-9-]+", "-", str(name or "").strip().lower()).strip("-")
    n = re.sub(r"^[^a-z]+", "", n)[:31].rstrip("-")
    return n


async def manage_services_alias(context=None, action: str = None, name: str = None, command: str = None,
                                port=None, lines=None, workdir: str = None, **kwargs) -> ToolOutcome:
    """`manage_services` is not advertised any more (§4SX D5); a model that remembers it is mapped to `run`
    (one release cycle). start → `run start where=workspace lifetime=server`; stop/restart/logs/status → the
    same on `run`; anything else is refused with the `run` way to do it."""
    action = str(action or kwargs.get("operation") or kwargs.get("op") or "").strip().lower()
    name = name or kwargs.get("service") or kwargs.get("service_name")
    command = command or kwargs.get("cmd") or kwargs.get("script")
    port = port if port is not None else kwargs.get("service_port")
    if str(port).strip() in ("0", ""):
        port = None          # review 11-05 R-m10: manage_services' portless opt-out (port=0) — `run` assigns one
    lines = lines if lines is not None else (kwargs.get("tail") or kwargs.get("n"))
    if action in ("list", "ls", ""):
        action = "status"
    if action in ("log", "tail"):
        action = "logs"
    if action not in ("start", "stop", "restart", "logs", "status"):
        return _refuse(f"`manage_services {action}` is gone — use the `run` tool: `run status` lists every run; "
                       "`run stop name=…` stops one.", "run_alias_refused")
    rn = _alias_name(name) if name else ""
    if name and not _NAME_RE.match(rn or "-"):
        return _refuse(f"{name!r} is not a run name — use the `run` tool with a name like `api` "
                       "(^[a-z][a-z0-9-]{0,30}$).")
    if action == "start" and workdir and command:
        command = f"cd {shlex.quote(str(workdir))} && {command}"
    args: Dict[str, Any] = {"action": action}
    if rn:
        args["name"] = rn
    if action == "start":
        args.update(command=command, where="workspace", lifetime="server")
        if port is not None:
            args["port"] = port
    if action == "logs" and lines is not None:
        args["lines"] = lines
    out = await tool_run(context=context, **args)
    shown = " ".join(f"{k}={v}" for k, v in args.items() if k not in ("command",))
    renamed = f" (name {name!r} → {rn!r})" if name and rn != str(name) else ""
    return _with_hint(out, f"(`manage_services` is now `run` — this ran as `run {shown}`{renamed}; use `run` "
                           "next time.)")


async def jobs_alias(context=None, action: str = None, job_id=None, **kwargs) -> ToolOutcome:
    """`jobs` is not advertised any more (§4SX D5): status → `run status`; collect/cancel <job_id> → `collect`
    / `stop` on the run row of that job; a job with no run row is still read by the old jobs tool (a job
    promoted before the switch)."""
    action = str(action or kwargs.get("operation") or "status").strip().lower()
    job_id = str(job_id or kwargs.get("id") or kwargs.get("job") or "").strip()
    if action in ("list", "", "status") and not job_id:
        return _with_hint(await tool_run(context=context, action="status"),
                          "(`jobs` is now `run` — this ran as `run status`; use `run` next time.)")
    if action in ("result", "get", "fetch"):
        action = "collect"
    if action == "list":
        action = "status"
    want = {"status": "status", "collect": "collect", "cancel": "stop"}.get(action)
    if want is None:
        return _refuse(f"`jobs {action}` is gone — use the `run` tool (`run status`, `run collect name=…`, "
                       "`run stop name=…`).", "run_alias_refused")
    _o, _owner, _r = _caller(context)
    if _owner and not _r and want == "collect" and not job_id:
        # r13 M1: the `run collect` rule (r12 F6) — a bare collect in an owned turn took every project's results
        return _refuse("name the job to collect (`run status` lists this conversation's/project's runs; a background "
                       "job by its id: `run collect name=job-…`)", "run_name_required")
    if _owner and not _r and job_id:
        try:
            from ..memory.run_registry import registry_for
            _reg = registry_for(context)
            _ids = _job_refs(context, job_id)       # r15 M1: the registry id names the same job
            _theirs = [r for r in (_reg.rows(None) if _reg is not None else [])
                       if r["backend"] == "jobs" and r["backend_ref"] in _ids and r["owner"] != _owner]
            _mine_refs = [r["backend_ref"] for r in (_reg.rows(_owner) if _reg is not None else [])
                          if r["backend"] == "jobs" and r["backend_ref"] in _ids]
            _mine = bool(_mine_refs)
            if _mine_refs:
                job_id = _mine_refs[-1]               # this owner's row is filed under that id: act on IT
        except Exception:  # noqa: BLE001
            _theirs, _mine = [], False
        if _theirs and not _mine:
            # r13 M2: the r12 F4 rule — another owner's job is not reached through the old name either
            return _refuse(_other_owner_wall(job_id, _theirs[-1], _o), "run_not_allowed")
    rn = run_name_for_job(context, job_id, _owner) if job_id and _owner and not _r else ""
    if not rn:
        row = _job_row(context, job_id, _owner) if job_id and _owner and not _r else None
        if row is not None:
            # review r4: the job's run name was REUSED by a newer job — act on THIS job's own row (the jobs tool
            # never held a `run`-started job, so the fallback below answered "no job …")
            return await _old_job_row_op(context, row, _o, want)
        if job_id:
            # r14: the same by-id route as `run … name=<job id>` (its rules, its grading) — the jobs tool's own
            # status ignored the id and listed every job
            return await _job_by_id(context, want, job_id)
        from .delegate import tool_jobs
        return await tool_jobs(action=action, job_id=None, context=context, **kwargs)
    return _with_hint(await tool_run(context=context, action=want, name=rn),
                      f"(`jobs` is now `run` — this ran as `run {want} name={rn}`; use `run` next time.)")


def _job_row(context, job_id: str, owner: str):
    """The newest run row (any state) of this owner whose backend is this workspace job, or None."""
    try:
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        for r in reversed(reg.rows(owner) if reg is not None else []):
            if r["backend"] == "jobs" and r["backend_ref"] == str(job_id):
                return r
    except Exception:  # noqa: BLE001
        pass
    return None


async def _old_job_row_op(context, row, origin, want: str) -> ToolOutcome:
    """`jobs collect/status/cancel job_id=<id>` on a job whose run name a newer job took (review r4)."""
    from ..memory.run_registry import registry_for
    reg = registry_for(context)
    hint = (f"(`jobs` is now `run`; the name {row['name']!r} now belongs to a newer run, so this read job "
            f"{row['backend_ref']} by its id.)")
    if want == "collect":
        return _with_hint(await _collect(context, reg, row, origin), hint)
    if want == "status":
        return _with_hint(_out("RUNS:\n" + _line(row, row["state"], row["state_note"], {}), OutcomeStatus.OK,
                               changed=False), hint)
    if row["ended_at"] is not None:
        return _refuse(f"job {row['backend_ref']} is not running — it is {row['state']}"
                       + (f" ({row['state_note']})" if row["state_note"] else "")
                       + f". `run stop name={row['name']}` would stop the NEWER run of that name.", "run_ended")
    # still live under a name a newer run took (nearly unreachable: a start ends an exited row first) — stopped
    # here by its own row, under the rules `run stop` applies
    if origin == "probe" and row["origin"] != "probe":
        return _refuse(f"job {row['backend_ref']} was started by {row['origin'] or 'the owner'} — a probe changes "
                       "only its own runs", "run_not_allowed")
    _leaf = str(_leaf_meta().get("leaf") or "")
    if _leaf and not _leaf_started(_leaf, row):
        return _refuse(f"job {row['backend_ref']} was not started by this build", "run_not_allowed")
    return _with_hint(await _stop(context, reg, row, origin), hint)


_JOB_END = {"done": "exited", "expired": "expired", "cancelled": "stopped", "lost": "lost"}


def end_landed_job_runs(context, entries) -> int:
    """Review (§4SX D5 M5): a workspace job that landed ends its run row — nothing else did (the reaper and the wake
    never wrote back), so the briefing's RUNNING block listed finished jobs as running for good. Called with the
    reaper's landed entries (local registry only, no docker exec). Returns rows ended. Never raises."""
    n = 0
    try:
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        if reg is None:
            return 0
        landed = {str(e.get("id") or ""): e for e in (entries or []) if isinstance(e, dict)
                  and str(e.get("state") or "") in _JOB_END}
        if not landed:
            return 0
        for r in reg.rows(live_only=True):
            e = landed.get(str(r["backend_ref"] or "")) if r["backend"] == "jobs" else None
            if e is None:
                continue
            code = e.get("exit_code")
            reg.set_state(r["run_id"], _JOB_END[str(e.get("state"))], f"exit {code}" if code is not None else "",
                          only_live=True)
            n += 1
    except Exception:  # noqa: BLE001
        logger.warning("landed jobs not written to their runs", exc_info=True)
    return n


def project_running_summary(context, project_id: str) -> list:
    """§4SX D5: the project briefing's RUNNING block — the project's live run rows (the state each had when last
    probed, and when) and its live labs from the lab inventory. Local records only: no probe, no host call, no
    docker exec per turn (D6 M9). ``[{kind, name, lifetime, place, state, at, port, service_key}]``."""
    out: list = []
    if not project_id:
        return out
    owner = f"project:{project_id}"
    try:
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        _rows = reg.rows(owner, live_only=True) if reg is not None else []
        try:
            # a job that landed while no reaper ran (local registry read, no exec) ends here too
            _, _jobs = _supervisors(context)
            if _jobs is not None and any(r["backend"] == "jobs" for r in _rows):
                _ents = [e for e in _jobs.list_entries()
                         if str(e.get("id") or "") in {r["backend_ref"] for r in _rows if r["backend"] == "jobs"}]
                if end_landed_job_runs(context, _ents):
                    _rows = reg.rows(owner, live_only=True)
        except Exception:  # noqa: BLE001
            logger.debug("running summary: job states not read", exc_info=True)
        # §4XD r1 minor 6: a row does not cover a SERVICES entry (which the briefing then lists under RUNNING only)
        # that ANOTHER start holds under its key (another token) — a same-key service started outside `run`, or after
        # the row ended, stays visible under SERVICES. A local registry read, no exec; unread → as before.
        _tokens: Dict[str, str] = {}
        _svc = None
        try:
            _svc, _ = _supervisors(context)
            if _svc is not None:
                _tokens = {str(e.get("key")): str(e.get("token") or "") for e in _svc.list_entries()}
        except Exception:  # noqa: BLE001
            _tokens = {}

        _netns: list = []                     # review r1: the network-mode read (a docker reload) once a turn

        def _sandbox_only(r) -> bool:
            """§4XO run 4 + 5: a workspace server on a port the sandbox does not publish — the owner's browser cannot
            open it (the `run start` result says so, but the report turn many turns later saw only "port 8600" and
            offered it "to take for a spin"). The published set is a cached read; the network mode (host mode
            publishes everything) is read at most ONCE per summary, and only for a port outside that set."""
            try:
                if _svc is None or r.get("place") != "workspace" or r.get("lifetime") != "server" or not r.get("port"):
                    return False
                from ..sandbox.services import is_published_port
                if is_published_port(int(r["port"]), published_ports=_svc._published_ports()):
                    return False
                if not _netns:
                    _netns.append(bool(_svc._binds_host_netns()))
                return not _netns[0]
            except Exception:  # noqa: BLE001 — unknown, never a false mark
                return False

        def _covers(r) -> str:
            k = str(r["backend_ref"] or "") if r["backend"] == "services" else ""
            if k and k in _tokens and _tokens[k] != str(r["backend_token"] or ""):
                return ""                       # another start holds the key: its SERVICES line stays
            return k
        # review: the NEWEST twelve (oldest-first hid a new run behind old ones)
        _now = time.time()
        for r in sorted(_rows, key=lambda x: float(x.get("started_at") or 0), reverse=True)[:12]:
            out.append({"kind": "run", "name": r["name"], "lifetime": r["lifetime"], "place": r["place"],
                        "state": r["state"], "at": r.get("last_probe_at"), "port": r.get("port"),
                        "service_key": _covers(r), "sandbox_only": _sandbox_only(r),
                        # §4UD F10: a lab run weeks past its 45 minutes read "running" here until someone ran
                        # `run status` — the record's own limit marks it, with no host call
                        "note": _PAST_LIMIT_NOTE if _past_limit(r, _now) else ""})
        # §4XD (operator): a server that ended in the last 7 days (a sandbox rebuild above all) stays in the block,
        # marked ENDED with its reason and the call that brings it back — nothing restarts it on its own
        for r in (_recent_ended_servers(reg, owner, _now) if reg is not None else [])[:8]:
            out.append({"kind": "run", "name": r["name"], "lifetime": r["lifetime"], "place": r["place"],
                        "state": f"ENDED {r['state']}", "at": None, "port": r.get("port"),
                        "service_key": _covers(r), "sandbox_only": _sandbox_only(r),
                        "note": ((r["state_note"] + "; ") if r["state_note"] else "")
                        + f"ended {_when_s(r.get('ended_at'), _now)} — NOT running; "
                        + _restart_hint(context, r, r["name"])})
    except Exception:  # noqa: BLE001 — the briefing never breaks a turn
        logger.debug("running summary: runs skipped", exc_info=True)
    try:
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        from .labs import _when
        _now = time.time()
        for r in (inv.rows(owner, live_only=True) if inv is not None else [])[:8]:
            _exp = r.get("expires_hard")
            _note = ""
            if _exp and not r.get("leftovers"):
                # §4UD F10: the hard expiry written at create — a lab cannot outlive it (a kept machine has none)
                _note = (f"past its maximum lifetime ({_when(_exp, _now)}) — gone unless it was kept; not checked, "
                         "`lab list` settles it" if _now > float(_exp) else f"gone by {_when(_exp, _now)} at the latest")
            out.append({"kind": "lab", "name": r["lab_id"], "lifetime": "", "place": r.get("template") or "",
                        "state": "leftovers" if r.get("leftovers") else "", "at": None, "port": None,
                        "label": r.get("label") or "", "service_key": "", "note": _note})
    except Exception:  # noqa: BLE001
        logger.debug("running summary: labs skipped", exc_info=True)
    return out
