"""Promoted long-running sandbox commands — "jobs" (2026-08-11).

``execute`` wraps every sandboxed run in a hard budget (``_EXEC_TIMEOUT_S``,
600 s). Before this module, hitting that budget was pure loss:

* the process was KILLED at the budget and everything it had done was thrown
  away;
* the tool returned exit 124, which the turn loop scores as a FAILURE — so a
  legitimately-long task burned a transient strike, and strike accounting
  feeds outcome labels and calibration (a miscounted strike poisons the
  learning signal, not just the log);
* the model, seeing a failure with no other explanation, RE-RAN the identical
  command — turning 10 minutes of loss into 20, 30, 40 (observed live
  2026-08-11: a yt-dlp download over Tor, killed at 600 s and immediately
  retried).

The fix is to PROMOTE instead of kill. When the budget expires and the
process is *still alive and still making progress*, we detach it as a
supervised job and tell the caller so:

    ▎ Still running at 600s — promoted to background job job-1a2b3c4d.
      Do NOT re-run this command — it was NOT killed and is still working.
    ▎ Poll it with run(action='status', name='job-1a2b3c4d'); read its
      full result with run(action='collect', …) once it finishes. …

**The TOOL decides, not the model.** Promotion happens on OBSERVED duration
and OBSERVED progress; nothing depends on the model predicting how long
``yt-dlp`` takes over Tor.

Two rails keep this from being a slower timeout / an unbounded wait:

1. **Progress, not just liveness.** A wedged process still dies at the
   budget. The discriminator, within ``progress_window_s()``: has the command
   WRITTEN anything (stdout/stderr growth, read host-side off the bind mount),
   or have ITS OWN I/O counters moved (``rchar``/``wchar`` summed across its
   session in ``/proc``)? CPU time is NOT progress — a spin-loop burns it
   too — but a quiet command that is computing at the budget gets ONE place
   (§5BA): it goes on as a job marked ``quiet`` with the ordinary lifetime
   cap instead of losing ten minutes of work, and while that place is taken
   the next one is killed as before. An endless loop so costs one core and
   one job place for ``job_ttl_s()``, never more than one at a time.
   Attribution is the subtle part: a first implementation asked "did a file
   under the workdir change", and a live test promoted a genuinely wedged
   ``sleep 300`` because a DIFFERENT job was writing in the same shared
   ``/workspace``. Per-process counters attribute to the job that earned
   them.
2. **A separate lifetime cap.** A promoted job is reaped at ``job_ttl_s()``
   (default 45 min) whether it has finished or not, so the unbounded-wait
   problem is not merely moved into the job layer. Reaping runs from the
   ``jobs`` tool, from a periodic sweeper, and at boot (a promoted job
   outlives the agent process — the container does not).

Mechanics mirror :mod:`sandbox.services` (the proven pattern for detached
container processes): the command ships as a SCRIPT through the bind mount
(no quoting hazards), launches under ``setsid nohup`` so it re-parents to the
container's PID 1 and survives the exec, records its own pid, and writes its
exit code to a sentinel file. State lives in
``<host_workspace>/.jobs/registry.json`` — host side of the bind mount, so it
survives an agent restart alongside the container.

Distinct from ``manage_services``: a service is a long-lived LISTENER with a
port lease that the model starts deliberately; a job is a one-shot COMMAND
the model ran in the foreground that simply took longer than the budget.
Neither replaces the other, and jobs never get a port.
"""

from __future__ import annotations

import json
import logging
import math
import os
import stat as _stat_mod
import re
import secrets
import shlex
import threading
import time
import uuid
from pathlib import Path

# A service/job registry is a few KB; anything larger is an attack.
_REGISTRY_MAX_BYTES = 8 * 1024 * 1024
# A pid/exit sentinel is a few bytes; anything larger is an attack.
_SENTINEL_MAX_BYTES = 4096

from ..tools.file_system import (
    read_bytes_nofollow as _fs_read_bytes_nofollow,
    write_text_nofollow as _write_text_nofollow,
)


#: §4XC r1b: the most a `.jobs` read without its own cap may take
_JOBS_READ_DEFAULT_CAP = 64 * 1024 * 1024


def _in_jobs_dir(path) -> bool:
    return Path(str(path)).parent.name == ".jobs"


def _read_bytes_nofollow(path, *, max_bytes: int = 0, from_start: bool = False) -> bytes:
    """§4XC r1b: a read of a FIXED name in `<workspace>/.jobs/` walks from the
    workspace root with O_NOFOLLOW at `.jobs` too (`host_paths.read_in_sandbox`)
    — `read_bytes_nofollow` refused a link only at the file, so `.jobs`
    swapped for a link after `host_dir` checked it read `registry.json`,
    `<jid>.log`, `.pid` or `.exit` from wherever it pointed (the log goes to
    the model). Stores outside the sandbox (nonces, launches) keep the plain
    last-component read."""
    if _in_jobs_dir(path):
        from ..utils.host_paths import read_in_sandbox
        pp = Path(str(path))
        return read_in_sandbox(pp.parent.parent, pp, max_bytes or _JOBS_READ_DEFAULT_CAP,
                               tail=not from_start and bool(max_bytes))
    return _fs_read_bytes_nofollow(path, max_bytes=max_bytes, from_start=from_start)


def _jobs_lstat(path) -> os.stat_result:
    """§4XC r1b: `lstat` of a `.jobs` entry with `.jobs` itself walked, not followed."""
    from ..utils.host_paths import lstat_in_sandbox
    pp = Path(str(path))
    return lstat_in_sandbox(pp.parent.parent, pp)
from typing import Dict, List, Optional, Tuple

from ..utils.logging import Icons, pretty_log
from . import registry_guard as _rg   # ONE home for pid/port/kill rules (§4GI)

logger = logging.getLogger("GhostAgent")

JOBS_DIRNAME = ".jobs"
CONTAINER_JOBS_DIR = "/workspace/.jobs"
CONTAINER_WORKDIR = "/workspace"

# Job states. RUNNING is the only non-terminal one.
STATE_RUNNING = "running"
STATE_DONE = "done"            # exited on its own; exit_code carries the code

#: §4PF (W7): callables told when a promoted job lands (DONE or LOST) — the
#: workspace ledger books the real outcome instead of "still running" forever
_FINISH_HOOKS: list = []


def register_finish_hook(fn) -> None:
    if fn not in _FINISH_HOOKS:
        _FINISH_HOOKS.append(fn)


def _fire_finish(entry: dict) -> None:
    for fn in list(_FINISH_HOOKS):
        try:
            fn(dict(entry))
        except Exception:  # noqa: BLE001 — a ledger fault never breaks the reaper
            logger.debug("job finish hook failed", exc_info=True)
STATE_EXPIRED = "expired"      # killed at job_ttl_s()
STATE_CANCELLED = "cancelled"  # killed on request
STATE_LOST = "lost"            # pid gone with no exit sentinel (recreate/OOM)
_STATES = frozenset({STATE_RUNNING, STATE_DONE, STATE_EXPIRED,
                     STATE_CANCELLED, STATE_LOST})

# MACHINE-READABLE PROMOTION MARKER. A promoted result is deliberately
# success-SHAPED (`EXIT CODE: 0`) so the turn loop does not score a strike —
# but roughly a dozen other consumers read an execute result to decide
# whether work SUCCEEDED, and to them "exit 0" would mean "finished, fine".
# Two of those decisions are consequential: project_advancer's verify gate
# marks a task DONE, and acquired_skills' TDD gate installs a skill. Prose is
# not a contract, so the result carries this marker in its FIRST LINE — well
# inside the `[:120]`/`[:200]` head slices those consumers take — and every
# grader tests for it explicitly.
PROMOTED_RESULT_MARKER = "[SANDBOX JOB PROMOTED]"
# ⚠ MATCH THE COMPOSITE BANNER, NOT THE BARE MARKER. The marker alone is a
# string that appears in this repo's own source, its tests, its transcripts
# and its git history — so a genuinely SUCCESSFUL `grep -rn "SANDBOX JOB
# PROMOTED" src/` (or a `cat` of this very file) was being read by every
# consumer as an unfinished command: the verify gate returned "inconclusive",
# the self-play reward counted an error, a macro step was marked failed. That
# is not hypothetical here — the agent reviews its own source. Requiring the
# whole first line, which only `_promoted_result` emits, discriminates:
#   grep of jobs.py → False ✅   cat of execute.py → False ✅
#   pytest echoing an assertion → False ✅   a real promoted result → True ✅
# Deliberately a SUBSTRING test rather than first-line-anchored: the turn
# loop can PREPEND a `[FAILURE BANNER]` line to a result before the corpus
# sees it, and that is exactly the path where the verdict matters most.
PROMOTED_RESULT_BANNER = f"--- COMMAND RESULT --- {PROMOTED_RESULT_MARKER}"


def _current_origin() -> str:
    try:
        from ..utils.logging import request_origin_label
        return request_origin_label()
    except Exception:  # noqa: BLE001
        return ""


def _current_request_id() -> str:
    try:
        from ..utils.logging import request_id_context
        return str(request_id_context.get() or "")
    except Exception:  # noqa: BLE001
        return ""


def _current_probe_root() -> str:
    """§5AT r2 F4: the running probe turn this command was started under ("" = none) — a `sub-leaf-…` turn a
    probe started has its own id, and its job woke later as an ordinary background turn."""
    try:
        from ..utils.logging import probe_root_context, under_live_probe
        return str(probe_root_context.get() or "") if under_live_probe() else ""
    except Exception:  # noqa: BLE001
        return ""


_WAKE_RID_RE = re.compile(r"^(?:sub-)?(job-[0-9a-f]{8})(?:#|$)")


def _wake_job_of(request_id: str) -> str:
    """§5AZ: the job whose follow-up turn ``request_id`` is, or runs inside ("" = none)."""
    rid = str(request_id or "")
    m = _WAKE_RID_RE.match(rid)
    if m is None and rid:
        try:
            from ..memory.projects import request_root
            m = _WAKE_RID_RE.match(str(request_root(rid) or ""))
        except Exception:  # noqa: BLE001
            m = None
    return m.group(1) if m else ""


#: §5AZ: runs this process is supervising in the foreground (no registry row yet) — a restart starts it empty
_LIVE_INFLIGHT: set = set()


def _other_live_agent(pid, noted_at) -> bool:
    """Is ``pid``, the agent that noted a run at ``noted_at``, another process that is still there? A process that
    began after the note only has its old number. Unknown counts as yes, until `_CUT_RUN_WAIT_S`."""
    try:
        at = float(noted_at)
    except (TypeError, ValueError):
        at = 0.0
    if abs(time.time() - at) > _CUT_RUN_WAIT_S:
        return False
    try:
        p = int(pid)
        if p == os.getpid():
            return False
        os.kill(p, 0)
    except ProcessLookupError:
        return False
    except Exception:  # noqa: BLE001 — not a number, or not ours to ask
        pass
    try:
        import psutil
        return psutil.Process(int(pid)).create_time() <= at + 5.0
    except Exception:  # noqa: BLE001
        return True


def is_promoted_result(text) -> bool:
    """True when an execute result describes a command that was DETACHED and
    is still running — neither a success nor a failure, and never evidence
    that anything was verified.

    The residual false positive is reading a TRANSCRIPT that quotes a real
    promoted result; no textual marker can fix that, only out-of-band
    signalling the plain-string tool contract cannot express today."""
    return PROMOTED_RESULT_BANNER in str(text or "")


_LOG_TAIL_BYTES = 16 * 1024
# Ceiling on how much of a job log is pulled into RAM at once. docker's own
# exec buffer has no such bound, so this is strictly safer than the path it
# replaces; head+tail keeps both ends of a pathological log readable.
_LOG_READ_CAP = 32 * 1024 * 1024
# Terminal rows kept in the registry. It is a worklist, not an archive: the
# output of a collected job is already in the model's context.
_MAX_TERMINAL_ROWS = 20
#: §5AZ: finished rows still owed a wake are kept past the limit above (a trimmed one was never told to anyone), up
#: to this many. Past it the oldest goes, and `lost_launches` tells the owner about it.
_MAX_OWED_ROWS = 100
#: §5AZ: `.jobs/job-*` files that belong to no row and no known run are removed at boot after this long (a job cannot
#: run longer than budget + 6 h + the margin)
_ORPHAN_FILE_AGE_S = 7 * 86400.0
#: §5AZ r2: no agent waits this long in the foreground: from here on a record is no longer another live agent's
_CUT_RUN_WAIT_S = 86400.0
# Registry cap on a stored command string. The re-run guard declines to match
# at or above this length, since the stored copy is a prefix.
_MAX_COMMAND_CHARS = 2000
_ID_RE = re.compile(r"^job-[0-9a-f]{8}$")
# The poll loop's container round-trip: liveness + the job's I/O counters in
# one exec. Without the liveness half, a job whose runner was SIGKILLed (so it
# never wrote its exit sentinel) would block the caller for the whole budget
# instead of returning the moment it died.
#
# The FIRST probe is deliberately late: a command that finishes in under two
# seconds — the overwhelming majority — must not pay a docker round-trip it
# will never need. After that, one probe per 30 s is ~20 execs across a
# 600 s run.
_PROBE_FIRST_AFTER_S = 2.0
_PROBE_EVERY_S = 30.0
# Grace for the exit sentinel to cross the bind mount after the process is
# gone. Without it a command that finished in the last instant would be
# reported as killed (exit 137) purely because of mount propagation lag.
_SENTINEL_GRACE_S = 3.0
# Slack added to the runner's last-resort `timeout` so the TTL reaper always
# fires first. Must exceed the sweeper's period (main._SANDBOX_JOB_REAP_EVERY_S,
# 60 s) — otherwise the ceiling lands the job as "exit 124" and the EXPIRED
# state, with its "hit its lifetime cap" message, becomes dead code.
# Sized against the WORST case, not the nominal one: promotion drift (launch
# RTT + probe + the inline reap) plus the sweeper's period plus a full reap
# walk, each of which is bounded by docker's own client deadlines (~75-90 s
# per round-trip) times the concurrency cap. Measured nominal ≈ 63 s; the
# slow-daemon bound is ≈ 840 s. Under-sizing it does not lose data — it makes
# the container ceiling fire first, landing the job as `exit 124` and turning
# STATE_EXPIRED into dead code.
_CEILING_MARGIN_S = 1200.0
#: how long `_computing` watches the processor time of a quiet command at the budget (seconds)
_CPU_LOOK_S = 3


def jobs_enabled() -> bool:
    """Kill switch. ``GHOST_SANDBOX_JOBS=0`` restores the pre-2026-08-11
    behaviour exactly: every sandboxed run goes through the plain
    ``timeout -k 5s`` wrapper and a budget overrun is killed."""
    return str(os.environ.get("GHOST_SANDBOX_JOBS", "1")).strip().lower() \
        not in ("0", "false", "no", "off")


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    """Read a bounded float from the environment. An unparseable or
    out-of-range value falls back to the default rather than disabling the
    rail it configures (a 0-second TTL would reap every job instantly)."""
    try:
        val = float(str(os.environ.get(name, "")).strip())
    except (TypeError, ValueError):
        return default
    return val if lo <= val <= hi else default


def promote_after_s() -> float:
    """How long a command must run before it is eligible for promotion.

    DELIBERATELY MUCH SHORTER THAN THE BUDGET (default 90 s vs 600 s), and
    they are different questions:

    * ``promote_after_s`` — "this is long-running; stop making the turn wait
      for it." Blocking a turn for ten minutes to reach a decision that was
      already obvious at ninety seconds is pure latency: the operator waits,
      and so does the model.
    * the exec BUDGET — "this has gone quiet; give up on it." A silent,
      purely-computational run still gets the full budget before it is
      killed, exactly as it did before promotion existed. Lowering the
      budget along with this would have made that class die 6.7× sooner —
      a regression dressed up as a speed-up.

    Promotion at 90 s is only safe because a landed job RE-ENGAGES the model
    (``main._reap_sandbox_jobs`` → an internal turn). Without that, an early
    promotion on a `pytest`/`pip install` would end the turn and strand the
    work until the operator spoke again. If auto-resume is ever disabled,
    raise this back toward the budget.

    Bounded to [5 s, 1 h].
    """
    return _env_float("GHOST_SANDBOX_JOB_PROMOTE_AFTER_S", 90.0, 5.0, 3600.0)


def job_ttl_s() -> float:
    """How long a PROMOTED job may keep running before the supervisor reaps
    it. The clock starts at promotion, so total wall time is at most the exec
    budget plus this. Default 45 min; bounded to [60 s, 6 h]."""
    return _env_float("GHOST_SANDBOX_JOB_TTL_S", 45 * 60.0, 60.0, 6 * 3600.0)


def job_max_log_bytes() -> int:
    """Hard ceiling on a SINGLE job's log file, in bytes.

    A promoted job writes its log for its whole TTL with no size cap; a fast
    writer (`yes`, a wget/curl loop) is "progressing", so it promotes and then
    fills the host disk (measured 100s of GB across budget + the 45-min TTL).
    Crossing this ceiling EXPIRES the job through the SAME _kill_pgroup +
    STATE_EXPIRED path the TTL uses. The live log is NEVER truncated in place —
    the writer holds the file offset, and deleting/rewinding an open file it is
    still writing to corrupts it; reads already head+tail via _LOG_READ_CAP.

    Default 1024 MB; a value of 0 disables the cap. Bounded to [0, 64 GB]."""
    mb = _env_float("GHOST_SANDBOX_JOB_MAX_LOG_MB", 1024.0, 0.0, 65536.0)
    return int(mb * 1024 * 1024) if mb > 0 else 0


def progress_window_s() -> float:
    """How recently the command must have shown progress to earn promotion.
    Default 120 s; bounded to [10 s, 1 h]."""
    return _env_float("GHOST_SANDBOX_JOB_PROGRESS_WINDOW_S",
                      120.0, 10.0, 3600.0)


def effective_window_s(budget: float) -> float:
    """The progress window actually used for a run of ``budget`` seconds.

    Clamped to half the budget. Configured alone the window is a foot-gun: a
    window >= the budget means no sample is ever older than it, the
    comparison falls back to the very first sample, and the rail silently
    degrades from "did it do anything RECENTLY" to "did it ever do anything
    at all" — i.e. off.

    The 10 s floor wins for budgets under 20 s, which is the test regime,
    not production's 600 s; there the fallback baseline is the t≈2 s sample,
    so the question becomes "anything since it started" — the most that can
    be asked of a run that short.

    A module-level function so it can be TESTED rather than reimplemented in
    a test: the previous pin computed the same arithmetic in its own body
    and stayed green when the clamp was deleted from production.
    """
    return max(10.0, min(progress_window_s(), max(1.0, float(budget)) / 2.0))


def max_concurrent_jobs() -> int:
    """Concurrent promoted jobs allowed. Without a cap, a loop of long
    commands piles up detached container processes nobody is watching."""
    return int(_env_float("GHOST_SANDBOX_JOB_MAX", 3.0, 1.0, 16.0))


def valid_job_id(job_id) -> bool:
    """Job ids reach this module from the MODEL (``jobs(job_id=…)``) and are
    interpolated into file paths, so the shape is enforced, not assumed."""
    return bool(_ID_RE.match(str(job_id or "")))



def _tool_stop_requested() -> bool:
    """§4RZ step 5: the batch this run belongs to was stopped by the owner
    (the ContextVar crosses `asyncio.to_thread`; unbound = never)."""
    try:
        from ..utils.tool_stop import requested
        return requested()
    except Exception:  # noqa: BLE001
        return False


def _tool_stop_arm(tool: str):
    try:
        from ..utils.tool_stop import arm
        return arm(tool)
    except Exception:  # noqa: BLE001
        return None


def _tool_stop_disarm(stop, tool: str) -> None:
    try:
        from ..utils.tool_stop import disarm
        disarm(stop, tool)
    except Exception:  # noqa: BLE001
        pass


def _tool_stop_note_killed(tool: str = "") -> None:
    try:
        from ..utils.tool_stop import note_killed
        note_killed(tool)
    except Exception:  # noqa: BLE001
        pass

def _host_path_under(root: Path, path, workspace=None) -> Path:
    """``path`` spelled under the RESOLVED ``root`` (§4XC r1): job paths are
    built from the unresolved workspace (`/tmp/x` vs `/private/tmp/x`), so a
    path under the unresolved ``workspace`` spelling is re-spelled under
    ``root`` — lexically, never by following a link below it. ValueError when
    ``path`` is under neither."""
    p = Path(os.path.normpath(str(path)))
    try:
        p.relative_to(root)
        return p
    except ValueError:
        pass
    if workspace is not None:
        ws = Path(os.path.normpath(str(workspace)))
        try:
            return Path(root) / p.relative_to(ws)
        except ValueError:
            pass
    raise ValueError(f"{path!r} is not under {root!r}")


class SandboxJobSupervisor:
    """Promote, track, and reap detached long-running sandbox commands.

    All methods are SYNC (they shell into the container via
    ``sandbox_manager.execute``) — call them through ``asyncio.to_thread``
    from async tool code, exactly like :class:`services.ServiceSupervisor`.
    """

    def __init__(self, sandbox_manager):
        self.sandbox = sandbox_manager
        self._lock = threading.RLock()
        # jid -> the per-job sentinel nonce this process minted. Persisted
        # (§4GI) in a HOST-ONLY file OUTSIDE the bind mount — never in the
        # registry, which is the file the nonce defends against — so a
        # restarted agent verifies the same nonce. Before this, a restart
        # dropped every nonce: a forged `echo 0 > .jobs/<jid>.exit` then
        # landed a running job as DONE (files cleaned, process orphaned),
        # and a GENUINE "<nonce> <rc>" sentinel failed the digit check and
        # landed the job as LOST. A job with NO known nonce is now
        # supervised on its real process only (fail closed).
        self._nonces: Dict[str, str] = {}
        self._nonce_pending: Dict[str, None] = {}
        self._nonce_store: Optional[Path] = None
        try:
            self._nonce_store = (Path(sandbox_manager.host_workspace).resolve().parent
                                 / "system" / "sandbox_job_nonces.json")
            self._nonces.update(self._load_nonces())
        except Exception:  # noqa: BLE001 — a stub manager has no workspace
            self._nonce_store = None
        # jids already warned about a bad sentinel (one line per job, not
        # one per poll tick).
        self._warned_nonce: set = set()
        self._cut_unknown = True                 # §5AZ: the first `reap` (at boot) runs `reap_cut_runs`
        self._cut_left: set = set()
        self._warned_state: set = set()          # §5AZ: likewise for a state the host did not see
        # §4NS C1: the HOST-ONLY launch ledger — who started each job, with
        # what command, and whether it was woken. `registry.json` is on the
        # bind mount: a command in the sandbox wrote a row
        # {"state":"done","woken_at":null,"started_by":"","command":"<text>"}
        # and the sweeper ran an owner-class wake turn with <text> as the
        # command it was told to continue. The wake path trusts THIS file.
        self._launch_store: Optional[Path] = (
            self._nonce_store.with_name("sandbox_job_launches.json")
            if self._nonce_store is not None else None)
        # §5AZ: HOST-ONLY too — the foreground runs that have no registry row yet, with the process and container
        # each was started as. A run its agent did not outlive is ended and cleaned at the next boot from it.
        self._inflight_store: Optional[Path] = (
            self._nonce_store.with_name("sandbox_job_inflight.json")
            if self._nonce_store is not None else None)
        self._inflight_lock = threading.Lock()

    # -- nonce store (host-only, §4GI) ---------------------------------------

    def _load_nonces(self) -> Dict[str, str]:
        if self._nonce_store is None or not self._nonce_store.is_file():
            return {}
        try:
            # The store is bounded (`_NONCE_STORE_MAX`), so a whole-file read
            # is small; `max_bytes` keeps the TAIL of a larger file, which
            # cut the JSON head and trusted nothing (R3 review).
            data = json.loads(_read_bytes_nofollow(
                self._nonce_store, max_bytes=8 << 20).decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001 — corrupt → nothing trusted
            return {}
        return {str(k): str(v) for k, v in (data or {}).items()
                if valid_job_id(k) and isinstance(v, str) and 8 <= len(v) <= 64}

    #: Backstop only. The real bound is `_sync_nonces`: a nonce exists while
    #: its job RUNS and is dropped when the registry says it is terminal.
    _NONCE_STORE_MAX = 512
    #: Jids whose nonce was minted by `_write_script` but whose registry row
    #: does not exist yet (`_promote` writes it seconds later, and the mint is
    #: NOT under `_lock`). Without this a concurrent `_save` would sync the
    #: fresh nonce away before the row it is judged against exists.
    #:
    #: ⚠ AGED OUT, NEVER COUNTED OUT (§4GK round 4). This started as a
    #: 64-entry FIFO — a COUNT bound on a TIME window — and that re-created
    #: the very regression round 3 removed, on a shorter fuse and with the
    #: same victim. A command has no registry row from `_write_script` until
    #: `_promote`, which is `promote_after_s()` (90 s) away and can be the
    #: whole exec budget; during that window the pending mark is the nonce's
    #: only protection. Sixty-four ordinary `execute` calls evicted it, the
    #: next `_save` dropped the nonce, `_read_exit` rejected the job's own
    #: genuine sentinel and a ten-minute run that exited 0 was reported to the
    #: model as EXIT CODE 137. Reproduced. Expiry is now by AGE, longer than
    #: any window in which a row can legitimately be missing: too-long costs
    #: one dict entry, too-short destroys an exit code.
    _NONCE_PENDING_MAX = 4096          # memory backstop only, never the rule

    #: Floor for the pending window. The mark protects the span from
    #: `_write_script` to `_promote`, and that span is the EXEC BUDGET, not
    #: `promote_after_s`: `_supervise` only promotes early when `_progressing`
    #: says so, and a quiet pure-compute command waits out the whole budget
    #: with no registry row. §4GK round 5 measured the round-4 formula at its
    #: own documented env floors (`JOB_TTL_S=60`, `PROMOTE_AFTER_S=5`) giving
    #: a 60 s window against a 600 s budget — the victim lost its mark 300 s
    #: in, then its nonce, then landed LOST with a fabricated exit code: the
    #: regression round 3 removed, reachable again by setting two knobs
    #: inside their own documented bounds. The budget is the clock that
    #: matters, so the floor is set above any of them.
    _NONCE_PENDING_FLOOR_S = 3600.0

    def _nonce_pending_ttl_s(self) -> float:
        """How long a jid may sit without a registry row before its pending
        mark is assumed dead. Too long costs one dict entry; too short
        destroys an exit code, so this errs long by construction."""
        return max(float(job_ttl_s()),
                   float(promote_after_s()) * 4.0,
                   self._NONCE_PENDING_FLOOR_S)

    def _note_pending_nonce(self, jid: str) -> None:
        now = time.time()
        self._nonce_pending[jid] = now
        ttl = self._nonce_pending_ttl_s()
        for _jid, _at in list(self._nonce_pending.items()):
            if not isinstance(_at, (int, float)) or (now - float(_at)) > ttl:
                self._nonce_pending.pop(_jid, None)
        # Pathological backstop: only ever reached if thousands of jobs are
        # genuinely un-promoted inside one TTL, which is not a state the
        # exit-code guarantee can protect anyway.
        while len(self._nonce_pending) > self._NONCE_PENDING_MAX:
            self._nonce_pending.pop(next(iter(self._nonce_pending)), None)

    def _release_nonce(self, jid: str) -> None:
        """This job is over and its files are gone: its nonce can never be
        needed again (§4GK round 4).

        `_sync_nonces` is described as THE lifecycle, but it is only reached
        from `_save`, and the two in-band exits — `_finish_completed` (normal
        completion, the commonest outcome by far) and `_kill_and_return` —
        write no registry row and never call `_save`. The store therefore grew
        without bound on the ordinary path, and past the cap it warned that
        "every one belongs to a job the registry says is RUNNING", which was
        false for every entry and sent the operator hunting rows that do not
        exist. Measured: 600 in-band jobs, 600 nonces retained, 0 dropped."""
        self._nonce_pending.pop(jid, None)
        if self._nonces.pop(jid, None) is not None:
            self._save_nonces()

    def _sync_nonces(self, reg: Dict[str, dict]) -> bool:
        """THE nonce lifecycle, in one place: a nonce is kept while its job is
        RUNNING (or its row is still being written), and dropped otherwise.

        Before this, four of the nine terminal transitions called a
        `_drop_nonce` helper and five did not — including the commonest one,
        normal completion. The store then grew until the 512 cap evicted
        oldest-first, which is precisely the LONG-RUNNING job: its genuine
        exit sentinel was rejected ("no nonce is known") and it landed LOST
        with its exit code destroyed — the regression the whole-file read was
        added to close. Called from `_save`, the one chokepoint every
        transition already goes through, so the lifecycle follows the STATE
        rather than being remembered at N call sites."""
        keep = {jid for jid, e in reg.items()
                if isinstance(e, dict) and e.get("state") == STATE_RUNNING}
        keep |= set(self._nonce_pending)
        stale = [jid for jid in list(self._nonces) if jid not in keep]
        for jid in stale:
            self._nonces.pop(jid, None)
        return bool(stale)

    def _save_nonces(self) -> None:
        if self._nonce_store is None:
            return
        if len(self._nonces) > self._NONCE_STORE_MAX:
            # Deliberately does NOT evict. Every surviving nonce belongs to a
            # job `_sync_nonces` believes is still running, and dropping one
            # destroys that job's exit code — the defect this cap used to
            # cause. Growth is bounded by concurrent running jobs; say so.
            logger.warning(
                "sandbox job nonce store holds %d entries (cap %d) — none is "
                "evicted, because dropping a nonce destroys that job's exit "
                "code; check for jobs that never reached a terminal state",
                len(self._nonces), self._NONCE_STORE_MAX)
        try:
            self._nonce_store.parent.mkdir(parents=True, exist_ok=True)
            # ⚠ UNIQUE, NOT PER-PROCESS (§4GK round 5). A per-pid name is
            # shared by every thread in this process, and there are three
            # unlocked writers (`_write_script`, `_save`, `_release_nonce` —
            # the last added in round 4, on the commonest path of all).
            # `write_text_nofollow` opens O_TRUNC, so writer B truncates the
            # temp A is mid-write on and both `os.replace` it: with the window
            # widened, 7 of 8 concurrent saves raised FileNotFoundError on the
            # replace — swallowed into a WARNING, so the caller believes the
            # nonce is persisted — and the file left on disk was corrupt JSON,
            # which makes `_load_nonces` return {} on the next restart and
            # every promoted job's genuine sentinel is then rejected. The
            # §4BW unique-temp-name class `registry.json` fixed thirty lines
            # below, never applied here.
            tmp = self._nonce_store.with_suffix(
                f".{os.getpid()}.{threading.get_ident():x}.{uuid.uuid4().hex[:8]}.tmp")
            _write_text_nofollow(tmp, json.dumps(self._nonces))
            os.replace(tmp, self._nonce_store)
        except Exception as e:  # noqa: BLE001 — a lost store = jobs supervised on pid only
            logger.warning("sandbox job nonce store not written: %s", e)

    # -- launch ledger (host-only, §4NS C1) ------------------------------------

    _LAUNCH_STORE_MAX = 512

    def _load_launches(self) -> Dict[str, dict]:
        if self._launch_store is None or not self._launch_store.is_file():
            return {}
        try:
            data = json.loads(_read_bytes_nofollow(
                self._launch_store, max_bytes=8 << 20).decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001 — corrupt → nothing trusted
            return {}
        return {str(k): v for k, v in (data or {}).items()
                if valid_job_id(k) and isinstance(v, dict)}

    def _save_launches(self, data: Dict[str, dict]) -> bool:
        if self._launch_store is None:
            return False
        if len(data) > self._LAUNCH_STORE_MAX:
            # §5AZ: a delivered one goes before one still owed
            for k in sorted(data, key=lambda j: (not data[j].get("woken"), float(data[j].get("at") or 0)))[
                    : len(data) - self._LAUNCH_STORE_MAX]:
                data.pop(k, None)
        try:
            self._launch_store.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._launch_store.with_suffix(
                f".{os.getpid()}.{threading.get_ident():x}.{uuid.uuid4().hex[:8]}.tmp")
            _write_text_nofollow(tmp, json.dumps(data))
            os.replace(tmp, self._launch_store)
            return True
        except Exception as e:  # noqa: BLE001 — a lost ledger = no wakes (fail closed)
            logger.warning("sandbox job launch ledger not written: %s", e)
            return False

    def _workspace_id(self) -> str:
        try:
            return str(Path(self.sandbox.host_workspace).resolve())
        except Exception:  # noqa: BLE001
            return ""

    def _record_launch(self, jid: str, started_by: str, command: str, entry: Optional[dict] = None) -> None:
        """``entry``: the registry row as the host wrote it. Its record then holds everything the host must not read
        back from the sandbox (§5AZ): project, process, and later the landing (`_land`). A record without
        it (older code) is trusted only for its starter and command, as before, and is never called lost."""
        with self._lock:
            data = self._load_launches()
            _parent = data.get(_wake_job_of(started_by))
            data[jid] = {"started_by": str(started_by or ""), "probe_root": _current_probe_root(),
                         "command": str(command or "")[:_MAX_COMMAND_CHARS],
                         "at": time.time(), "woken": False,
                         # §5AZ: how many follow-up turns lead to this job; an owner's (or any other) request: 0
                         "generation": (self._count(_parent, "generation") + 1) if isinstance(_parent, dict) else 0}
            if isinstance(entry, dict):
                data[jid]["row"] = {k: entry.get(k) for k in ("project_id", "pid", "container_id")}
                data[jid]["workspace"] = self._workspace_id()
            self._save_launches(data)

    @staticmethod
    def _count(rec, field: str) -> int:
        """A counter of a launch record; 0 when absent (an older record) or not a number."""
        try:
            return max(0, int((rec or {}).get(field) or 0))
        except (TypeError, ValueError, AttributeError):
            return 0

    def _host_view(self, jid: str, entry: dict, rec) -> dict:
        """§5AZ: the row with the host's own facts. The registry is on the bind mount: a command could write its
        running job "done, exit 0", or into another project, and was believed — the job left supervision and woke the
        agent with that. A terminal state counts only with the landing the host recorded; without one the row goes
        back to RUNNING and the next sweep judges the real process and exit file."""
        if not isinstance(rec, dict) or not isinstance(rec.get("row"), dict):
            return entry
        entry = {**entry, **rec["row"], "started_by": rec.get("started_by") or "",
                 "command": rec.get("command") or ""}
        if entry.get("state") == STATE_RUNNING:
            return entry
        landing = rec.get("landing")
        if isinstance(landing, dict) and landing.get("state") in _STATES:
            entry.update({k: landing.get(k) for k in ("state", "exit_code")})
        elif not rec.get("woken"):
            if jid not in self._warned_state:
                self._warned_state.add(jid)
                pretty_log("Job State Rejected",
                           f"{jid}: the registry says {entry.get('state')!r}, but the agent did not see it end — "
                           f"still supervised on its real process", level="WARNING", icon=Icons.SHIELD)
            entry.update(state=STATE_RUNNING, exit_code=None)
            for k in ("reported_at", "woken_at", "finished_at"):
                entry.pop(k, None)
        return entry

    # -- foreground runs the agent may not outlive (§5AZ) ----------------------

    def _load_inflight(self) -> Dict[str, dict]:
        if self._inflight_store is None or not self._inflight_store.is_file():
            return {}
        try:
            data = json.loads(_read_bytes_nofollow(
                self._inflight_store, max_bytes=8 << 20).decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001 — corrupt → nothing known, nothing killed
            return {}
        return {str(k): v for k, v in (data.items() if isinstance(data, dict) else ())
                if valid_job_id(k) and isinstance(v, dict)}

    def _set_inflight(self, jid: str, rec: Optional[dict]) -> None:
        """Note (or forget) a foreground run. Never raises: the run matters more than its note."""
        if self._inflight_store is None:
            return
        if rec is not None:
            _LIVE_INFLIGHT.add(jid)
        try:
            with self._inflight_lock:
                data = self._load_inflight()
                if rec is None and jid not in data:
                    return
                data.pop(jid, None)
                if rec is not None:
                    data[jid] = rec
                self._inflight_store.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._inflight_store.with_suffix(
                    f".{os.getpid()}.{threading.get_ident():x}.{uuid.uuid4().hex[:8]}.tmp")
                _write_text_nofollow(tmp, json.dumps(data))
                os.replace(tmp, self._inflight_store)
        except Exception as e:  # noqa: BLE001
            logger.warning("sandbox foreground-run note not written: %s", e)
        finally:
            if rec is None:
                _LIVE_INFLIGHT.discard(jid)      # after its record: `reap_cut_runs` never sees one without the other

    def _note_inflight(self, jid: str, pid, cleanup_paths=None) -> None:
        self._set_inflight(jid, {"pid": pid, "container_id": self._container_generation(), "agent_pid": os.getpid(),
                                 "workspace": self._workspace_id(), "at": time.time(),
                                 "cleanup_paths": [str(x) for x in (cleanup_paths or [])]})

    def reap_cut_runs(self) -> Dict[str, List[str]]:
        """§5AZ, at the first `reap` (boot): a command the previous agent process still waited for has no registry
        row, so it had no lifetime cap, no log cap, and its files stayed for good. End it and remove its files — only
        when the host recorded its process, its container is the one running now, the pid is alive in it and its own
        pid file agrees. One that wrote its exit file had ended: its files go, nothing is signalled (the number may be
        another process by now). Anything unclear is left and logged; what has no answer yet is asked again. Files with no row and no record go after `_ORPHAN_FILE_AGE_S`."""
        out: Dict[str, List[str]] = {"ended": [], "cleaned": [], "left": []}
        self._cut_unknown = False
        with self._lock:
            rows = self._load()
            if getattr(self, "_registry_unreadable", False):
                self._cut_unknown = True
                return out
            for jid, rec in self._load_inflight().items():
                if jid in _LIVE_INFLIGHT or rec.get("workspace") != self._workspace_id():
                    continue
                if jid in rows:
                    self._set_inflight(jid, None)            # it was promoted: the row decides
                    continue
                if _other_live_agent(rec.get("agent_pid"), rec.get("at")):
                    self._cut_unknown = True             # asked again until that one ends (or `_CUT_RUN_WAIT_S`)
                    out["left"].append(jid)
                    continue
                if self._has_exit_file(jid):
                    ident, alive = False, False
                else:
                    ident, alive = self._stamped_state(rec) if rec.get("container_id") else (None, None)
                if ident is None or (ident is True and alive is None):
                    self._cut_unknown = True             # no answer from the container yet: the sweep asks again
                    out["left"].append(jid)
                    continue
                if ident is True and alive:
                    if self._read_pid(jid) != rec.get("pid") or not self._kill_pgroup(rec.get("pid")):
                        out["left"].append(jid)
                        continue
                    out["ended"].append(jid)
                else:
                    out["cleaned"].append(jid)
                self._cleanup_files(jid, drop_log=True, entry=rec)
                self._release_nonce(jid)
                self._set_inflight(jid, None)
            self._clean_old_files(set(rows) | set(self._load_inflight()) | _LIVE_INFLIGHT, out)
        if out["ended"] or out["cleaned"] or set(out["left"]) != self._cut_left:
            self._cut_left = set(out["left"])
            pretty_log("Cut Runs", "commands of the previous agent process: "
                       + ", ".join(f"{len(v)} {k}" for k, v in out.items() if v)
                       + (f" (left alone, not verified: {', '.join(out['left'][:5])})" if out["left"] else ""),
                       icon=Icons.STOP, level="WARNING" if out["left"] else "INFO")
        return out

    def _has_exit_file(self, jid: str) -> bool:
        try:
            _jobs_lstat(self._paths(jid)["exit"])
            return True
        except (OSError, ValueError):
            return False

    def _clean_old_files(self, known: set, out: Dict[str, List[str]]) -> None:
        try:
            from ..utils.host_paths import pinned_parent
            ages: Dict[str, float] = {}
            root = Path(self.sandbox.host_workspace).resolve()
            with pinned_parent(root, _host_path_under(root, self.host_dir / "registry.json",
                                                      self.sandbox.host_workspace)) as (dfd, _n):
                for name in os.listdir(dfd):
                    jid = name.split(".", 1)[0]
                    if (valid_job_id(jid) and jid not in known
                            and name[len(jid):] in (".cmd.sh", ".log", ".pid", ".exit", ".exit.tmp")):
                        ages[jid] = max(ages.get(jid, 0.0),
                                        os.stat(name, dir_fd=dfd, follow_symlinks=False).st_mtime)
            for jid, newest in ages.items():
                if time.time() - newest > _ORPHAN_FILE_AGE_S:
                    self._cleanup_files(jid, drop_log=True)
                    out["cleaned"].append(jid)
        except (OSError, ValueError):
            pass

    # -- paths / registry ----------------------------------------------------

    @property
    def host_dir(self) -> Path:
        """``<host_workspace>/.jobs`` — verified to be a real directory
        inside the sandbox, not a symlink out of it.

        ⚠ SECURITY BOUNDARY, same class as ``_safe_cleanup_paths``. This
        path is inside the bind mount, so the supervised command can replace
        it with a symlink; every file this module writes and deletes derives
        from it. Measured: `ln -s /somewhere/else /workspace/.jobs` made the
        host side write the runner script into — and delete files from —
        an arbitrary directory at the agent's uid, with no race needed.
        Hardening cleanup_paths alone left this door open.
        """
        root = Path(self.sandbox.host_workspace)
        path = root / JOBS_DIRNAME
        try:
            if path.is_symlink() or (
                    path.exists()
                    and path.resolve().parent != root.resolve()):
                raise RuntimeError(
                    f"sandbox job dir {path} is not a real directory inside "
                    f"{root} (symlink or redirected) — refusing to use it")
        except RuntimeError:
            raise
        except OSError:
            pass
        return path

    @property
    def _registry_path(self) -> Path:
        return self.host_dir / "registry.json"

    def _load(self) -> Dict[str, dict]:
        """Registry rows, MALFORMED ONES DROPPED.

        This file lives on the bind mount at ``/workspace/.jobs/`` — inside
        the sandbox, writable by the very commands this module supervises. So
        it is untrusted input, and every field a KILL or a PATH is built from
        is validated here rather than at the point of use:

        * the key must be the ``job-<8 hex>`` shape (it becomes a filename);
        * ``pid`` must be an integer above 1 (``kill -- -1`` is "every
          process in the container" — see ``_kill_pgroup``);
        * every row must carry a numeric ``deadline_at``. Without this check
          a row with no deadline read as ``float(None or 0) == 0``, i.e.
          "expired in 1970" — instant expiry AND an instant kill on the next
          sweep, which is a fail-DANGEROUS default for a missing field.
        """
        try:
            # ⚠ O_NOFOLLOW + bounded. `registry.json` is a FIXED name in a
            # model-writable directory: a symlink there made this read any
            # host file, and an unbounded read of an attacker-sized file is
            # a host-OOM lever from one poll tick. Found by the AST
            # enumeration in tests/test_model_writable_root_ops.py, not by a
            # sixth review round.
            data = json.loads(_read_bytes_nofollow(
                self._registry_path,
                max_bytes=_REGISTRY_MAX_BYTES).decode("utf-8", "replace"))
        except RuntimeError:
            # ⚠ NOT SWALLOWED — mirrors services.py. `host_dir` raises only
            # when `.jobs` has been replaced by a symlink; folding that into
            # `return {}` reports "No background jobs" while the directory is
            # hijacked. A guard that fires and tells nobody.
            raise
        except Exception as _lexc:  # noqa: BLE001 — absent / damaged / unreadable (§4MD M9)
            from .registry_guard import registry_load_failed
            return registry_load_failed(self._registry_path, _lexc, self)
        self._registry_unreadable = False
        if not isinstance(data, dict):
            return {}
        clean: Dict[str, dict] = {}
        launches = self._load_launches() if data else {}
        for key, entry in data.items():
            if not (valid_job_id(key) and isinstance(entry, dict)):
                continue
            entry = self._host_view(key, entry, launches.get(key))
            try:
                pid = int(entry.get("pid"))
                deadline = float(entry.get("deadline_at"))
            except (TypeError, ValueError):
                logger.warning(
                    "sandbox job registry: dropping malformed row %s "
                    "(pid=%r deadline_at=%r)", key,
                    entry.get("pid"), entry.get("deadline_at"))
                continue
            # NaN/Infinity parse as floats and pass a `<= 0` test, which
            # would make `time.time() >= deadline` permanently False — an
            # infinite TTL smuggled in as a number.
            if _rg.valid_pid(pid) is None or not math.isfinite(deadline) or deadline <= 0:
                logger.warning(
                    "sandbox job registry: dropping unsafe row %s "
                    "(pid=%s deadline=%r) — a pid of 0/1 would signal the "
                    "whole container, and a non-finite deadline is an "
                    "unbounded lifetime", key, pid, entry.get("deadline_at"))
                continue
            # An unknown `state` must not let a row opt OUT of reaping: a
            # single trailing space ("done ") made the sweep skip it, so its
            # pid was never probed and its lifetime cap never fired. Unknown
            # normalises to RUNNING — the state that gets supervised.
            if entry.get("state") not in _STATES:
                logger.warning(
                    "sandbox job registry: row %s has unknown state %r — "
                    "treating it as running so the lifetime cap still "
                    "applies", key, entry.get("state"))
                entry = {**entry, "state": STATE_RUNNING}
            clean[key] = entry
        return clean

    def _save(self, reg: Dict[str, dict]) -> None:
        # The nonce lifecycle follows the job STATE (§4GJ round 3): every
        # terminal transition already reaches this chokepoint, so syncing
        # here closes the class that four scattered `_drop_nonce` calls left
        # half-open. Persisted only when something actually changed.
        self.host_dir.mkdir(parents=True, exist_ok=True)
        # UNIQUE temp name. A fixed `registry.tmp` (the shape inherited from
        # services.py) is not safe against a second process sharing this
        # workspace — a throwaway instance for an ablation, or the test
        # suite: B can truncate the file A is still writing, then rename it
        # into place, so A's remaining bytes land in what is now the live
        # registry. The result parses as garbage, `_load` returns {}, and
        # EVERY running job silently loses its row — never reaped, never
        # killed, never collectable.
        from .registry_guard import refuse_save_if_unreadable
        refuse_save_if_unreadable(self)              # §4MD M9
        # §4XC leftovers: the temp write AND the rename relative to ONE fd on `.jobs`, opened O_NOFOLLOW from the
        # workspace root — `.jobs` swapped for a link after `host_dir` checked it can no longer move the registry
        # (unique temp name kept: the §4BW concurrent-writer fix).
        from ..utils.host_paths import write_text_atomic_under
        write_text_atomic_under(Path(self.sandbox.host_workspace), self._registry_path,
                                json.dumps(reg, indent=2))
        # §4XD r2 M-1: the nonces follow the state the registry HOLDS — synced only after the write landed. Synced
        # before it, a write that failed (and a landing rolled back) still dropped the running job's nonce, and
        # the next sweep refused its genuine exit file: an exit-0 job landed LOST.
        if self._sync_nonces(reg):
            self._save_nonces()

    def list_entries(self) -> List[dict]:
        """Read-only snapshot of every tracked job, oldest first."""
        return sorted(self._load().values(),
                      key=lambda e: float(e.get("promoted_at") or 0.0))

    def get(self, job_id) -> Optional[dict]:
        return self._load().get(str(job_id or ""))

    # -- container helpers ---------------------------------------------------

    def _exec(self, cmd: str, timeout: int = 30) -> Tuple[str, int]:
        """A bookkeeping round-trip: liveness, I/O counters, a kill. Always
        QUIET — these fire every 30 s per running job and once a minute per
        job from the reaper, and a subsystem whose purpose is to run
        unattended must not flood the stream the operator watches. Managers
        without the `quiet` kwarg (older stubs) still work — asked of the
        signature (§4NV: a TypeError retry could run a kill twice)."""
        from .registry_guard import accepts_quiet
        if accepts_quiet(self.sandbox.execute):
            out, code = self.sandbox.execute(cmd, timeout=timeout, quiet=True)
        else:
            out, code = self.sandbox.execute(cmd, timeout=timeout)
        return (out or ""), code

    def _container_generation(self) -> Optional[str]:
        """Id of the LIVE sandbox container, or None when unknown. Stamped on
        every entry: a container recreate invalidates every pid, and a
        same-numbered pid in the NEW container is an unrelated process — so a
        generation mismatch means the job is gone, never "kill that pid"."""
        # ⚠ id + StartedAt, not id alone — see the twin in services.py.
        # A graceful stop→resume keeps the id but resets the pid counter, so
        # a bare-id stamp let the TTL reaper aim `_kill_pgroup` (a
        # SESSION-wide kill) at a recycled pid within its 45-min window
        # (§4BW CRITICAL-1). StartedAt changes on every restart; a legacy
        # id-only stamp mismatches this form and `_generation_verdict` reads it
        # dead — the safe direction for a kill primitive.
        try:
            container = getattr(self.sandbox, "container", None)
            cid = getattr(container, "id", None)
            if not cid:
                return None
            started = ""
            try:
                attrs = getattr(container, "attrs", None) or {}
                started = (attrs.get("State", {}) or {}).get("StartedAt", "")
                if not started and hasattr(container, "reload"):
                    container.reload()
                    attrs = getattr(container, "attrs", None) or {}
                    started = (attrs.get("State", {}) or {}).get("StartedAt", "")
            except Exception:  # noqa: BLE001 — attrs/reload may be stubbed
                started = ""
            return f"{cid}:{started}" if started else str(cid)
        except Exception:  # noqa: BLE001 — a mock may refuse attributes
            return None

    def _pid_state(self, pid) -> Optional[bool]:
        """True alive, False dead, **None UNKNOWN**.

        The third value is the important one. This probe runs through the
        container, and ``sandbox.execute`` reports an infra fault (wedged
        daemon, a container restart, the provision-backoff refusal) as exit 1
        with an ``[SANDBOX INFRA ERROR]`` body — indistinguishable, on the
        exit code alone, from "that pid is gone". Reading a docker hiccup as
        DEATH is how a healthy job got exit 137, its log deleted out from
        under it, and its process left running with no registry row: an
        orphan created by the very code meant to prevent orphans. Unknown
        stays unknown, and callers pick the safe direction for themselves.

        Live AND not a zombie: ``kill -0`` alone reports zombies as alive,
        and a finished job whose parent shell has exited IS a zombie until
        PID 1 reaps it — which would make a done job read as running forever
        (the trap services.py hit in 2026-07). State is the first field after
        the LAST ')' in /proc/<pid>/stat (comm may contain spaces/parens)."""
        return _rg.pid_state(self._exec, pid)

    def _pid_alive(self, pid) -> bool:
        """Strict liveness — UNKNOWN reads as not-alive. Only for callers
        where that is the safe direction (verifying a kill actually landed).
        Anything that would KILL or DISCARD on the answer must use
        :meth:`_pid_state` and handle None."""
        return self._pid_state(pid) is True

    def _identity_now(self) -> Optional[str]:
        """The CURRENT container identity, read only once a container EXISTS
        (§4XD M3): with no container object the stamp check used to be
        skipped and the bare pid probed through an exec that itself created
        or resumed the container — a pid stamped in an OLD container read
        alive as whatever process now has that number, and the reaper or
        cancel would signal that process's SESSION. None = still unknown."""
        if getattr(self.sandbox, "container", None) is None:
            try:
                _ens = getattr(self.sandbox, "ensure_running", None)
                if callable(_ens):
                    _ens()
                else:
                    self._exec("true", timeout=10)
            except Exception:  # noqa: BLE001 — unknown, never "same container"
                return None
        return self._container_generation()

    def _generation_verdict(self, entry: dict) -> Optional[bool]:
        """True: the row's pid belongs to the container that exists now.
        False: a POSITIVE mismatch — the pid belonged to a container that no
        longer exists, so the number must never be trusted OR signalled.
        None: the current identity could not be read (§4XD M3: never "same
        container" by default — nothing is signalled or landed on it)."""
        if not isinstance(entry, dict):
            return False
        stamped = entry.get("container_id")
        if not stamped:
            # ⚠ NOT "benefit of the doubt" any more. The registry lives on
            # the bind mount, so a supervised command can write a row naming
            # ANY live pid; an unstamped row that reads as "same generation"
            # turned the TTL reaper into an arbitrary in-container
            # session-kill primitive (measured: a planted row with
            # deadline_at=1 killed an unrelated setsid'd service tree, and
            # services.py launches under setsid too). Every row THIS module
            # writes is stamped whenever the generation is knowable, so an
            # unstamped row is either forged or predates the stamp — neither
            # earns a signal. Only trusted when the generation is itself
            # unknown (a stub manager with no container).
            # §4XD r2 m-4: a REAL manager (one that provisions: `ensure_running`)
            # whose container is not there yet is not "unknown generation,
            # trust the pid" — probing the bare pid would create the container
            # and read whatever has that number now. A stub with no container
            # and no way to make one keeps the old trust.
            if (callable(getattr(self.sandbox, "ensure_running", None))
                    and getattr(self.sandbox, "container", None) is None):
                return None
            return self._container_generation() is None
        gen = self._identity_now()
        if not gen:
            return None
        return gen == stamped

    def _stamped_state(self, entry: dict) -> tuple:
        """``(identity, state)`` — THE liveness check for a registry row
        (§4XD M3): the identity verdict, then the pid probe, then the identity
        read AGAIN — a container recreated during the probe makes the stamped
        process gone, whatever the probe saw. A pid is signalled only when
        identity is True and state is not False."""
        ident = self._generation_verdict(entry)
        if ident is not True:
            return ident, (False if ident is False else None)
        st = self._pid_state(entry.get("pid"))
        if entry.get("container_id"):
            g2 = self._container_generation()
            if not g2:
                return None, None
            if g2 != entry.get("container_id"):
                return False, False
        return True, st

    def _entry_alive(self, entry: dict) -> bool:
        if not isinstance(entry, dict):
            return False
        return self._stamped_state(entry) == (True, True)

    def _land(self, jid: str, entry: dict, reg: dict, state: str, *, notify: bool = True,
              **fields) -> bool:
        """THE terminal transition of a job (§4XD M4): RUNNING → ``state``,
        SAVED, its files cleaned, then the finish hook fired EXACTLY once (the
        workspace ledger books the real outcome). ``notify``: queue the report
        + wake (``reported_at``/``woken_at`` present and null). A row that is
        not RUNNING is left alone (False) — a second landing never fires
        twice. §4XD r1: the landing is on disk BEFORE the hook fires; a save
        that fails puts the row back as it was and raises (the job's nonce is
        untouched: `_save` syncs nonces only after the write), so the hook
        fires on the landing that does reach the disk, once.

        AT-MOST-ONCE, deliberately (§4XD r2 m-4): the hook (the workspace
        ledger's `record_job_finished`) appends an outcome row and is not
        idempotent, so it is never re-fired; an agent crash between the save
        and the hook leaves that one outcome unbooked. Every terminal state
        write in this module goes through here
        (tests/test_4xd_x2_services_jobs.py enumerates them)."""
        if not isinstance(entry, dict) or entry.get("state") != STATE_RUNNING:
            return False
        if state not in _STATES or state == STATE_RUNNING:
            raise ValueError(f"not a terminal job state: {state!r}")
        before = dict(entry)
        now = time.time()
        entry["state"] = state
        entry["finished_at"] = now
        entry.update(fields)
        if notify:
            entry["reported_at"] = None
            entry["woken_at"] = None
        try:
            # §5AZ: the host's own record of it first — a terminal row without one is not believed (`_host_view`).
            # A stop asked for (``notify`` False) owes no wake: its launch is settled here, never "lost" later.
            launches = self._load_launches()
            if isinstance(launches.get(jid), dict):
                launches[jid]["landing"] = {"state": state, "exit_code": entry.get("exit_code"), "at": now}
                if not notify:
                    launches[jid]["woken"] = True
                if not self._save_launches(launches):
                    raise RuntimeError("the job's landing could not be recorded")
            self._save(reg)
        except Exception:
            entry.clear()
            entry.update(before)
            raise
        self._cleanup_files(jid, entry=entry)
        _fire_finish(entry)
        return True

    def _kill_pgroup(self, pid) -> bool:
        """TERM then KILL the whole process group (``setsid`` made the job's
        shell the leader), with a plain-pid fallback for the odd case where
        setsid was unavailable. Returns True when the pid is gone afterwards.

        ⚠ THE PID FLOOR IS A SAFETY BOUNDARY, NOT A TIDINESS CHECK. In POSIX
        ``kill -- -1`` means "every process the caller may signal" — NOT
        "process group 1" — so a pid of 1 here TERMs and then KILLs the whole
        container: every service, every other job, tor. Verified in a live
        container: the shell issuing it did not survive to print its next
        line. ``0`` is nearly as bad (``-0`` = the caller's own process
        group). The registry that supplies this number lives on the bind
        mount and is therefore writable by the sandboxed process itself, so
        the number is untrusted input; ``_load`` rejects malformed rows and
        this floor is the second gate.
        """
        if _rg.valid_pid(pid) is None:
            pretty_log(
                "Job Kill Refused",
                f"refusing to signal pid {pid!r} — 'kill -{pid}' targets "
                f"the whole container, not one job (registry row is "
                f"malformed or tampered with)",
                level="ERROR", icon=Icons.SHIELD)
            return False
        pid = int(pid)
        # SESSION-scoped, not just process-group-scoped. Measured live: the
        # runner's own last-resort `timeout` wrapper calls setpgid() on
        # itself (GNU timeout runs its child in a NEW process group unless
        # --foreground), so `kill -- -<runner pid>` killed the runner shell
        # and left `timeout` + the actual command alive — a wedged `sleep
        # 999` survived its own kill, and the leader dying made it look
        # successful. A session is inherited and cannot be changed by a
        # child, so scoping by session id reaches the whole tree however it
        # re-groups. The group kill is kept as the no-/proc fallback.
        # ⚠ NO `--` BEFORE THE NEGATIVE PID. The container's /bin/sh is dash,
        # whose builtin `kill` consumes `-TERM` and then parses `--` as a pid:
        # `kill -TERM -- -123` fails with "Illegal number: -" and sends
        # NOTHING (measured in python:3.11-slim-bookworm). `kill -TERM -123`
        # is the portable form and does signal the group. The plain-pid
        # fallback matters too: without it, a job whose /proc scan comes up
        # empty (no /proc, no sed, or setsid never ran so the recorded pid is
        # not a session leader) would be marked reaped while its process
        # kept running — the invisible orphan this module exists to prevent.
        # Membership is SESSION **or** PPID-ANCESTRY. Session alone is not
        # an ancestor-closed set: a descendant that changes session or
        # process group escapes the group kill and the session scan, and —
        # because the verification used that same scan — was certified as a
        # clean kill. The ancestry walk is bounded (depth 32) so a cycle in
        # a hostile /proc cannot hang it.
        #
        # ⚠ KNOWN LIMIT, measured, and NOT a regression: a descendant that
        # DAEMONIZES (`setsid sleep … &` and friends) both re-sessions AND
        # re-parents to PID 1, which erases every link back to us — so
        # neither scan can reach it. Verified in the real image that the
        # CLASSIC `timeout -k 5s` path leaks exactly the same process, so
        # this is a property of the sandbox, not of promotion. The
        # backgrounded-server guard in tools/execute.py is what actually
        # addresses that class, by refusing the command up front.
        # The script itself lives in registry_guard.kill_tree_script (§4GI).
        # §4NV: the kill is on the durable record (the probes are quiet and
        # logger.debug is dropped in production)
        pretty_log("Job Kill", f"killing process tree of pid {pid}", icon=Icons.STOP, durable_only=True)
        _rg.kill_tree(self._exec, pid, timeout=30)
        # Verify against the SESSION too: _probe reports alive when ANY
        # member is still running, so a surviving grandchild cannot be
        # mistaken for a clean kill just because the leader is gone.
        alive, _io = self._probe(pid)
        return alive is False

    # -- job files -----------------------------------------------------------

    @staticmethod
    def _new_id() -> str:
        return f"job-{uuid.uuid4().hex[:8]}"

    def _paths(self, jid: str) -> dict:
        """Host- and container-side paths for one job's files."""
        if not valid_job_id(jid):
            raise ValueError(f"malformed job id {jid!r}")
        return {
            "script": self.host_dir / f"{jid}.cmd.sh",
            "log": self.host_dir / f"{jid}.log",
            "pid": self.host_dir / f"{jid}.pid",
            "exit": self.host_dir / f"{jid}.exit",
            "c_script": f"{CONTAINER_JOBS_DIR}/{jid}.cmd.sh",
            "c_log": f"{CONTAINER_JOBS_DIR}/{jid}.log",
            "c_pid": f"{CONTAINER_JOBS_DIR}/{jid}.pid",
            "c_exit": f"{CONTAINER_JOBS_DIR}/{jid}.exit",
        }

    def log_rel_path(self, jid: str) -> str:
        """Workspace-relative log path — readable with ``file_system``."""
        return f"{JOBS_DIRNAME}/{jid}.log"

    def _read_log(self, jid: str) -> bytes:
        try:
            path = self._paths(jid)["log"]
            # §4XC M2: ONE bounded read decides the branch. `path.stat()` then
            # an uncapped read let the container grow the file in between
            # (and stat() followed a link).
            first = _read_bytes_nofollow(path, max_bytes=_LOG_READ_CAP + 1, from_start=True)
            if len(first) <= _LOG_READ_CAP:
                return first
            # ⚠ O_NOFOLLOW on every read: this log is returned TO THE MODEL,
            # and a symlink planted at `<jid>.log` inside the (guarded) .jobs
            # dir made it any host file (round 4; the over-cap branch below
            # once used a plain `open()`).
            size = max(_jobs_lstat(path).st_size, _LOG_READ_CAP + 1)
            half = _LOG_READ_CAP // 2
            # §4LO: read the two ends, never the whole file — a 1 GB job log
            # read whole cost ~2 GB of host memory to keep 32 MB of it
            head = _read_bytes_nofollow(path, max_bytes=half, from_start=True)
            tail = _read_bytes_nofollow(path, max_bytes=half)
            return (head
                    + f"\n\n[... {size - _LOG_READ_CAP} bytes of job output "
                      f"omitted — read {self.log_rel_path(jid)} ...]\n\n"
                      .encode()
                    + tail)
        except (OSError, ValueError):
            return b""

    def log_tail(self, jid: str, lines: int = 40) -> str:
        # ⚠ THE SIBLING OF `_read_log`, DIRECTLY BELOW IT, AND IT WAS MISSED.
        # Round 4 hardened `_read_log` and left this one on a plain `open()`
        # — and THIS is the one whose output reaches the model's SYSTEM
        # prompt (`main.py`) and a delegate job result. Same file, same
        # class, ten lines apart.
        try:
            raw = _read_bytes_nofollow(self._paths(jid)["log"],
                                       max_bytes=_LOG_TAIL_BYTES)
        except (OSError, ValueError):
            return "(no output)"
        if not raw:
            return "(no output)"
        text = raw.decode("utf-8", "replace")
        return "\n".join(text.splitlines()[-max(1, int(lines)):])

    def _read_exit(self, jid: str) -> Optional[int]:
        """The command's own exit code once the sentinel has landed, else
        None.

        The sentinel is written tmp+rename inside the container, but a
        bind-mount read can still catch a partial/empty file — an unparseable
        read is treated as NOT-yet-there rather than as exit 0.

        ⚠ AND IT CARRIES A NONCE. The sentinel lives in a directory the
        supervised command can write, so a bare exit code was forgeable AND
        creatable by accident: one line —
        ``echo 0 > /workspace/.jobs/<jid>.exit`` — made `execute` return
        `EXIT CODE: 0` in 0.0 s for a command that kept running, with no
        registry row, no TTL and no reaper. Any command that merely wipes or
        writes into `.jobs/` produced the same result. The nonce is minted
        host-side per job and only the runner script quotes it back."""
        try:
            # ⚠ CAPPED. An unbounded read of a model-writable file is a
            # host-OOM lever: a 300 MB sentinel took peak RSS from 357 MB to
            # 992 MB, repeatable every poll tick. A pid or exit code is a
            # handful of bytes.
            txt = _read_bytes_nofollow(
                self._paths(jid)["exit"],
                max_bytes=_SENTINEL_MAX_BYTES).decode("utf-8", "replace").strip()
            # ⚠ The int() below used to sit OUTSIDE this try. One poisoned
            # sentinel (4301 digits — Python's int-parse limit) raised
            # ValueError out of here, aborted `reap()`'s per-row loop, and
            # EVERY background job stopped landing, logged only at debug.
        except (OSError, ValueError):
            return None
        nonce = self._nonces.get(jid)
        if not nonce:
            # §4GI: no nonce known for this job (promoted by a pre-fix
            # process, or the store is gone) — a bare sentinel is exactly
            # the forgery the nonce exists to stop. The job stays supervised
            # on its real process (pid death → LOST/reaped by TTL).
            if jid not in self._warned_nonce:
                self._warned_nonce.add(jid)
                pretty_log(
                    "Job Sentinel Rejected",
                    f"{jid}: exit sentinel present but no nonce is known for "
                    f"this job — ignoring it; the job is supervised on its "
                    f"real process instead.",
                    level="WARNING", icon=Icons.SHIELD)
            return None
        if nonce:
            prefix = nonce + " "
            if not txt.startswith(prefix):
                # ONCE per job: this is read on every poll tick, so an
                # unauthenticated sentinel would otherwise emit ~45 warnings
                # per run — burying the one line that matters.
                if jid not in self._warned_nonce:
                    self._warned_nonce.add(jid)
                    pretty_log(
                        "Job Sentinel Rejected",
                        f"{jid}: exit sentinel without the expected nonce — "
                        f"ignoring it. The command wrote its own, or wiped "
                        f"{JOBS_DIRNAME}/; the job is supervised on its real "
                        f"process instead.",
                        level="WARNING", icon=Icons.SHIELD)
                return None
            txt = txt[len(prefix):].strip()
        # ⚠ LENGTH-CAPPED. `int()` on a 4301-digit string raises ValueError
        # (Python's int-parse limit), and this used to sit outside the try:
        # one poisoned sentinel file aborted `reap()`'s per-row loop and
        # EVERY background job stopped landing, logged only at debug.
        if len(txt) > 32 or not txt.lstrip("-").isdigit():
            return None
        try:
            return int(txt)
        except ValueError:
            return None

    def _read_pid(self, jid: str) -> Optional[int]:
        try:
            # ⚠ CAPPED. An unbounded read of a model-writable file is a
            # host-OOM lever: a 300 MB sentinel took peak RSS from 357 MB to
            # 992 MB, repeatable every poll tick. A pid or exit code is a
            # handful of bytes.
            txt = _read_bytes_nofollow(
                self._paths(jid)["pid"],
                max_bytes=_SENTINEL_MAX_BYTES).decode("utf-8", "replace").strip()
            # ⚠ The int() below used to sit OUTSIDE this try. One poisoned
            # sentinel (4301 digits — Python's int-parse limit) raised
            # ValueError out of here, aborted `reap()`'s per-row loop, and
            # EVERY background job stopped landing, logged only at debug.
        except (OSError, ValueError):
            return None
        return int(txt) if txt.isdigit() else None

    def _log_size(self, jid: str) -> int:
        try:
            return _jobs_lstat(self._paths(jid)["log"]).st_size
        except (OSError, ValueError):
            return 0

    def _cleanup_files(self, jid: str, drop_log: bool = False,
                       entry: Optional[dict] = None) -> None:
        """Drop a job's bookkeeping files. The LOG is kept by default — it is
        the job's output, and ``collect`` still has to return it.

        ``<jid>.exit.tmp`` is included: a job killed between the runner's
        ``echo`` and its ``mv`` leaves one behind, and nothing else would
        ever remove it.

        ``entry['cleanup_paths']`` are HOST paths the caller handed over —
        the ephemeral script an ``execute(content=…)`` run is still
        executing. It cannot be deleted while the job runs (the interpreter
        is reading it), and it is persisted on the row rather than held in
        memory so a restart still cleans it up."""
        try:
            paths = self._paths(jid)
        except ValueError:
            return
        # §4XC r1 (reproduced: 1,291 host-file deletions in 39,748 cleanups):
        # every unlink walks from the RESOLVED sandbox root with O_NOFOLLOW
        # (`host_paths.unlink_under`) — a folder on the way swapped for a link
        # between the check and the unlink is refused, never followed. A
        # directory is never removed.
        from ..utils.host_paths import unlink_under
        try:
            root = Path(self.sandbox.host_workspace).resolve()
        except Exception:  # noqa: BLE001
            return
        keys = ["script", "pid", "exit"] + (["log"] if drop_log else [])
        targets = [paths[key] for key in keys] + [self.host_dir / f"{jid}.exit.tmp"]
        targets += self._safe_cleanup_paths((entry or {}).get("cleanup_paths"))
        for target in targets:
            try:
                unlink_under(root, _host_path_under(root, target, self.sandbox.host_workspace))
            except (OSError, ValueError):
                pass

    def _safe_cleanup_paths(self, raw) -> List[Path]:
        """``cleanup_paths`` entries that are provably inside the sandbox.

        ⚠ THIS IS A SECURITY BOUNDARY, not tidiness. These paths come off the
        registry, which is bind-mounted read-write INTO the container — so a
        sandboxed command can write them, and unlinking them unvalidated
        would hand it an arbitrary HOST file-deletion primitive against
        anything the agent's uid can remove (its own source tree, GHOST_HOME
        databases, keys). ``_load`` already validates every field a KILL is
        built from for the same reason; this is the field a PATH is built
        from. Resolved (so ``..`` cannot escape) and required to sit under
        the sandbox root.
        """
        out: List[Path] = []
        try:
            root = Path(self.sandbox.host_workspace).resolve()
        except Exception:  # noqa: BLE001
            return out
        for item in raw or ():
            # §4XC r1: judged LEXICALLY (absolute, normalised, no `..`), never
            # by `.resolve()` — resolving follows a link the container planted
            # and the verdict then described the link's target. The unlink
            # itself re-walks from the root with O_NOFOLLOW, so a path through
            # a link is refused at use.
            try:
                s = str(item)
                if not os.path.isabs(s) or "\x00" in s:
                    raise ValueError
                path = Path(os.path.normpath(s))
                if ".." in Path(s).parts:
                    raise ValueError
            except (OSError, ValueError, TypeError):
                continue
            try:
                path = _host_path_under(root, path, self.sandbox.host_workspace)
            except ValueError:
                path = None
            if path is None or path == root or root not in path.parents:
                logger.warning(
                    "sandbox job cleanup: refusing to delete %s — outside "
                    "the sandbox root %s (registry row is malformed or "
                    "tampered with)", item, root)
                continue
            try:                  # unlink() only; never a tree (shipped rule) — lstat: a link is not followed
                if _stat_mod.S_ISDIR(os.lstat(str(path)).st_mode):
                    continue
            except OSError:
                pass              # missing now: the unlink re-walks and refuses or no-ops
            out.append(path)
        return out

    # -- progress ------------------------------------------------------------

    def _probe(self, pid) -> tuple:
        """One container round-trip answering both questions the poll loop
        needs: is the job ALIVE, and how much I/O has it done in total?

        ``(alive, io_chars_or_None)``. ``io_chars`` sums ``rchar + wchar``
        across every process in the job's SESSION — ``setsid`` made the
        recorded pid the session leader, so descendants are included and
        nothing else is. None means the counters were unreadable.

        **Why not "did a file under the workdir change recently".** That was
        the first implementation and a live test killed it: a genuinely
        wedged ``sleep 300`` was PROMOTED because a *different* job writing
        in the same ``/workspace`` looked like its progress. The workdir is
        shared — by other jobs, other conversations, services — so mtimes
        there attribute to nobody. Per-process I/O counters attribute
        exactly, which is what "has IT made progress" actually means.

        rchar+wchar (not just writes): a job pulling a large file over the
        network, or reading its way through a big input, is working. A wedged
        process — blocked on a dead socket, deadlocked, or sleeping — moves
        neither, and neither does a syscall-free spin loop. Both remain
        killable, which is the point of the rail.
        """
        try:
            sid = int(pid)
        except (TypeError, ValueError):
            return False, None
        # Iterate /proc rather than shelling to `ps`: procps is not
        # guaranteed in the image, /proc always is. Session id is the 4th
        # field after the LAST ')' in stat (comm can contain spaces/parens);
        # state is the 1st, so liveness + zombie-rejection come from the same
        # read services.py's _pid_alive does.
        script = (
            f'S={sid}; N=0; A=0; T=0; '
            f'for f in /proc/[0-9]*; do '
            f'  s=$(sed "s/^.*) //" "$f/stat" 2>/dev/null); '
            f'  [ -n "$s" ] || continue; '
            f'  st=$(echo "$s" | cut -d" " -f1); '
            f'  sd=$(echo "$s" | cut -d" " -f4); '
            f'  [ "$sd" = "$S" ] || continue; '
            f'  N=$((N+1)); '
            f'  [ "$st" = "Z" ] || A=1; '
            f'  v=$(sed -n "s/^[rw]char:[[:space:]]*//p" "$f/io" 2>/dev/null); '
            f'  for n in $v; do T=$((T+n)); done; '
            f'done; echo "$N $A $T"'
        )
        out, code = self._exec(f"sh -c {shlex.quote(script)}", timeout=20)
        parts = (out or "").split()
        # N == 0 means either the session is gone or /proc is not readable
        # (a non-Linux host in a test). Those are indistinguishable from
        # here, so both defer to the plain pid check — authoritative for
        # liveness, and reporting NO io evidence rather than false evidence.
        # Degrading this way lands on the pre-2026-08-11 behaviour (kill at
        # the budget unless the log grew), never on "promote blindly".
        if code != 0 or len(parts) < 3 or parts[0] == "0":
            return self._pid_state(sid), None
        alive = parts[1] == "1"
        try:
            return alive, int(parts[2])
        except ValueError:
            return alive, None

    def _computing(self, pid) -> bool:
        """§5BA: does the job's session use the processor right now — at least half a core over
        ``_CPU_LOOK_S``? Time of children that have ended counts with their parent. False whenever it
        cannot be read (the command is then killed at the budget, as before)."""
        try:
            sid = int(pid)
        except (TypeError, ValueError):
            return False
        script = (
            f'S={sid}; look() {{ T=0; for f in /proc/[0-9]*; do '
            f's=$(sed "s/^.*) //" "$f/stat" 2>/dev/null); [ -n "$s" ] || continue; '
            f'set -- $s; [ "$4" = "$S" ] || continue; '
            f'T=$((T+${{12}}+${{13}}+${{14}}+${{15}})); done; echo $T; }}; '
            f'a=$(look); sleep {_CPU_LOOK_S}; b=$(look); echo "$a $b $(getconf CLK_TCK 2>/dev/null || echo 100)"'
        )
        out, code = self._exec(f"sh -c {shlex.quote(script)}", timeout=20 + _CPU_LOOK_S)
        try:
            before, after, hz = (int(x) for x in (out or "").split())
        except ValueError:
            return False
        return code == 0 and after - before >= hz * _CPU_LOOK_S / 2

    # -- launch / poll -------------------------------------------------------

    def _write_script(self, jid: str, cmd: str, hard_ceiling_s: float) -> None:
        """The runner script: record our pid, run the command, publish the
        exit code atomically. Written from the HOST through the bind mount so
        no shell quoting can corrupt the command."""
        paths = self._paths(jid)
        self.host_dir.mkdir(parents=True, exist_ok=True)
        # Clear BEFORE writing: a recycled id would otherwise inherit a stale
        # sentinel and "finish" instantly. Ids are random, but the cost of
        # being sure is one unlink — and doing it after the write would
        # delete the script we just laid down.
        self._cleanup_files(jid, drop_log=True)
        # LAST-RESORT CEILING, inside the container. The classic path wrapped
        # every run in `timeout -k 5s <budget>s`, which survived the agent
        # process dying; the job path replaces that with a HOST-side poll
        # loop plus `deadline_at`, and both die with the agent. A deploy is a
        # plain `kill` here (launchd respawns), so an agent killed mid-run
        # would otherwise leave a detached process with no registry row, no
        # TTL, and no wrapper — immortal until the container is recreated.
        # The ceiling must never pre-empt the normal reaper — it only catches
        # the case where nothing is left to reap. budget + TTL alone is NOT
        # enough: that fires at the same instant as `deadline_at`, and since
        # the sweeper only polls every 60 s the ceiling usually wins, landing
        # the job DONE/exit 124 instead of EXPIRED and telling the model its
        # command FAILED. The margin is the sweeper's period plus slack.
        ceiling = int(max(60.0, float(hard_ceiling_s)) + _CEILING_MARGIN_S)
        nonce = secrets.token_hex(8)
        self._nonces[jid] = nonce
        self._note_pending_nonce(jid)
        self._save_nonces()
        # §4XC leftovers: written relative to an O_NOFOLLOW fd on `.jobs` — a directory swapped for a link
        # after `host_dir` checked it is refused (ELOOP), not followed onto the host.
        from ..tools.file_system import write_text_nofollow_in_dir
        write_text_nofollow_in_dir(paths["script"].parent, paths["script"].name,
            "#!/bin/sh\n"
            # $$ under setsid is the session/group leader, so `kill -- -$$`
            # reaps the whole tree (the command may fork children).
            f"echo $$ > {paths['c_pid']}\n"
            # Probed, not assumed: `timeout` is coreutils (present in the
            # Debian sandbox image, absent on a BSD host and on a minimal
            # image). Unset _T expands to nothing, so the command still runs
            # — losing only the last-resort ceiling, never the run.
            "_T=\"\"\n"
            "command -v timeout >/dev/null 2>&1 && "
            f"_T=\"timeout -k 5s {ceiling}s\"\n"
            # §5BB: a shell without job control starts `… &` with SIGINT and SIGQUIT ignored, and a program
            # inherits that: a test of its own Ctrl-C handling never saw the signal. Only `env` can undo it (a
            # shell cannot `trap -` a signal that was ignored when it started). Probed like `timeout`.
            "_E=\"\"\n"
            "env --default-signal=INT,QUIT true >/dev/null 2>&1 && _E=\"env --default-signal=INT,QUIT\"\n"
            f"$_T $_E {cmd}\n"
            "_rc=$?\n"
            # tmp+rename: a reader on the host must never see a half-written
            # sentinel and conclude "exit 0".
            f"echo \"{nonce} $_rc\" > {paths['c_exit']}.tmp\n"
            f"mv {paths['c_exit']}.tmp {paths['c_exit']}\n"
            "exit \"$_rc\"\n"
        )

    def _launch_exec(self, cmd: str, exec_kwargs: dict) -> Tuple[str, int]:
        """Run a short command in the container, preferring the raw
        ``_exec_run`` (so the caller's user/workdir kwargs apply) and falling
        back to the manager's public ``execute`` for stub managers."""
        runner = getattr(self.sandbox, "_exec_run", None)
        if runner is None:
            out, code = self.sandbox.execute(cmd, timeout=60,
                                             **{k: v for k, v in exec_kwargs.items()
                                                if k == "workdir"})
            return (out or ""), code
        result = runner(cmd, deadline_s=60, **exec_kwargs)
        raw = getattr(result, "output", b"") or b""
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        return raw, int(getattr(result, "exit_code", 0) or 0)

    def _launch(self, jid: str, exec_kwargs: dict) -> Optional[int]:
        """Start the runner detached; return the launcher pid (a fallback —
        the script's own ``$$`` is authoritative and read by the poll loop).

        No ``cd`` here: the exec already starts in ``exec_kwargs['workdir']``
        and the detached child inherits it, so a missing workdir fails the
        same way it does on the classic path instead of turning into a
        confusing shell error.
        """
        paths = self._paths(jid)
        inner = (f"setsid nohup sh {paths['c_script']} > {paths['c_log']} "
                 f"2>&1 < /dev/null & echo $!")
        out, code = self._launch_exec(f"sh -c {shlex.quote(inner)}",
                                      exec_kwargs)
        if code != 0:
            raise RuntimeError(
                f"job launcher failed (exit {code}): {out.strip()[:300]}")
        for tok in reversed(out.split()):
            if tok.isdigit():
                return int(tok)
        return None

    def _find_running(self, identity: str, workdir: str) -> Optional[dict]:
        """A RUNNING job with this exact IDENTITY + workdir, or None. Reaps
        first so a job that has since finished cannot masquerade as one.

        Identity is the command by default, but the caller may supply
        something narrower. It must, for a SCRIPT run: there the command is
        ``python3 -u build.py``, which is stable across every rewrite of
        build.py — so a model that reads the promotion banner, FIXES the
        script and re-runs it would be handed the old job back, told "already
        running", given the old job's log as its output, and blocked from
        running the fix for up to the whole TTL. The execute tool therefore
        folds a hash of the script's CONTENT into the identity.
        """
        with self._lock:
            self.reap()
            if len(str(identity)) >= _MAX_COMMAND_CHARS:
                # The stored command is TRUNCATED, so a comparison at this
                # length is prefix-only: two different long commands sharing
                # a prefix would collide, and the second would never run
                # while being told it was "already running". Decline to
                # match rather than guess.
                return None
            for entry in self._load().values():
                if (entry.get("state") == STATE_RUNNING
                        and entry.get("identity") == str(identity)
                        and str(entry.get("workdir") or "") == str(workdir)):
                    return dict(entry)
        return None

    def _wait_for_sentinel(self, jid: str, grace_s: float) -> Optional[int]:
        """Poll briefly for a late exit sentinel (bind-mount propagation)."""
        deadline = time.monotonic() + max(0.0, float(grace_s))
        while True:
            code = self._read_exit(jid)
            if code is not None or time.monotonic() >= deadline:
                return code
            time.sleep(0.1)

    def run(self, cmd: str, *, timeout: float, workdir: str = None,
            label: str = None, project_id=None, exec_kwargs: dict = None,
            cleanup_paths=None, identity: str = None):
        """Run ``cmd`` with a budget; promote instead of killing when it is
        still alive AND still progressing at the budget.

        Returns ``(stdout_bytes, exit_code, job_entry_or_None)``. When
        ``job_entry`` is not None the command is STILL RUNNING and
        ``exit_code`` is 0 by convention — a promotion is not a failure and
        must not burn a strike; ``stdout_bytes`` is the output so far.
        """
        wd = str(workdir or (exec_kwargs or {}).get("workdir")
                 or CONTAINER_WORKDIR)
        budget = max(1.0, float(timeout))
        window = effective_window_s(budget)

        # RE-RUN GUARD. The banner tells the model not to re-run a promoted
        # command; this makes it true whether or not the model complies. The
        # old exit-124 path had the strike counter as a brake — a promotion
        # deliberately removes that, so without this a model that re-runs
        # detaches a SECOND copy of a heavy command competing for the same
        # container CPU, and a third, until the concurrency cap. Identity is
        # the exact command + workdir, and only against a job that is still
        # RUNNING, so an ordinary repeated `ls` can never match (it finishes,
        # so it is never a job in the first place).
        existing = self._find_running(identity or cmd, wd)
        if existing is not None:
            pretty_log(
                "Job Already Running",
                f"{existing['id']} is this exact command, still running — "
                f"NOT starting a second copy: {str(cmd)[:70]}",
                level="WARNING", icon=Icons.JOB_PROMOTE)
            return (self._read_log(existing["id"]), 0,
                    {**existing, "duplicate": True})

        jid = self._new_id()
        self._write_script(jid, cmd, budget + job_ttl_s())
        launcher_pid = None
        try:
            # The LAUNCH is inside the guard: it is the docker round-trip
            # most likely to fail, and it can fail AFTER the container has
            # already spawned the detached runner (a client-deadline
            # abandonment, a socket error on the read). Outside the guard,
            # that leaves a live process with no row, no TTL and no reaper.
            launcher_pid = self._launch(jid, dict(exec_kwargs or {}))
            self._note_inflight(jid, launcher_pid, cleanup_paths)
            _armed = _tool_stop_arm("execute")     # §4RZ step 5: a stop may still kill it
            try:
                return self._supervise(jid, cmd, launcher_pid, budget=budget,
                                       window=window, workdir=wd, label=label,
                                       project_id=project_id,
                                       cleanup_paths=cleanup_paths,
                                       identity=identity)
            finally:
                _tool_stop_disarm(_armed, "execute")
        except BaseException:
            # ⚠ BaseException, NOT Exception (§4BW CRITICAL-2). This guard's
            # whole job is "kill the detached process on any exit from the
            # launch→registration window" — but the window is dominated by
            # `_supervise`'s poll-loop SLEEP, so an interrupt (KeyboardInterrupt
            # / SystemExit from a Ctrl-C, a pytest timeout, a killed batch)
            # lands here far more often than an ordinary Exception. Those are
            # BaseException and used to sail straight through, leaking an
            # immortal detached process with no row and no reaper — the source
            # of the week-old busy-loop orphans on this box. The re-raise
            # below preserves the interrupt.
            #
            # EVERYTHING from here to the registry write runs with a live
            # detached process and no row tracking it. A docker fault (wedged
            # daemon, container restart, a raise from the registry save) would
            # otherwise leave that process running with no TTL, no reaper, and
            # nothing that knows it exists. Kill it and re-raise — the caller
            # (docker._execute_impl) turns the exception into a normal
            # [SANDBOX INFRA ERROR] result.
            pid = self._read_pid(jid) or launcher_pid
            if pid:
                try:
                    self._kill_pgroup(pid)
                except Exception:  # noqa: BLE001 — already unwinding
                    pass
            self._cleanup_files(jid, drop_log=True,
                                entry={"cleanup_paths": cleanup_paths})
            raise
        finally:
            self._set_inflight(jid, None)

    def start_detached(self, cmd: str, *, workdir: str = None, label: str = None,
                       project_id=None, started_via: str = "run") -> Tuple[Optional[dict], str]:
        """§4SX Phase C (design r1 H1): start ``cmd`` detached RIGHT AWAY as a
        tracked job (no budget wait, no progress test — the caller asked for a
        background run). Same script, launcher, row, TTL, cap and re-run guard
        as a promoted job. Returns ``(entry, "")``, ``(existing+duplicate, "")``
        or ``(None, reason)``."""
        wd = str(workdir or CONTAINER_WORKDIR)
        existing = self._find_running(cmd, wd)
        if existing is not None:
            return {**existing, "duplicate": True}, ""
        with self._lock:
            self.reap()
            live = [e for e in self._load().values() if e.get("state") == STATE_RUNNING]
            if len(live) >= max_concurrent_jobs():
                return None, (f"{len(live)}/{max_concurrent_jobs()} background jobs already running — "
                              "stop one first")
        jid = self._new_id()
        self._write_script(jid, cmd, job_ttl_s())
        launcher_pid = None
        try:
            launcher_pid = self._launch(jid, {"workdir": wd})
            self._note_inflight(jid, launcher_pid)
            pid = None
            for _ in range(20):
                pid = self._read_pid(jid)
                if pid:
                    break
                time.sleep(0.1)
            pid = pid or launcher_pid
            if not pid:
                raise RuntimeError("the job did not report a pid")
            entry = self._promote(jid, cmd=cmd, pid=pid, workdir=wd, label=label,
                                  project_id=project_id, ran_s=0.0, started_via=started_via)
            if entry is None:                      # the cap filled in between
                self._kill_pgroup(pid)
                self._cleanup_files(jid, drop_log=True)
                return None, "the background job cap was reached — stop one first"
            return entry, ""
        except BaseException:
            # same guard as run(): no live process without a row
            pid = self._read_pid(jid) or launcher_pid
            if pid:
                try:
                    self._kill_pgroup(pid)
                except Exception:  # noqa: BLE001
                    pass
            self._cleanup_files(jid, drop_log=True)
            raise
        finally:
            self._set_inflight(jid, None)

    def _supervise(self, jid: str, cmd: str, launcher_pid, *, budget: float,
                   window: float, workdir: str, label, project_id,
                   cleanup_paths=None, identity: str = None):
        """The poll loop, split out so :meth:`run` can guarantee the launched
        process is killed on ANY failure between launch and registration."""
        started = time.monotonic()
        pid = None
        last_size = 0
        # None until the log ACTUALLY grows. Seeding it with the start time
        # would mean "it wrote something at t=0" for a command that never
        # writes anything — and any budget shorter than the window would then
        # promote every silent process, which is precisely the wedge case
        # this discriminator exists to kill.
        last_growth = None
        # (monotonic_ts, io_chars) samples from the periodic probe. The
        # promotion test asks "did EITHER counter move within the window",
        # so we only need the newest sample plus the newest one older than
        # the window — but the list is tiny (one per 30 s) and keeping it
        # whole makes the comparison obvious.
        io_samples = []
        maxlog = job_max_log_bytes()
        promote_after = min(float(promote_after_s()), budget)
        # A probe lands exactly at the promotion threshold, so the decision
        # is taken at ~90 s rather than at the next 30 s tick after it.
        next_probe = min(started + _PROBE_FIRST_AFTER_S,
                         started + promote_after)
        # Poll cadence: tight at first so a 50 ms `ls` stays a 50 ms `ls`,
        # then relaxed so a 10-minute run costs ~600 stat calls, not 12,000.
        while True:
            code = self._read_exit(jid)
            if code is not None:
                return self._finish_completed(jid, code)
            if pid is None:
                pid = self._read_pid(jid)
            size = self._log_size(jid)
            now = time.monotonic()
            if size > last_size:
                last_size, last_growth = size, now
            if maxlog and size > maxlog:
                # Runaway writer within the budget window (before it even
                # promotes): kill now rather than let a fast producer fill the
                # host disk for the rest of the budget. Same cap as the reaper.
                pid = pid or self._read_pid(jid) or launcher_pid
                pretty_log(
                    "Job Log Cap",
                    f"{jid} exceeded the {maxlog // (1024 * 1024)}MB job-log "
                    f"cap mid-run — killed: {str(cmd)[:70]}",
                    level="WARNING", icon=Icons.STOP)
                return self._kill_and_return(jid, pid, 124,
                                             cleanup_paths=cleanup_paths)
            if _tool_stop_requested():
                # §4RZ step 5: the owner stopped this call; the turn goes on
                pid = pid or self._read_pid(jid) or launcher_pid
                return self._stopped(jid, pid, cmd, cleanup_paths)
            if now - started >= budget:
                break
            if now >= next_probe:
                # Before the threshold, the next probe lands ON it (so the
                # decision is taken at ~90 s, not at the next 30 s tick
                # after it); past it, the ordinary cadence resumes. `max`
                # here would have pushed the first decision out to 32 s.
                next_probe = (min(now + _PROBE_EVERY_S,
                                  started + promote_after)
                              if now - started < promote_after
                              else now + _PROBE_EVERY_S)
                probe_pid = pid or launcher_pid
                if probe_pid:
                    alive, io_chars = self._probe(probe_pid)
                    if io_chars is not None:
                        io_samples.append((now, io_chars))
                    # ── EARLY PROMOTION ──────────────────────────────────
                    # Past the threshold, a command that is demonstrably
                    # WORKING is detached immediately instead of making the
                    # turn wait out the rest of the budget. The budget keeps
                    # its other job: a command that is NOT progressing is
                    # left alone here and only killed when the full budget
                    # expires, so a silent pure-compute run gets exactly the
                    # patience it always had.
                    if (alive is not False
                            and now - started >= promote_after):
                        if self._progressing(now, last_growth, io_samples,
                                             io_chars, window):
                            entry = self._promote(
                                jid, cmd=cmd, pid=probe_pid, workdir=workdir,
                                label=label, project_id=project_id,
                                ran_s=now - started,
                                cleanup_paths=cleanup_paths,
                                identity=identity)
                            if entry is not None:
                                return self._read_log(jid), 0, entry
                            # Cap full — fall through and keep waiting; the
                            # budget still bounds it.
                    if alive is False:
                        # Runner gone with no sentinel — SIGKILL, OOM, or the
                        # container went away. Return NOW instead of blocking
                        # the caller for the rest of the budget. Only on a
                        # DEFINITE death: `None` means the probe itself
                        # failed, and treating that as death deleted a live
                        # job's log and orphaned its process.
                        code = self._wait_for_sentinel(jid, _SENTINEL_GRACE_S)
                        if code is not None:
                            return self._finish_completed(jid, code)
                        out = self._read_log(jid)
                        self._cleanup_files(jid, drop_log=True)
                        # §4GK round 5: an in-band exit writes no registry row and never
                        # reaches `_save`, so nothing else drops the nonce. Round 4 wired
                        # the release into two of the FIVE terminal returns; these are the
                        # other in-band ones.
                        self._release_nonce(jid)
                        return out, 137, None
            elapsed = now - started
            time.sleep(0.05 if elapsed < 1.0
                       else 0.2 if elapsed < 10.0
                       else 1.0)

        # --- budget reached -------------------------------------------------
        pid = pid or self._read_pid(jid) or launcher_pid
        # One last look: the command may have landed in the final tick.
        code = self._wait_for_sentinel(jid, 0.2)
        if code is not None:
            return self._finish_completed(jid, code)

        alive, io_now = (self._probe(pid) if pid else (False, None))
        if alive is False:
            code = self._wait_for_sentinel(jid, _SENTINEL_GRACE_S)
            if code is not None:
                return self._finish_completed(jid, code)
            out = self._read_log(jid)
            self._cleanup_files(jid, drop_log=True)
            # §4GK round 5: an in-band exit writes no registry row and never
            # reaches `_save`, so nothing else drops the nonce. Round 4 wired
            # the release into two of the FIVE terminal returns; these are the
            # other in-band ones.
            self._release_nonce(jid)
            return out, 137, None
        # alive is None → the probe failed, not the job. Handled below, at
        # the promotion decision: it must not fall through to the progress
        # test, because the same fault zeroes the I/O evidence that test
        # reads.

        now = time.monotonic()
        # The probe failed rather than the job: `_probe` zeroes BOTH values
        # on a fault, so `did_io` would be False for want of evidence and
        # the "not progressing" branch below would KILL a healthy job — the
        # false failure this whole module exists to prevent, re-entering
        # through the diagnostics. Promote instead: the job is then TRACKED
        # and TTL-bounded, which is strictly better than an untracked kill
        # that (on the same fault) also fails.
        if alive is None:
            entry = self._promote(jid, cmd=cmd, pid=pid, workdir=workdir,
                                  label=label, project_id=project_id,
                                  ran_s=budget, cleanup_paths=cleanup_paths,
                                  identity=identity)
            if entry is not None:
                pretty_log(
                    "Job Probe Failed",
                    f"{jid} could not be probed at the budget (docker "
                    f"fault) — promoted rather than killed; the reaper "
                    f"settles it: {str(cmd)[:60]}",
                    level="WARNING", icon=Icons.JOB_PROMOTE)
                return self._read_log(jid), 0, entry
            return self._kill_and_return(jid, pid, 124,
                                         cleanup_paths=cleanup_paths)
        progressing = self._progressing(now, last_growth, io_samples,
                                        io_now, window)
        quiet = not progressing and self._computing(pid)
        if _tool_stop_requested():                 # §5BA: pressed during that look
            return self._stopped(jid, pid, cmd, cleanup_paths)
        if not progressing and not quiet:
            pretty_log(
                "Job Not Promoted",
                f"produced no output and did no I/O for {int(window)}s at "
                f"the {int(budget)}s budget — killed: {str(cmd)[:80]}",
                level="WARNING", icon=Icons.STOP)
            return self._kill_and_return(jid, pid, 124,
                                        cleanup_paths=cleanup_paths)

        entry = self._promote(jid, cmd=cmd, pid=pid, workdir=workdir,
                              label=label, project_id=project_id,
                              ran_s=budget, cleanup_paths=cleanup_paths,
                              identity=identity, quiet=quiet)
        if entry is None:
            # Cap reached — the job cannot be tracked, so it must not be left
            # running unsupervised.
            return self._kill_and_return(jid, pid, 124,
                                        cleanup_paths=cleanup_paths)
        return self._read_log(jid), 0, entry

    def _stopped(self, jid: str, pid, cmd: str, cleanup_paths):
        """The owner stopped the call that runs this command."""
        pretty_log("Job Stopped", f"{jid} stopped by the user mid-run: {str(cmd)[:70]}", icon=Icons.STOP)
        return self._kill_and_return(jid, pid, 130, cleanup_paths=cleanup_paths,
                                     on_killed=lambda: _tool_stop_note_killed("execute"))

    def _kill_and_return(self, jid: str, pid, code: int, cleanup_paths=None, on_killed=None):
        """Kill the job and return its output. The log is dropped ONLY when
        the kill is confirmed — a surviving process is still writing to it,
        and deleting an open file leaves it writing to an unlinked inode
        nobody can read. ``on_killed`` runs only on a confirmed kill."""
        killed = self._kill_pgroup(pid)
        if killed and on_killed is not None:
            on_killed()
        out = self._read_log(jid)
        self._cleanup_files(jid, drop_log=killed,
                            entry={"cleanup_paths": cleanup_paths})
        self._release_nonce(jid)
        if not killed:
            logger.warning(
                "sandbox job %s: pid %s survived TERM+KILL — its log is "
                "kept at %s", jid, pid, self.log_rel_path(jid))
        return out, code, None

    @staticmethod
    def _progressing(now, last_growth, io_samples, io_now, window) -> bool:
        """Did this job produce output, or move its own I/O counters, within
        the window? Shared by the early-promotion check and the at-budget
        check so the two can never drift apart."""
        if last_growth is not None and (now - last_growth) <= window:
            return True
        if io_now is None or not io_samples:
            return False
        # Compare against the newest sample from BEFORE the window, so the
        # question is "did anything happen in the LAST `window` seconds".
        # When the run is shorter than the window there is no such sample and
        # the oldest one stands in — the comparison is then over the whole
        # run, which is the most that can be asked.
        older = [c for ts, c in io_samples if now - ts >= window]
        baseline = older[-1] if older else io_samples[0][1]
        # CHANGED, not INCREASED: the sum spans the job's whole session, so a
        # child exiting REMOVES its counters and the total can fall. Either
        # direction means the process tree did something; a total that has
        # not moved at all in `window` seconds is the wedge.
        return io_now != baseline

    def _finish_completed(self, jid: str, code: int):
        """Normal completion — read the output, then drop every file for this
        job (nothing will poll for it)."""
        out = self._read_log(jid)
        self._cleanup_files(jid, drop_log=True)
        self._release_nonce(jid)
        return out, int(code), None

    def _promote(self, jid: str, *, cmd: str, pid: int, workdir: str,
                 label, project_id, ran_s: float,
                 cleanup_paths=None, identity: str = None,
                 started_via: str = None, quiet: bool = False) -> Optional[dict]:
        """Register a still-running command as a tracked job. Returns None
        when the concurrency cap is already taken (the caller kills)."""
        with self._lock:
            self.reap()
            reg = self._load()
            live = [e for e in reg.values() if e.get("state") == STATE_RUNNING]
            cap = max_concurrent_jobs()
            if len(live) >= cap:
                pretty_log(
                    "Job Cap Reached",
                    f"{len(live)}/{cap} promoted jobs already running — "
                    f"killing this one instead of detaching it (free a slot "
                    f"with run(action='stop', name=<job id>)): {str(cmd)[:60]}",
                    level="WARNING", icon=Icons.STOP)
                return None
            if quiet and any(e.get("quiet") for e in live):
                pretty_log("Job Not Promoted",
                           f"computing without output, and another such job is still running — killed: {str(cmd)[:80]}",
                           level="WARNING", icon=Icons.STOP)
                return None
            now = time.time()
            entry = {
                "id": jid,
                "command": str(cmd)[:_MAX_COMMAND_CHARS],
                # What the re-run guard compares. For a script run this
                # carries a content hash, so a REWRITTEN script is a
                # different job (see _find_running).
                "identity": str(identity or cmd)[:_MAX_COMMAND_CHARS],
                "label": str(label or cmd)[:200],
                "workdir": workdir,
                "pid": int(pid),
                "project_id": str(project_id) if project_id else None,
                "state": STATE_RUNNING,
                "exit_code": None,
                "started_at": now - float(ran_s),
                "promoted_at": now,
                "deadline_at": now + job_ttl_s(),
                "ran_before_promotion_s": round(float(ran_s), 1),
                "container_id": self._container_generation(),
                "log": self.log_rel_path(jid),
                # HOST paths this job owns until it ends — the ephemeral
                # script an `execute(content=…)` run is still executing.
                # Persisted (not held in memory) so a restart still cleans up.
                "cleanup_paths": [str(x) for x in (cleanup_paths or [])],
                # WHO started it (§4LZ A-F2): the wake-up turn must keep the
                # starter's class — a probe's job woke as an owner turn
                "started_by": _current_request_id(),
                # §4PF r4: WHO promoted it, read at promotion time — the reaper
                # that lands it runs in whoever's context, never the starter's
                "origin": _current_origin(),
            }
            if quiet:
                entry["quiet"] = True              # §5BA: computing, nothing written (see `_computing`)
            if started_via:
                # §4SX C (design r1 H2): a `run`-started job — the jobs tool
                # does not adopt it and its wake names `run collect`
                entry["started_via"] = str(started_via)
            reg[jid] = entry
            self._save(reg)
            self._record_launch(jid, entry["started_by"], entry.get("command") or cmd, entry)
        pretty_log(
            "Job Promoted",
            f"{jid} still running at {int(ran_s)}s (pid {pid}) — detached "
            f"instead of killed; reaped at {int(job_ttl_s() / 60)}min: "
            f"{str(cmd)[:70]}",
            icon=Icons.JOB_PROMOTE)
        return dict(entry)

    # -- lifecycle -----------------------------------------------------------

    def take_unreported(self) -> List[dict]:
        """Terminal transitions nobody has REPORTED yet — drained once.

        ⚠ WHY (queue #9, 2026-08-21). ``reap()`` is the sole writer of
        terminal states and returns each transition EXACTLY ONCE, to
        whoever happened to call it. It has four callers, and three of them
        drop that return value: ``_sync_sandbox_jobs`` recorded it but never
        woke the model, and the two inside ``register``/``promote`` discard
        it entirely — so a job landing during an ``execute`` call was
        reported to nobody at all. Measured on the live box: 7 jobs, 6
        landed and NONE collected, 6 ledger records written by the tool
        path, and **zero** wake turns in the corpus for the loop whose whole
        purpose is to stop a promoted job stranding until the operator
        speaks again ("the half that makes promoting at 90s instead of 600s
        safe").

        The state change was always durable; only the NOTIFICATION was
        ephemeral. This makes the notification durable too: a landing is
        stamped ``reported_at=None`` when it happens, and this drains it
        once — so it survives whoever raced to observe it, and survives a
        restart in between.

        Rows that landed BEFORE this shipped carry no ``reported_at`` key at
        all and are treated as already reported: the key must be PRESENT and
        null. Without that, the first drain after deploy would wake the
        model once per historical landing (6 of them on the live box).
        """
        return self._drain("reported_at", stamp=True)

    def pending_wakes(self) -> List[dict]:
        """Terminal transitions that still owe the model a WAKE.

        ⚠ SEPARATE FROM `reported_at`, and the separation is the point (R2 of
        this pass). Recording and waking fail differently: recording always
        succeeds, but a wake DEFERS whenever a turn is already in flight —
        and stamping on read meant a deferred wake was consumed and lost for
        ever. That is the very defect this pass exists to fix, re-created
        inside the fix. So this SELECTS without stamping; the caller stamps
        via `mark_woken` only once the wake is actually delivered (or
        explicitly declined), and a deferral simply comes back next tick.
        """
        rows = self._drain("woken_at", stamp=False)
        # §4NS C1: only a job THIS host launched, once, and with the starter
        # and command the host recorded — never the registry's own fields
        launches = self._load_launches()
        out = []
        for r in rows:
            rec = launches.get(str(r.get("id") or ""))
            if not isinstance(rec, dict) or rec.get("woken"):
                continue
            r["started_by"] = rec.get("started_by") or ""
            r["probe_root"] = rec.get("probe_root") or ""        # §5AT r2 F4: "" in a record of older code
            r["command"] = rec.get("command") or ""
            r["wake_attempts"] = self._count(rec, "wake_attempts")            # §5AZ
            r["generation"] = self._count(rec, "generation")
            out.append(r)
        return out

    def begin_wake(self, job_id) -> int:
        """§5AZ: a follow-up turn for this job starts NOW — count it on disk before the model runs. ``woken`` is
        written only after the turn, so a turn the agent did not outlive was run again at every boot, with nothing
        saying it had run before."""
        jid = str(job_id or "")
        with self._lock:
            launches = self._load_launches()
            rec = launches.get(jid)
            if not isinstance(rec, dict):
                return 0
            rec["wake_attempts"] = self._count(rec, "wake_attempts") + 1
            self._save_launches(launches)
            return rec["wake_attempts"]

    def lost_launches(self) -> List[dict]:
        """§5AZ: jobs this host started in this workspace whose registry row is gone although nobody was told how
        they ended (a command removed or damaged `.jobs/registry.json`, or the row was trimmed). Nothing compared the
        two records, so such a job ended in silence. The caller tells the owner and then calls `mark_woken`.
        Records of older code are left out: it did not note a cancelled job there, so a missing row proves nothing.
        Nothing is concluded from a registry that cannot be read now."""
        with self._lock:
            if not Path(self.sandbox.host_workspace).is_dir():
                return []
            rows = self._load()
            if getattr(self, "_registry_unreadable", False):
                return []
            here = self._workspace_id()
            return [{"id": jid, "started_by": rec.get("started_by") or "", "probe_root": rec.get("probe_root") or "",
                     "command": rec.get("command") or "", "landing": rec.get("landing")}
                    for jid, rec in self._load_launches().items()
                    if jid not in rows and not rec.get("woken")
                    and here and rec.get("workspace") == here]

    def mark_woken(self, job_id) -> bool:
        """Stamp one row as woken. Called after the wake landed."""
        jid = str(job_id or "")
        if not jid:
            return False
        with self._lock:
            _l = self._load_launches()
            if isinstance(_l.get(jid), dict):
                _l[jid]["woken"] = True
                self._save_launches(_l)
            reg = self._load()
            entry = reg.get(jid)
            if not isinstance(entry, dict) or "woken_at" not in entry:
                return False
            if entry["woken_at"]:
                return False
            entry["woken_at"] = time.time()
            self._save(reg)
        return True

    def _drain(self, field: str, *, stamp: bool) -> List[dict]:
        """Rows whose ``field`` is PRESENT and null — optionally stamping.

        "Present and null" (not merely falsy-or-absent) is what makes this
        safe to deploy: rows that landed before these markers existed carry
        neither key and are treated as already handled. Absence meaning
        "pending" would have woken the model once per historical landing on
        the first tick after deploy — six of them on the live box, against a
        cap of twelve an hour.
        """
        out: List[dict] = []
        with self._lock:
            reg = self._load()
            dirty = False
            for _jid, entry in reg.items():
                if entry.get("state") == STATE_RUNNING:
                    continue
                if field not in entry or entry[field]:
                    continue
                if stamp:
                    entry[field] = time.time()
                    dirty = True
                out.append(dict(entry))
            if dirty:
                self._save(reg)
        return out

    def reap(self) -> List[dict]:
        """Land finished jobs and kill expired ones. Returns the entries whose
        state CHANGED, so a caller can report only the news.

        Safe to call from anywhere at any cadence: it is the only writer of
        terminal states and every transition is idempotent."""
        if self._cut_unknown:
            self.reap_cut_runs()
        changed: List[dict] = []
        with self._lock:
            reg = self._load()
            dirty = False
            for jid, entry in list(reg.items()):
                if entry.get("state") != STATE_RUNNING:
                    continue
                code = self._read_exit(jid)
                if code is not None:
                    self._land(jid, entry, reg, STATE_DONE, exit_code=int(code))      # §4PF (W7)
                    changed.append(entry)
                    dirty = True
                    continue
                # GENERATION FIRST, ALWAYS BEFORE ANY SIGNAL. A recreated
                # container invalidates every recorded pid, and fresh
                # containers hand out LOW pids — so the number in this row
                # very plausibly belongs to a supervised service, another
                # job, or tor. services.py had to learn this in 2026-07
                # ("PID recycling across a container recreate … pointed
                # stop() at innocents"); the expiry branch below used to
                # kill before asking, which is the same defect.
                # §4XD M3: the identity is read AFTER the container exists;
                # unreadable → the row is left for the next sweep (neither
                # landed nor signalled). §4XD M4: LOST here fires the finish
                # hook like every other landing — the ledger read "still
                # running" for good.
                gen_ok = self._generation_verdict(entry)
                if gen_ok is None:
                    continue
                if gen_ok is False:
                    self._land(jid, entry, reg, STATE_LOST)
                    changed.append(entry)
                    dirty = True
                    continue
                maxlog = job_max_log_bytes()
                if maxlog and self._log_size(jid) > maxlog:
                    # Runaway writer: a fast producer promotes (it is
                    # "progressing") and would otherwise write for its whole
                    # TTL, filling the host disk (measured 100s of GB). Expire
                    # it exactly like the TTL does — probe BEFORE signalling (a
                    # generation match is not proof this pid is still the job's
                    # process). The live log is kept, NOT truncated in place:
                    # the writer holds its offset, and _read_log already
                    # head+tails it for the model.
                    _id, _st = self._stamped_state(entry)
                    if _id is None:
                        continue
                    if _id is True and _st is not False:
                        self._kill_pgroup(entry.get("pid"))
                    self._land(jid, entry, reg, STATE_EXPIRED if _id else STATE_LOST,  # §4PF r4
                               **({"expired_reason": "log_size_cap"} if _id else {}))
                    changed.append(entry)
                    dirty = True
                    if _id:
                        pretty_log(
                            "Job Log Cap",
                            f"{jid} exceeded the {maxlog // (1024 * 1024)}MB "
                            f"job-log cap and was killed: "
                            f"{str(entry.get('command'))[:70]}",
                            level="WARNING", icon=Icons.STOP)
                    continue
                if time.time() >= float(entry.get("deadline_at") or 0):
                    # Probe BEFORE signalling. A generation match only says
                    # "same container" — it does not say this pid is still
                    # the job's process. An expired row whose process died
                    # without a sentinel (OOM) while the agent was down would
                    # otherwise have its recycled pid signalled, and the blast
                    # radius is now a whole SESSION (services launch under
                    # setsid too, so that could be an entire service tree).
                    _id, _st = self._stamped_state(entry)
                    if _id is None:
                        continue
                    if _id is True and _st is not False:
                        self._kill_pgroup(entry.get("pid"))
                    self._land(jid, entry, reg, STATE_EXPIRED if _id else STATE_LOST)   # §4PF r4
                    changed.append(entry)
                    dirty = True
                    if _id:
                        pretty_log(
                            "Job Expired",
                            f"{jid} hit its {int(job_ttl_s() / 60)}min lifetime "
                            f"cap and was killed: "
                            f"{str(entry.get('command'))[:70]}",
                            level="WARNING", icon=Icons.STOP)
                    continue
                _id, state = self._stamped_state(entry)
                if _id is None or (_id is True and state is not False):
                    # Alive, or UNKNOWN (the probe failed, not the job).
                    # Leaving the row RUNNING costs one more sweep; calling
                    # it LOST on a docker hiccup would stop tracking a live
                    # process for good — no TTL, no reaper, no collect.
                    continue
                # The pid is gone. It may have finished in the instant
                # between the sentinel read above and this probe — a real
                # race (measured: a job exiting mid-reap was marked LOST and
                # its exit code destroyed), so re-read before concluding.
                late = self._wait_for_sentinel(jid, _SENTINEL_GRACE_S)
                if late is not None:
                    self._land(jid, entry, reg, STATE_DONE, exit_code=int(late))     # §4PF (W7)
                else:
                    self._land(jid, entry, reg, STATE_LOST)
                changed.append(entry)
                dirty = True
            if self._trim_terminal(reg):
                dirty = True
            # Stale `registry.<pid>.<hex>.tmp` files from a process that died
            # between write and rename. Harmless but they accumulate in a
            # directory the model can list.
            # §4XC r1: listed and removed relative to the PINNED `.jobs` fd
            # (a glob + unlink by path followed `.jobs` swapped for a link)
            try:
                from ..utils.host_paths import pinned_parent as _pp
                _root = Path(self.sandbox.host_workspace).resolve()
                with _pp(_root, _host_path_under(_root, self.host_dir / "registry.json",
                                                  self.sandbox.host_workspace)) as (_dfd, _n):
                    for _name in os.listdir(_dfd):
                        if not (_name.startswith("registry.") and _name.endswith(".tmp")):
                            continue
                        try:
                            _st = os.stat(_name, dir_fd=_dfd, follow_symlinks=False)
                            if time.time() - _st.st_mtime > 3600:
                                os.unlink(_name, dir_fd=_dfd)
                        except OSError:
                            pass
            except (OSError, ValueError):
                pass
            if dirty:
                self._save(reg)
        return changed

    def _trim_terminal(self, reg: Dict[str, dict]) -> bool:
        """Bound the registry: drop the oldest terminal rows (and their logs)
        past ``_MAX_TERMINAL_ROWS``. Running rows are never dropped."""
        # ⚠ Keyed by the REGISTRY KEY, never by the row's own `id` field. A
        # desynced (or planted) `id` aimed the pop at a DIFFERENT row: it
        # destroyed a RUNNING job and its log, left the intended row in
        # place — so the count never dropped and the next sweep ate another
        # live job, every minute, forever.
        terminal = sorted(
            ((k, e) for k, e in reg.items()
             if e.get("state") != STATE_RUNNING),
            key=lambda kv: float(kv[1].get("finished_at")
                                 or kv[1].get("promoted_at") or 0.0))
        # §5AZ: a row still owed a wake stays (a long deferral trimmed three of 23: never woken, never told)
        launches = self._load_launches() if len(terminal) > _MAX_TERMINAL_ROWS else {}
        owed = [(k, e) for k, e in terminal if "woken_at" in e and not e["woken_at"]
                and isinstance(launches.get(k), dict) and not launches[k].get("woken")]
        _owed = {k for k, _ in owed}
        done = [(k, e) for k, e in terminal if k not in _owed]
        drop = (done[:max(0, len(terminal) - _MAX_TERMINAL_ROWS)]
                + owed[:max(0, len(owed) - _MAX_OWED_ROWS)])
        if not drop:
            return False
        for key, entry in drop:
            reg.pop(key, None)
            self._cleanup_files(key, drop_log=True, entry=entry)
        return True

    def cancel(self, job_id) -> Tuple[bool, str]:
        """Kill a running job's process group.

        Returns ``(killed, message)``. The BOOLEAN is the point: the caller
        marks its own row cancelled on it, and a message-sniffing caller got
        this wrong — "already done — nothing to cancel" carries no ``Error:``
        prefix, so it read as a successful kill and overwrote a COMPLETED
        job's result with CANCELLED. Only an actual kill returns True.
        """
        jid = str(job_id or "")
        if not valid_job_id(jid):
            return False, f"Error: malformed job id {jid!r}."
        with self._lock:
            reg = self._load()
            entry = reg.get(jid)
            if entry is None:
                return False, f"Error: no sandbox job {jid!r}."
            if entry.get("state") != STATE_RUNNING:
                return False, (f"Job {jid} is already {entry.get('state')} "
                               f"— nothing to cancel.")
            # §5AZ: it may have ended by itself since the last sweep — then its exit code is the answer, not
            # "cancelled" over it. No wake: whoever asked for the stop is told here.
            code = self._read_exit(jid)
            if code is not None:
                self._land(jid, entry, reg, STATE_DONE, notify=False, exit_code=int(code))
                return False, (f"Job {jid} had already finished (exit {code}) — nothing to cancel. Its output is in "
                               f"{self.log_rel_path(jid)}.")
            # Same rule as reap: never signal a pid from a dead container
            # generation — it belongs to an unrelated process now (§4XD M3:
            # judged against the identity read after the container exists).
            _id, _st = self._stamped_state(entry)
            if _id is None:
                return False, (
                    f"Error: could not read the sandbox container's identity, so "
                    f"job {jid}'s pid {entry.get('pid')} cannot be verified as its "
                    f"process — nothing was signalled; it stays RUNNING. Retry.")
            if _id is False:
                self._land(jid, entry, reg, STATE_LOST, notify=False)               # §4XD M4
                self._save(reg)
                return False, (
                    f"Job {jid} is gone — its container was recreated, so "
                    f"the process no longer exists and its pid must not be "
                    f"signalled. Marked lost.")
            killed = self._kill_pgroup(entry.get("pid"))
            if not killed:
                return False, (
                    f"Error: could not kill job {jid} (pid "
                    f"{entry.get('pid')} still alive after TERM+KILL). "
                    f"Left RUNNING — reporting a cancel that did not happen "
                    f"would hide a live process.")
            self._land(jid, entry, reg, STATE_CANCELLED, notify=False)              # §4PF r4
            self._save(reg)
        pretty_log("Job Cancelled", f"{jid} killed on request", icon=Icons.STOP)
        return True, (f"Job {jid} cancelled (process group killed). Output so "
                      f"far is in {self.log_rel_path(jid)}.")

    def forget(self, job_id) -> None:
        """Drop a terminal job's registry row AND its log.

        Deliberately has no production caller. Landing a job used to call it,
        which destroyed the full output before anything could read it — the
        `jobs` reconcile runs on every call, and the promotion banner had just
        pointed the model at that log. Bounding is `_trim_terminal`'s job
        instead. Kept as the explicit release path for tests and for an
        operator clearing one job by hand."""
        jid = str(job_id or "")
        if not valid_job_id(jid):
            return
        with self._lock:
            reg = self._load()
            entry = reg.get(jid)
            if entry is None or entry.get("state") == STATE_RUNNING:
                return
            reg.pop(jid, None)
            self._save(reg)
        self._cleanup_files(jid, drop_log=True, entry=entry)

    # -- reporting -----------------------------------------------------------

    def summary_line(self) -> Optional[str]:
        """One-line boot report, or None when nothing is tracked."""
        entries = self.list_entries()
        if not entries:
            return None
        running = [e for e in entries if e.get("state") == STATE_RUNNING]
        done = [e for e in entries if e.get("state") != STATE_RUNNING]
        now = time.time()
        bits = []
        for entry in running[:3]:
            age = int(now - float(entry.get("started_at") or now))
            bits.append(f"{entry.get('id')} running {age}s "
                        f"({str(entry.get('command'))[:40]})")
        for entry in done[:3]:
            code = entry.get("exit_code")
            bits.append(f"{entry.get('id')} {entry.get('state')}"
                        + (f" exit {code}" if code is not None else ""))
        return (f"{len(running)} promoted sandbox job(s) running, "
                f"{len(done)} finished — " + " · ".join(bits))


def get_job_supervisor(sandbox_manager) -> Optional[SandboxJobSupervisor]:
    """Get-or-create the supervisor bound to this sandbox manager. Returns
    None when there is no usable sandbox, so call sites degrade instead of
    raising."""
    if sandbox_manager is None:
        return None
    sup = getattr(sandbox_manager, "_job_supervisor", None)
    if isinstance(sup, SandboxJobSupervisor):
        return sup
    if not getattr(sandbox_manager, "host_workspace", None):
        return None
    sup = SandboxJobSupervisor(sandbox_manager)
    try:
        sandbox_manager._job_supervisor = sup
    except Exception:  # noqa: BLE001 — a mock may refuse attributes
        pass
    return sup


__all__ = [
    "SandboxJobSupervisor", "get_job_supervisor", "jobs_enabled",
    "job_ttl_s", "promote_after_s", "progress_window_s",
    "effective_window_s",
    "max_concurrent_jobs", "valid_job_id",
    "PROMOTED_RESULT_MARKER", "PROMOTED_RESULT_BANNER",
    "is_promoted_result",
    "STATE_RUNNING", "STATE_DONE", "STATE_EXPIRED", "STATE_CANCELLED",
    "STATE_LOST", "JOBS_DIRNAME", "CONTAINER_JOBS_DIR",
]
