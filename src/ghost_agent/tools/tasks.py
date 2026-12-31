import asyncio
import copy
import hashlib
import json
import logging
import shlex
import threading
import time
from pathlib import Path

# APScheduler is optional. Production removed it in favour of the native
# asyncio biological_watchdog. Wrapping the import lets `pip uninstall
# apscheduler` not crash the whole tool registry — the user-cron tools
# below simply degrade to "scheduling disabled" when CronTrigger is None.
try:
    from apscheduler.triggers.cron import CronTrigger
except ImportError:
    CronTrigger = None

from ..utils.logging import pretty_log, Icons

logger = logging.getLogger("GhostAgent")

# This will need to be bound to run_proactive_task from agent.py
run_proactive_task_fn = None

# Reactive-WATCH runner (2026-07-16), bound from main.py like the proactive
# runner. A watch task polls a shell CONDITION on an interval and fires its
# reaction prompt only when the condition first becomes true (edge-triggered),
# so the scheduler can react to external state (a log pattern, an endpoint
# going down, a threshold crossed) instead of only firing on a clock.
run_watch_condition_fn = None

# JSON file holding every user-scheduled task, bound by main.py at lifespan
# start (like run_proactive_task_fn above). The AsyncIOScheduler jobstore is
# IN-MEMORY, and the operator deploys by killing the agent — so before this
# store existed, every deploy silently WIPED all user cron tasks while the
# "task X is running" note written to vector memory kept asserting they were
# alive. Scheduled tasks run with nobody watching; a silent wipe is exactly
# the invisible-for-weeks failure class. None ⇒ persistence disabled
# (test/degraded contexts keep the old semantics).
task_store_path = None

# §5AZ: bound by main.py. `cancel_run_fn(request_id)` stops a live turn and answers "stopped", "stopping"
# or "" (nothing to stop); `report_fn(job_id, task_name, text)` tells the owner once.
cancel_run_fn = None
report_fn = None

#: §5AZ: every load-change-save of the store holds this. A fire is noted from a worker thread while the event
#: loop creates, stops and fires other tasks: two tasks due in the same minute lost one of the two marks, and
#: the next restart ran that task a second time.
_STORE_LOCK = threading.RLock()

#: §5AZ: changes the file did not take (full disk, unreadable file). Reads see them, so a watch keeps its
#: record and its edge for this session, and the next save that works writes them.
_UNSAVED = {"path": None, "cleared": False, "recs": {}}


def _unsaved() -> dict:
    if _UNSAVED["path"] != str(task_store_path):          # another store: these are not about it
        _UNSAVED.update(path=str(task_store_path), cleared=False, recs={})
    return _UNSAVED


def _load_task_store() -> dict:
    """The task map ({job_id: {...}}): the file, with the changes it did not take on top."""
    with _STORE_LOCK:
        tasks = _read_task_file()
        extra = _unsaved()
        if extra["cleared"]:
            tasks = {}
        for job_id, rec in extra["recs"].items():
            if rec is None:
                tasks.pop(job_id, None)
            else:
                tasks[job_id] = copy.deepcopy(rec)
        return tasks


def _update_task_store(change) -> bool:
    """THE way to change the store: load, ``change(tasks)`` (returns falsy when nothing changed), save, under
    one lock. False when the file could not take the change (it is kept in memory for this session)."""
    if not task_store_path:
        return True
    with _STORE_LOCK:
        tasks = _load_task_store()
        before = copy.deepcopy(tasks)
        if not change(tasks):
            return not _STORE_STATE["unreadable"]
        if _save_task_store(tasks):
            return True
        recs = _unsaved()["recs"]
        for job_id in set(before) | set(tasks):
            if job_id not in tasks:
                recs[job_id] = None
            elif before.get(job_id) != tasks[job_id]:
                recs[job_id] = copy.deepcopy(tasks[job_id])
        return False


def _read_task_file() -> dict:
    """Read the persisted task map ({job_id: {...}}). Best-effort: a missing
    or corrupt store reads as empty rather than raising."""
    if not task_store_path:
        return {}
    try:
        p = Path(task_store_path)
        if not p.is_file():
            _STORE_STATE["unreadable"] = False
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"not a task store: a JSON {type(data).__name__}")
        except (ValueError, UnicodeDecodeError) as je:
            # set it aside, or the next save keeps only the new task (§4LZ C1);
            # a valid-JSON non-dict (null, []) is damaged too (§4MD review: it
            # read as "unreadable" forever)
            from ..utils.json_store import preserve_corrupt
            preserve_corrupt(p, je, "scheduled-task store", is_valid=lambda d: isinstance(d, dict))
            _STORE_STATE["unreadable"] = False
            return {}
        tasks = data.get("tasks")
        _STORE_STATE["unreadable"] = False
        return tasks if isinstance(tasks, dict) else {}
    except Exception as e:  # noqa: BLE001
        # NOT empty: the file is there and could not be READ (EACCES, EIO).
        # Saving "the store plus one task" now would overwrite every other
        # task — the next save is refused until a read succeeds (§4MD M6)
        _STORE_STATE["unreadable"] = True
        logger.warning("scheduled-task store unreadable (%s) — saves are held until it reads again", e)
        return {}


#: the last load could not READ the store (not a decode error, which sets the
#: file aside): a save would overwrite tasks it never saw (§4MD M6)
_STORE_STATE = {"unreadable": False}


def _save_task_store(tasks: dict) -> bool:
    """Atomic write (tmp + os.replace) so a crash mid-save can't truncate
    the store. Never raises; returns False when the store was NOT written —
    the caller must say so (§4MD M7: a failed write replied SUCCESS and the
    task vanished at the next restart). The live scheduler state stays
    authoritative for this session."""
    if not task_store_path:
        return True
    if _STORE_STATE["unreadable"]:
        logger.warning("scheduled-task store not saved: it could not be read, and a save would drop its tasks")
        return False
    try:
        p = Path(task_store_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        from ..utils.json_store import write_json_atomic
        write_json_atomic(p, {"tasks": tasks})               # fsync (§4LZ C1)
        _unsaved().update(cleared=False, recs={})
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("scheduled-task store write failed: %s", e)
        return False


def _persist_task(job_id: str, task_name: str, prompt: str,
                  cron_expression: str, kind: str = "task",
                  check_command: str = None, owner: str = "") -> bool:
    rec = {
        "task_name": task_name,
        "prompt": prompt,
        "cron_expression": cron_expression,
        "created_at": time.time(),
        "last_fire_ts": 0.0,              # §5AZ: present = this task's runs are noted (an older record's were not)
    }
    if owner:
        rec["owner"] = owner              # §4SX D4: "project:<id>" — listed with the project, removed with it
    if kind == "watch":
        # A watch carries its condition command + the edge-trigger state so
        # a restart doesn't re-fire a condition that was already true.
        rec["kind"] = "watch"
        rec["check_command"] = check_command
        rec["last_fired"] = False

    def _add(tasks):
        tasks[job_id] = rec
        return True
    return _update_task_store(_add)


def get_watch_record(job_id: str) -> dict:
    """The persisted record for a watch job (check_command, prompt,
    last_fired), or {} if absent. Read by the watch runner each tick."""
    return _load_task_store().get(job_id) or {}


def _same_task(rec, created_at) -> bool:
    """Is ``rec`` the task a run started from, not one created later under the same name (same id)?"""
    return isinstance(rec, dict) and (created_at is None or rec.get("created_at") == created_at)


def set_watch_state(job_id: str, last_fired: bool, created_at=None) -> None:
    """Persist a watch's edge-trigger state so it fires only on the
    transition to true and survives a restart."""
    def _set(tasks):
        if not _same_task(tasks.get(job_id), created_at):
            return False
        tasks[job_id]["last_fired"] = bool(last_fired)
        tasks[job_id].pop("gave_way_ts", None)            # §5BV
        return True
    _update_task_store(_set)


def _unpersist_task(job_id: str) -> bool:
    """False when the removal could NOT be saved — the task comes back at the
    next restart, and the caller must say so (§4MD review)."""
    return _update_task_store(lambda tasks: tasks.pop(job_id, None) is not None)


def _unpersist_all() -> bool:
    if not task_store_path:
        return True
    with _STORE_LOCK:
        _read_task_file()                     # can the file be read right now?
        if _save_task_store({}):
            return True
        _unsaved().update(cleared=True, recs={})
        return False


_DOW_NAMES = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")


def _standard_dow(field: str) -> str:
    """§4NS: STANDARD cron day-of-week (0/7 = Sunday) as APScheduler names.
    APScheduler 3 counts 0 = MONDAY, so `0 9 * * 1-5` ("weekdays") fired
    Tuesday–Saturday and `* * * * 7` was rejected. Numbers, ranges and steps
    are expanded to explicit day names; names pass through."""
    out = []
    for item in str(field).split(","):
        item = item.strip().lower()
        if not item:
            continue
        base, _, step = item.partition("/")
        for end in base.split("-", 1) if base[:1].isdigit() else ():
            if end.isdigit() and int(end) > 7:
                raise ValueError(f"day-of-week {end} is out of range 0-7")
        try:
            st = int(step) if step else 1
        except ValueError:
            out.append(item)
            continue
        if base in ("*", "?"):
            if not step:
                out.append("*")
                continue
            days = list(range(0, 7, st))
        elif "-" in base and all(p.isdigit() for p in base.split("-", 1)):
            a, b = (int(p) for p in base.split("-", 1))
            # §5AZ: 5-1 is Friday to Monday, as FRI-MON (it read as an empty range: "1,5-0" ran on Mondays only)
            days = list(range(a, b + 1, st)) if a <= b else (list(range(a, 7)) + list(range(0, b + 1)))[::st]
        elif base.isdigit():
            days = list(range(int(base), 7, st)) if step else [int(base)]
        elif "-" in base and all(p in _DOW_NAMES for p in base.split("-", 1)):
            # r1: name ranges in STANDARD order (SUN-THU was refused)
            a, b = (_DOW_NAMES.index(p) for p in base.split("-", 1))
            days = list(range(a, b + 1, st)) if a <= b else (list(range(a, 7)) + list(range(0, b + 1)))[::st]
        else:
            out.append(item)              # single names: APScheduler reads them
            continue
        for d in days:
            if not 0 <= d <= 7:
                raise ValueError(f"day-of-week {d} is out of range 0-7")
            out.append(_DOW_NAMES[d % 7])
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return ",".join(uniq) if "*" not in uniq else "*"


def cron_trigger(expr: str):
    """A UTC CronTrigger for a STANDARD 5-field cron expression (§4NS:
    day-of-week translated — see `_standard_dow`)."""
    parts = str(expr or "").split()
    if len(parts) == 5:
        parts[4] = _standard_dow(parts[4])
    return CronTrigger.from_crontab(" ".join(parts), timezone="UTC")


#: exits of a watch's check that say it did not RUN (never "the condition is false"): 124 out of time, 125 the
#: `timeout` wrapper itself, 126 not executable (and bash cannot parse it, below), 127 not found, 137 killed.
#: NOT 2: `grep` on a log that is not there yet and `ls` on a missing file end in 2, and are real answers.
CHECK_DID_NOT_RUN = frozenset({None, 124, 125, 126, 127, 137})


def check_in_shell(command: str) -> str:
    """A watch's check as one bash command: the sandbox runs its string with NO shell (`timeout 60s <words>`), so
    `$(…)`, `!`, `|`, `&&` and `*` were plain arguments — checks were false for ever, or true by accident (§5AZ).
    Quoted as `execute` quotes its commands, without its pipefail: `cat big.log | grep -q ERROR` ends in 141
    there (grep stops reading at the first match). A command bash cannot parse ends in 126, before any of it runs."""
    return ("bash -c " + shlex.quote('bash -n -c "$1" || exit 126; exec bash -c "$1"') + " watch "
            + shlex.quote(str(command or "")))


_AT = "at:"


def is_one_time(expr) -> bool:
    """§5AZ: ``at:<ISO time>`` — a task that runs once."""
    return str(expr or "").strip().lower().startswith(_AT)


def at_time(expr) -> float:
    """The moment of an ``at:`` expression, as a timestamp. With no offset it is UTC, like cron. ValueError when
    it is not an ISO date and time."""
    import datetime as _dt
    raw = str(expr or "").strip()[len(_AT):].strip()
    if raw[-1:] in ("Z", "z"):                       # Python 3.10's fromisoformat does not read it
        raw = raw[:-1] + "+00:00"
    try:
        if len(raw) < 16:                            # a date with no time is midnight to fromisoformat
            raise ValueError(raw)
        when = _dt.datetime.fromisoformat(raw)
    except ValueError:
        raise ValueError(f"malformed one-time schedule '{expr}'. Use 'at:' and an ISO date and time with its "
                         f"offset, e.g. 'at:2027-03-01T17:00+02:00'; without an offset it is read as UTC.") from None
    if when.tzinfo is None:
        when = when.replace(tzinfo=_dt.timezone.utc)
    return when.timestamp()


def _utc_text(ts: float) -> str:
    import datetime as _dt
    return _dt.datetime.fromtimestamp(float(ts), tz=_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _from_now(ts: float) -> str:
    """How far off a moment is: a time given in the wrong zone shows here."""
    m = max(0, round((float(ts) - time.time()) / 60))
    d, h, m = m // 1440, m % 1440 // 60, m % 60
    return "in " + (" ".join(f"{n} {u}" for n, u in ((d, "d"), (h, "h"), (m, "min")) if n) or "less than a minute")


def make_scheduler():
    """The AsyncIOScheduler the tasks run on. It looks at the wall clock at least once a minute: its one timer is
    asyncio's, which stands still while the machine sleeps, so after a night's sleep a 09:00 task fired hours late
    (§5AZ)."""
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    class _Scheduler(AsyncIOScheduler):
        def _start_timer(self, wait_seconds):
            super()._start_timer(None if wait_seconds is None else min(wait_seconds, 60.0))
    return _Scheduler(timezone="UTC")


def _add_job(scheduler, job_id: str, task_name: str, prompt: str,
             cron_expression: str, kind: str = "task",
             check_command: str = None, anchor_ts: float = None):
    """Register one job on the scheduler. Returns an error STRING on a
    rejected/malformed schedule, None on success. Shared by the create tool
    and the boot-time restore so both interpret expressions identically."""
    if kind == "watch":
        # A watch polls its condition on an interval; the watch runner reads
        # check_command + edge state from the store by job_id each tick.
        if run_watch_condition_fn is None:
            return "Error: the watch runner is not initialized in this context."
        if not str(cron_expression).startswith("interval:"):
            return ("Error: a watch must use 'interval:SECONDS' (it POLLS the "
                    "condition) — cron schedules are for time-based tasks.")
        try:
            secs = int(cron_expression.split(":", 1)[1].strip())
        except (IndexError, ValueError):
            return (f"Error: malformed watch interval '{cron_expression}'. "
                    "Use 'interval:SECONDS', e.g. 'interval:60'.")
        if secs < MIN_TASK_INTERVAL_S:
            # §4NS: was 10 s — a flapping condition fired a full LLM turn
            # (holding the agent's one slot) every 20 s, bypassing §4LD's floor
            return (f"Error: watch interval must be >= {MIN_TASK_INTERVAL_S} seconds — each "
                    f"fire is a full agent turn.")
        scheduler.add_job(
            run_watch_condition_fn, 'interval', seconds=secs,
            args=[job_id], id=job_id, name=task_name, replace_existing=True,
            misfire_grace_time=300, coalesce=True,
        )
        return None
    if cron_expression.startswith("interval:"):
        parts = cron_expression.split(":")
        raw = parts[1].strip() if len(parts) > 1 else ""
        try:
            secs = int(raw)
        except ValueError:
            # Reject rather than silently run every 60s while reporting
            # SUCCESS with the original (wrong) expression — the agent
            # would believe "interval:5m" fires every 5 minutes when it
            # actually fired every minute.
            return (
                f"Error: malformed interval schedule '{cron_expression}'. "
                "Use 'interval:SECONDS' with an integer, e.g. 'interval:300' "
                "for every 5 minutes."
            )
        if secs <= 0:
            return f"Error: interval must be a positive number of seconds, got {secs}."
        # Fresh review (§4KW): restored with no start date, each restart put
        # the next run a FULL interval after boot — a daily task on a box that
        # restarts more often than daily never fired, while `list` showed a
        # future "Next Run". Anchored at creation, the cadence survives a
        # restart (next run = created_at + k·interval after now).
        _anchor = {}
        if anchor_ts:
            try:
                import datetime as _dt
                _anchor = {"start_date": _dt.datetime.fromtimestamp(float(anchor_ts), tz=_dt.timezone.utc)}
            except (TypeError, ValueError, OverflowError, OSError):
                _anchor = {}
        scheduler.add_job(
            run_proactive_task_fn,
            'interval',
            seconds=secs,
            **_anchor,
            args=[job_id, prompt],
            id=job_id,
            name=task_name,
            replace_existing=True,
            # APScheduler's default misfire grace is 1s — a fire landing in
            # any >1s event-loop stall (prompt assembly, sync memory work)
            # was silently SKIPPED with nothing in the activity ledger.
            misfire_grace_time=300,
            coalesce=True,
        )
        return None
    if is_one_time(cron_expression):
        import datetime as _dt
        try:
            when = at_time(cron_expression)
        except ValueError as e:
            return f"Error: {e}"
        scheduler.add_job(run_proactive_task_fn, 'date', run_date=_dt.datetime.fromtimestamp(when, tz=_dt.timezone.utc),
                          args=[job_id, prompt], id=job_id, name=task_name, replace_existing=True,
                          misfire_grace_time=300)
        return None
    if CronTrigger is None:
        return "Error: cron-style schedules require apscheduler. Use 'interval:SECONDS' instead."
    scheduler.add_job(
        run_proactive_task_fn,
        # timezone MUST be explicit: a pre-built trigger instance never
        # inherits the scheduler's UTC — from_crontab() alone defaults to
        # the LOCAL zone, so every cron task fired hours off the UTC time
        # the tool contract tells the model to convert to (and drifted
        # with DST).
        cron_trigger(cron_expression),
        args=[job_id, prompt],
        id=job_id,
        name=task_name,
        replace_existing=True,
        misfire_grace_time=300,
        coalesce=True,
    )
    return None


class TaskRun:
    """§5AZ: one run of a task, from its dispatch to its recorded result."""

    def __init__(self, job_id: str, name: str = ""):
        self.base_id = str(job_id).split("__")[0]
        self.request_id = f"sched-{job_id}"
        self.name = name or self.base_id
        self.stopped = False                          # `stop` / `stop_all` reached it
        self.began = False                            # its turn holds the turn lock (`note_run_started`)
        self.over = False                             # `finish_run` was called
        rec = _load_task_store().get(self.base_id)
        rec = rec if isinstance(rec, dict) else {}
        #: which task this is: a stop and a new task of the same name share the id
        self.created_at = rec.get("created_at")
        self.known = bool(rec)
        self.watch = rec.get("kind") == "watch"
        self.once = is_one_time(rec.get("cron_expression"))


#: the runs in flight in this process
_RUNS: set = set()


def begin_run(job_id: str, name: str = "") -> TaskRun:
    run = TaskRun(job_id, name)
    _RUNS.add(run)
    return run


def note_run_started(run: TaskRun, ts: float) -> None:
    """The run's turn begins. The run is in the store from here until `finish_run`: a mark still there at boot is a
    run a restart cut short, which nobody was told about (§5AZ). ``last_fire_ts`` is what the missed-run check reads
    (§4MD). Not called for a run that only waits for the turn lock: nothing of it was done, so a restart then makes
    it a missed run. A watch needs neither: its edge is spent only after its reaction ran."""
    def _set(tasks):
        rec = tasks.get(run.base_id)
        if run.watch or run.over or not run.known or not _same_task(rec, run.created_at):
            return False
        run.began = True
        rec["last_fire_ts"] = rec["run_started_ts"] = float(ts)
        return True
    _update_task_store(_set)


#: how often a waiting run's note is renewed (the window for catching it up counts from the note)
_WAIT_NOTE_EVERY_S = 1800


def note_run_waiting(job_id: str, created_at, ts: float) -> None:
    """§5AZ: a due run was put off. Its slot may be past the catch-up window by the time it gets its turn (hours
    behind the others), so the window counts from this note, not from the slot."""
    def _set(tasks):
        rec = tasks.get(job_id)
        if not _same_task(rec, created_at) or rec.get("kind") == "watch":
            return False
        if 0 <= float(ts) - float(rec.get("waiting_ts") or 0) < _WAIT_NOTE_EVERY_S:
            return False
        rec["waiting_ts"] = float(ts)
        return True
    _update_task_store(_set)


class WaitLine:
    """§5AZ: the runs that were put off and come back by themselves in a minute, oldest first. One run goes at a
    time, so a task that fires often would else take every free moment before the others look again."""
    COMES_BACK_S = 150.0                              # the retry's minute and some lateness; then it lost its place

    def __init__(self):
        self._until: dict = {}

    def is_next(self, job_id: str, now: float) -> bool:
        for j in [j for j, t in self._until.items() if not 0 <= t - now <= self.COMES_BACK_S]:
            del self._until[j]
        return next(iter(self._until), job_id) == job_id

    def put_off(self, job_id: str, now: float, first: bool = False) -> bool:
        """Keep (or take) a place; ``first``: back to the front, where the run came from. True when it is new."""
        new = job_id not in self._until
        self._until[job_id] = now + self.COMES_BACK_S
        if first:
            self._until = {job_id: self._until.pop(job_id), **self._until}
        return new

    def leave(self, job_id: str) -> None:
        self._until.pop(job_id, None)


def finish_run(run: TaskRun) -> None:
    """The run's outcome is recorded: its mark goes, and a one-time task with it."""
    run.over = True
    _RUNS.discard(run)

    def _set(tasks):
        rec = tasks.get(run.base_id)
        if not run.known or not _same_task(rec, run.created_at):
            return False                              # stopped, or another task has the name now
        if is_one_time(rec.get("cron_expression")):
            del tasks[run.base_id]
            return True
        gave_way = rec.pop("gave_way_ts", None)
        if run.watch:
            return gave_way is not None
        if not run.began:
            rec["last_fire_ts"] = time.time()         # over without a turn: used up, not missed
        rec.pop("waiting_ts", None)
        rec.pop("run_started_ts", None)
        return True
    _update_task_store(_set)


#: §5BV: a run that gave way comes back this much later (a minute, and it would start in every pause of a chat)
GAVE_WAY_RETRY_S = 600


def put_back_run(run: TaskRun, ts: float) -> None:
    """§5BV: the run was stopped to let somebody's message through. It is owed, not over: no "interrupted" mark for
    the next boot, a note to catch it up from, and ``gave_way_ts``, which tells the next run that this one began."""
    run.over = True
    _RUNS.discard(run)

    def _set(tasks):
        rec = tasks.get(run.base_id)
        if not run.known or not _same_task(rec, run.created_at):
            return False
        rec["gave_way_ts"] = float(ts)
        if not run.watch:
            rec.pop("run_started_ts", None)
            rec["waiting_ts"] = float(ts)
        return True
    _update_task_store(_set)


def drop_run(run: TaskRun) -> None:
    """The run is given up unfinished. The process goes down: the mark of a turn that began stays for the next boot
    to report. Or it was put off before its turn: it has no mark."""
    _RUNS.discard(run)


def _tell_owner(job_id: str, name: str, text: str) -> None:
    tell = report_fn
    if not callable(tell):
        logger.warning("scheduled task %s (%s): %s", job_id, name, text)
        return
    try:
        tell(job_id, name, text)  # pylint: disable=not-callable  # main.py fills it in
    except Exception as e:  # noqa: BLE001
        logger.warning("scheduled task %s: the owner could not be told (%s): %s", job_id, e, text)


#: how far back a missed fire is still caught up
CATCHUP_WINDOW_S = 6 * 3600
#: an interval this short comes round again before a catch-up is worth a run (as the deferral retry)
_SHORT_INTERVAL_S = 120


def _missed_slot(rec: dict, now: float):
    """The time of a fire that is due since the task's last run and not older than the window, or None. However
    many were missed, one is enough to know."""
    expr = str(rec.get("cron_expression") or "").strip()
    last = rec.get("last_fire_ts") or rec.get("created_at")
    if not expr or rec.get("kind") == "watch" or not last:
        return None
    last = float(last)
    waited = float(rec.get("waiting_ts") or 0)
    if expr.startswith("interval:") and int(expr.split(":", 1)[1]) <= _SHORT_INTERVAL_S:
        return None
    if waited > last and now - CATCHUP_WINDOW_S <= waited <= now:
        return waited                                 # §5AZ: it was due and stood behind other runs
    oldest = max(last + 1, now - CATCHUP_WINDOW_S)
    if is_one_time(expr):
        slot = at_time(expr)
        return slot if now - CATCHUP_WINDOW_S <= slot < now else None
    if expr.startswith("interval:"):
        secs, start = int(expr.split(":", 1)[1]), float(rec.get("created_at") or 0)
        if not start or "last_fire_ts" not in rec:
            return None                               # an older version did not note interval runs
        slot = start + int((now - start) // secs) * secs
        # 5 s: `created_at` is written a moment after the live schedule was anchored
        return slot if slot > start and slot > last + 5 and slot >= oldest else None
    if CronTrigger is None:
        return None
    import datetime as _dt
    nxt = cron_trigger(expr).get_next_fire_time(None, _dt.datetime.fromtimestamp(oldest, tz=_dt.timezone.utc))
    return nxt.timestamp() if nxt is not None and nxt.timestamp() < now else None


def _schedule_missed_fire(scheduler, job_id: str, rec: dict, now: float) -> bool:
    """A fire that fell inside a restart was skipped until its next slot — a
    daily task due during a one-minute deploy waited a day (§4MD MINOR 7).
    Run it ONCE, a minute from now, when the missed fire is recent; older
    misses are left to the schedule. §5AZ: also for a fire that came too late
    in a running process (`on_job_missed`), and for interval tasks."""
    slot = _missed_slot(rec, now)
    if slot is None:
        return False
    import datetime as _dt
    once = is_one_time(rec.get("cron_expression"))
    name = str(rec.get("task_name") or job_id)
    run_id = job_id if once else f"{job_id}__catchup"
    scheduler.add_job(
        run_proactive_task_fn, 'date',
        run_date=_dt.datetime.fromtimestamp(now + 60, tz=_dt.timezone.utc),
        args=[run_id, str(rec.get("prompt") or "")],
        id=run_id, name=name if once else f"{name} (missed run)",
        replace_existing=True, misfire_grace_time=300)
    logger.info("scheduled task %s missed its %s run — running it once in a minute", job_id, _utc_text(slot))
    return True


def _report_missed_once(job_id: str, rec: dict) -> None:
    _tell_owner(job_id, str(rec.get("task_name") or job_id),
                f"did not run: it was due once at {_utc_text(at_time(rec.get('cron_expression')))}, when the agent "
                f"was not running, and that is too long ago to run it now. It is removed; ask me to do it if you "
                f"still want it.")


def on_job_missed(scheduler, event) -> None:
    """APScheduler drops a fire that comes more than the grace late (the machine slept, the loop stalled) with a
    line in its own log. §5AZ: it is a missed run like one that fell inside a restart. A watch polls again by
    itself."""
    job_id = str(getattr(event, "job_id", "") or "").split("__")[0]
    try:
        rec = _load_task_store().get(job_id)
        if not isinstance(rec, dict):
            return
        now = time.time()
        if _schedule_missed_fire(scheduler, job_id, rec, now):
            pretty_log("Scheduled Task Late", f"{job_id} — its time passed while the machine slept or was busy; "
                       f"it runs once in a minute", icon=Icons.REQ_WAIT)
        elif is_one_time(rec.get("cron_expression")) and at_time(rec["cron_expression"]) < now - CATCHUP_WINDOW_S:
            _report_missed_once(job_id, rec)
            _unpersist_task(job_id)
    except Exception as e:  # noqa: BLE001 — a listener never breaks the scheduler
        logger.warning("late scheduled task %s not recovered: %s", job_id, e)


def restore_persisted_tasks(scheduler, only_new: bool = False) -> int:
    """Re-register every persisted task on a fresh scheduler at boot.
    Returns the number restored. A malformed record is skipped with a
    warning (and dropped from the store) rather than aborting the rest —
    one rotten task must not take down every other schedule.
    ``only_new``: leave the tasks this process already has alone (the store
    became readable after boot)."""
    if not scheduler or run_proactive_task_fn is None:
        return 0
    tasks = _load_task_store()
    if not tasks:
        return 0
    restored = 0
    dropped = []
    finished = []                             # one-time tasks that are over
    changed = {}                              # job_id -> its record as it must be saved
    for job_id, rec in tasks.items():
        if not isinstance(rec, dict):
            # §4NS: `rec.get` raised INSIDE the except below, escaping the
            # loop — one non-dict record stopped every later task, every boot
            logger.warning("skipping persisted task %s: not a record", job_id)
            dropped.append(job_id)
            continue
        if only_new and (scheduler.get_job(job_id) is not None or any(r.base_id == job_id for r in _RUNS)):
            continue
        _expr = str(rec.get("cron_expression") or "")
        if rec.get("kind") == "watch" and _expr.startswith("interval:"):
            try:
                if int(_expr.split(":", 1)[1]) < MIN_TASK_INTERVAL_S:
                    # §4NS r1: the 60 s watch floor must not DELETE a watch made
                    # before it — raise its interval instead
                    rec["cron_expression"] = f"interval:{MIN_TASK_INTERVAL_S}"
                    changed[job_id] = rec
            except ValueError:
                pass
        _once = is_one_time(_expr)
        try:
            _cut = rec.pop("run_started_ts", None)
            if _cut:
                changed[job_id] = rec
                rec.pop("gave_way_ts", None)              # §5BV: told here; the next run is another one
                _tell_owner(job_id, str(rec.get("task_name") or job_id),
                            f"was interrupted by a restart of the agent: the run that started at {_utc_text(_cut)} "
                            f"did not finish, and is not repeated by itself (it may have done part of its work). "
                            + ("It was to run once, so it is removed." if _once else "The schedule goes on."))
                if _once:
                    finished.append(job_id)
                    continue
            _now = time.time()
            if _once and at_time(_expr) <= _now:
                if not _schedule_missed_fire(scheduler, job_id, rec, _now):
                    _report_missed_once(job_id, rec)
                    finished.append(job_id)
                    continue
                restored += 1
                continue
            err = _add_job(
                scheduler, job_id,
                str(rec.get("task_name") or job_id),
                str(rec.get("prompt") or ""),
                str(rec.get("cron_expression") or ""),
                kind=str(rec.get("kind") or "task"),
                check_command=rec.get("check_command"),
                anchor_ts=rec.get("created_at"),
            )
            if err:
                raise ValueError(err)
            restored += 1
            try:
                _schedule_missed_fire(scheduler, job_id, rec, _now)
            except Exception as _ce:  # noqa: BLE001 — a catch-up never blocks a restore
                logger.debug("catch-up check for %s skipped: %s", job_id, _ce)
            if "last_fire_ts" not in rec and rec.get("kind") != "watch" and _expr.startswith("interval:"):
                rec["last_fire_ts"] = _now    # §5AZ: a record of an older version: its runs are noted from here on
                changed[job_id] = rec
        except Exception as e:  # noqa: BLE001
            logger.warning("skipping persisted task %s (%s): %s",
                           job_id, rec.get("task_name"), e)
            dropped.append(job_id)
    if dropped or finished or changed:
        def _apply(now_stored):
            for j, rec in changed.items():
                if j in now_stored:
                    now_stored[j] = rec
            for j in dropped + finished:
                now_stored.pop(j, None)
            return True
        _update_task_store(_apply)
    if restored:
        pretty_log(
            "Scheduled Tasks Restored",
            f"{restored} user task(s) re-registered from the persistent store"
            + (f"; {len(dropped)} malformed record(s) dropped" if dropped else ""),
            icon=Icons.BRAIN_PLAN,
        )
    return restored


async def restore_when_readable(scheduler, every_s: float = 60.0) -> None:
    """§5AZ: the store was there at boot but could not be read, so no task was registered, and nothing tried
    again until the next restart. Say so once, and restore as soon as it reads."""
    _tell_owner("task_store", "scheduled tasks",
                "the file that holds them could not be read when the agent started, so none of the saved tasks and "
                "watches run. I try again every minute and start them as soon as it can be read.")
    while _STORE_STATE["unreadable"]:
        await asyncio.sleep(every_s)
        _load_task_store()
    restore_persisted_tasks(scheduler, only_new=True)


def should_defer_scheduled_task(llm_client, run=None) -> bool:
    """True when a scheduled (idle-time autonomous) task should skip THIS
    firing because a live user request is in flight.

    Turns are serialized (agent_semaphore == 1, see core.agent #22), so a
    scheduled job dispatched now would queue against the user's turn. These
    jobs are idle-time work and the scheduler re-fires them on the next tick,
    so skipping is strictly better than making a user wait. Only a REAL
    positive int defers — a missing attr or a mocked client (MagicMock) reads
    as "no user active" so tests and partial contexts proceed.

    §5AZ: also while another scheduled run is on its way (``run``: the caller's
    own). The counter goes up only when a turn is handed over, awaits after
    this check: runs of the same second all passed it and queued on the turn
    lock, an owner's message behind all of them."""
    cur = getattr(llm_client, "foreground_requests", 0)
    return (isinstance(cur, int) and cur > 0) or any(r is not run for r in _RUNS)

async def tool_schedule_task(task_name: str, prompt: str, cron_expression: str, scheduler, memory_system,
                             owner: str = ""):
    pretty_log("Task Schedule", f"Name: {task_name} | Expr: {cron_expression}", icon=Icons.BRAIN_PLAN)
    if not scheduler:
        return "Error: Background task scheduling is disabled or not available in this context."
    if run_proactive_task_fn is None:
        return "Error: Proactive task runner not initialized."
        
    try:
        job_id = f"task_{hashlib.md5(str(task_name).encode()).hexdigest()[:10]}"

        if is_one_time(cron_expression):
            try:
                _when = at_time(cron_expression)
            except ValueError as e:
                return f"Error: {e}"
            if _when <= time.time():
                return (f"Error: {_utc_text(_when)} is already past — the time now is {_utc_text(time.time())}. "
                        f"Nothing was scheduled.")
        err = _add_job(scheduler, job_id, task_name, prompt, cron_expression)
        if err:
            return err

        # Persist AFTER the live registration succeeds, so the store only
        # ever holds tasks that were actually schedulable. Survives agent
        # restarts (the jobstore itself is in-memory); best-effort like the
        # memory note below.
        _saved = _persist_task(job_id, task_name, prompt, cron_expression, owner=owner)

        # The job is already scheduled at this point. A failure to write the
        # bookkeeping memory entry must NOT be reported as a scheduling
        # failure (the task WOULD still fire) — isolate it so the outcome we
        # return matches the real scheduler state.
        memory_entry = f"Scheduled task '{task_name}' is running with ID {job_id} on schedule {cron_expression}."
        if memory_system:
            try:
                # §4M (Lens C MINOR): "manual" is a prunable type and the
                # eviction tie-break sorts a MISSING timestamp as oldest —
                # a timestamp-less note is the first eviction victim.
                from ..utils.helpers import get_utc_timestamp as _uts
                await asyncio.to_thread(
                    memory_system.add, memory_entry,
                    {"type": "manual", "task_id": job_id,
                     "timestamp": _uts()})
            except Exception as mem_err:
                pretty_log("Schedule Memory", f"note write failed (task still scheduled): {mem_err}",
                           level="WARNING", icon=Icons.WARN)

        if is_one_time(cron_expression):
            _note = f" It runs once, at {_utc_text(_when)}, {_from_now(_when)}, and is then removed."
        else:
            _note = ""
        if not _saved:
            from .outcome import ToolOutcome
            return ToolOutcome.partial(
                f"PARTIAL: Task '{task_name}' is scheduled for THIS session (ID: {job_id}) but could NOT "
                f"be saved — it will be lost at the next restart. Tell the user.",
                reason_code="task_not_persisted")
        return (f"SUCCESS: Task '{task_name}' scheduled (ID: {job_id}).{_note}"
                " It starts by itself and its result reaches the owner on its own: do not wait for it or do it now, "
                "just say when it will come."
                + (f" It belongs to {owner}: listed with it, removed when it is deleted." if owner else ""))
    except Exception as e:
        pretty_log("Schedule Error", str(e), level="ERROR", icon=Icons.FAIL)
        return f"ERROR: {e}"

async def tool_watch_condition(task_name: str, check_command: str,
                               reaction_prompt: str, interval_secs,
                               scheduler, memory_system, owner: str = ""):
    """Register a reactive WATCH: poll ``check_command`` every
    ``interval_secs``; when it first SUCCEEDS (exit 0 — shell ``if``
    semantics), fire ``reaction_prompt`` as a background agent turn with the
    check's output attached. Edge-triggered (fires on the transition to true,
    not every tick it stays true)."""
    pretty_log("Watch Register",
               f"Name: {task_name} | every {interval_secs}s | check: {str(check_command)[:60]}",
               icon=Icons.BRAIN_PLAN)
    if not scheduler:
        return "Error: Background task scheduling is disabled or not available in this context."
    if run_watch_condition_fn is None:
        return "Error: the watch runner is not initialized."
    if not (task_name and check_command and reaction_prompt):
        return "Error: watch requires task_name, check_command, and prompt (the reaction)."
    try:
        secs = int(interval_secs)
    except (TypeError, ValueError):
        return "Error: interval_secs must be an integer number of seconds (e.g. 60)."
    try:
        job_id = f"watch_{hashlib.md5(str(task_name).encode()).hexdigest()[:10]}"
        cron = f"interval:{secs}"
        err = _add_job(scheduler, job_id, task_name, reaction_prompt, cron,
                       kind="watch", check_command=check_command)
        if err:
            return err
        _saved = _persist_task(job_id, task_name, reaction_prompt, cron,
                               kind="watch", check_command=check_command, owner=owner)
        if memory_system:
            try:
                from ..utils.helpers import get_utc_timestamp as _uts
                await asyncio.to_thread(
                    memory_system.add,
                    f"Watch '{task_name}' (ID {job_id}) polls `{check_command}` every {secs}s "
                    f"and reacts when it succeeds.",
                    {"type": "manual", "task_id": job_id,
                     "timestamp": _uts()})
            except Exception as mem_err:
                pretty_log("Watch Memory", f"note write failed (watch still active): {mem_err}",
                           level="WARNING", icon=Icons.WARN)
        if not _saved:
            from .outcome import ToolOutcome
            return ToolOutcome.partial(
                f"PARTIAL: Watch '{task_name}' is active for THIS session (ID: {job_id}) but could NOT be "
                f"saved — it will be lost at the next restart. Tell the user.",
                reason_code="task_not_persisted")
        return (f"SUCCESS: Watch '{task_name}' active (ID: {job_id}) — polling every {secs}s. "
                f"It fires the reaction the moment `{str(check_command)[:60]}` first exits 0.")
    except Exception as e:
        pretty_log("Watch Error", str(e), level="ERROR", icon=Icons.FAIL)
        return f"ERROR: {e}"


def _stop_runs(ids=None) -> str:
    """Stop the runs in flight of these tasks (None: of all). Returns what to tell the user ("" when none ran).
    A stopped run is recorded as stopped whatever its turn still returns."""
    out = []
    for run in [r for r in list(_RUNS) if not r.stopped and (ids is None or r.base_id in ids)]:
        run.stopped = True                            # not started yet: the runner reads this and does not start it
        try:
            cancel = cancel_run_fn
            how = cancel(run.request_id) if callable(cancel) else None  # pylint: disable=not-callable  # main.py fills it in
        except Exception as e:  # noqa: BLE001
            logger.warning("the run of %s could not be stopped: %s", run.base_id, e)
            how = None
        if how is None:
            out.append(f"A run of '{run.name}' had already started and could not be stopped: it is still running.")
        elif how == "stopping":
            out.append(f"A run of '{run.name}' was in progress: it was told to stop and ends at its next step. "
                       f"What it already did is not undone.")
        else:
            out.append(f"A run of '{run.name}' that had just started was stopped too.")
    return (" " + " ".join(out)) if out else ""


async def tool_stop_all_tasks(scheduler):
    pretty_log("Task Clear", "Deleting all scheduled jobs", icon=Icons.STOP)
    if not scheduler:
        return "Error: Background task scheduling is disabled or not available in this context."
    try:
        jobs = scheduler.get_jobs()
        # §5AZ: tasks, not their one-shot runs; with a one-time task that is running (it has left the scheduler)
        count = len({str(j.id).split("__")[0] for j in jobs} | set(_load_task_store())
                    | {r.base_id for r in list(_RUNS) if not r.stopped})
        if not count and not _STORE_STATE["unreadable"]:
            return "No active tasks to stop."
        scheduler.remove_all_jobs()
        _ran = _stop_runs()
        if not _unpersist_all():
            from .outcome import ToolOutcome
            return ToolOutcome.partial(
                f"PARTIAL: Stopped {count} scheduled tasks for THIS session, but the task store could NOT "
                f"be updated — they come back at the next restart. Tell the user.{_ran}",
                reason_code="task_not_persisted")
        return f"SUCCESS: Stopped and removed {count} scheduled tasks.{_ran}"
    except Exception as e:
        return f"Error stopping tasks: {e}"

async def tool_stop_task(task_identifier: str, scheduler):
    pretty_log("Task Stop", task_identifier, icon=Icons.STOP)
    if not scheduler:
        return "Error: Background task scheduling is disabled or not available in this context."
    # §4NS r1: a one-shot retry/catch-up is never the task itself
    known = [(j.id, getattr(j, "name", "")) for j in scheduler.get_jobs() if "__" not in str(j.id)]
    # §5AZ: a one-time task has left the scheduler once it runs; a saved one may not be registered
    known += [(r.base_id, r.name) for r in list(_RUNS) if not r.stopped]
    known += [(k, str(v.get("task_name") or k)) for k, v in _load_task_store().items() if isinstance(v, dict)]
    target = next(((i, n) for i, n in known if task_identifier in (i, n)), None)
    if not target:
        return f"Error: No active task found matching '{task_identifier}'."
    job_id, name = target
    try:
        for _id in (job_id, f"{job_id}__catchup", f"{job_id}__retry"):   # its pending one-shot runs go with it
            try:
                scheduler.remove_job(_id)
            except Exception:  # noqa: BLE001 — none scheduled
                pass
        _ran = _stop_runs({job_id})
        if not _unpersist_task(job_id):
            from .outcome import ToolOutcome
            return ToolOutcome.partial(
                f"PARTIAL: Stopped '{name}' for THIS session, but the task store could NOT be "
                f"updated — it comes back at the next restart. Tell the user.{_ran}",
                reason_code="task_not_persisted")
        return f"SUCCESS: Stopped background task '{name}' (ID: {job_id}).{_ran}"
    except Exception as e:
        return f"Error stopping task: {e}"

async def tool_list_tasks(scheduler):
    pretty_log("Task List", "Querying scheduler", icon=Icons.BRAIN_PLAN)
    if not scheduler:
        return "Error: Background task scheduling is disabled or not available in this context."
    jobs = scheduler.get_jobs()
    visible_jobs = [j for j in jobs if j.id != 'idle_dream_monitor']
    _store = _load_task_store()
    _unread = ("WARNING: the task store could not be read. Tasks saved in it do not run until it can be; it is "
               "tried again every minute." if _STORE_STATE["unreadable"] else "")
    _here = {str(j.id).split("__")[0] for j in visible_jobs}
    _live = {r.base_id: r for r in list(_RUNS) if not r.stopped}
    if not visible_jobs and not _live:
        return _unread or "No active scheduled tasks."
    # The scheduler runs on UTC — say so, or a "Next Run: 06:00" reads as
    # local time and the operator concludes the task fired 3 hours late.
    lines = ["ACTIVE SCHEDULED TASKS (times in UTC):"]
    if _unread:
        lines.append(_unread)
    _owners = {k: str(v.get("owner") or "") for k, v in _store.items() if isinstance(v, dict)}
    for job in visible_jobs:
        # Convert explicitly: next_run_time carries the TRIGGER's zone, and
        # printing a local-zone datetime under a "times in UTC" header
        # misleads the operator.
        _nrt = job.next_run_time
        try:
            if _nrt is not None and getattr(_nrt, "tzinfo", None) is not None:
                from datetime import timezone as _tz
                _nrt = _nrt.astimezone(_tz.utc)
        except Exception:  # noqa: BLE001
            pass
        _own = _owners.get(str(job.id).split("__")[0], "")
        _rec = _store.get(str(job.id))
        lines.append(f"- ID: {job.id} | Name: {job.name} | Next Run: {_nrt}"
                     + (" | once" if isinstance(_rec, dict) and is_one_time(_rec.get("cron_expression")) else "")
                     + (" | running now" if str(job.id) in _live else "") + (f" | {_own}" if _own else ""))
    for _id, _run in _live.items():
        if _id not in _here:                  # a one-time task has left the scheduler once it runs
            lines.append(f"- ID: {_id} | Name: {_run.name} | running now")
    return "\n".join(lines)

#: §4LD bounds: a task fires a full LLM turn holding the agent's one slot
MAX_TASKS = 20
MIN_TASK_INTERVAL_S = 60


def _schedule_refusal(action, scheduler, task_name, cron_expression, interval_secs):
    """Why this create/watch/stop_all must not run, or None (§4LD):
      * an unattended run (a scheduled task, a job, a sub-agent) never
        schedules or wipes tasks — a task could re-schedule itself forever
        or erase the owner's;
      * a probe never leaves a task behind (it fired forever as an internal
        turn);
      * at most MAX_TASKS, at most one per MIN_TASK_INTERVAL_S (300 tasks at
        interval:1 fired 600 turns in 2.2 s);
      * a name already scheduled is not silently REPLACED (the id is the
        name's hash — "SUCCESS" overwrote the old prompt)."""
    from ..utils.logging import (request_id_context, is_probe_request_id, request_origin_context,
                                 ORIGIN_PROBE, under_live_probe)
    from ..core.autonomous_activity import is_internal_request
    rid = str(request_id_context.get() or "")
    from .outcome import ToolOutcome          # §4UR-w: these two are who-may-act walls
    if is_internal_request(rid):
        return ToolOutcome.rejected(
            f"Error: a scheduled or background run cannot {action.replace('_', ' ')} tasks — only the "
            f"user can, in a conversation.", world_changed=False, reason_code="who_may_act")
    if (is_probe_request_id(rid) or str(request_origin_context.get() or "") == ORIGIN_PROBE
            or under_live_probe()):                                                    # §5AT r2 F4
        return ToolOutcome.rejected("Error: a probe request does not create or stop scheduled tasks.",
                                    world_changed=False, reason_code="who_may_act")
    # a task is a STANDING instruction replayed as the owner's own message
    # (and a watch runs its command with no model at all): never from a
    # turn the owner did not send whose content came from outside (§4MB;
    # §4YB: the owner's own turn is not refused for what it read)
    from ..utils.provenance import refuse_if_untrusted
    _ref = refuse_if_untrusted("the scheduled task" if action in ("create", "watch")
                               else "the change to scheduled tasks", done="made")
    if _ref is not None:
        return _ref
    if action in ("stop_all", "stop"):
        return None
    try:
        # the agent's own jobs (the idle dream monitor) are not the owner's
        # tasks and do not count toward the limit (§4LI review)
        jobs = [j for j in scheduler.get_jobs() if getattr(j, "id", None) != "idle_dream_monitor"]
    except Exception:  # noqa: BLE001
        jobs = []
    # one name, one job, across BOTH kinds: a task and a watch with the same
    # name made "stop <name>" stop whichever came first (docs-pass review)
    _h = hashlib.md5(str(task_name).encode()).hexdigest()[:10]
    if any(getattr(j, "id", None) in (f"task_{_h}", f"watch_{_h}") for j in jobs):
        return (f"Error: a task named {task_name!r} already exists — stop it first (action='stop') "
                f"or choose another name.")
    if len(jobs) >= MAX_TASKS:
        return f"Error: {len(jobs)} tasks are scheduled (the limit is {MAX_TASKS}); stop one first."
    if action == "create" and str(cron_expression or "").startswith("interval:"):
        try:
            secs = int(str(cron_expression).split(":", 1)[1].strip())
        except (IndexError, ValueError):
            return None              # the scheduler's own parser reports it
        if 0 < secs < MIN_TASK_INTERVAL_S:        # ≤ 0: the scheduler's own "positive" error
            return (f"Error: a task runs a full agent turn — the interval must be at least "
                    f"{MIN_TASK_INTERVAL_S} seconds (got {secs}).")
    return None


async def tool_manage_tasks(action: str = None, scheduler=None, memory_system=None, task_name: str = None, cron_expression: str = None, prompt: str = None, task_identifier: str = None, check_command: str = None, interval_secs=None, project_owned=None, _ctx_project_id=None, **kwargs):
    if not action:
        return "SYSTEM ERROR: The 'action' parameter is MANDATORY. You must specify it."
    # Normalise like the sibling tools (introspect, …):
    # the dispatcher passes arg VALUES through raw, so "Create"/" list " would
    # otherwise fall through to "unknown action" and silently no-op.
    action = str(action or "").strip().lower()
    if not scheduler:
        return "Error: Background task scheduling is disabled or not available in this context."
    # "stop" too (§4LI review): a scheduled run refused stop_all could still
    # stop the owner's tasks one by one
    if action in ("create", "watch", "stop_all", "stop"):
        _why = _schedule_refusal(action, scheduler, task_name, cron_expression, interval_secs)
        if _why:
            return _why

    # §4SX D4: project_owned=true → the task belongs to the request's project (the system's id, never the model's)
    _owner = ""
    if action in ("create", "watch") and str(project_owned).strip().lower() in ("true", "1", "yes"):
        if not (isinstance(_ctx_project_id, str) and _ctx_project_id):
            return ("Error: project_owned=true needs a project in focus — open the project first, or schedule "
                    "the task without project_owned.")
        _owner = f"project:{_ctx_project_id}"
    if action == "create":
        if not (task_name and cron_expression and prompt):
                return "Error: 'create' requires task_name, cron_expression, and prompt."
        return await tool_schedule_task(task_name, prompt, cron_expression, scheduler, memory_system, owner=_owner)
    elif action == "watch":
        if not (task_name and check_command and prompt and interval_secs):
            return ("Error: 'watch' requires task_name, check_command (a shell condition that "
                    "exits 0 when the thing to react to is TRUE), prompt (the reaction), and "
                    "interval_secs.")
        return await tool_watch_condition(task_name, check_command, prompt, interval_secs, scheduler, memory_system,
                                          owner=_owner)
    elif action == "list":
        return await tool_list_tasks(scheduler)
    elif action == "stop":
        if not task_identifier: return "Error: 'stop' requires task_identifier."
        return await tool_stop_task(task_identifier, scheduler)
    elif action == "stop_all":
        return await tool_stop_all_tasks(scheduler)
    else:
        return f"Error: Unknown action '{action}'"

# ------------------------------------------------------------------ §4SX D4: schedules a project owns

def project_schedules(project_id: str, *, strict: bool = False) -> list:
    """The persisted tasks/watches owned by ``project:<project_id>``: [{id, name, kind, cron}]. ``strict``
    raises when the store could not be read (a teardown must not read "none")."""
    owner = f"project:{project_id}"
    tasks = _load_task_store()
    if strict and _STORE_STATE["unreadable"]:
        raise RuntimeError("the scheduled-task store could not be read")
    return [{"id": k, "name": str(v.get("task_name") or k), "kind": str(v.get("kind") or "task"),
             "cron": str(v.get("cron_expression") or "")}
            for k, v in tasks.items() if isinstance(v, dict) and v.get("owner") == owner]


def remove_project_schedule(scheduler, job_id: str) -> bool:
    """Stop one project-owned task (and its pending one-shot runs) and drop it from the store. True when the
    store no longer holds it."""
    for jid in (job_id, f"{job_id}__catchup", f"{job_id}__retry"):
        try:
            if scheduler is not None and scheduler.get_job(jid) is not None:
                scheduler.remove_job(jid)
        except Exception:  # noqa: BLE001 — not scheduled in this session
            pass
    _stop_runs({job_id})
    return _unpersist_task(job_id)
