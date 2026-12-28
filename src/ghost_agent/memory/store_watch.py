"""§4WM (store review 2026-12-06): the last known size of each memory store.

A zero-length or missing `knowledge_graph.db` / `episodic_memory.db` /
`fact_ledger.db` booted as an EMPTY store with no word anywhere, and a missing
`user_profile.json` read as a fresh install: the default identity was served
and the next write saved it over nothing. Nothing in the process knew the
store had ever held anything.

`note(memory_dir, counts)` records the sizes (idle maintenance and boot call
it); `emptied(memory_dir, counts)` names every store that held rows the last
time and holds none now. A store that is reported empty keeps its last known
size on file, so the alarm repeats until the operator restores the store from
`system/backups` or accepts the loss with `forget_known(memory_dir, name)`.

§5AS (V4): the watch also sees a store that EXISTS but could not be opened or
counted (-1: the vector store whose collection failed to open was left out, a
count that raised was skipped) and a LARGE DROP (`large_drop`: 8421 rows → 3
said nothing, only a drop to zero did). A large drop is said ONCE and the new
size is recorded: rows are also deleted on purpose (a document removed).
"""
from __future__ import annotations

import functools
import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

FILE_NAME = "store_counts.json"
#: one writer of the record at a time in this process (the idle pass's `note` and a delete's `removed_on_purpose`
#: both read, change and rewrite the file)
_FILE_LOCK = threading.RLock()
#: review r1: a store emptied by the owner's own forgets raised the alarm for
#: ever (2 fields, one deleted). A store this small can be emptied by hand in
#: a step; an alarm is for a store that held real content and holds none.
ALARM_FROM = 5


def _read(memory_dir) -> dict:
    try:
        data = json.loads((Path(memory_dir) / FILE_NAME).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _count(row) -> int:
    try:
        return max(0, int(row.get("count") or 0))
    except (TypeError, ValueError, AttributeError, OverflowError):
        return 0


#: §5AS (V4): a LARGE DROP is fewer than half of the last known rows AND at least this many rows lost (40 → 19
#: alarms, 40 → 21 and 30 → 14 do not: the second keeps more than half, the third lost fewer than 20)
DROP_KEEPS_UNDER = 0.5
DROP_MIN_LOST = 20


def large_drop(was: int, now: int) -> bool:
    return now > 0 and now < was * DROP_KEEPS_UNDER and (was - now) >= DROP_MIN_LOST


def _day(row) -> str:
    try:
        # the owner's date (§5AS G11: the UTC date named the previous day for a note at 01:00 local time)
        return time.strftime("%Y-%m-%d", time.localtime(float(row.get("at"))))
    except (TypeError, ValueError, AttributeError, OverflowError, OSError):
        return "an earlier run"


#: the key of `store_counts.json` that holds {store: when its loss was accepted} — not a store
ACCEPTED_KEY = "_accepted"


def accepted_at(memory_dir, name: str) -> float:
    """When the operator accepted that store ``name`` is empty (0.0: never)."""
    acc = _read(memory_dir).get(ACCEPTED_KEY)
    try:
        return float(acc.get(name) or 0.0) if isinstance(acc, dict) else 0.0
    except (TypeError, ValueError):
        return 0.0


def known_sizes(memory_dir) -> Dict[str, tuple]:
    """``{store: (rows, when)}`` of every store recorded with `ALARM_FROM` rows or more."""
    out = {}
    for name, row in _read(memory_dir).items():
        if name != ACCEPTED_KEY and _count(row) >= ALARM_FROM:
            try:
                at = float(row.get("at") or 0.0)
            except (TypeError, ValueError, AttributeError):
                at = 0.0
            out[name] = (_count(row), at)
    return out


def known(memory_dir, name: str) -> int:
    """The last recorded size of store ``name`` when it is large enough to
    alarm on (0 when never recorded, or under `ALARM_FROM`)."""
    n = _count(_read(memory_dir).get(name))
    return n if n >= ALARM_FROM else 0


class Line(str):
    """One sentence of `emptied` / `note`. ``kind``: "empty" (a store that held rows holds none, or could not be
    opened) or "drop" (§5AS r2, S2-m6: a large drop — said once, not an emptied store)."""
    kind = "empty"


def _line(text: str, kind: str) -> "Line":
    out = Line(text)
    out.kind = kind
    return out


def report(lines) -> None:
    """Log the sentences of `note` (boot and idle maintenance call this — one place). §5AS r2 (S2-m6): a large
    drop was logged under the title "Memory Store Empty" at ERROR; it has its own title, at WARNING."""
    from ..utils.logging import Icons, pretty_log
    for line in lines or ():
        if getattr(line, "kind", "empty") == "drop":
            pretty_log("Memory Store Shrank", str(line), level="WARNING", icon=Icons.WARN)
        else:
            pretty_log("Memory Store Empty", str(line), level="ERROR", icon=Icons.FAIL)


def emptied(memory_dir, counts: Dict[str, Optional[int]]) -> List[str]:
    """One sentence per store that held `ALARM_FROM` rows or more at the last
    note and is empty (or, ``None`` given as -1, could not be opened) now."""
    seen = _read(memory_dir)
    out = []
    for name, n in (counts or {}).items():
        if n is None:
            continue
        was = _count(seen.get(name))
        if was >= ALARM_FROM and int(n) <= 0:
            state = "could not be OPENED" if int(n) < 0 else "is EMPTY"
            out.append(_line(
                f"the {name} store {state} but held {was} on {_day(seen.get(name))} — restore it with "
                f"scripts/snapshot_stores.py --restore <snapshot>, or accept the loss with --accept-empty {name!r}",
                "empty"))
        elif large_drop(was, int(n)):
            out.append(_line(
                f"the {name} store holds {int(n)} but held {was} on {_day(seen.get(name))} — if that many "
                f"were not deleted on purpose, restore it with scripts/snapshot_stores.py --restore "
                f"<snapshot> (said once: the new size is recorded now)", "drop"))
    return out


def note(memory_dir, counts: Dict[str, Optional[int]]) -> List[str]:
    """Record the sizes; returns `emptied(...)` for the same counts. A store
    that alarms keeps its old record. Never raises."""
    try:
        problems = emptied(memory_dir, counts)
    except Exception:  # noqa: BLE001
        problems = []
    _FILE_LOCK.acquire()
    try:
        seen = _read(memory_dir)
        now = time.time()
        for name, n in (counts or {}).items():
            if n is None:
                continue
            if int(n) <= 0 and _count(seen.get(name)) >= ALARM_FROM:
                if isinstance(seen.get(name), dict):
                    seen[name]["alarm"] = now          # r2: only an alarming record may be accepted
                continue
            _was = _count(seen.get(name))
            _row = {"count": max(0, int(n)), "at": now}
            if large_drop(_was, int(n)):
                _row.update(dropped_from=_was, dropped_at=now)      # §5AS (V4): kept for whoever reads the file
            seen[name] = _row
        from ..utils.json_store import write_json_atomic
        write_json_atomic(Path(memory_dir) / FILE_NAME, seen)
    except Exception:  # noqa: BLE001 — bookkeeping only
        pass
    finally:
        _FILE_LOCK.release()
    return problems


def _accept(memory_dir, seen: dict, name: str) -> bool:
    """Drop the record of ``name`` and stamp WHEN its emptiness was accepted."""
    seen.pop(name, None)
    # §5AS (V3): WHEN the loss was accepted — a snapshot of the empty store is refused against the last snapshot's
    # own counts until then (`memory/snapshot.py`)
    _acc = seen.get(ACCEPTED_KEY) if isinstance(seen.get(ACCEPTED_KEY), dict) else {}
    _acc[name] = time.time()
    seen[ACCEPTED_KEY] = _acc
    try:
        from ..utils.json_store import write_json_atomic
        write_json_atomic(Path(memory_dir) / FILE_NAME, seen)
        return True
    except Exception:  # noqa: BLE001
        return False


def removed_on_purpose(memory_dir, name: str, before, left) -> bool:
    """§5AS r3 (T3-B1): a delete of store ``name`` ran; the store held ``before`` rows just before it and holds
    ``left`` now (both counted by the store, under its own lock; None: could not be counted). The recorded size
    follows the delete ONLY when the delete accounts for it:

    - nothing was removed (``left >= before``), or a count is unknown: nothing changes;
    - a record that already carries the alarm mark is never changed (the operator's ``--accept-empty`` ends it);
    - the store held FEWER rows before the delete than the watch knows of (the record, or the last snapshot when
      that is newer than the record): rows went missing that no delete reported — nothing changes, so the store
      keeps alarming and its snapshot stays refused. Round 2's `emptied_on_purpose` asked only "is it empty
      now?": a store that had LOST its 36 rows was blessed by the next unrelated delete (an expired temporary
      document, one forgotten episode's twin, a probe row added and removed), and the empty snapshots then
      rotated the good copies out;
    - otherwise the record becomes ``left``; at 0 the emptiness is accepted as an operator's ``--accept-empty``
      would (the record dropped, the time stamped: the last snapshot's own counts stop refusing too).

    Returns True when the record was changed. Never raises."""
    try:
        if not memory_dir or name == ACCEPTED_KEY or before is None or left is None:
            return False
        before, left = int(before), int(left)
        if left < 0 or left >= before or not Path(memory_dir).is_dir():
            return False
        with _FILE_LOCK:
            seen = _read(memory_dir)
            row = seen.get(name)
            if isinstance(row, dict) and row.get("alarm"):
                return False
            was = _count(row)
            try:
                row_at = float(row.get("at") or 0.0) if isinstance(row, dict) else 0.0
            except (TypeError, ValueError):
                row_at = 0.0
            snap_n, snap_at = 0, 0.0
            try:
                from .snapshot import last_snapshot_counts
                snap_n, snap_at = last_snapshot_counts(Path(memory_dir).parent / "backups").get(name, (0, 0.0))
                snap_n, snap_at = int(snap_n or 0), float(snap_at or 0.0)
            except Exception:  # noqa: BLE001 — no snapshot to compare with
                snap_n, snap_at = 0, 0.0
            snap_counts = snap_n >= ALARM_FROM and snap_at > accepted_at(memory_dir, name)
            # the last snapshot is the newer witness when it was taken after the record was written
            snap_newer = snap_counts and snap_at > row_at
            known_rows = max(was, snap_n) if snap_newer else was
            if before < known_rows:
                return False
            if left == 0 and (name in seen or snap_counts):
                # accounted for to the last row: no snapshot taken before now is a witness against it (whichever
                # snapshot a later check reads as "the last")
                return _accept(memory_dir, seen, name)
            if name not in seen and left < ALARM_FROM and not snap_newer:
                return False        # a small store nobody recorded: nothing to alarm on, nothing to write
            seen[name] = {"count": left, "at": time.time()}
            from ..utils.json_store import write_json_atomic
            write_json_atomic(Path(memory_dir) / FILE_NAME, seen)
            return True
    except Exception:  # noqa: BLE001 — bookkeeping only
        return False


def counted(count_fn):
    """``count_fn()`` as an int, or None when it raises (a count that cannot be read reports nothing: the
    watch then keeps its record and alarms)."""
    try:
        return int(count_fn())
    except Exception:  # noqa: BLE001
        return None


def reports_removed(name: str, count_attr: str):
    """Decorator for a store method that deletes rows (the store has ``db_path`` and a counting method
    ``count_attr``): the rows held before and after the call are told to `removed_on_purpose`. The lock is not
    held across the call — `removed_on_purpose` compares ``before`` with the record and then takes ``left`` as
    it is, so a row added meanwhile is simply counted."""
    def deco(fn):
        @functools.wraps(fn)
        def inner(self, *args, **kwargs):
            count = getattr(self, count_attr)
            before = counted(count)
            try:
                return fn(self, *args, **kwargs)
            finally:
                removed_on_purpose(Path(self.db_path).parent, name, before, counted(count))
        return inner
    return deco


def _empty_on_disk(memory_dir, name: str) -> bool:
    """Is store ``name`` missing, unreadable or without rows in the files of ``memory_dir``?"""
    try:
        from .snapshot import store_counts_of
        counts = store_counts_of(Path(memory_dir))
        return name in counts and not (counts[name] or 0) > 0
    except Exception:  # noqa: BLE001
        return False


def forget_known(memory_dir, name: str) -> bool:
    """The operator accepts that store ``name`` is empty: drop its record.
    Review r2: it also cleared the record of a healthy store; only a store
    whose last check ALARMED (empty or failed to open) is accepted."""
    seen = _read(memory_dir)
    if name == ACCEPTED_KEY:
        return False
    # §5AS (V3): a store with no record here that the LAST SNAPSHOT says held rows (the whole memory folder was
    # lost, this file with it) can be accepted too — otherwise nothing could end the snapshot's refusal
    _snap_says = False
    if _count(seen.get(name)) < ALARM_FROM:
        try:
            from .snapshot import last_snapshot_counts
            _n, _at = last_snapshot_counts(Path(memory_dir).parent / "backups").get(name, (0, 0.0))
            _snap_says = int(_n or 0) >= ALARM_FROM and float(_at or 0) > accepted_at(memory_dir, name)
        except Exception:  # noqa: BLE001
            _snap_says = False
    if name not in seen and not _snap_says:
        return False
    alarmed = _snap_says or (isinstance(seen.get(name), dict) and bool(seen[name].get("alarm")))
    # §5AS r2 (S2-m1): …or the store IS empty in the files now. The alarm mark is set by the watch's next pass
    # only, and never for a store the running agent no longer counts (the snapshot counts the files and refused
    # it, while this refused to accept it: a dead end)
    alarmed = alarmed or _empty_on_disk(memory_dir, name)
    if not alarmed and name == "profile":
        # a missing/unreadable profile is refused by the profile itself, never counted
        try:
            json.loads((Path(memory_dir) / "user_profile.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            alarmed = True
    if not alarmed:
        return False
    return _accept(memory_dir, seen, name)


def store_counts(context) -> Dict[str, Optional[int]]:
    """The sizes of the stores on ``context`` (None for one that is absent or
    cannot be counted). Never raises."""
    def _try(fn):
        # §5AS (V4): a store that EXISTS and cannot be counted is -1 ("could not be OPENED"), not None — None
        # is skipped by the watch, so a count that raised said nothing
        try:
            return int(fn())
        except Exception:  # noqa: BLE001
            return -1

    out: Dict[str, Optional[int]] = {}
    pm = getattr(context, "profile_memory", None)
    if pm is not None and getattr(pm, "_degraded", False) is not True:
        def _fields():
            data = pm.load() or {}
            return sum(len(sub) for sub in data.values() if isinstance(sub, dict))
        n = _try(_fields)
        # the seeded skeleton (`root.name = User`) is not a stored fact
        out["profile"] = n if n < 0 else (0 if n <= 1 else n)
    g = getattr(context, "graph_memory", None)
    if g is not None and hasattr(g, "count_edges"):
        out["graph"] = _try(g.count_edges)
    ep = getattr(context, "episodic_memory", None)
    if ep is not None and hasattr(ep, "count"):
        out["episodes"] = _try(ep.count)
    ms = getattr(context, "memory_system", None)
    if ms is not None and hasattr(ms, "collection"):
        col = getattr(ms, "collection", None)
        # §5AS (V4): chroma failed to open → `collection` is None and the store was left out of the watch
        out["vector"] = _try(col.count) if col is not None and hasattr(col, "count") else -1
    led = getattr(pm, "ledger", None) if pm is not None else None
    if led is not None and hasattr(led, "count"):
        out["fact ledger"] = _try(led.count)
    return out
