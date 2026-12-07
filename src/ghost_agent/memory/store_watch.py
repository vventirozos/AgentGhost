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
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

FILE_NAME = "store_counts.json"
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


def _day(row) -> str:
    try:
        return time.strftime("%Y-%m-%d", time.gmtime(float(row.get("at"))))
    except (TypeError, ValueError, AttributeError, OverflowError, OSError):
        return "an earlier run"


def known(memory_dir, name: str) -> int:
    """The last recorded size of store ``name`` when it is large enough to
    alarm on (0 when never recorded, or under `ALARM_FROM`)."""
    n = _count(_read(memory_dir).get(name))
    return n if n >= ALARM_FROM else 0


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
            out.append(f"the {name} store {state} but held {was} on {_day(seen.get(name))} — restore it with "
                       f"scripts/snapshot_stores.py --restore <snapshot>, or accept the loss with --accept-empty {name!r}")
    return out


def note(memory_dir, counts: Dict[str, Optional[int]]) -> List[str]:
    """Record the sizes; returns `emptied(...)` for the same counts. A store
    that alarms keeps its old record. Never raises."""
    try:
        problems = emptied(memory_dir, counts)
    except Exception:  # noqa: BLE001
        problems = []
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
            seen[name] = {"count": max(0, int(n)), "at": now}
        from ..utils.json_store import write_json_atomic
        write_json_atomic(Path(memory_dir) / FILE_NAME, seen)
    except Exception:  # noqa: BLE001 — bookkeeping only
        pass
    return problems


def forget_known(memory_dir, name: str) -> bool:
    """The operator accepts that store ``name`` is empty: drop its record.
    Review r2: it also cleared the record of a healthy store; only a store
    whose last check ALARMED (empty or failed to open) is accepted."""
    seen = _read(memory_dir)
    if name not in seen:
        return False
    alarmed = isinstance(seen.get(name), dict) and bool(seen[name].get("alarm"))
    if not alarmed and name == "profile":
        # a missing/unreadable profile is refused by the profile itself, never counted
        try:
            json.loads((Path(memory_dir) / "user_profile.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            alarmed = True
    if not alarmed:
        return False
    seen.pop(name, None)
    try:
        from ..utils.json_store import write_json_atomic
        write_json_atomic(Path(memory_dir) / FILE_NAME, seen)
        return True
    except Exception:  # noqa: BLE001
        return False


def store_counts(context) -> Dict[str, Optional[int]]:
    """The sizes of the stores on ``context`` (None for one that is absent or
    cannot be counted). Never raises."""
    def _try(fn):
        try:
            return int(fn())
        except Exception:  # noqa: BLE001
            return None

    out: Dict[str, Optional[int]] = {}
    pm = getattr(context, "profile_memory", None)
    if pm is not None and getattr(pm, "_degraded", False) is not True:
        def _fields():
            data = pm.load() or {}
            return sum(len(sub) for sub in data.values() if isinstance(sub, dict))
        n = _try(_fields)
        # the seeded skeleton (`root.name = User`) is not a stored fact
        out["profile"] = None if n is None else (0 if n <= 1 else n)
    g = getattr(context, "graph_memory", None)
    if g is not None and hasattr(g, "count_edges"):
        out["graph"] = _try(g.count_edges)
    ep = getattr(context, "episodic_memory", None)
    if ep is not None and hasattr(ep, "count"):
        out["episodes"] = _try(ep.count)
    ms = getattr(context, "memory_system", None)
    col = getattr(ms, "collection", None) if ms is not None else None
    if col is not None and hasattr(col, "count"):
        out["vector"] = _try(col.count)                 # r2: the vector store was not watched
    led = getattr(pm, "ledger", None) if pm is not None else None
    if led is not None and hasattr(led, "count"):
        out["fact ledger"] = _try(led.count)
    return out
