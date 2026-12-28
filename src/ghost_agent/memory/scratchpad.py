import json
import re
import logging
import os
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Optional
from collections import OrderedDict

logger = logging.getLogger("GhostAgent")

# Default TTL: 24 hours (in seconds)
_DEFAULT_TTL = 86400

import re as _re  # noqa: E402 — one pattern, kept beside the constant it serves
#: §4IC — the turn-loop checkpoint keys (`_checkpoint_t15`, `_checkpoint_t30`).
#: Request-scoped by definition; purged at every load, whatever scope they
#: were written under, because no request survives a process boot.
TURN_CHECKPOINT_RE = _re.compile(r"^_checkpoint_t\d+$")

# Cap on the value echoed back by `set()`. The return string is handed
# straight to the model (tools/memory.py `remember`), so echoing a multi-KB
# swarm result doubled it into the context for zero information gain — the
# model just wrote it. The stored value is NEVER truncated (that would
# corrupt the very results this scratchpad exists to protect); only the
# acknowledgement is bounded.
_DEFAULT_MAX_ECHO_CHARS = 500

# Sentinel for "no namespace filter given". `None` is a REAL namespace (the
# global/free-chat scope), so it can't double as "unset".
_UNSET = object()


#: §4NW: keys the runtime writes for itself (project binding sentinels,
#: per-session counters) — never notes for the model.
#: §4XO run 7: `_state_of_work:<session>` too — it is shown to ITS session only, through its own section
#: (`task_state.render_state_of_work`); in the shared SCRAPBOOK a cancelled run's note ("the previous turn of this
#: conversation … wrote index.html … these files exist now") reached a NEW session after the project was deleted,
#: and the model hunted the files across the workspace for three turns (then `rm -rf`'d `.services`).
_INTERNAL_KEY_RE = re.compile(r"^__\w+__$|^_(?:session|promotion)_\w+$|^_state_of_work:")


def is_internal_key(key) -> bool:
    return bool(_INTERNAL_KEY_RE.match(str(key or "")))


#: §5AS (G2): the keys the RUNTIME writes (project binding, job results, turn checkpoints, the runtime's counters).
#: One list: the scratchpad tool refuses to change them (`tools/memory._scratch_reserved`) and the capacity rule
#: below never lets one of them push out a note of the owner.
RUNTIME_KEY_PREFIXES = ("__", "_swarm_task_id::", "_checkpoint_t", "proj::", "_session_", "_promotion_")
#: the scopes only the runtime writes into: a background request's notes (`tools/memory.SCRATCH_BACKGROUND_NS`) and a
#: request's turn checkpoints (`core/agent.request_checkpoint_namespace`)
RUNTIME_NAMESPACE = "bg"
RUNTIME_NAMESPACE_PREFIXES = ("req:",)
#: §5AS r2 (S2-m4): room for the runtime's own keys ABOVE `max_entries`. Without it, on a pad full of the owner's
#: notes every runtime write pushed out the one runtime key before it: two sessions' `_state_of_work`, a turn
#: checkpoint and a job result took turns deleting each other.
RUNTIME_RESERVE = 10


def is_runtime_key(key, namespace=None) -> bool:
    """Is this entry the runtime's own (by its key or by the scope it was written into), not a note of the owner?"""
    k, ns = str(key or ""), str(namespace or "")
    return (k.startswith(RUNTIME_KEY_PREFIXES) or is_internal_key(k)
            or ns == RUNTIME_NAMESPACE or ns.startswith(RUNTIME_NAMESPACE_PREFIXES))


def _is_sentinel(key) -> bool:
    k = str(key or "")
    return k.startswith("__") and k.endswith("__")


class Scratchpad:
    """In-memory LRU scratchpad with optional SQLite persistence.

    When ``persist_path`` is provided, entries survive process restarts.
    A TTL (default 24 hours) auto-expires stale entries on load. When no
    persist path is given, the scratchpad is purely in-memory (original
    behaviour, used by self-play isolation contexts).

    Scopes (2026-07-22)
    -------------------
    One process-wide scratchpad is shared by every conversation, project and
    background job, so "clear the previous project's keys" used to mean
    "delete everything that isn't a sentinel" — which silently destroyed
    in-flight swarm results owned by another conversation (verified in prod:
    the live DB was down to its 2 sentinel rows).

    Each entry now carries a NAMESPACE tag (``None`` == global/free-chat).
    ``set()`` tags with ``active_namespace`` unless told otherwise, and
    :meth:`clear_namespace` deletes ONE scope, so a project switch can drop
    exactly the outgoing project's keys and nothing else.

    The tag is metadata, NOT part of the key: the key a caller writes is the
    key everyone else reads. Folding the namespace into the key string would
    have broken every cross-subsystem lookup that addresses a key by its bare
    name (``tools/swarm.py`` ``output_key``, the job registry's
    ``result_resolver``, ``recall``, the ``proj::``/sentinel conventions in
    ``tools/projects.py``) — i.e. it would have re-created the same
    "collect returns None" failure from the other side.
    """

    def __init__(self, max_entries: int = 50, persist_path: Path = None, ttl: int = _DEFAULT_TTL,
                 max_echo_chars: int = _DEFAULT_MAX_ECHO_CHARS):
        self._data: OrderedDict = OrderedDict()
        # Per-entry insertion timestamps used to enforce TTL on `get()`.
        # Without this the in-memory cache served stale entries indefinitely
        # — `_load_from_db` only purged at construction time.
        self._timestamps: dict = {}
        # key -> namespace tag (None == global scope, i.e. owned by nobody
        # in particular and never dropped by a scope clear).
        self._scopes: dict = {}
        # Namespace applied to writes that don't name one. Set by the project
        # layer when a project is activated/parked; None == free chat.
        self.active_namespace: Optional[str] = None
        self.max_entries = max_entries
        self.max_echo_chars = max_echo_chars
        self.persist_path = persist_path
        self.ttl = ttl
        self._lock = threading.RLock()
        if self.persist_path:
            self._init_db()
            self._load_from_db()

    def _init_db(self):
        # A corrupt/unreadable DB must not take down boot (the launchd
        # supervisor would respawn-loop) — degrade to in-memory instead.
        try:
            with closing(sqlite3.connect(self.persist_path)) as conn:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS scratchpad (
                        key TEXT PRIMARY KEY,
                        value TEXT,
                        created_at REAL,
                        accessed_at REAL,
                        namespace TEXT
                    )
                ''')
                # Migrate pre-scope DBs in place: without the column the
                # scope tags would be lost on every restart and project
                # isolation would silently stop working.
                cols = {row[1] for row in conn.execute("PRAGMA table_info(scratchpad)")}
                if "namespace" not in cols:
                    conn.execute("ALTER TABLE scratchpad ADD COLUMN namespace TEXT")
                conn.commit()
        except Exception as e:
            logger.warning(
                f"Scratchpad DB unusable ({self.persist_path}): {e} — "
                f"falling back to in-memory (state will not survive restarts)"
            )
            self.persist_path = None

    def _load_from_db(self):
        """Load non-expired entries from SQLite into memory."""
        if not self.persist_path:
            return
        cutoff = time.time() - self.ttl
        try:
            with closing(sqlite3.connect(self.persist_path)) as conn:
                # Purge expired entries
                conn.execute("DELETE FROM scratchpad WHERE accessed_at < ?", (cutoff,))
                conn.commit()
                # §4IC: a turn checkpoint belongs to ONE request, and no
                # request survives a process boot — whatever scope it was
                # written under (the pre-§4IC writes had none), it must not be
                # served to the next request's prompt. Purged at load.
                try:
                    stale = [k for (k,) in conn.execute("SELECT key FROM scratchpad")
                             if TURN_CHECKPOINT_RE.match(str(k or ""))]
                    for k in stale:
                        conn.execute("DELETE FROM scratchpad WHERE key = ?", (k,))
                    if stale:
                        conn.commit()
                        logger.info("scratchpad: dropped %d stale turn checkpoint(s) at load: %s",
                                    len(stale), ", ".join(stale[:6]))
                except Exception as _pe:  # noqa: BLE001 — a purge must not block the load
                    logger.debug("scratchpad checkpoint purge skipped: %s", _pe)
                cursor = conn.execute(
                    "SELECT key, value, accessed_at, namespace FROM scratchpad "
                    "ORDER BY accessed_at ASC"
                )
                for key, value_json, accessed_at, namespace in cursor:
                    try:
                        self._data[key] = json.loads(value_json)
                    except Exception:
                        self._data[key] = value_json
                    # Seed timestamps from the persisted accessed_at so the
                    # TTL check in get() can fire on entries loaded from disk.
                    try:
                        self._timestamps[key] = float(accessed_at)
                    except (TypeError, ValueError):
                        self._timestamps[key] = time.time()
                    self._scopes[key] = namespace or None
                # Trim to max: the runtime's own keys only, oldest first (§5AS G2: the
                # blind oldest-first trim dropped the owner's notes from memory)
                while len(self._data) > self.max_entries + RUNTIME_RESERVE:     # r2: the same bound as `set`
                    evicted = self._eviction_victim()
                    if evicted is None:
                        logger.warning("scratchpad: %d entries on disk, over the %d kept — all of them the "
                                       "owner's notes, none dropped", len(self._data),
                                       self.max_entries + RUNTIME_RESERVE)
                        break
                    self._data.pop(evicted, None)
                    self._timestamps.pop(evicted, None)
                    self._scopes.pop(evicted, None)
        except Exception as e:
            logger.debug(f"Scratchpad DB load failed (non-critical): {e}")

    def _persist_entry(self, key: str, value: Any, namespace: Optional[str] = None) -> bool:
        if not self.persist_path:
            return False
        try:
            now = time.time()
            value_json = json.dumps(value, default=str)
            with closing(sqlite3.connect(self.persist_path)) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO scratchpad (key, value, created_at, accessed_at, namespace) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (key, value_json, now, now, namespace)
                )
                conn.commit()
            return True
        except Exception as e:
            # WARNING, not debug: a full disk or a locked DB makes every
            # swarm result memory-only while `set()` keeps returning
            # "Stored:" — the loss only surfaced after the next restart.
            # The operator watches the live stream, so this must be visible
            # there the moment it starts happening.
            logger.warning(
                f"Scratchpad persist FAILED for key '{key}' ({type(e).__name__}: {e}) — "
                f"the value is in memory only and will NOT survive a restart"
            )
            return False

    def _persist_access(self, key: str):
        if not self.persist_path:
            return
        try:
            with closing(sqlite3.connect(self.persist_path)) as conn:
                conn.execute(
                    "UPDATE scratchpad SET accessed_at = ? WHERE key = ?",
                    (time.time(), key)
                )
                conn.commit()
        except Exception:
            pass

    def _persist_delete(self, key: str):
        if not self.persist_path:
            return
        try:
            with closing(sqlite3.connect(self.persist_path)) as conn:
                conn.execute("DELETE FROM scratchpad WHERE key = ?", (key,))
                conn.commit()
        except Exception:
            pass

    def _persist_clear(self):
        if not self.persist_path:
            return
        try:
            with closing(sqlite3.connect(self.persist_path)) as conn:
                conn.execute("DELETE FROM scratchpad")
                conn.commit()
        except Exception:
            pass

    def _eviction_victim(self, spare=None):
        """§5AS (G2): the entry to drop when the scratchpad is over capacity: the OLDEST of the runtime's own keys
        (`is_runtime_key`), never a `__sentinel__`, never ``spare`` (the key being written), never a note of the
        owner. None when only the owner's notes and sentinels are left."""
        for k in self._data:  # oldest-first (OrderedDict)
            if k != spare and not _is_sentinel(k) and is_runtime_key(k, self._scopes.get(k)):
                return k
        return None

    def _expired(self, key, now: float) -> bool:
        ts = self._timestamps.get(key)
        return ts is not None and (now - ts) > self.ttl

    def _drop_expired(self) -> list:
        """Remove every entry past its lifetime (memory and disk); the keys removed. Caller holds the lock."""
        now = time.time()
        gone = [k for k in list(self._data) if self._expired(k, now)]
        for k in gone:
            del self._data[k]
            self._timestamps.pop(k, None)
            self._scopes.pop(k, None)
            self._persist_delete(k)
        return gone

    def _echo(self, value: Any) -> str:
        """Bounded rendering of a stored value for the `set()` ack."""
        text = str(value)
        cap = self.max_echo_chars
        if cap and cap > 0 and len(text) > cap:
            return (f"{text[:cap]}… [+{len(text) - cap} chars truncated in this "
                    f"acknowledgement only — the FULL value is stored]")
        return text

    def set(self, key: str, value: Any, namespace: Any = _UNSET):
        """Store ``value`` under ``key``.

        ``namespace`` tags the entry with a scope; omitted, it inherits
        ``active_namespace``. Pass ``namespace=None`` explicitly for an entry
        that must belong to NO scope (sentinels, background-job output) and
        therefore survive every project switch.
        """
        ns = self.active_namespace if namespace is _UNSET else namespace
        ns = str(ns) if ns else None
        with self._lock:
            _had = key in self._data
            if _had:
                self._data.move_to_end(key)
            self._data[key] = value
            self._timestamps[key] = time.time()
            self._scopes[key] = ns

            # Over capacity (§5AS G2). The old rule dropped the OLDEST entry of
            # any kind, on disk too, without a word: 50 runtime keys
            # (`_state_of_work:<session>`, job outputs) pushed the owner's note
            # out. Now: entries past their lifetime go first, then the oldest
            # of the runtime's own keys; a note of the owner is never dropped
            # to make room. When only the owner's notes are left, a NEW note is
            # refused (the caller shows the error); a runtime key is still
            # written — the runtime needs it — and the overflow is logged.
            # Only a NEW key grows the pad: changing a note that is already
            # there is never refused (a file loaded over capacity stays so).
            # §5AS r2 (S2-m4): two bounds. The owner's NOTES fill `max_entries`; the pad as a whole holds
            # `RUNTIME_RESERVE` more, so the runtime's keys always have that much room of their own (with one
            # bound, a pad full of notes left room for ONE runtime key and each new one deleted the last).
            _runtime = is_runtime_key(key, ns)
            _total_cap = self.max_entries + RUNTIME_RESERVE

            def _notes() -> int:
                return sum(1 for k in self._data if not is_runtime_key(k, self._scopes.get(k)))
            if not _had and (len(self._data) > _total_cap or (not _runtime and _notes() > self.max_entries)):
                self._drop_expired()
            if not _had and not _runtime and _notes() > self.max_entries:
                del self._data[key]
                self._timestamps.pop(key, None)
                self._scopes.pop(key, None)
                logger.warning("scratchpad full (%d notes): the new note '%s' was NOT stored — no older "
                               "note is dropped to make room", self.max_entries, key)
                return (f"Error: the scratchpad is full ({self.max_entries} notes) — '{key}' was NOT stored. "
                        f"Nothing was removed to make room: delete a note you no longer need "
                        f"(action='delete'), then set it again.")
            if not _had and len(self._data) > _total_cap:
                evicted_key = self._eviction_victim(spare=key)
                if evicted_key is not None:
                    self._data.pop(evicted_key, None)
                    self._timestamps.pop(evicted_key, None)
                    self._scopes.pop(evicted_key, None)
                    self._persist_delete(evicted_key)
                    logger.info("scratchpad full (%d): dropped the oldest runtime key '%s' for '%s'",
                                _total_cap, evicted_key, key)
                else:
                    logger.warning("scratchpad over capacity (%d > %d): the runtime key '%s' was kept beside "
                                   "the owner's notes", len(self._data), _total_cap, key)

            _saved = self._persist_entry(key, value, ns) if self.persist_path else True
        if not _saved:
            # §4MD MINOR 3: the note is held for this session only — say so
            return (f"Stored: {key} = {self._echo(value)} — for THIS session only: it could not be "
                    f"saved to disk and will be lost at the next restart.")
        return f"Stored: {key} = {self._echo(value)}"

    def get(self, key: str, renew: bool = True) -> Optional[Any]:
        """``renew=False`` (§5AS G9: a probe's read): the value as it stands, and NOTHING is written — no
        new lifetime, no `accessed_at`, no change of order, and an expired note is not deleted by it."""
        with self._lock:
            if key in self._data:
                # TTL check (was missing — `_load_from_db` purged at init
                # but live entries past their TTL stayed in cache forever).
                ts = self._timestamps.get(key)
                if not renew:
                    return None if ts is not None and (time.time() - ts) > self.ttl else self._data[key]
                if ts is not None and (time.time() - ts) > self.ttl:
                    del self._data[key]
                    self._timestamps.pop(key, None)
                    self._scopes.pop(key, None)
                    self._persist_delete(key)
                    return None
                self._data.move_to_end(key)
                self._persist_access(key)
                # Refresh timestamp on access so the TTL behaves like a
                # sliding window (matches the persisted `accessed_at`).
                self._timestamps[key] = time.time()
                return self._data[key]
        return None

    def export_state(self) -> dict:
        """Lock-held snapshot for session export:
        ``{key: {"value": ..., "namespace": ...}}``. Session export used to
        read ``_data`` directly (racing concurrent mutation → RuntimeError
        mid-export) and dropped the namespace tags, so a later restore
        re-tagged every key into whatever namespace happened to be
        active."""
        with self._lock:
            return {
                k: {"value": v, "namespace": self._scopes.get(k)}
                for k, v in self._data.items()
            }

    def restore_state(self, data: dict) -> int:
        """Inverse of :meth:`export_state`. Also accepts the legacy flat
        ``{key: value}`` export shape — those restore into the GLOBAL
        scope (namespace=None), never the currently-active one."""
        n = 0
        for k, v in (data or {}).items():
            if isinstance(v, dict) and "value" in v and "namespace" in v:
                out = self.set(k, v.get("value"), namespace=v.get("namespace"))
            else:
                out = self.set(k, v, namespace=None)
            # §5AS r2 (S2-m5): a refused `set` (the pad is full of notes) was counted as restored
            n += 0 if str(out).startswith("Error") else 1
        return n

    def list_all(self, namespace: Any = _UNSET, exclude=(), hide_namespaces=(),
                 hide_internal: bool = False) -> str:
        """Render the scratchpad. With no argument this is every entry
        (unchanged); pass ``namespace`` to render one scope only
        (``namespace=None`` → the global/free-chat scope). ``exclude``: keys
        left out (§4LB). ``hide_internal``: leave out the runtime's own
        bookkeeping keys (§4NW: the model read ``__current_project__`` as its
        current project — a pointer to a deleted one)."""
        with self._lock:
            # §5AS (G7): the listing obeyed no lifetime — it showed a note that
            # `get` then answered "not found" for (and deleted)
            self._drop_expired()
            if namespace is _UNSET:
                items = list(self._data.items())
            else:
                ns = str(namespace) if namespace else None
                items = [(k, v) for k, v in self._data.items()
                         if self._scopes.get(k) == ns]
            items = [(k, v) for k, v in items if k not in set(exclude or ())]
            if hide_internal:
                items = [(k, v) for k, v in items if not is_internal_key(k)]
            if hide_namespaces:
                _hide = set(hide_namespaces)
                items = [(k, v) for k, v in items if self._scopes.get(k) not in _hide]
            if not items:
                return "Scratchpad is empty."
            return "\n".join([f"{k}: {v}" for k, v in items])

    def clear(self):
        with self._lock:
            self._data.clear()
            self._timestamps.clear()
            self._scopes.clear()
            self._persist_clear()
        return "Scratchpad cleared."

    def delete(self, key: str) -> bool:
        """Remove a single entry. Returns True if the key existed."""
        with self._lock:
            if key in self._data:
                del self._data[key]
                self._timestamps.pop(key, None)
                self._scopes.pop(key, None)
                self._persist_delete(key)
                return True
        return False

    def count(self) -> int:
        with self._lock:
            return len(self._data)

    # ------------------------------------------------------------------ scopes

    def keys(self) -> list:
        """All live keys, oldest-touched first."""
        with self._lock:
            return list(self._data.keys())

    def namespace_of(self, key: str) -> Optional[str]:
        """Scope tag of ``key`` (None == global, or key unknown)."""
        with self._lock:
            return self._scopes.get(key)

    def namespaces(self) -> list:
        """Distinct NON-global scope tags currently in use."""
        with self._lock:
            seen = []
            for k in self._data:
                ns = self._scopes.get(k)
                if ns and ns not in seen:
                    seen.append(ns)
            return seen

    def keys_in_namespace(self, namespace: Optional[str]) -> list:
        """Keys tagged with ``namespace`` (None → the global scope)."""
        ns = str(namespace) if namespace else None
        with self._lock:
            return [k for k in self._data if self._scopes.get(k) == ns]

    def clear_namespace(self, namespace: Optional[str], protect=None) -> list:
        """Delete every entry tagged with ``namespace``; return the keys hit.

        ``protect`` is an iterable of keys to spare even inside the scope —
        used for entries a background job still owns (its result may land
        long after the scope that dispatched it was parked). Entries in OTHER
        scopes, and global (untagged) entries, are never touched.
        """
        ns = str(namespace) if namespace else None
        spared = set(protect or ())
        with self._lock:
            victims = [k for k in list(self._data.keys())
                       if self._scopes.get(k) == ns and k not in spared]
            for k in victims:
                del self._data[k]
                self._timestamps.pop(k, None)
                self._scopes.pop(k, None)
                self._persist_delete(k)
        return victims