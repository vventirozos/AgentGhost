import json
import re
import logging
import os
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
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


def _ns_name(namespace) -> str:
    """A scope tag as the hidden store keys it ("" == the global/free-chat scope)."""
    return str(namespace) if namespace else ""


def is_project_note(key, namespace) -> bool:
    """§5AT (delta m3): a note written inside a project — tagged with a scope that is not the runtime's, under a
    key that is not the runtime's. It has NO lifetime of its own: it lives until it is deleted, until its project
    is parked (it then lives in the project's snapshot) or until its project is deleted."""
    return bool(namespace) and not is_runtime_key(key, namespace)


def _is_sentinel(key) -> bool:
    k = str(key or "")
    return k.startswith("__") and k.endswith("__")


# one object per file (main.py makes the only one): a second one does not see the first one's writes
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

    Hidden notes (§5AT, D-M3)
    -------------------------
    ONE entry per key is shown. A note that a write TAGGED WITH ANOTHER SCOPE
    would replace (a project's stored note loaded over the free-chat note of
    the same key, a job's scribble on the owner's key) is kept, out of view,
    under (scope, key), and is shown again when the entry that hides it goes.
    The same table holds the project notes a full pad could not take. Every
    reader still addresses an entry by its bare key and sees one value.

    Which notes are whole (§5AT r2)
    -------------------------------
    A project's notes in the pad are either WHOLE (its stored snapshot was
    read into the pad, so the pad is the truth and the snapshot is not read
    again) or not (written while the snapshot could not be read: they are
    merged into it, pad first, when it is read).

    One operation of the pad is one SQLite transaction (``_batch``), and the
    table ``scratchpad_state`` is written in every one of them: which scopes
    are whole, and which of those the owner emptied. The file is therefore
    always the image of the pad after some operation. Triggers in the file
    set its ``touched`` mark at every change of a row, and only this code, at
    the end of its own transaction, takes the mark away: a mark found at the
    start means OTHER code wrote the file since (a rollback to a version that
    knows no state table — the triggers run for it all the same). Then nothing
    the state says is believed, no scope is whole, and the stored snapshots
    are merged under whatever rows are there.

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
        # layer when a project is activated/parked; None == free chat. In memory only.
        self.active_namespace: Optional[str] = None
        # §5AT (D-M3): (scope name, key) -> (value, hidden_at). Notes kept out of view; see the class docstring.
        self._parked: dict = {}
        # §5AT r2: the project scopes whose notes in the pad are WHOLE, and those of them whose last note the
        # owner / the model removed — the only case in which an empty snapshot may be stored over a project's
        # notes. Both are saved in the transaction of the change itself (`_commit`).
        self._loaded: set = set()
        self._emptied: set = set()
        self._saved_state = ("[]", "[]")
        self._rewrite = False           # a commit failed: the next one writes the whole pad, not only its change
        self._load_failed = False       # the file could not be read: it may hold notes this object knows nothing of
        self.max_entries = max_entries
        self.max_echo_chars = max_echo_chars
        self.persist_path = persist_path
        self.ttl = ttl
        self._lock = threading.RLock()
        self._ops: list = []
        self._depth = 0
        self._last_saved = True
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
                conn.execute("CREATE TABLE IF NOT EXISTS scratchpad_parked (namespace TEXT NOT NULL, "
                             "key TEXT NOT NULL, value TEXT, parked_at REAL, PRIMARY KEY (namespace, key))")
                conn.execute("CREATE TABLE IF NOT EXISTS scratchpad_state (id INTEGER PRIMARY KEY CHECK (id = 1), "
                             "loaded TEXT, emptied TEXT, touched INTEGER)")
                for what in ("INSERT", "UPDATE", "DELETE"):
                    conn.execute(f"CREATE TRIGGER IF NOT EXISTS scratchpad_touched_{what.lower()} AFTER {what} "
                                 "ON scratchpad BEGIN UPDATE scratchpad_state SET touched = 1; END")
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

    @staticmethod
    def _decode(value_json):
        try:
            return json.loads(value_json)
        except Exception:
            return value_json

    def _load_from_db(self):
        """Load non-expired entries from SQLite into memory."""
        if not self.persist_path:
            return
        now = time.time()
        try:
            with closing(sqlite3.connect(self.persist_path)) as conn:
                rows = conn.execute("SELECT key, value, accessed_at, namespace FROM scratchpad "
                                    "ORDER BY accessed_at ASC").fetchall()
                hidden = conn.execute("SELECT namespace, key, value, parked_at FROM scratchpad_parked").fetchall()
                state = conn.execute("SELECT loaded, emptied, touched FROM scratchpad_state").fetchone()
                ours = state is not None and state[2] == 0
                loaded, emptied = (set(json.loads(state[0])), set(json.loads(state[1]))) if ours else (set(), set())
        except Exception as e:
            self._load_failed = True
            logger.warning(f"Scratchpad DB load failed (its notes are not available until the next restart): {e}")
            return
        with self._batch():
            purged = []
            for key, value_json, accessed_at, namespace in rows:
                try:
                    at = float(accessed_at)
                except (TypeError, ValueError):
                    at = now
                namespace = namespace or None
                # Purge expired entries — §5AT (delta m3): never a project's note (`is_project_note`).
                # §4IC: a turn checkpoint belongs to ONE request, and no
                # request survives a process boot — whatever scope it was
                # written under (the pre-§4IC writes had none), it must not be
                # served to the next request's prompt. Purged at load.
                if ((now - at) > self.ttl and not is_project_note(key, namespace)) or TURN_CHECKPOINT_RE.match(
                        str(key or "")):
                    self._persist_delete(key)
                    purged.append(key)
                    continue
                self._data[key] = self._decode(value_json)
                # Seed timestamps from the persisted accessed_at so the
                # TTL check in get() can fire on entries loaded from disk.
                self._timestamps[key] = at
                self._scopes[key] = namespace
            dropped = []
            for ns, key, value_json, parked_at in hidden:
                name = _ns_name(ns)
                try:
                    at = float(parked_at)
                except (TypeError, ValueError):
                    at = now
                if key in self._data and _ns_name(self._scopes.get(key)) == name:
                    ok = False                                   # the scope's own note is shown: the newer one
                elif name:
                    # written by other code since: the stored snapshot is that project's truth, not a hidden row
                    ok = ours
                else:
                    # r3 (R3-N2): a hidden free-chat note is never dropped before its lifetime ends, whoever
                    # wrote the file since: hidden, or shown below when nothing covers it. One the owner deleted
                    # under the other code can come back: the accepted error, never a note lost
                    ok = (now - at) <= self.ttl
                if ok:
                    self._parked[(name, key)] = (self._decode(value_json), at)
                else:
                    self._op("DELETE FROM scratchpad_parked WHERE namespace = ? AND key = ?", (ns, key))
                    dropped.append(f"{name or 'free chat'}/{key}")
            if dropped:
                logger.warning("scratchpad: %d hidden note(s) were not taken over at load (the file was written "
                               "by other code since, or they are past their lifetime): %s",
                               len(dropped), ", ".join(dropped[:6]))
            have = {n["namespace"] for n in self.all_notes() if n["namespace"]}
            self._emptied = emptied
            self._loaded = loaded & (have | self._emptied)       # whole without a note: only an emptied one
            for key in purged:                       # what a purged entry was hiding is shown again
                self._show_parked(key)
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
            # the pad starts in free chat: a free-chat note must not stay behind a project's until a request moves it
            self.surface(None)

    # ------------------------------------------------------------ one operation, one transaction

    @contextmanager
    def _batch(self):
        """§5AT r2: every row change of ONE operation of the pad is committed together, when the outermost
        operation ends. (Before: a commit per row — a stop between two of them left a project's rows cleared
        and the record that the pad held its notes still set.)"""
        with self._lock:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0:
                    ops, self._ops = self._ops, []
                    self._last_saved = self._commit(ops) if ops or self._state_changed() else True

    #: several calls as ONE operation, for a caller outside this module (the workspace load)
    transaction = _batch

    def _state(self) -> tuple:
        return json.dumps(sorted(self._loaded)), json.dumps(sorted(self._emptied))

    def _state_changed(self) -> bool:
        return bool(self.persist_path) and self._state() != self._saved_state

    def _image(self) -> list:
        """The statements that write the whole pad, as it is in memory."""
        ops = [("DELETE FROM scratchpad", ()), ("DELETE FROM scratchpad_parked", ())]
        for k, v in self._data.items():
            at = self._timestamps.get(k) or time.time()
            ops.append((self._INSERT, (k, json.dumps(v, default=str), at, at, self._scopes.get(k))))
        for (n, k), (v, at) in self._parked.items():
            ops.append((self._INSERT_PARKED, (n, k, json.dumps(v, default=str), at)))
        return ops

    _INSERT = ("INSERT OR REPLACE INTO scratchpad (key, value, created_at, accessed_at, namespace) "
               "VALUES (?, ?, ?, ?, ?)")
    _INSERT_PARKED = "INSERT OR REPLACE INTO scratchpad_parked (namespace, key, value, parked_at) VALUES (?, ?, ?, ?)"

    def _op(self, sql: str, params: tuple = ()) -> None:
        if self.persist_path:
            self._ops.append((sql, params))

    def _commit(self, ops: list) -> bool:
        try:
            state = self._state()
            with closing(sqlite3.connect(self.persist_path)) as conn:
                for sql, params in (self._image() if self._rewrite else ops):
                    conn.execute(sql, params)
                conn.execute("INSERT OR REPLACE INTO scratchpad_state (id, loaded, emptied, touched) "
                             "VALUES (1, ?, ?, 0)", state)
                conn.commit()
            self._saved_state, self._rewrite = state, False
            return True
        except Exception as e:
            # WARNING, not debug: a full disk or a locked DB makes every
            # swarm result memory-only while `set()` keeps returning
            # "Stored:" — the loss only surfaced after the next restart.
            # The operator watches the live stream, so this must be visible
            # there the moment it starts happening.
            # The file is now behind the pad: the next commit writes all of it (never after a failed load —
            # the file may then hold notes that are not in memory)
            self._rewrite = not self._load_failed
            logger.warning(
                f"Scratchpad persist FAILED ({type(e).__name__}: {e}) — {len(ops)} change(s) are in memory "
                f"only until the next one that can be saved, and are lost if the process stops before"
            )
            return False

    # ------------------------------------------------------------ whole scopes

    def is_loaded(self, namespace) -> bool:
        """Are the notes the pad holds under ``namespace`` WHOLE — the project's truth, over which no stored
        snapshot is read? (The project layer asks; free chat and the runtime's scopes have no snapshot.)"""
        with self._lock:
            return _ns_name(namespace) in self._loaded

    def take_stored(self, namespace: str, stored: dict, skip=()) -> list:
        """The project's stored snapshot is read into the pad: its notes here are WHOLE from now on. A note the
        pad already holds for the project is newer than the snapshot's (m1) and stays; ``skip``: keys left out
        (a running job owns them). Returns the keys the full pad could not show — kept out of view. ONE
        transaction: a stop inside it leaves the project not whole, never whole with half of its notes."""
        ns, refused = str(namespace), []
        with self._batch():
            for k, v in stored.items():
                if k in skip or (ns, k) in self._parked or (k in self._data and self._scopes.get(k) == ns):
                    continue
                if str(self.set(k, v, namespace=ns)).startswith("Error"):
                    refused.append(k)
                    self.park(k, v, ns)
            self._loaded.add(ns)
        return refused

    def loaded_namespaces(self):
        with self._lock:
            return set(self._loaded)

    def was_emptied(self, namespace) -> bool:
        """Did the owner / the model delete the last note of this WHOLE scope?"""
        with self._lock:
            return _ns_name(namespace) in self._emptied

    def _note_emptied(self, namespace) -> None:
        ns = _ns_name(namespace)
        if (ns and ns in self._loaded and not any(n == ns for (n, _k) in self._parked)
                and not any(is_project_note(k, s) and s == ns for k, s in self._scopes.items())):
            self._emptied.add(ns)

    # ------------------------------------------------------------ hidden notes

    def _persist_park(self, ns: str, key: str, value: Any, at: float) -> None:
        self._op(self._INSERT_PARKED, (ns, key, json.dumps(value, default=str), at))

    def park(self, key: str, value: Any, namespace) -> None:
        """Keep a note of ``namespace`` out of view (a project note the full pad could not take)."""
        with self._batch():
            at = time.time()
            self._emptied.discard(_ns_name(namespace))
            self._parked[(_ns_name(namespace), key)] = (value, at)
            self._persist_park(_ns_name(namespace), key, value, at)

    def _drop_parked(self, namespace, key: str) -> bool:
        ns = _ns_name(namespace)
        if self._parked.pop((ns, key), None) is None:
            return False
        self._op("DELETE FROM scratchpad_parked WHERE namespace = ? AND key = ?", (ns, key))
        return True

    def parked_in_namespace(self, namespace) -> dict:
        """``{key: value}`` of the notes of ``namespace`` that are kept out of view (of free chat's, those
        within their lifetime)."""
        ns, now = _ns_name(namespace), time.time()
        with self._lock:
            return {k: v for (n, k), (v, at) in self._parked.items() if n == ns and (n or (now - at) <= self.ttl)}

    def parked_namespaces(self) -> list:
        with self._lock:
            return sorted({n for (n, _k) in self._parked if n})

    def _active(self) -> Optional[str]:
        return self.active_namespace if isinstance(self.active_namespace, str) and self.active_namespace else None

    def _show_parked(self, key: str) -> None:
        """``key`` has just left the view: show the note it was hiding — the active scope's, else free chat's.
        Another project's hidden note stays hidden. Caller holds the lock, inside a batch."""
        if key in self._data:
            return
        seen = []
        for ns in (self._active(), None):
            name = _ns_name(ns)
            if name in seen:
                continue
            seen.append(name)
            held = self._parked.get((name, key))
            if held is None:
                continue
            value, at = held
            if not name and (time.time() - at) > self.ttl:
                self._drop_parked(None, key)             # a free-chat note past its lifetime
                continue
            self._data[key] = value
            self._timestamps[key] = time.time()
            self._scopes[key] = ns or None
            self._persist_entry(key, value, ns or None)
            self._drop_parked(ns, key)
            return

    def _room_for_note(self) -> bool:
        return sum(1 for k in self._data if not is_runtime_key(k, self._scopes.get(k))) < self.max_entries

    def surface(self, namespace) -> list:
        """Show the hidden notes of ``namespace`` while there is room (the project layer calls it when a request
        starts in that scope — §5AT r2, m4: never inside a delete, so a slot the model frees is the model's
        for the rest of its request). A note of another scope shown under the same key is hidden in its place.
        Returns the keys that still could not be shown: the pad is full, or the key is the runtime's."""
        ns = str(namespace) if namespace else None
        name, left = _ns_name(ns), []
        with self._batch():
            for (n, k), (v, at) in list(self._parked.items()):
                if n != name:
                    continue
                if k in self._data:
                    cur = self._scopes.get(k)
                    if cur == ns:                        # this scope's own note is shown: the hidden copy is older
                        self._drop_parked(ns, k)
                        continue
                    if is_runtime_key(k, cur):
                        left.append(k)
                        continue
                elif not name and (time.time() - at) > self.ttl:
                    self._drop_parked(None, k)
                    continue
                elif not is_runtime_key(k, ns) and not self._room_for_note():
                    left.append(k)
                    continue
                if str(self.set(k, v, namespace=ns)).startswith("Error"):
                    left.append(k)
            if ns is not None:
                # a free-chat note hidden behind ANOTHER project's note (one kept in the pad because its
                # snapshot could not be stored): in this project the free-chat note is the one to show
                for (n, k), (v, _at) in list(self._parked.items()):
                    cur = self._scopes.get(k) if not n and k in self._data else None
                    if cur and cur != ns and not is_runtime_key(k, cur):
                        self.set(k, v, namespace=None)
        return left

    def _persist_entry(self, key: str, value: Any, namespace: Optional[str] = None) -> bool:
        """Queue the row for this operation's transaction. False: nothing was (or could be) saved — known at
        once only for a call that is an operation of its own; inside one, the operation's end tells
        (`_last_saved`)."""
        if not self.persist_path:
            return False
        now = time.time()
        with self._batch():
            self._op(self._INSERT, (key, json.dumps(value, default=str), now, now, namespace))
            top = self._depth == 1
        return self._last_saved if top else True

    def _persist_delete(self, key: str) -> None:
        self._op("DELETE FROM scratchpad WHERE key = ?", (key,))

    def _eviction_victim(self, spare=None):
        """§5AS (G2): the entry to drop when the scratchpad is over capacity: the OLDEST of the runtime's own keys
        (`is_runtime_key`), never a `__sentinel__`, never ``spare`` (the key being written), never a note of the
        owner. None when only the owner's notes and sentinels are left."""
        for k in self._data:  # oldest-first (OrderedDict)
            if k != spare and not _is_sentinel(k) and is_runtime_key(k, self._scopes.get(k)):
                return k
        return None

    def _expired(self, key, now: float) -> bool:
        # §5AT (delta m3): a project's note has no lifetime — a note 25 hours old disappeared from a project the
        # owner was still in, and the project's next snapshot recorded the loss
        if is_project_note(key, self._scopes.get(key)):
            return False
        ts = self._timestamps.get(key)
        return ts is not None and (now - ts) > self.ttl

    def _drop_expired(self) -> list:
        """Remove every entry past its lifetime (memory and disk); the keys removed. Caller holds the lock,
        inside a batch."""
        now = time.time()
        gone = [k for k in list(self._data) if self._expired(k, now)]
        for k in gone:
            del self._data[k]
            self._timestamps.pop(k, None)
            self._scopes.pop(k, None)
            self._persist_delete(k)
        for k in gone:
            self._show_parked(k)
        for (n, k), (_v, at) in list(self._parked.items()):
            if not n and (now - at) > self.ttl:          # a hidden free-chat note ages like a shown one
                self._drop_parked(None, k)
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

        §5AT r3 (R3-N1): a write inside a project is ALWAYS that project's note, also when only free chat has a
        note of that key: the free-chat one is hidden until the project is left. (r2 updated the free-chat note
        in place: every project that wrote `todo` wrote the same one.)
        """
        ns = self.active_namespace if namespace is _UNSET else namespace
        ns = str(ns) if ns else None
        with self._batch():
            _had = key in self._data
            if _had:
                _was = self._scopes.get(key)
                if _was != ns and not is_runtime_key(key, _was):
                    # §5AT (D-M3): a write of ANOTHER scope does not replace the owner's note of this key — the
                    # note is kept out of view and shown again when this entry goes (`_show_parked`)
                    _at = self._timestamps.get(key) or time.time()
                    self._parked[(_ns_name(_was), key)] = (self._data[key], _at)
                    self._persist_park(_ns_name(_was), key, self._data[key], _at)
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
            self._drop_parked(ns, key)          # this write replaces the scope's own hidden copy, if it had one
            self._emptied.discard(_ns_name(ns))
            _top = self._depth == 1
        if not _saved or (_top and not self._last_saved):
            logger.warning(f"Scratchpad persist FAILED for key '{key}' — the value is in memory only and will "
                           f"NOT survive a restart")
            # §4MD MINOR 3: the note is held for this session only — say so
            return (f"Stored: {key} = {self._echo(value)} — for THIS session only: it could not be "
                    f"saved to disk and will be lost at the next restart.")
        return f"Stored: {key} = {self._echo(value)}"

    def get(self, key: str, renew: bool = True) -> Optional[Any]:
        """``renew=False`` (§5AS G9: a probe's read): the value as it stands, and NOTHING is written — no
        new lifetime, no `accessed_at`, no change of order, and an expired note is not deleted by it."""
        with self._batch():
            if key in self._data:
                # TTL check (was missing — `_load_from_db` purged at init
                # but live entries past their TTL stayed in cache forever).
                _gone = self._expired(key, time.time())
                if not renew:
                    return None if _gone else self._data[key]
                if _gone:
                    del self._data[key]
                    self._timestamps.pop(key, None)
                    self._scopes.pop(key, None)
                    self._persist_delete(key)
                    self._show_parked(key)
                    return self._data.get(key)
                self._data.move_to_end(key)
                self._op("UPDATE scratchpad SET accessed_at = ? WHERE key = ?", (time.time(), key))
                # Refresh timestamp on access so the TTL behaves like a
                # sliding window (matches the persisted `accessed_at`).
                self._timestamps[key] = time.time()
                return self._data[key]
        return None

    def is_foreign(self, key: str) -> bool:
        """§5AT r2 (m5): is the entry shown under ``key`` a note of a project OTHER than the active one? Such a
        note is in the pad only until its project's snapshot can be stored; the model-facing views leave it
        out (`list_all(hide_internal=True)`, the scratchpad tool) — hidden, never deleted."""
        with self._lock:
            ns = self._scopes.get(key)
            return key in self._data and is_project_note(key, ns) and ns != self._active()

    def export_state(self) -> dict:
        """Lock-held snapshot for session export:
        ``{key: {"value": ..., "namespace": ...}}``. Session export used to
        read ``_data`` directly (racing concurrent mutation → RuntimeError
        mid-export) and dropped the namespace tags, so a later restore
        re-tagged every key into whatever namespace happened to be
        active. ONE entry per key: the notes kept out of view are not in it —
        a reader that must see every note uses :meth:`all_notes`."""
        with self._lock:
            return {
                k: {"value": v, "namespace": self._scopes.get(k)}
                for k, v in self._data.items()
            }

    def export_hidden(self) -> list:
        """§5AT: the notes kept out of view, ``[{"key", "value", "namespace"}]`` — beside `export_state`, whose
        shape (one entry per key) cannot hold them. A save that left them out lost, at the next load, the
        free-chat note a project's note of the same key was hiding."""
        with self._lock:
            return [{"key": k, "value": v, "namespace": n or None} for (n, k), (v, _at) in self._parked.items()]

    def all_notes(self) -> list:
        """§5AT r2 (R2-N4) — EVERY entry the pad holds, shown or hidden, of every scope:
        ``[{"key", "value", "namespace", "hidden"}]``. The one reader for code that must not miss a note (a
        forget read `export_state`, which shows one entry per key: the note hidden behind it kept the name)."""
        with self._lock:
            return ([{"key": k, "value": v, "namespace": self._scopes.get(k), "hidden": False}
                     for k, v in self._data.items()]
                    + [{"key": k, "value": v, "namespace": n or None, "hidden": True}
                       for (n, k), (v, _at) in self._parked.items()])

    def restore_hidden(self, entries) -> int:
        """Inverse of :meth:`export_hidden`: each entry is kept out of view again, or shown when nothing
        stands under its key. Never over a note its scope holds now (shown or hidden); malformed entries are
        left out; how many were taken."""
        n = 0
        for e in entries if isinstance(entries, list) else []:
            if not isinstance(e, dict) or not isinstance(e.get("key"), str) or "value" not in e:
                continue
            ns = e.get("namespace")
            if ns is not None and not isinstance(ns, str):
                continue
            with self._batch():
                if (_ns_name(ns), e["key"]) in self._parked or (
                        e["key"] in self._data and _ns_name(self._scopes.get(e["key"])) == _ns_name(ns)):
                    continue                             # the scope's own note of this key is the newer one
                self.park(e["key"], e["value"], ns)
                if self._room_for_note() and e["key"] not in self._data and not ns:
                    self._show_parked(e["key"])
            n += 1
        return n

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
        left out (§4LB). ``hide_internal``: the view the MODEL reads — without
        the runtime's own bookkeeping keys (§4NW: the model read
        ``__current_project__`` as its current project — a pointer to a
        deleted one) and (§5AT r2, m5) without the notes of a project other
        than the active one, which wait in the pad for their snapshot."""
        with self._batch():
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
                items = [(k, v) for k, v in items if not is_internal_key(k) and not self.is_foreign(k)]
            if hide_namespaces:
                _hide = set(hide_namespaces)
                items = [(k, v) for k, v in items if self._scopes.get(k) not in _hide]
            if not items:
                return "Scratchpad is empty."
            return "\n".join([f"{k}: {v}" for k, v in items])

    def clear(self):
        """Everything goes (the owner's /clear). A project whose notes were whole in the pad was emptied by
        the owner: that is recorded when it leaves the pad, as before."""
        with self._batch():
            self._data.clear()
            self._timestamps.clear()
            self._scopes.clear()
            self._parked.clear()
            self._emptied |= self._loaded
            self._op("DELETE FROM scratchpad")
            self._op("DELETE FROM scratchpad_parked")
        return "Scratchpad cleared."

    def clear_except(self, keep_namespaces) -> list:
        """§5AT (sweep m3): remove every entry, shown or hidden, whose scope is NOT one of ``keep_namespaces``
        (the global scope is never kept by this call); the keys removed. A workspace load uses it: it replaces
        the free-chat notes and the runtime's, and leaves the notes of the projects it does not touch."""
        keep = {_ns_name(n) for n in (keep_namespaces or ()) if n}
        with self._batch():
            gone = [k for k in self._data if _ns_name(self._scopes.get(k)) not in keep]
            for k in gone:
                del self._data[k]
                self._timestamps.pop(k, None)
                self._scopes.pop(k, None)
                self._persist_delete(k)
            for (n, k) in list(self._parked):
                if n not in keep:
                    self._drop_parked(n, k)
                    if k not in gone:
                        gone.append(k)
            self._loaded &= keep
            self._emptied &= keep
        return gone

    def delete(self, key: str) -> bool:
        """Remove a single entry. Returns True if the key existed.

        The active scope's note of that key goes first — shown, or not shown (§5AT, delta m1: the pad was full
        when its project was loaded; it is still that scope's note, deleted by its name like any other) — else
        the entry shown under the key. An entry of the RUNTIME (a job's scribble over the owner's note) is what
        the caller sees: that goes, not the owner's note behind it. The note it was hiding is shown again."""
        act = self._active()
        with self._batch():
            ns = self._scopes.get(key)
            if key in self._data and (ns == act or is_runtime_key(key, ns)
                                      or (_ns_name(act), key) not in self._parked):
                del self._data[key]
                self._timestamps.pop(key, None)
                self._scopes.pop(key, None)
                self._persist_delete(key)
                self._show_parked(key)
                self._note_emptied(ns)
                return True
            if self._drop_parked(act, key):
                self._note_emptied(act)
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

    def _clear_scope(self, ns: Optional[str], spared) -> list:
        victims = [k for k in list(self._data.keys())
                   if self._scopes.get(k) == ns and k not in spared]
        for k in victims:
            del self._data[k]
            self._timestamps.pop(k, None)
            self._scopes.pop(k, None)
            self._persist_delete(k)
        # §5AT: the scope's hidden notes go with it, and what its entries were hiding is shown again
        for (n, k) in list(self._parked):
            if n == _ns_name(ns) and k not in spared:
                self._drop_parked(ns, k)
                if k not in victims:
                    victims.append(k)
        for k in victims:
            self._show_parked(k)
        return victims

    def clear_namespace(self, namespace: Optional[str], protect=None) -> list:
        """Delete every entry tagged with ``namespace``; return the keys hit.

        ``protect`` is an iterable of keys to spare even inside the scope —
        used for entries a background job still owns (its result may land
        long after the scope that dispatched it was parked). Entries in OTHER
        scopes, and global (untagged) entries, are never touched.

        This is the owner's / the model's clear (the scratchpad tool): a whole
        project scope it empties was EMPTIED ON PURPOSE (`was_emptied`). The
        project layer, which removes a project's notes after storing them,
        uses :meth:`release_namespace`.
        """
        ns = str(namespace) if namespace else None
        with self._batch():
            victims = self._clear_scope(ns, set(protect or ()))
            self._note_emptied(ns)
        return victims

    def release_namespace(self, namespace: str, protect=None) -> list:
        """§5AT r2 (R2-N1): the project's notes leave the pad (its snapshot was stored, or it no longer
        exists): its rows, shown and hidden, and the pad's claim to hold the project's truth, in ONE
        transaction. Returns the keys removed."""
        ns = _ns_name(namespace)
        if not ns:
            return []
        with self._batch():
            victims = self._clear_scope(ns, set(protect or ()))
            self._loaded.discard(ns)
            self._emptied.discard(ns)
        return victims
