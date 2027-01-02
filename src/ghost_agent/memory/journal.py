import json
import logging
import re
import threading
import time
import os
import uuid
from pathlib import Path

logger = logging.getLogger("GhostAgent")

# How many times a journal item that failed on an upstream-transient
# error gets re-queued before it is dropped for good. Bounded so a
# permanently-broken item can't pin the drain loop forever.
JOURNAL_MAX_RETRIES = 2


class RetryableConsolidationError(Exception):
    """An upstream-transient failure (5xx / timeout / connection error)
    inside a journal-drain task, raised AFTER the in-client retries
    (worker-node failover + one 5xx retry) are exhausted and BEFORE any
    memory write happened. The drain loop catches this and re-queues the
    journal item (bounded by ``JOURNAL_MAX_RETRIES``) instead of losing
    the consolidation — the item was already popped, so an ordinary
    log-and-swallow made the drop permanent and invisible."""


#: §4WM (review F14): how many drains an item may TIME OUT in before it is
#: dropped. A timeout is a slow or busy model, not a bad item, so it has its
#: own cap and spends none of ``JOURNAL_MAX_RETRIES`` — with the shared cap of
#: 2, three slow drains (about three minutes) lost the owner's fact.
JOURNAL_MAX_TIMEOUTS = 10


class ConsolidationTimeout(RetryableConsolidationError):
    """The model call timed out (§4WM): the item is re-queued and counted
    under ``timeouts`` (cap ``JOURNAL_MAX_TIMEOUTS``), not under ``retries``."""


def is_timeout(exc: BaseException) -> bool:
    """Is this failure a TIMEOUT (by type anywhere in its cause chain, or by
    the words the LLM client re-raises it with)? A 5xx or a refused
    connection is transient but not a timeout."""
    import asyncio as _aio
    seen, e = set(), exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, (TimeoutError, _aio.TimeoutError)) or "timeout" in type(e).__name__.lower():
            return True
        e = e.__cause__ or e.__context__
    msg = str(exc).lower()
    return "timed out" in msg or "timeout" in msg


class ConsolidationNodeDown(RetryableConsolidationError):
    """Every worker node failed (consolidation review 2026-10-31): the item is
    kept WITHOUT spending a retry and the drain stops — the rest of the batch
    would fail the same way, and an outage of hours must not exhaust
    ``JOURNAL_MAX_RETRIES`` and drop the owner's facts."""


class ConsolidationDeferred(RetryableConsolidationError):
    """§5AZ: the background call was deferred — never sent, because a live
    request held the main server (which is the worker since §4ZR). Says
    nothing about the item or the worker: no counter moves, the drain ends."""


#: §4WM r1 (D10): how many times an item whose GATES raised is re-queued
#: (§4WM r2, E10: counted under the item's own ``gate_retries``, not ``retries``)
JOURNAL_MAX_GATE_RETRIES = 1


class ConsolidationGateError(Exception):
    """An exception inside the extractor's gates, after the model answered
    (§4WM r1, D10). What failed: any gate bug dropped the journal item for
    good ("extraction failed … dropped"), losing the owner's fact. The drain
    re-queues the item ONCE (it counts as a retry), then drops it. Not a
    `RetryableConsolidationError`: that path allows more attempts."""


# --- transient classification -------------------------------------------
# Phrases that only ever appear in a failure whose *cause* is upstream
# state (a restarted / busy / disconnected llama-server), i.e. re-running
# the identical request later can succeed. These exist because
# ``core.llm`` deliberately re-raises some upstream failures as PLAIN
# ``RuntimeError`` / ``Exception`` with an explanatory message instead of
# the original httpx type, so a type-only classifier called them
# definitive and the consolidation was dropped:
#   * llm.py `raise RuntimeError("Upstream returned an empty/non-JSON
#     response … the request did not complete.")` (post context-overflow
#     / upstream restart)
#   * "max retries exceeded": what other clients' retry loops say.
_TRANSIENT_MESSAGE_MARKERS = (
    "max retries exceeded",
    "the request did not complete",
    "upstream restart",
    "empty/non-json response",
    "timed out",
    "timeout",
    "connection reset",
    "connection refused",
    "connection aborted",
    "connection error",
    "server disconnected",
    "remote end closed",
    "broken pipe",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "internal server error",
    "server is busy",
    "slot unavailable",
)

# An HTTP status rendered INTO a message string. 5xx = retry, 4xx = never
# (the request was rejected on its own merits and will be rejected again).
_HTTP_5XX_IN_MESSAGE = re.compile(r"\bhttp[ /]?5\d\d\b|\b5\d\d\s+(?:server error|internal|bad gateway|service unavailable)\b")
_HTTP_4XX_IN_MESSAGE = re.compile(r"\bhttp[ /]?4\d\d\b")


def is_upstream_refusal(exc: BaseException) -> bool:
    """§5CG: the server answered with a 4xx that the same request gets again (not "too many", not a timeout)."""
    code = getattr(getattr(exc, "response", None), "status_code", None)
    if code is None:
        said = _HTTP_4XX_IN_MESSAGE.search(str(exc).lower())
        code = said.group(0)[-3:] if said else 0
    return 400 <= int(code) < 500 and int(code) not in (401, 403, 404, 408, 409, 425, 429)


def is_upstream_transient(exc: BaseException) -> bool:
    """True for failures worth re-running the same task against later:
    timeouts, connection-level errors, and HTTP 5xx. A 4xx or a parsing
    error would fail identically on retry, so it is NOT transient.

    Boundary (deliberately conservative — a too-broad classifier makes a
    permanently-broken item retry until ``JOURNAL_MAX_RETRIES`` burns out
    on every drain):

    1. TYPE first, and *definitively* so. ``ValueError`` (which
       ``json.JSONDecodeError`` subclasses), ``TypeError``, ``KeyError``,
       ``AttributeError``, ``IndexError`` are bugs or malformed payloads:
       always False, and short-circuited BEFORE any message matching so a
       decoder error whose text happens to contain "timeout" can't sneak
       through.
    2. httpx types keep their existing authoritative meaning: 5xx →
       transient, anything else (4xx included) → definitive, with no
       fall-through to the message heuristics.
    3. Builtin transport-ish types (``TimeoutError`` — which
       ``asyncio.TimeoutError`` aliases on 3.11+ — and ``ConnectionError``).
    4. ONLY THEN a message allow-list, for the plain
       ``RuntimeError``/``Exception`` values ``core.llm`` raises after it
       has exhausted its own retries.
    """
    if exc is None:
        return False

    # (1) Structurally definitive: parse / programming errors.
    if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError,
                        IndexError, NotImplementedError)):
        return False

    # (2) httpx — authoritative, never falls through to text matching.
    try:
        import httpx
    except Exception:  # pragma: no cover - httpx is a hard dep in prod
        httpx = None
    if httpx is not None:
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                return int(exc.response.status_code) >= 500
            except Exception:
                return False
        # TimeoutException subclasses TransportError in httpx, but name both:
        # the timeout case is the one the in-client retry loop does NOT cover.
        if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
            return True

    # (3) Builtin transport failures (asyncio.TimeoutError is TimeoutError).
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    # (4) Message allow-list for the re-raised-as-plain-Exception cases.
    try:
        msg = str(exc).lower()
    except Exception:
        return False
    if not msg:
        return False
    if _HTTP_4XX_IN_MESSAGE.search(msg):
        return False
    if _HTTP_5XX_IN_MESSAGE.search(msg):
        return True
    return any(m in msg for m in _TRANSIENT_MESSAGE_MARKERS)


def _redact_journal_data(data):
    """Best-effort redaction of secret-shaped strings in a journal entry
    before it hits disk. Tool-output dumps (e.g. an ``env`` listing, a DB
    URI) can carry secrets; the local journal is a softer target than the
    already-redacted trajectory corpus, so we run the same scrubber here.
    Never raises — redaction failure must not drop the journal entry."""
    try:
        from ..distill.redact import redact_text
    except Exception:
        return data

    def _walk(v):
        if isinstance(v, str):
            return redact_text(v)
        if isinstance(v, dict):
            return {k: _walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_walk(x) for x in v]
        return v

    try:
        return _walk(data)
    except Exception:
        return data


class MemoryJournal:
    """Crash-safe buffer of consolidations waiting for an idle window.

    TAKE / ACK lifecycle (2026-07-22)
    ---------------------------------
    ``pop_all()`` used to empty the on-disk queue in one atomic write and
    hand the items to the drain loop, which then spends up to 90 s of LLM
    time PER ITEM. ``asyncio.CancelledError`` is a ``BaseException``, so
    the drain's ``except Exception`` does not catch it and it has no
    ``finally`` — the documented deploy procedure (a plain ``kill``)
    landing mid-drain therefore destroyed up to ``max_capacity`` buffered
    facts and lessons, silently: the file was already ``[]``, so nothing
    on restart could tell that anything had been lost.

    The queue now hands work over in two steps:

    ``pop_all()``   copies the batch to an on-disk IN-FLIGHT staging file
                    (``memory_journal.inflight.json``) BEFORE clearing the
                    queue, then returns the items exactly as before —
                    signature and semantics unchanged, so the un-updated
                    drain in ``core.agent`` keeps working untouched.
    ``ack()``       clears (or partially clears) the staging file once the
                    caller has durably consumed the batch. Optional: a
                    caller that never acks still gets at-least-once
                    delivery, see below.
    ``recover_inflight()``
                    folds an orphaned staging batch back to the FRONT of
                    the queue. Runs automatically on construction and on
                    the first ``load()`` of the process, so recovery needs
                    no cooperation from any caller.

    Because the current drain cannot ack (it is owned by another module),
    the staging file is also ROTATED on the next ``pop_all()``: a fresh
    take implies the previous drain returned, since the drain is awaited
    serially. Net effect:

      * crash / cancel mid-drain  → items come back on next boot
        (at-least-once: an item whose consolidation had already been
        written may be re-consolidated once — the memory layer dedups
        facts, and re-doing a consolidation is cheap next to losing 50);
      * normal operation          → staging file is rotated away, no
        replay, no growth.

    A crash in the ~1 ms window between staging and clearing the queue
    would leave the item in BOTH files; recovery de-duplicates against the
    queue contents, so that window cannot double-deliver either.
    """

    def __init__(self, path: Path, max_capacity: int = 256):
        self.file_path = path / "memory_journal.json"
        self.inflight_path = path / "memory_journal.inflight.json"
        self.overflow_path = path / "memory_journal.overflow.json"
        # The drain runs ONLY in idle windows (each consolidation spends up to
        # ~90 s of LLM and must not compete with the user's live turn). Under
        # sustained back-to-back load with no idle gap the hot buffer fills.
        # Historically (cap 50) it then DROPPED the oldest items silently —
        # ~25 back-to-back turns lost buffered consolidations, and an ablation
        # driver (hundreds of turns, zero idle) lost far more (found 2026-07-23
        # in the B4 pilot). The hot cap is now larger AND overflow past it
        # SPILLS to `overflow_path` (drained oldest-first), never dropped.
        self.max_capacity = max_capacity
        self._lock = threading.RLock()
        self._recovered = False
        self._forgets: list = []         # §4YV: (number, edit) of this process's forgets
        self._forgets_made = 0
        self._said_after: dict = {}      # §5CG: a message's `qid` -> how many forgets had been made when it was queued
        if not self.file_path.exists():
            self._save([])
        self.purge_old_corrupt_sidecars()       # §5AS (G12)
        try:
            self.recover_inflight()
        except Exception as exc:
            # Never let a boot-time recovery problem take the agent down;
            # `load()` retries it (recover_inflight resets the flag).
            logger.warning("Journal in-flight recovery deferred: %s", exc)

    # ------------------------------------------------------------ storage

    def _atomic_write(self, target: Path, data) -> None:
        """Write ``data`` as JSON to ``target`` durably.

        ``os.replace`` is atomic w.r.t. the DIRECTORY entry, but without an
        fsync the temp file's CONTENT may still be in the page cache when
        the machine loses power — the rename then publishes a zero-length
        or torn file. The journal is small and written rarely (once per
        append / take), so the fsync is free in practice.
        """
        temp_path = target.with_suffix('.tmp')
        payload = json.dumps(data, indent=2)
        with open(temp_path, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_path, target)

    def _save(self, data):
        self._atomic_write(self.file_path, data)

    @staticmethod
    def _preserve_corrupt(path, label: str, exc="") -> list:
        """PRESERVE a corrupt file's raw bytes in a timestamped sidecar
        BEFORE any subsequent write destroys them, then report empty.
        If even the preserve fails, say so LOUDLY — silence here is the
        exact loss mode this mechanism exists to prevent."""
        try:
            sidecar = path.with_suffix(f".corrupt-{int(time.time())}.json")
            os.replace(path, sidecar)
            logger.warning(
                "%s was corrupt (%s); preserved to %s.",
                label, exc or "undecodable", sidecar.name,
            )
        except FileNotFoundError:
            pass
        except Exception as p_exc:
            logger.warning(
                "%s was corrupt (%s) and could NOT be preserved (%s: %s) — "
                "the bytes may be destroyed by the next write.",
                label, exc or "undecodable", type(p_exc).__name__, p_exc,
            )
        return []

    #: §5AS (G12): how long a `*.corrupt-<time>.json` sidecar is kept. It holds the raw bytes of a queue file that
    #: did not parse — the owner's messages among them — and nothing ever removed one: a forget cannot edit bytes
    #: that do not parse. The same 30 days the forgotten-episodes archive keeps.
    CORRUPT_RETENTION_DAYS = 30
    _CORRUPT_NAME = re.compile(r"^memory_journal(?:\.\w+)?\.corrupt-(\d+)\.json$")

    def purge_old_corrupt_sidecars(self, now: float = None) -> list:
        """Delete the corrupt-queue sidecars older than `CORRUPT_RETENTION_DAYS` (by the time in their name).
        Called at boot and by every forget (`edit_pending`). Returns the names removed; never raises."""
        removed = []
        cutoff = (time.time() if now is None else float(now)) - self.CORRUPT_RETENTION_DAYS * 86400
        try:
            for f in sorted(self.file_path.parent.iterdir()):
                m = self._CORRUPT_NAME.match(f.name)
                if not m or float(m.group(1)) >= cutoff or f.is_symlink() or not f.is_file():
                    continue
                try:
                    f.unlink()
                    removed.append(f.name)
                except OSError as exc:
                    logger.warning("corrupt queue sidecar %s could not be removed: %s", f.name, exc)
        except OSError:
            return removed
        if removed:
            logger.warning("removed %d corrupt queue sidecar(s) older than %d days: %s", len(removed),
                           self.CORRUPT_RETENTION_DAYS, ", ".join(removed[:5]))
        return removed

    def _quarantine_corrupt(self) -> list:
        """Corruption: PRESERVE the raw bytes in a timestamped sidecar
        BEFORE any subsequent _save() overwrites them, then start clean.
        Without this, a partial write silently discarded every queued
        smart_memory entry (the hippocampus work queue). Matches the FrontierTracker recovery policy."""
        return self._preserve_corrupt(self.file_path, "memory_journal.json")

    def load(self):
        with self._lock:
            # First load of the process folds any orphaned in-flight batch
            # (a drain killed mid-flight) back into the queue.
            self._maybe_recover_inflight()
            return self._read_queue()

    def pending_count(self) -> int:
        """Total items owed a consolidation = overflow (spilled past the hot
        cap) + the hot buffer. 'Is there work to drain?' checks MUST use this,
        NOT ``len(load())``: overflow is invisible to load() but still needs
        draining, so a burst that spilled — or a preemption that requeued to
        the overflow head — would otherwise sit undrained forever."""
        with self._lock:
            return len(self._read_overflow()) + len(self.load())

    def _read_queue(self):
        with self._lock:
            try:
                content = self.file_path.read_text()
            except FileNotFoundError:
                return []
            except UnicodeDecodeError:
                # Undecodable bytes are corruption, not disk sickness —
                # same preserve-and-restart path as bad JSON below.
                return self._quarantine_corrupt()
            # Any OTHER OSError (EIO, EACCES, disk full…) propagates:
            # treating a transient read failure as "empty journal" let the
            # next append() atomically overwrite the intact on-disk queue
            # with a single-entry list — silent data loss. Callers' append
            # wrappers log a warning (fail loud, never read a
            # failed read as an empty store).
            if not content.strip():
                return []
            try:
                data = json.loads(content)
                # A valid-JSON-but-wrong-TYPE file (dict/scalar) would break
                # append()/pop_all() (which expect a list). Treat as corrupt.
                if not isinstance(data, list):
                    raise ValueError(f"journal is a {type(data).__name__}, expected list")
                return data
            except Exception:
                return self._quarantine_corrupt()

    # ----------------------------------------------------- in-flight queue

    def _read_inflight(self) -> list:
        """Contents of the staging file, or [] when there is none.

        Corruption is quarantined like the queue's; a transient OSError
        propagates (same fail-loud rule — pretending the staging file is
        empty is exactly the silent-loss bug this mechanism exists to
        prevent)."""
        try:
            content = self.inflight_path.read_text()
        except FileNotFoundError:
            return []
        except UnicodeDecodeError as exc:
            # Undecodable bytes are corruption too — treating them as an
            # EMPTY staging file let recover_inflight unlink the batch with
            # no sidecar and no log (the exact silent loss TAKE/ACK exists
            # to prevent).
            return self._preserve_corrupt(
                self.inflight_path, "memory_journal.inflight.json", exc)
        if not content.strip():
            return []
        try:
            data = json.loads(content)
            if not isinstance(data, list):
                raise ValueError(
                    f"in-flight is a {type(data).__name__}, expected list")
            return data
        except Exception as exc:
            return self._preserve_corrupt(
                self.inflight_path, "memory_journal.inflight.json", exc)

    def _clear_inflight(self) -> None:
        try:
            self.inflight_path.unlink()
        except FileNotFoundError:
            pass
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not clear journal in-flight file: %s", exc)

    # ------------------------------------------------------ overflow spill
    # The logical queue is `overflow + hot` (oldest → newest). `load()` returns
    # only the hot buffer; overflow holds items spilled past the hot cap and is
    # invisible to load() but drained FIRST (oldest owed a consolidation → done
    # first). Nothing here ever drops an item — that is the whole point.

    def _read_overflow(self) -> list:
        """Contents of the overflow file (oldest-first), or []. Corruption is
        quarantined to a sidecar like the main queue's — never silently lost."""
        try:
            content = self.overflow_path.read_text()
        except FileNotFoundError:
            return []
        except UnicodeDecodeError as exc:
            # Same rule as the in-flight reader: undecodable = corrupt,
            # never "empty" (an empty read here both hid pending work from
            # pending_count() and let the next spill overwrite the bytes).
            return self._preserve_corrupt(
                self.overflow_path, "memory_journal.overflow.json", exc)
        if not content.strip():
            return []
        try:
            data = json.loads(content)
            if not isinstance(data, list):
                raise ValueError(
                    f"overflow is a {type(data).__name__}, expected list")
            return data
        except Exception as exc:
            return self._preserve_corrupt(
                self.overflow_path, "memory_journal.overflow.json", exc)

    def _clear_overflow(self) -> None:
        try:
            self.overflow_path.unlink()
        except FileNotFoundError:
            pass
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not clear journal overflow file: %s", exc)

    def _write_overflow(self, over: list) -> None:
        """Persist the overflow list (or clear the file when it drains empty).

        The overflow is intentionally UNBOUNDED: it holds items owed a
        consolidation that the idle-only drain hasn't reached yet, and losing
        them is the exact bug this file exists to prevent. Items are small text
        and any idle window drains the lot, so it stays tiny in practice; a
        genuinely runaway size means the agent has had no idle gap for a very
        long time, which the drain warnings surface on their own."""
        if over:
            self._atomic_write(self.overflow_path, over)
        else:
            self._clear_overflow()

    def _spill_to_overflow(self, items: list) -> None:
        """Append items to the TAIL of the overflow (newer than what is already
        spilled, older than the hot buffer)."""
        if items:
            self._write_overflow(self._read_overflow() + list(items))

    @staticmethod
    def _dedup_key(entry):
        """Canonical identity of a queue item for crash-recovery dedup.
        Volatile bookkeeping keys are EXCLUDED: the transient-retry path
        re-queues a copy with a mutated ``retries`` counter, so an
        exact-dump key treated the staged original and its requeued twin
        as two DIFFERENT items — a kill in that window folded both back
        in at recovery and the item was consolidated twice."""
        try:
            e = entry
            # `node_down` (§4SN): the worker-outage counter, mutated like retries
            # §4WM: the timeout counter too; §4WM r2 (E10): and the gate counter
            # §4WN (A6): and `committed` (the stages a retry skips) — the
            # requeued copy carries it, the staged original does not
            _volatile = ("retries", "conv_tries", "node_down", "timeouts", "gate_retries", "committed")
            if isinstance(entry, dict) and any(k in entry for k in _volatile):
                e = {k: v for k, v in entry.items() if k not in _volatile}
            return json.dumps(e, sort_keys=True)
        except Exception:
            return None

    def _prepend_overflow(self, items: list) -> int:
        """Put items at the HEAD of the overflow (logical front of the queue) —
        re-queued / recovered work owed a consolidation, so drained first.
        De-dups against what is already buffered (the ~1 ms crash window can
        leave an item in two files). Returns how many NEW items were folded."""
        if not items:
            return 0
        with self._lock:
            over = self._read_overflow()
            seen = set()
            for e in over + self._read_queue():
                key = self._dedup_key(e)
                if key is not None:
                    seen.add(key)
            fresh = []
            for e in items:
                key = self._dedup_key(e)
                if key is not None and key in seen:
                    continue
                fresh.append(e)
            if fresh:
                self._write_overflow(fresh + over)
            return len(fresh)

    def _maybe_recover_inflight(self) -> int:
        if self._recovered:
            return 0
        return self.recover_inflight()

    def recover_inflight(self) -> int:
        """Fold an orphaned in-flight batch back into the FRONT of the
        queue and clear the staging file. Returns how many items came
        back. Idempotent, and automatic (construction + first ``load()``),
        so a restart after a mid-drain kill loses nothing."""
        with self._lock:
            self._recovered = True  # set first: _read_queue() calls back in
            try:
                staged = self._read_inflight()
                if not staged:
                    self._clear_inflight()
                    return 0
                queue = self._read_queue()
                # De-dup against the queue: a crash in the window between
                # staging and clearing leaves an item in BOTH files.
                seen = set()
                for entry in queue:
                    key = self._dedup_key(entry)
                    if key is not None:
                        seen.add(key)
                fresh = []
                for entry in staged:
                    key = self._dedup_key(entry)
                    if key is not None and key in seen:
                        continue
                    fresh.append(entry)
                # A recovered batch is the OLDEST work (a drain takes
                # oldest-first) and can exceed the hot cap, so it folds to the
                # overflow HEAD — never the capped hot queue, whose old merge
                # dropped the surplus. `_prepend_overflow` de-dups again against
                # both files, so this is safe alongside the `seen` set above.
                if fresh:
                    self._prepend_overflow(fresh)
                self._clear_inflight()
                # INFO not WARNING: the journal is lossless-by-design and this
                # recovery fires on EVERY restart — expected/routine, so it
                # belongs in the durable log, not flashing 🔶 on the operator's
                # pretty stream each deploy.
                logger.info(
                    "Recovered %d in-flight journal item(s) from an "
                    "interrupted drain (%d already back in the queue).",
                    len(fresh), len(staged) - len(fresh),
                )
                return len(fresh)
            except Exception:
                # Let the next load() try again rather than skipping
                # recovery for the whole process lifetime.
                self._recovered = False
                raise

    def ack(self, items: list = None) -> None:
        """Confirm that a batch handed out by ``pop_all``/``drain`` has
        been durably consumed, so it will NOT be replayed on restart.

        ``ack()`` clears the whole staging batch. ``ack(items)`` clears
        only those entries (partial ack for a drain that processes item by
        item). Callers that never ack still get at-least-once delivery —
        the batch is rotated away by the next take.

        Count-aware (2026-07-29): keys are pure content, and ``append``
        does not de-duplicate, so a batch can stage byte-identical twins
        under ONE key. A set-based partial ack removed BOTH staged twins
        when the first was consumed — the second twin then ran its ~90 s
        consolidation with no staging record, and a kill in that window
        lost it permanently (the exact loss mode this lifecycle exists to
        prevent). Each acked occurrence now removes exactly ONE staged
        occurrence of its key."""
        with self._lock:
            if items is None:
                self._clear_inflight()
                return
            staged = self._read_inflight()
            if not staged:
                return
            done: dict = {}
            for entry in items or []:
                key = self._dedup_key(entry)
                if key is not None:
                    done[key] = done.get(key, 0) + 1
            remaining = []
            for entry in staged:
                key = self._dedup_key(entry)
                if key is not None and done.get(key, 0) > 0:
                    done[key] -= 1
                    continue
                remaining.append(entry)
            if remaining:
                self._atomic_write(self.inflight_path, remaining)
            else:
                self._clear_inflight()

    # (§4WM: the `commit = ack` alias had no caller in src/, scripts/ or tests/ — removed.)

    def inflight(self) -> list:
        """Items currently handed out but not yet acked (diagnostics)."""
        with self._lock:
            return self._read_inflight()

    # ------------------------------------------------------------- public

    def append(self, item_type: str, data: dict):
        data = _redact_journal_data(data)
        with self._lock:
            journal = self.load()
            # WHEN it was said (§4KZ): a re-queued older item must not
            # overwrite a newer fact when it is finally consolidated
            import time as _t
            qid = uuid.uuid4().hex          # §5CG: which message it is, whatever a forget cuts out of it
            if self._forgets_made:
                self._said_after[qid] = self._forgets_made
            journal.append({"type": item_type, "data": data, "ts": _t.time(), "qid": qid})
            if len(journal) > self.max_capacity:
                # Was silently DROPPING the oldest until 2026-07-23 (~25
                # back-to-back turns overflowed the old cap of 50 before the
                # idle-only drain ever ran; a B4 ablation driver lost far
                # more). Now the oldest surplus SPILLS to the overflow file —
                # drained oldest-first on the next idle window — so a busy
                # agent defers consolidation but never loses it.
                surplus = len(journal) - self.max_capacity
                spill, journal = journal[:surplus], journal[-self.max_capacity:]
                self._spill_to_overflow(spill)
                logger.info(
                    "Memory journal hot buffer full (capacity %d): spilled %d "
                    "oldest item(s) to the overflow file; the drain will consume "
                    "them on the next idle window (nothing is lost).",
                    self.max_capacity, surplus,
                )
            self._save(journal)

    def waiting(self) -> list:
        """Everything still to be read, oldest first, left where it is (§5CG: is a conversation ready?); also what a drain
        left staged and could not put back."""
        with self._lock:
            over, hot = self._read_overflow(), self.load()
            return self._left_staged(over + hot) + over + hot

    def _left_staged(self, queue: list) -> list:
        """The staged items that do not wait in ``queue`` too, each as often as it is missing there."""
        here: dict = {}
        for it in queue:
            here[self._dedup_key(it)] = here.get(self._dedup_key(it), 0) + 1
        left = []
        for it in self._read_inflight():
            if here.get(self._dedup_key(it), 0) > 0:
                here[self._dedup_key(it)] -= 1
            else:
                left.append(it)
        return left

    def take_ready(self, split):
        """§5CG: ``split(items) -> (ready, waiting)`` over the whole queue: the waiting items stay where they are and
        ``ready`` comes back as ``split`` made it: lists of items. Those are staged like a drained batch, so a stop at
        any point loses nothing and doubles nothing: no item moves between the two files, and a start takes out of the
        staged ones what still waits. What an earlier drain left staged (its disk was full) goes first."""
        with self._lock:
            over, hot = self._read_overflow(), self.load()
            left = self._left_staged(over + hot)
            if left:
                over = left + over
                self._write_overflow(over)
            ready, _waiting = split(over + hot)
            if not ready:
                return []
            taken = {id(it) for group in ready for it in group}
            self._atomic_write(self.inflight_path, [it for group in ready for it in group])
            self._write_overflow([it for it in over if id(it) not in taken])
            self._save([it for it in hot if id(it) not in taken])
            return ready

    def drop_conversation(self, keys) -> int:
        """§5CG: a conversation the owner deleted is not read afterwards; how many of its messages waited. What is said
        under the same key later is newer than this forget, and stays."""
        from .conversation_notes import CONV_CHARS, _conv
        keys = {str(k)[:CONV_CHARS] for k in keys if k}
        return self.edit_pending(lambda it: (None, True) if _conv(it) in keys else (it, False)) if keys else 0

    def _take_all(self) -> list:
        """Shared body of pop_all/drain: stage the batch as in-flight,
        clear the queue, return the items. The batch is the WHOLE logical
        queue — overflow (oldest, spilled past the hot cap) then hot — so a
        drain consolidates everything owed, oldest-first."""
        with self._lock:
            hot = self.load()
            overflow = self._read_overflow()
            journal = overflow + hot
            if not journal:
                # Nothing to take → the previous batch (if any) is done.
                self._clear_inflight()
                return journal
            try:
                # Stage BEFORE clearing. Rotating the file here is also the
                # implicit ack of the previous batch: the drain is awaited
                # serially, so a fresh take means the last one returned.
                self._atomic_write(self.inflight_path, journal)
            except Exception as exc:
                # Staging is an availability win, not a precondition — do
                # not block the drain on it, but say so loudly.
                logger.warning(
                    "Journal in-flight staging failed (%s); this batch of %d "
                    "is not crash-recoverable.", exc, len(journal),
                )
            self._save([])
            self._clear_overflow()
            return journal

    def pop_all(self):
        return self._take_all()

    def edit_pending(self, edit) -> int:
        """§4YV: ``edit(item) -> (item or None, changed)`` over everything still waiting: the hot buffer, the overflow
        and the batch a drain has taken. None drops the item. The drain holds that batch in memory, so the edit is
        kept: `after_forgets` applies it to each item before it is read, and to what comes back. Returns how many
        changed."""
        self.purge_old_corrupt_sidecars()       # §5AS (G12)
        with self._lock:
            hot, over, staged = self.load(), self._read_overflow(), self._read_inflight()
            seen = set()                # a re-queued item also stands in the staging file: one message, not two
            for items, save in ((over, self._write_overflow), (hot, self._save),
                                (staged, lambda left: self._atomic_write(self.inflight_path, left))):
                done = [edit(it) for it in items]
                hits = [self._dedup_key(it) for it, (_left, changed) in zip(items, done) if changed]
                if hits:
                    save([it for it, _c in done if it is not None])
                    seen.update(hits)
            self._forgets_made += 1
            self._forgets = [*self._forgets, (self._forgets_made, edit)]     # all: a bulk forget makes one per entry
            return len(seen)

    def after_forgets(self, item):
        """``item`` as the forgets made since it was said leave it; None when nothing of it is left."""
        with self._lock:
            forgets = list(self._forgets)
            # §5CG: by the order of things, not by the clock, which may be set back. What this process did not queue
            # itself is older than all its forgets.
            before = self._said_after.get(item.get("qid"), 0) if isinstance(item, dict) else 0
        for number, edit in forgets:
            if item is not None and number > before:
                item = edit(item)[0]
        # §5BI: the sentence a deleted profile value came from; asked of the disk, so it holds after a restart too
        from .origins import strip_item
        return strip_item(self.file_path.parent, item) if isinstance(item, dict) else item

    def push_front(self, items: list):
        """Return ``items`` to the FRONT of the logical queue — the drain
        requeues work it could not finish (the user came back, or a transient
        consolidation failure needs a retry). They fold to the overflow HEAD,
        so the next drain takes them FIRST. Lossless: unlike the old
        capacity-bounded merge (which dropped the surplus), nothing is ever
        discarded — the overflow file absorbs any amount."""
        items = [it for it in map(self.after_forgets, items or []) if it is not None]
        if not items:
            return
        with self._lock:
            self._prepend_overflow(items)

    def drain(self) -> list:
        """Atomically return and clear all journal entries.

        Used by the dream consolidator to take ownership of the journal
        contents in a single critical section. Equivalent to `pop_all`
        (same in-flight staging / ack lifecycle) but named to make the
        lifecycle (drain → consolidate → discard) explicit at the call
        site.
        """
        return self._take_all()
