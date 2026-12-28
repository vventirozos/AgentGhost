"""§4MN: verified, paired snapshots of the agent's stores.

There was no backup of any kind: no Time Machine destination, no scheduled
copy — only the copies repair scripts make before they run, and those copied
`chroma.sqlite3` WITHOUT its HNSW segment folder, which cannot be restored
(reproduced: "Error finding id"). A snapshot here is:

* **complete for the stores that must agree** — every SQLite database through
  the online-backup API (consistent even while the agent writes), the chroma
  segment folders WITH `chroma.sqlite3`, and the JSON/JSONL stores;
* **verified before it counts** — written to `<name>.partial/`, then every
  database passes `integrity_check`, chroma opens from the copy and finds its
  own vectors; only then is it renamed to `<name>/` (an unverified snapshot
  is never left looking complete);
* **bounded** — the newest ``KEEP`` complete snapshots are kept.

Operator decision (2026-10-08): local only for now (`system/backups/`); an
off-disk destination is a later choice — `take_snapshot(dest_root=...)`.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import sqlite3
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("GhostAgent")

KEEP = 7
#: regenerable or not the agent's state — left out of every snapshot.
#: `head_saves` holds llama-server KV-cache slot files (~6 GB each): a cache,
#: not a store — 18 of a 23 GB backups folder on 2026-10-27. `scratch_trash`
#: holds MODEL-written sandbox files kept 7 days with their modes (§4NY): one
#: chmod 000 file there failed every snapshot for a week (review r6)
_SKIP_DIRS = {"eval", "bench", "tokenizer", "llm_recordings", "backups", "head_saves",
              "scratch_trash", "project_trash", "__pycache__"}   # §4SU: swept project files
_SKIP_FILES = {"ghost-agent.log", "ghost-agent.log.1"}
_SQLITE_SUFFIXES = (".db", ".sqlite3")


def _is_repair_copy(name: str) -> bool:
    """A repair script's copy or a crash product — never a live store. r2:
    a bare "removed" also matched the live `profile_removed.jsonl`; the
    repair artifacts are `*.removed-4mi.jsonl` / `*_removed`."""
    n = name.lower()
    # §5AS r2: + what `restore_memory` leaves beside the live folder (`memory.broken-<time>`, a
    # `memory.restoring-…` staging folder) — each was copied into every later snapshot
    return (n.endswith((".bak", ".tmp", ".lock")) or ".pre-" in n or ".bak-" in n or ".removed-" in n
            or ".broken-" in n or ".restoring-" in n
            or n.endswith("_removed") or ".corrupt" in n or n.endswith(("-wal", "-shm", "-journal")))


#: the sandbox (project files, generated images) is snapshotted too — a
#: restored `projects.db` without its folders is inconsistent (r2) — minus
#: any single file bigger than this (a downloaded model, a dataset)
SANDBOX_FILE_MAX = 50 << 20
#: §5AZ (owner's decision): hidden project files are copied (`.git`, `.env`); every name starting with "." was left
#: out before. Left out by name: installed packages and caches, which are made again (the browser profile among them
#: — it holds cookies), and the agent's own temp folder.
_SANDBOX_CACHES = {"node_modules", ".venv", "__pycache__", ".cache", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                   ".ipynb_checkpoints", ".browser_profile", ".tox", ".nox", ".npm", ".ghost_tmp", ".DS_Store"}
#: §5AZ r2: an unfinished copy nobody holds is removed when it is older than this
PARTIAL_STALE_S = 3600
#: rows of ``skipped`` a manifest lists at most (their number is always whole)
SKIPPED_LISTED = 200


def _sqlite_backup(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as s, sqlite3.connect(dst) as d:
        s.backup(d)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_sandbox(sandbox: Path, out: Path, skipped: Optional[list] = None, caches: Optional[list] = None) -> list:
    """The sandbox is MODEL-WRITABLE: copied with `copytree_nofollow`
    (every entry opened O_NOFOLLOW relative to its parent fd — a planted
    link can never pull a host file into the snapshot), skipping caches and
    any file over `SANDBOX_FILE_MAX`. ``skipped`` receives ``{"path",
    "reason"}`` for everything that is not in the copy, ``caches`` the cache
    folders left out on purpose (§5AZ: the copy said "verified" and named none)."""
    skipped = [] if skipped is None else skipped
    caches = [] if caches is None else caches

    if not sandbox.is_dir():
        return []
    from ..tools.file_system import copytree_nofollow
    real = os.path.realpath(str(sandbox))      # the copy names its entries by the resolved path

    def _rel(p) -> str:
        return "sandbox/" + os.path.relpath(str(p), real)

    def _ignore(dirpath, names):
        skip = {n for n in names if n in _SANDBOX_CACHES}
        caches.extend(_rel(os.path.join(dirpath, n)) for n in sorted(skip))
        return skip
    try:
        lines = copytree_nofollow(sandbox, out, sandbox, ignore=_ignore, dirs_exist_ok=True,
                                  max_file_bytes=SANDBOX_FILE_MAX) or []
    except Exception as e:  # noqa: BLE001 — §5AZ r2: the project files never cost the backup of the stores
        if getattr(e, "errno", None) in (errno.ENOSPC, errno.EROFS, errno.EDQUOT):
            raise
        lines = []
        skipped.append({"path": "sandbox", "reason": f"the copy of the project files ended early: "
                                                     f"{type(e).__name__}: {e}"})
    for line in lines:
        path, _sep, why = str(line).rpartition(": ")
        skipped.append({"path": _rel(path), "reason": why})
    manifest = []
    # §5AZ r2: our own copy, read by directory handle: a path over 1024 bytes has no name to stat
    for root, _dirs, names, fd in (os.fwalk(out) if out.is_dir() else ()):
        for n in names:
            try:
                st = os.stat(n, dir_fd=fd, follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                manifest.append({"path": "sandbox/" + os.path.relpath(os.path.join(root, n), out),
                                 "bytes": st.st_size})
    return manifest


def _store_files(system: Path) -> list:
    """The files of `system/` a snapshot copies, relative to it."""
    files = []
    for root, dirs, names in os.walk(system):
        rel_root = Path(root).relative_to(system)
        dirs[:] = sorted(d for d in dirs if not (rel_root == Path(".") and d in _SKIP_DIRS)
                         and not _is_repair_copy(d) and not d.startswith("."))
        for n in sorted(names):
            if (rel_root == Path(".") and n in _SKIP_FILES) or _is_repair_copy(n) or n.startswith("."):
                continue
            files.append(rel_root / n)
    return files


def _bytes_of_stores(home: Path) -> int:
    """§5AZ r2: what the stores in a snapshot of ``home`` take, about."""
    total, system = 0, Path(home) / "system"
    for rel in _store_files(system):
        try:
            total += os.lstat(system / rel).st_size
        except OSError:
            continue
    return total


def _bytes_of_projects(home: Path) -> int:
    """§5AZ r2: what the project files in a snapshot of ``home`` take, about."""
    total, sandbox = 0, Path(home) / "sandbox"
    for _root, dirs, names, fd in (os.fwalk(sandbox) if sandbox.is_dir() else ()):
        dirs[:] = [d for d in dirs if d not in _SANDBOX_CACHES]
        for n in names:
            try:
                st = os.stat(n, dir_fd=fd, follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_size <= SANDBOX_FILE_MAX and n not in _SANDBOX_CACHES:
                total += st.st_size
    return total


def _no_room(home: Path, dest_root: Path) -> list:
    """§5AZ r2: a problem when the disk cannot hold the copy of the stores (it was written until the disk was full).
    The project files are judged by themselves, after the stores: they never cost the stores their backup (r3)."""
    at = Path(dest_root)
    while not at.exists() and at != at.parent:
        at = at.parent
    need, free = _bytes_of_stores(home), shutil.disk_usage(at).free
    if free >= need:
        return []
    return [f"not enough free disk space: the copy needs about {need / 1e9:.1f} GB, {free / 1e9:.1f} GB are free"]


def _copy_tree(system: Path, out: Path) -> list:
    """Copy `system/` into `out/` — SQLite through the backup API, chroma
    segment folders after their `chroma.sqlite3` — and return the manifest."""
    manifest = []
    files = _store_files(system)
    # databases FIRST, then everything else: a chroma segment file copied
    # after its sqlite is at least as new as it (an older segment than its
    # sqlite is what made the repair backups unrestorable)
    files.sort(key=lambda r: (0 if r.suffix in _SQLITE_SUFFIXES else 1, str(r)))
    for rel in files:
        src, dst = system / rel, out / rel
        try:
            if src.is_symlink() or not src.is_file():
                continue
            if src.suffix in _SQLITE_SUFFIXES:
                _sqlite_backup(src, dst)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            manifest.append({"path": str(rel), "bytes": dst.stat().st_size, "sha256": _sha256(dst)})
        except FileNotFoundError:
            continue                        # a store rotated away while we walked
    return manifest


# ── §5AS (V3): what a snapshot's stores HOLD ────────────────────────────────
#
# A snapshot was "verified" when its databases passed `integrity_check` and chroma found its own vectors. An
# EMPTIED store passes both: a 0-byte `knowledge_graph.db` is a sound database, a missing `chroma.sqlite3` was not
# looked at, an empty collection returned no problems. Seven such snapshots, one a day, pushed the last good copy
# out (KEEP = 7), and `restore_memory` accepted any of them. A snapshot now counts its stores, is refused when one
# that is known to have held rows is empty or missing, and writes the counts into its manifest.

def _sql_count(db: Path, sql: str) -> Optional[int]:
    """Rows by ``sql`` in the copy ``db``; None when the file is missing, empty or does not answer."""
    from contextlib import closing
    try:
        if not db.is_file() or db.stat().st_size == 0:
            return None
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as c:
            return int(c.execute(sql).fetchone()[0] or 0)
    except (sqlite3.Error, OSError, TypeError, ValueError):
        return None


def store_counts_of(memory: Path) -> dict:
    """``{store: rows}`` of a memory folder ON DISK (a snapshot's copy), under `store_watch`'s names. None: the
    store's file is missing, zero-length or unreadable. Read with plain SQLite — nothing is opened for writing."""
    memory = Path(memory)
    out = {
        "graph": _sql_count(memory / "knowledge_graph.db", "SELECT COUNT(*) FROM triplets WHERE valid_until IS NULL"),
        "episodes": _sql_count(memory / "episodic_memory.db", "SELECT COUNT(*) FROM episodes"),
        "fact ledger": _sql_count(memory / "fact_ledger.db", "SELECT COUNT(*) FROM ledger"),
        "vector": _sql_count(memory / "chroma.sqlite3", "SELECT COUNT(*) FROM embeddings"),
    }
    try:
        data = json.loads((memory / "user_profile.json").read_text(encoding="utf-8"))
        n = sum(len(sub) for sub in data.values() if isinstance(sub, dict)) if isinstance(data, dict) else None
        # the seeded skeleton (`root.name = User`) is not a stored fact — as `store_watch.store_counts`
        out["profile"] = None if n is None else (0 if n <= 1 else n)
    except (OSError, ValueError, AttributeError):
        out["profile"] = None
    return out


def _manifest_of(snap: Path) -> dict:
    try:
        data = json.loads((Path(snap) / "MANIFEST.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def last_snapshot_counts(dest_root: Path) -> dict:
    """``{store: (rows, taken_at)}`` from the newest complete snapshot's manifest ({} when there is none, or it
    predates the counts)."""
    last = latest_snapshot(Path(dest_root))
    man = _manifest_of(last) if last is not None else {}
    stores = man.get("stores")
    if not isinstance(stores, dict):
        return {}
    try:
        at = float(man.get("taken_at") or 0.0)
    except (TypeError, ValueError):
        at = 0.0
    return {k: (int(v), at) for k, v in stores.items() if isinstance(v, int) and not isinstance(v, bool)}


def emptied_stores(counts: dict, system: Path, dest_root: Path, place: str = "this copy") -> list:
    """Problems for a snapshot whose ``counts`` hold an empty or missing store that is KNOWN to have held rows.
    The baseline: the store-size record (`store_watch`, which keeps the old size while it alarms) and the last
    snapshot's own counts — the second for the case the record went with the stores (a wiped memory folder). A
    fresh install has neither, and its empty stores are fine. The operator's `--accept-empty <store>` ends the
    refusal: it drops the record and is newer than the last snapshot."""
    from . import store_watch
    mem = Path(system) / "memory"
    try:
        known = store_watch.known_sizes(mem)
    except Exception:  # noqa: BLE001
        known = {}
    try:
        before = last_snapshot_counts(dest_root)
    except Exception:  # noqa: BLE001
        before = {}
    out = []
    for name, n in sorted((counts or {}).items()):
        if n is not None and int(n) > 0:
            continue
        was, where = known.get(name, (0, 0.0))[0], "the store-size record"
        if was < store_watch.ALARM_FROM:
            b_n, b_at = before.get(name, (0, 0.0))
            if b_n >= store_watch.ALARM_FROM and b_at > store_watch.accepted_at(mem, name):
                was, where = b_n, "the last snapshot"
        if was >= store_watch.ALARM_FROM:
            state = "is MISSING or unreadable" if n is None else "is EMPTY"
            out.append(f"the {name} store {state} in {place} but held {was} ({where}) — restore it with "
                       f"scripts/snapshot_stores.py --restore <snapshot>, or accept the loss with "
                       f"--accept-empty {name!r}")
    return out


def refusal_before_copy(home: Path, dest_root: Optional[Path] = None) -> list:
    """§5AS r2 (S2-m1): `emptied_stores` for the LIVE files, before anything is copied. The check ran on the
    finished copy only: while a store stood empty, every idle pass copied and verified the whole tree (minutes,
    the vector writers paused) and then threw it away. The copy is still checked afterwards."""
    system = Path(home) / "system"
    dest_root = Path(dest_root) if dest_root else system / "backups"
    out = []
    for check in (lambda: emptied_stores(store_counts_of(system / "memory"), system, dest_root,
                                         place="the live folder"),
                  lambda: _no_room(home, dest_root)):
        try:
            out += check()
        except Exception as e:  # noqa: BLE001 — the copy's own check decides then
            logger.debug("snapshot pre-check skipped: %s", e)
    return out


def verify_snapshot(snap: Path) -> list:
    """Problems found restoring ``snap`` ([] = sound): every database passes
    `integrity_check`; chroma opens from the copy and each sampled vector
    finds itself."""
    problems = []
    found = []
    for root, dirs, names in os.walk(snap):
        # review r4: the sandbox is MODEL-WRITABLE — a text file named
        # `notes.db` (or a project db half-written while copied) refused
        # every snapshot of the stores; sandbox files are copied, not judged
        # (§5AZ r2: nor listed: a path too long to name raised)
        if Path(root) == Path(snap):
            dirs[:] = [d for d in dirs if d != "sandbox"]
        found += [Path(root) / n for n in names]
    for db in sorted(found):
        if db.suffix in _SQLITE_SUFFIXES and db.is_file():
            try:
                with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
                    r = c.execute("PRAGMA integrity_check").fetchone()[0]
                if r != "ok":
                    problems.append(f"{db.relative_to(snap)}: integrity {r}")
            except sqlite3.Error as e:
                problems.append(f"{db.relative_to(snap)}: {e}")
    chroma = snap / "memory" / "chroma.sqlite3"
    if chroma.exists():
        problems += _verify_chroma(chroma.parent)
    return problems


def _verify_chroma(memory_copy: Path) -> list:
    """Open the copied chroma store (a scratch copy of it — opening may
    write) and check that sampled vectors find themselves."""
    import tempfile
    try:
        import chromadb
        from chromadb.config import Settings
    except Exception as e:  # noqa: BLE001
        return [f"chroma: cannot import ({e})"]
    with tempfile.TemporaryDirectory(prefix="ghost-snapverify-") as td:
        tmp = Path(td)
        shutil.copy2(memory_copy / "chroma.sqlite3", tmp / "chroma.sqlite3")
        for seg in memory_copy.iterdir():
            if seg.is_dir() and len(seg.name) == 36 and seg.name.count("-") == 4:
                shutil.copytree(seg, tmp / seg.name)
        try:
            client = chromadb.PersistentClient(path=str(tmp), settings=Settings(anonymized_telemetry=False))
            col = client.get_collection("agent_memory")
            n = col.count()
            if n == 0:
                return []
            # a RANDOM sample across the store (r2: the first 20 rows are the
            # oldest — a stale segment found "1 of 20" there)
            import random
            offs = sorted(random.sample(range(n), min(n, 20)))
            got = {"ids": [], "embeddings": []}
            for o in offs:
                g = col.get(limit=1, offset=o, include=["embeddings"])
                got["ids"] += g.get("ids") or []
                got["embeddings"] += list(g.get("embeddings") if g.get("embeddings") is not None else [])
            ids, embs = got.get("ids") or [], got.get("embeddings")
            embs = [] if embs is None else list(embs)
            # 10-28: k=10 failed a sound store ("1 of 20"): 16 of 8421 live
            # vectors missed their own top-10 — and top-100 — yet were rank 0
            # at distance 0 from k=200 (HNSW nodes the greedy search reaches
            # only with a wide ef). k=n searches the whole index (1.4 s for 20
            # at 8.4k), so only a vector ABSENT from the index fails.
            missed = 0
            for i, e in zip(ids, embs):
                hit = col.query(query_embeddings=[list(e)], n_results=n, include=["distances"])
                if i not in ((hit.get("ids") or [[]])[0]):
                    missed += 1
            return [f"chroma: {missed} of {len(ids)} sampled vectors do not find themselves"] if missed else []
        except Exception as e:  # noqa: BLE001
            return [f"chroma: {type(e).__name__}: {e}"]


#: a snapshot folder's name (`take_snapshot`): `<UTC stamp>-<tag>[-n]`
_SNAP_NAME = re.compile(r"^\d{8}T\d{6}Z-")
#: review r2: a tag is one plain name part — `x.partial` was pruned as
#: unfinished, `a/b` nested out of reach, `../` wrote outside backups/
_TAG = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def _rmtree(p: Path) -> bool:
    """Delete ``p`` whole; True when it is gone.

    10-27: the sandbox copy keeps the sandbox's modes, and a read-only project
    folder (`48e0373aaab3`) made `rmtree(ignore_errors=True)` fail on every old
    snapshot without a word — it took the writable top level (MANIFEST.json
    with it) and left the rest, which no later prune counted again: 29
    snapshots against KEEP=7. Our own copies, so a failed entry is made
    writable (its folder too, never ``p``'s own parent — the backups folder)
    and retried."""
    top = os.path.abspath(str(p))

    def _retry(func, path, _exc):
        if not os.path.lexists(path):   # review r3: another prune took it — re-deleting recursed forever
            return
        for q in ((path,) if os.path.abspath(path) == top else (os.path.dirname(path), path)):
            try:
                st = os.lstat(q)
                if stat.S_ISLNK(st.st_mode):      # never through a link to outside the copy
                    continue
                os.chmod(q, st.st_mode | stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
            except OSError:
                pass
        try:
            if func in (os.rmdir, os.unlink, os.remove):
                func(path)
            else:
                # review 10-27: an unreadable folder fails in os.open/os.scandir,
                # which cannot be re-called bare — delete it, now readable, whole
                shutil.rmtree(path, onerror=_retry)
        except FileNotFoundError:       # review r2: another prune removed it meanwhile
            pass
    def _open_folders():
        # §5AZ r2: `_retry` names an entry by its full path; under one over 1024 bytes nothing could be retried
        for _root, dirs, _names, fd in os.fwalk(top):
            for d in dirs:
                with contextlib.suppress(OSError):
                    if stat.S_ISDIR(os.stat(d, dir_fd=fd, follow_symlinks=False).st_mode):
                        os.chmod(d, 0o700, dir_fd=fd)
    for before in (None, _open_folders):
        try:
            if before is not None:
                before()
            shutil.rmtree(p, onerror=_retry)
        except Exception as e:  # noqa: BLE001 — a prune must never fail a published snapshot
            if before is not None and os.path.lexists(p):
                logger.warning("snapshot %s could not be removed: %s", p.name, e)
        if not os.path.lexists(p):
            return True
    return False


def _lock_partial(p: Path) -> Optional[int]:
    """§5AZ r2: the copy being written holds a lock on its own folder until it is published or removed; the system
    drops it when the process dies. The open folder, or None where the file system has no such lock. Raises
    BlockingIOError when another process holds it."""
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        raise
    except OSError:
        os.close(fd)
        return None


def _abandoned(p: Path) -> bool:
    """Is this `.partial` nobody's? Not a young one (a copy of the version before the lock)."""
    age = time.time() - p.stat().st_mtime
    if 0 <= age <= PARTIAL_STALE_S:
        return False
    try:
        fd = _lock_partial(p)
    except BlockingIOError:
        return False
    except OSError:
        fd = None
    if fd is None:                  # nothing to ask: a day, as before the lock
        return not 0 <= age <= 86400
    os.close(fd)
    return True


def _retire(p: Path) -> bool:
    """Delete a published snapshot: renamed to ``<name>.partial`` FIRST, so a
    delete that fails half-way (MANIFEST.json gone, the rest left) is retried
    by the daily `.partial` sweep instead of stranded (review r2). True when
    it is gone; False when another prune got there first or it is left."""
    gone = p.with_name(p.name + ".partial")
    try:
        os.rename(p, gone)
    except FileNotFoundError:
        return False
    except OSError as e:
        logger.warning("snapshot %s could not be removed: %s", p.name, e)
        return False
    return _rmtree(gone)


def _ours(p: Path, partial: bool) -> bool:
    """A complete snapshot folder (``partial=False``) or a `.partial`
    nobody writes any more (``partial=True``) of `take_snapshot`'s naming — never a link.
    Review r2: one odd entry (no x bit, renamed away meanwhile) raised out of
    the scan and failed a snapshot that was already published."""
    try:
        if (not _SNAP_NAME.match(p.name) or p.name.endswith(".partial") != partial
                or p.is_symlink() or not p.is_dir()):
            return False
        if partial:
            return _abandoned(p)
        return (p / "MANIFEST.json").exists()
    except OSError:
        return False


def sweep_partials(dest_root: Path) -> list:
    """Remove what a killed copy left (§5AZ r2: also before a new copy; only a PUBLISHED one did it, so a copy that
    never finished left one more folder each time). Returns the names."""
    if not Path(dest_root).is_dir():
        return []
    return [p.name for p in [q for q in Path(dest_root).iterdir() if _ours(q, True)] if _rmtree(p)]


def prune_snapshots(dest_root: Path, keep: int = KEEP) -> list:
    """Delete all but the newest ``keep`` COMPLETE snapshots, and any stale
    `.partial` nobody writes. Returns what was removed.

    Only snapshot-named real folders with a MANIFEST.json count (review
    10-27: a link or a `zz…` folder sorted "newest" and pushed real ones
    out). A stamp-named folder WITHOUT one is never touched: repair scripts
    keep their own backups here under the same names
    (`<stamp>-4qn/memory/fact_ledger.db`)."""
    removed = []
    if not dest_root.is_dir():
        return removed
    done = sorted((p for p in dest_root.iterdir() if _ours(p, False)), key=lambda p: p.name)
    for p in done[:-keep] if keep > 0 else done:
        if _retire(p):
            removed.append(p.name)
    return removed + sweep_partials(dest_root)


def latest_snapshot(dest_root: Path) -> Optional[Path]:
    if not dest_root.is_dir():
        return None
    # review r4: the same test as prune — a `zz…` folder with a manifest read
    # as the newest (no daily snapshot due), a folder without x raised
    done = sorted(p for p in dest_root.iterdir() if _ours(p, False))
    return done[-1] if done else None


def newest_snapshot_age(dest_root: Path) -> float:
    """§5AZ: seconds since the newest complete snapshot that is not stamped ahead of the clock (``inf``: none)."""
    ages = []
    for p in (dest_root.iterdir() if dest_root.is_dir() else ()):
        try:
            if _ours(p, False):
                ages.append(time.time() - p.stat().st_mtime)
        except OSError:
            continue
    return min((a for a in ages if a >= 0), default=float("inf"))


#: §5BA: beside the backups folder: when the attempts began to fail, how many did, whether the owner was told
ATTEMPTS_NAME = "backup_attempts.json"
#: the owner is told at the second failure in a row, and not sooner than this after the first
TELL_AFTER_S = 3600.0


def failing_since(home: Path) -> dict:
    """``{"since", "count", "told", "problem"}`` while the attempts fail, else {}."""
    try:
        d = json.loads((Path(home) / "system" / ATTEMPTS_NAME).read_text(encoding="utf-8"))
        return {"since": float(d["since"]), "count": int(d["count"]), "told": bool(d.get("told")),
                "problem": str(d.get("problem") or "")}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def note_attempt(home: Path, problem: str, tell) -> None:
    """§5BA: one backup attempt ended (``problem`` "" = there is a good, recent backup). ``tell(text)`` reaches the
    owner and returns True when it was recorded; it is called ONCE when the backups keep failing and once when they
    work again. Kept in a file: a restart does not begin the count, or the notice, again."""
    home = Path(home)
    path, now, st = home / "system" / ATTEMPTS_NAME, time.time(), failing_since(home)
    from ..utils.json_store import write_json_atomic
    if not problem:
        if st:
            path.unlink(missing_ok=True)
            if st["told"] and not tell("Backups work again: a new verified backup of the memory and projects exists."):
                write_json_atomic(path, st)                       # not recorded: said at the next pass
        return
    st = {"since": min(st.get("since", now), now), "count": st.get("count", 0) + 1, "told": st.get("told", False),
          "problem": str(problem)[:300]}
    due = not st["told"] and st["count"] >= 2 and now - st["since"] >= TELL_AFTER_S
    # written BEFORE the owner is told: a state that cannot be written said the same thing at every attempt
    write_json_atomic(path, dict(st, told=st["told"] or due))
    if due:
        age = newest_snapshot_age(home / "system" / "backups")
        last = ("There is no good backup." if age == float("inf") else
                f"The last good backup is {age / 86400:.1f} days old." if age >= 86400 else
                f"The last good backup is {age / 3600:.0f} hours old.")
        if not tell(f"Backups are failing: {st['count']} attempts in a row since "
                    f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(st['since']))}. {last} "
                    f"Reason: {st['problem']}"):
            write_json_atomic(path, st)


def _make_private(root: Path, skipped: list) -> None:
    """§5AZ: a snapshot holds the projects' `.env` and `.git` now: every entry loses its group and other bits. The
    folder itself is closed from the moment it is made (`take_snapshot`); this is for what is copied elsewhere from
    it. r2: by directory handle (a full path over 1024 bytes failed every backup). A store that cannot be closed
    raises; a project file goes on the ``skipped`` list."""
    def _failed(rel: str, e: OSError) -> None:
        if rel.split(os.sep)[0] != "sandbox":
            raise e
        skipped.append({"path": rel, "reason": f"copied, but not closed to other accounts ({type(e).__name__})"})
    for base, dirs, names, fd in os.fwalk(root):
        for n in dirs + names:
            try:
                st = os.stat(n, dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISLNK(st.st_mode) and st.st_mode & 0o077:
                    os.chmod(n, stat.S_IMODE(st.st_mode) & ~0o077, dir_fd=fd)
            except OSError as e:
                _failed(os.path.relpath(os.path.join(base, n), root), e)


def take_snapshot_isolated(home: Path, dest_root: Optional[Path] = None, tag: str = "auto",
                           hold=None, timeout_s: float = 1800.0, again: bool = False) -> dict:
    """`take_snapshot` from a CHILD process, while holding ``hold`` (the
    vector store's write lock) when given.

    §4MR: taken inside the agent process, the copy of `chroma.sqlite3` tore
    while the agent wrote vectors — chroma writes through its own bundled
    SQLite, and POSIX file locks do not exclude within one process (6 of 6
    torn in one measurement; verification refused every one, so the cost was
    a missed daily backup). Across processes the file locks hold (5 of 5
    clean); holding the in-process write lock as well pauses the agent's own
    writers for the copy.

    §5AZ r2: only for the copy of the STORES: the child says when they are
    copied, and the lock is let go before the project files and the check. A
    child that takes longer than ``timeout_s`` is stopped and its unfinished
    folder removed."""
    import subprocess
    import sys
    import tempfile
    import threading
    pkg_root = str(Path(__file__).resolve().parents[2])        # …/src
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = ("import json, sys; from pathlib import Path; "
            "from ghost_agent.memory.snapshot import _take_repaired; "
            "d = sys.argv[2] or None; say = lambda row: print(json.dumps(row), flush=True); "
            "say(_take_repaired(Path(sys.argv[1]), Path(d) if d else None, sys.argv[3], sys.argv[4], say))")
    argv = [sys.executable, "-c", code, str(home), str(dest_root or ""), str(tag),
            "" if hold is None else "force" if again else "held"]
    result, part, late = None, None, threading.Event()
    with contextlib.ExitStack() as held, tempfile.TemporaryFile("w+", errors="replace") as err, \
            tempfile.TemporaryDirectory(prefix="ghost-snapshot-") as tmp:
        env["TMPDIR"] = tmp                 # the check's scratch copy of the vectors goes with a stopped child
        if hold is not None:
            held.enter_context(hold)
        p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=err, text=True)

        def _stop():
            late.set()
            p.kill()
        timer = threading.Timer(timeout_s, _stop)
        timer.daemon = True
        timer.start()
        try:
            for line in p.stdout:
                try:
                    row = json.loads(line) if line.strip().startswith("{") else {}
                except ValueError:
                    continue
                part = row.get("part") or part
                if row.get("stores_copied"):
                    held.close()
                if "ok" in row:
                    result = row
            code_ = p.wait()
        finally:
            timer.cancel()
            if p.poll() is None:
                p.kill()
                p.wait()
            p.stdout.close()
        err.seek(0)
        said = err.read()[-300:]
    if result is not None and hold is not None and not again and any(
            str(x).startswith("memory/chroma.sqlite3: ") for x in result.get("problems") or ()):
        # §5BA: the text index is damaged; the lock was let go after the copy, so the repair is a new child under it
        second = take_snapshot_isolated(home, dest_root, tag, hold, timeout_s, again=True)
        return result if second.get("unrepaired") else second
    if result is not None:          # its last word: published, or refused and cleaned up
        return result
    if part and str(part).endswith(".partial") and os.path.lexists(part):
        _rmtree(Path(part))
    return {"ok": False, "path": None, "files": 0, "bytes": 0, "seconds": 0,
            "problems": [f"stopped: not finished after {timeout_s:.0f} s" if late.is_set()
                         else f"snapshot child exited {code_}: {said}"]}


def _take_repaired(home: Path, dest_root: Optional[Path], tag: str, repair: str, say=None) -> dict:
    """§5BA: `take_snapshot` in the child process. ``repair`` "held": the agent holds the vector store's write lock, so
    rows with NUL characters are cleaned first (`nul_text.repair`: once per store); "force": the whole store is read
    again, after a copy failed its integrity check; "": the store is not ours to write."""
    from . import nul_text
    done = {}
    if repair:
        try:
            done = nul_text.repair(Path(home) / "system" / "memory", force=repair == "force")
        except Exception as e:  # noqa: BLE001 — the copy's own check decides
            logger.warning("vector store repair failed, nothing was changed: %s", e)
    if repair == "force" and not (done.get("ok") and (done.get("rows") or done.get("rebuilt"))):
        return {"ok": False, "unrepaired": True, "problems": []}
    return take_snapshot(home, dest_root, tag, say=say)


def take_snapshot(home: Path, dest_root: Optional[Path] = None, tag: str = "auto", keep: int = KEEP,
                  say=None) -> dict:
    """Copy, verify, publish, prune. Returns
    ``{"ok", "path", "bytes", "files", "problems", "seconds", "pruned"}``.
    ``say(row)`` is told the unfinished folder (``part``) and when the stores are copied (``stores_copied``)."""
    t0 = time.time()
    if not _TAG.fullmatch(str(tag)):     # review r5: `$` let "auto\n" through
        return {"ok": False, "path": None, "files": 0, "bytes": 0, "seconds": 0.0,
                "problems": [f"bad tag {tag!r}: letters, digits, '-' and '_' only"]}
    system = Path(home) / "system"
    dest_root = Path(dest_root) if dest_root else system / "backups"
    try:
        sweep_partials(dest_root)
    except OSError as e:
        logger.warning("unfinished snapshots not swept: %s", e)
    _pre = refusal_before_copy(home, dest_root)
    if _pre:
        logger.warning("snapshot NOT taken — %s", "; ".join(_pre[:3]))
        return {"ok": False, "path": None, "files": 0, "bytes": 0, "seconds": round(time.time() - t0, 1),
                "problems": _pre, "copied": False}
    base = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{tag}"
    # §4MS: unique within the second — two snapshots in one second (a
    # cleanup re-run) collided and the second publish failed (ENOTEMPTY)
    # review r3: the name is RESERVED (an exclusive mkdir of its .partial) —
    # an exists() check let two processes in one second share one .partial;
    # r5: checked again AFTER the reservation — another process can publish
    # the name between the first check and the mkdir
    name, _n = base, 1
    try:
        dest_root.mkdir(parents=True, exist_ok=True)
        if dest_root == system / "backups":     # the agent's own folder (older snapshots in it too); never a --dest
            os.chmod(dest_root, 0o700)
        while True:
            part = dest_root / f"{name}.partial"
            if not (dest_root / name).exists():
                try:
                    part.mkdir(mode=0o700)
                    if not (dest_root / name).exists():
                        break
                    part.rmdir()
                except FileExistsError:
                    pass
            _n += 1
            name = f"{base}-{_n}"
    except OSError as e:                 # r5: a read-only or full backups folder
        return {"ok": False, "path": None, "files": 0, "bytes": 0, "seconds": round(time.time() - t0, 1),
                "problems": [f"{type(e).__name__}: {e}"]}
    lock = None
    try:
        with contextlib.suppress(OSError):
            lock = _lock_partial(part)
        return _fill_and_publish(Path(home), dest_root, part, name, t0, keep, say or (lambda _row: None))
    finally:
        if lock is not None:
            os.close(lock)


def _fill_and_publish(home: Path, dest_root: Path, part: Path, name: str, t0: float, keep: int, say) -> dict:
    """`take_snapshot` from the reserved ``part`` on."""
    system = home / "system"
    try:
        say({"part": str(part)})
        manifest = _copy_tree(system, part)
        say({"stores_copied": True})
        skipped: list = []
        caches: list = []
        need, free = _bytes_of_projects(home), shutil.disk_usage(part).free
        if need > free:
            logger.warning("snapshot %s: the project files are left out, %.1f GB do not fit in %.1f GB", name,
                           need / 1e9, free / 1e9)
            skipped.append({"path": "sandbox", "reason": "not enough free disk space for the project files"})
        else:
            manifest += _copy_sandbox(home / "sandbox", part / "sandbox", skipped, caches)
        os.chmod(part, 0o700)
        _make_private(part, skipped)
        problems = verify_snapshot(part)
        # §5AS (V3): …and its stores are not EMPTY where they are known to have held rows — such a copy is not
        # published, so it does not count towards KEEP and never pushes the last good snapshot out
        stores = store_counts_of(part / "memory")
        if not problems:
            problems = emptied_stores(stores, system, dest_root)
    except Exception as e:  # noqa: BLE001
        # r2: a raise (ENOSPC, a locked db, a permission) left ~185 MB of
        # .partial behind on EVERY attempt — clean up and say why
        _rmtree(part)
        return {"ok": False, "path": None, "files": 0, "bytes": 0,
                "problems": [f"{type(e).__name__}: {e}"], "seconds": round(time.time() - t0, 1)}
    out = {"ok": not problems, "path": None, "files": len(manifest),
           "bytes": sum(m["bytes"] for m in manifest), "problems": problems, "skipped": len(skipped)}
    if problems:
        logger.warning("snapshot %s NOT published — %s", name, "; ".join(problems[:3]))
        _rmtree(part)
    else:
        final = dest_root / name
        try:
            # review r4: a full disk here raised out of take_snapshot (and the
            # scripts that call it directly) and left the .partial behind
            (part / "MANIFEST.json").write_text(json.dumps(
                {"created": name, "home": str(home), "taken_at": t0, "stores": stores,
                 "skipped_count": len(skipped), "skipped": skipped[:SKIPPED_LISTED],
                 "caches_left_out_count": len(caches), "caches_left_out": caches[:SKIPPED_LISTED],
                 "files": manifest}, indent=1), encoding="utf-8")
            os.chmod(part / "MANIFEST.json", 0o600)
            os.replace(part, final)
        except OSError as e:            # a full disk, or its name published meanwhile
            _rmtree(part)
            out.update(ok=False, problems=[f"publish failed: {type(e).__name__}: {e}"])
            out["seconds"] = round(time.time() - t0, 1)
            return out
        out["path"] = str(final)
        try:
            out["pruned"] = prune_snapshots(dest_root, keep)
        except Exception as e:  # noqa: BLE001 — published is published
            logger.warning("snapshot prune failed: %s", e)
            out["pruned"] = []
    out["seconds"] = round(time.time() - t0, 1)
    return out


def restore_memory(home: Path, snap: Path, folder: str = "memory") -> dict:
    """§4WM (store review 2026-12-06): put a snapshot's store folder back —
    until now restore was a paragraph of instructions in a script docstring,
    and the dangerous step in it (copying INTO a live folder: SQLite replays
    the leftover `*-wal` onto the restored database, §4MR) was the easy one
    to get wrong. Refuses while another process holds the stores (the agent
    must be stopped) and when the snapshot does not verify. The live folder
    is MOVED aside whole to ``<folder>.broken-<utc time>`` and the snapshot's
    copy takes its place; nothing is deleted. Returns ``{"ok", "restored",
    "set_aside", "problems"}``."""
    import time as _time
    home, snap = Path(home), Path(snap)
    live = home / "system" / folder
    src = snap / folder
    out = {"ok": False, "restored": str(live), "set_aside": None, "problems": []}
    if not src.is_dir():
        out["problems"].append(f"the snapshot has no {folder}/ folder: {src}")
        return out
    # review r1: an empty `memory/`, a torn profile in the snapshot and a wrong
    # GHOST_HOME all "restored" with ok
    if not (home / "system").is_dir():
        out["problems"].append(f"no system/ folder under {home}: is GHOST_HOME right?")
        return out
    if folder == "memory":
        try:
            _prof = json.loads((src / "user_profile.json").read_text(encoding="utf-8"))
            if not isinstance(_prof, dict):
                raise ValueError("not an object")
        except (OSError, ValueError) as e:
            out["problems"].append(f"the snapshot's user_profile.json does not read ({type(e).__name__}: {e})")
            return out
    from .store_lock import acquire_writer_lock, adopt_writer_lock, lock_folder, StoreLockedError
    try:
        if live.is_dir():
            acquire_writer_lock(live, "restore")
    except StoreLockedError as e:
        out["problems"].append(str(e))
        return out
    problems = verify_snapshot(snap)
    if problems:
        out["problems"] = [f"the snapshot does not verify: {p}" for p in problems]
        return out
    if folder == "memory":
        # §5AS (V3): a store the snapshot's own manifest says held rows is empty or missing in the copy
        _said = _manifest_of(snap).get("stores")
        _has = store_counts_of(src)
        for _name, _n in sorted(_said.items()) if isinstance(_said, dict) else ():
            if isinstance(_n, int) and _n > 0 and not (_has.get(_name) or 0) > 0:
                out["problems"].append(f"the snapshot's {_name} store is empty or missing, its manifest says it "
                                       f"held {_n} — not restored")
        if out["problems"]:
            return out
    # §5AS (V5): the copy is made into a STAGING folder that this process locks before it takes the live name.
    # The lock file lives inside the folder: moving the live folder aside moved the lock away with it, and the
    # restored folder stood unlocked — a second process (the agent, started early) could open the stores while
    # they were still being copied.
    stamp = _time.strftime('%Y%m%dT%H%M%SZ', _time.gmtime())
    staging = live.with_name(f"{folder}.restoring-{stamp}-{os.getpid()}")
    try:
        shutil.copytree(src, staging)
        _fd = lock_folder(staging, "restore")
    except Exception as e:  # noqa: BLE001 — nothing live was touched
        shutil.rmtree(staging, ignore_errors=True)
        out["problems"].append(f"copy failed, the live folder is unchanged: {type(e).__name__}: {e}")
        return out
    aside = None
    if live.exists():
        aside = live.with_name(f"{folder}.broken-{stamp}")
        _n = 1
        while aside.exists():                      # r1: a second restore in the same second
            _n += 1
            aside = live.with_name(f"{aside.name.split('--')[0]}--{_n}")
        try:
            os.replace(live, aside)
        except OSError as e:
            shutil.rmtree(staging, ignore_errors=True)
            out["problems"].append(f"the live folder could not be set aside, nothing changed: {e}")
            return out
    try:
        os.replace(staging, live)
    except OSError as e:          # put the live folder back: no store folder at all is worse than the broken one
        try:
            if aside is not None and not live.exists():
                os.replace(aside, live)
                aside = None
        except OSError:
            pass
        shutil.rmtree(staging, ignore_errors=True)
        out["problems"].append("the restored copy could not take the live folder's place: "
                               f"{type(e).__name__}: {e}"
                               + (f" — the live folder is at {aside}" if aside is not None else
                                  " — the live folder is unchanged"))
        return out
    adopt_writer_lock(live, _fd)      # this process holds the restored folder's lock until it exits
    out.update(ok=True, set_aside=str(aside) if aside else None)
    return out

