"""§4MN: one writer process per memory directory.

Chroma (and the other stores) assume a single writer; the contract lived in
repair-script docstrings ("run ONLY with the agent stopped") and nothing
enforced it. Two processes writing the same chroma store, the first one then
SIGTERMed (the deploy path), left it segfaulting on every open in 4 of 7
runs — the agent then crash-loops at boot under KeepAlive with no Python
error line, and the recovery script crashes on the same read.

`acquire_writer_lock(memory_dir)` takes an exclusive, non-blocking `flock` on
`<memory_dir>/store.writer.lock` and keeps it for the life of the process
(released by the OS on exit, crash or kill — no stale lock to clean up). A
second process gets `StoreLockedError`. Re-entrant within one process.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # POSIX only; on a platform without fcntl the lock is a no-op
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

LOCK_NAME = "store.writer.lock"
_HELD: dict = {}


class StoreLockedError(RuntimeError):
    """Another process holds the memory directory's writer lock."""


def _holder(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip() or "unknown"
    except OSError:
        return "unknown"


def acquire_writer_lock(memory_dir, who: str = "") -> Path:
    """Take (or confirm we already hold) the writer lock for ``memory_dir``.
    Raises `StoreLockedError` naming the holder when another process has it."""
    d = Path(memory_dir).resolve()
    key = str(d)
    path = d / LOCK_NAME
    if key in _HELD or fcntl is None:
        return path
    d.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise StoreLockedError(
            f"{d} is being written by another process ({_holder(path)}). Stores are single-writer: "
            f"stop the agent (or the other script) first.") from None
    os.ftruncate(fd, 0)
    os.write(fd, f"pid {os.getpid()} {who}".strip().encode())
    _HELD[key] = fd
    return path


def lock_folder(folder, who: str = "") -> int:
    """§5AS (V5): take the writer lock of a folder that is NOT live yet (a restore's staging copy) and return the
    open descriptor. A `flock` belongs to the file, not to its path: when the folder is renamed to the live name
    the lock goes with it. Hand the descriptor to `adopt_writer_lock` after the rename."""
    d = Path(folder)
    fd = os.open(str(d / LOCK_NAME), os.O_CREAT | os.O_RDWR, 0o600)
    if fcntl is None:  # pragma: no cover
        return fd
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise StoreLockedError(f"{d} is being written by another process ({_holder(d / LOCK_NAME)}).") from None
    os.ftruncate(fd, 0)
    os.write(fd, f"pid {os.getpid()} {who}".strip().encode())
    return fd


def adopt_writer_lock(memory_dir, fd: int) -> None:
    """§5AS (V5): ``fd`` (from `lock_folder`, its folder now renamed to ``memory_dir``) becomes this process's
    writer lock for ``memory_dir``. The lock held on the folder that stood there before is let go: that folder
    was moved aside and is nobody's store now."""
    key = str(Path(memory_dir).resolve())
    old = _HELD.pop(key, None)
    _HELD[key] = fd
    if old is not None and old != fd:
        try:
            os.close(old)
        except OSError:
            pass


def assert_no_other_writer(memory_dir, who: str = "repair script") -> None:
    """For offline scripts: exit with a clear message unless this process can
    become the memory directory's only writer (i.e. the agent is stopped)."""
    try:
        acquire_writer_lock(memory_dir, who)
    except StoreLockedError as e:
        raise SystemExit(f"refusing to run: {e}")


def release_writer_lock(memory_dir) -> None:
    """Tests only — a running process keeps its lock until it exits."""
    key = str(Path(memory_dir).resolve())
    fd = _HELD.pop(key, None)
    if fd is not None and fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def other_writer(memory_dir):
    """§4WM (store review 2026-12-06): the holder text when ANOTHER process
    holds ``memory_dir``'s writer lock, else None. The lock was taken only by
    the vector store, so a second process was refused there while its profile,
    graph and episode writes all went through — the first process's in-memory
    graph never saw the edge and its next profile save could overwrite the
    write. This is a probe: it takes nothing for itself (a directory nobody
    ever locked has no lock file and is not probed at all).

    WHO ASKS (§5AS V10 — the text above read as if every store did): the
    profile's writers (`ProfileMemory._other_writer`) and the graph's
    `add_triplets`. The episode store does NOT probe, nor do the graph's
    deletes: a second process can still write episodes beside a running agent.
    Offline scripts must call `assert_no_other_writer` themselves."""
    if fcntl is None:
        return None
    try:
        d = Path(memory_dir).resolve()
        if str(d) in _HELD:
            return None
        path = d / LOCK_NAME
        if not path.exists():
            return None
        fd = os.open(str(path), os.O_RDWR)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return _holder(path)
    except OSError:
        return None
    else:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return None
    finally:
        os.close(fd)

