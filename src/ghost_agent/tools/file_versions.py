"""§4UY C6/C21 — the previous version of a workspace file is kept before a tool overwrites or deletes it.

One rule for every writer (§4UX C6: `file_system` refused to overwrite or delete a file the request had not
read, while `execute` — `>`, heredocs, `sed -i`, `rm`, `execute(filename=, content=)` — did not; and nothing
kept an old version, C21). The refusal was the over-restriction (§4UI) and its delete form asked the user for
a yes (§4UK). Now no ordinary coding step is refused: whatever replaces or removes an existing file first
copies it to the version store, and the result says so. Only a wipe of a whole project folder is still
refused (`shell_analysis._bulk_destructive`).

WHERE (§4UY review r1, MAJOR): the store lives OUTSIDE the sandbox bind mount, under
``<GHOST_HOME>/system/file_versions/<workspace key>/<workspace-relative path>@<UTC stamp>``. Inside the workspace a model
could plant a symlink in the store (or at a version's name) and turn "keep a version" into a write anywhere on
the host. Every destination is resolved and checked to stay inside the store, files are created with
O_EXCL|O_NOFOLLOW, and a source that is a symlink is kept AS a symlink — a source link is never followed (to
the host or anywhere). The model lists and restores versions through `file_system` (`versions`, `restore`).

What is versioned: what a TOOL overwrites or deletes — `file_system` write/edit/replace/download/delete/restore
(§5AT M3: `edit` and `replace` kept nothing), an upload over a file that is there and a report written over
one (§5AT), and the paths a shell command names (`rm`, `>`, `sed -i`, `cp` onto, …). A program writing a file
itself (python `open(…, 'w')`) is not.

WHOSE (§5AT M1): a store entry `<name>@<stamp>` is a version of the file named exactly `<name>` — the text
before its LAST `@<stamp>` whose stamp has this store's own shape (`split_version`). Never a prefix test.

Bounds: a file larger than ``MAX_FILE_BYTES`` is not copied; one call keeps at most ``MAX_FILES_PER_CALL``
files / ``MAX_BYTES_PER_CALL`` bytes and STOPS walking when that budget is spent ("kept N of M"); a walk skips
generated folders (``SKIP_DIRS``: dist, build, target, .next, node_modules, venvs, caches); each file keeps its
newest ``KEEP_PER_FILE`` versions; versions older than ``MAX_AGE_S`` (14 days, operator decision) expire, and
the whole store is held under ``MAX_STORE_BYTES`` oldest-first. Never raises: a version that cannot be kept is
reported, never a reason to block the write.

WHICH content (§5AT r2 F1) — the invariant, for every keeper because it lives here (``keep_previous`` and
``_prune``): **after any sequence of overwrites inside one request, `restore` brings back what the file held
when that request first changed it.**
  * ONE version per (file, request): the first keep a request makes of a file is the content from before the
    request; a later keep by the same request adds nothing WHILE THE FILE STILL HOLDS WHAT THAT REQUEST LEFT
    (seven edits, six re-rendered reports each spent one of the five slots and the owner's original was the
    one pruned). "What it left" is the file's stamp, noted when the tool call ends (``own_writes``) or right
    after the write (``note_own_write``). A stamp that differs is somebody else's content — an upload, another
    request, a program, another file renamed onto the name — and is kept as main kept it. A writer that
    forgets to note its write costs one version more, never a lost one.
    The request is its id AND its start (`sched-<task>` is the same id on every run); a caller with no
    request (the upload route) names its own ``scope`` and a ``window_s``.
  * §5BB, a DELETE (``removes``): what this request had made of the file is kept too, as ``<stamp>d`` ("as it was
    when it was deleted", one per request). Nothing else holds that text once the file is gone, and `delete`
    promises that `restore` brings it back. It is what `restore` takes while the file is not there; once the file
    stands again the invariant above holds: `restore` brings back the content from before the request.
  * a version younger than ``MIN_AGE_BEFORE_PRUNE_S`` is never pruned for the count; only the per-file byte
    cap (``MAX_BYTES_PER_FILE``) drops one, oldest first, and the result then says NOT kept.
  * ``discard_kept``: a write that failed and left the file whole takes its version back (it added nothing).
What it does not promise: a file the request itself CREATED and then overwrote has its first written content
kept (there was nothing before); a program that writes the file WHILE a command of the same request runs is
taken for that command. The memory of who left what is this process's; nothing of it is on disk.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import re
import stat
import time
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger("GhostAgent")

STORE_REL = Path("system") / "file_versions"
KEEP_PER_FILE = 5
#: §5AT r2 F1: a version younger than this is never pruned to make room (the count rule waits for it)
MIN_AGE_BEFORE_PRUNE_S = 3600.0
#: §5AT r2 F1: all the versions of ONE file together; over it the oldest go, young or not, and it is said
MAX_BYTES_PER_FILE = 25 * 1024 * 1024
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_FILES_PER_CALL = 200
MAX_BYTES_PER_CALL = 50 * 1024 * 1024
MAX_AGE_S = 14 * 86400
MAX_STORE_BYTES = 500 * 1024 * 1024
#: how often (seconds) a keep sweeps the store for expired versions and the total cap
SWEEP_EVERY_S = 3600.0
#: never versioned: the store itself, version control, the services registry
_SKIP_PARTS = frozenset({".ghost_versions", ".git", ".services", ".ghost_folder"})
#: §5BB: what a keep of a WHOLE folder took is written beside its files' versions, as ``<folder>/.ghost_folder@<stamp>``
#: (JSON: the version ids, the empty files, what was not kept) — `restore <folder>` reads it
_FOLDER_MARK = ".ghost_folder"
_FOLDER_EMPTY_MAX = 2000
#: §5BB: a version has the permission bits of its file. Versions from before that were all 0600, so a file that is
#: really 0600 is stored under bits no file here has: a stored 0600 always means "not recorded".
_MODE_NOT_RECORDED = 0o600
_MODE_PRIVATE = 0o602
#: a WALK (a deleted folder) does not descend into generated folders — their content is rebuilt, not written
SKIP_DIRS = frozenset({"node_modules", "dist", "build", "target", ".next", ".nuxt", "out", "__pycache__",
                       ".venv", "venv", "env", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox",
                       ".cache", ".gradle", "coverage", ".parcel-cache", ".turbo"})
_last_sweep = 0.0
#: §5AT M1: the store's own stamp shape (`_stamp`). A store entry is a version of the file whose name is
#: EXACTLY what stands before its LAST `@<stamp>` — never a prefix test: `icon@2x@<stamp>` is a version of
#: `icon@2x` and of nothing else (`name + "@"` made it one of `icon` too: pruned, listed and restored as icon's).
_STAMP_RE = re.compile(r"\d{8}T\d{6}\.\d{6}Zd?")
#: §5BB: ends the stamp of a version that holds a file as it was when it was deleted
_AT_DELETE = "d"


def at_delete(version_id: str) -> bool:
    """The version holds what a request had made of the file by the time it deleted it."""
    return str(version_id).endswith("Z" + _AT_DELETE)


def split_version(entry: str) -> Optional[Tuple[str, str]]:
    """``(file name, stamp)`` of a store entry (or a version id), None when it is not one."""
    name, sep, stamp = str(entry or "").rpartition("@")
    if not sep or not name or not _STAMP_RE.fullmatch(stamp):
        return None
    return name, stamp


def _is_version_of(entry: str, name: str) -> bool:
    sv = split_version(entry)
    return sv is not None and sv[0] == name


def _expired(entry: str, now: Optional[float] = None) -> bool:
    """§5AT m1: a version past MAX_AGE_S is gone for every reader, swept from the disk or not yet (the sweep
    ran only when something was overwritten)."""
    sv = split_version(entry)
    if sv is None:
        return False
    t = _stamp_time(entry, 0.0)
    return bool(t) and (time.time() if now is None else now) - t > MAX_AGE_S


def store_root() -> Path:
    return _home() / STORE_REL


def _store(root) -> Path:
    """One store per workspace root (keyed by its real path), so two sandboxes never share a version id."""
    import hashlib
    key = hashlib.sha1(os.path.realpath(root).encode("utf-8", "surrogateescape")).hexdigest()[:12]
    return store_root() / key


def _stamp() -> str:
    t = time.time()
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime(t)) + f".{int((t % 1) * 1e6):06d}Z"


def _inside(child: str, parent: str) -> bool:
    return child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)


def _relative(path: Path, root: Path) -> Optional[Path]:
    return _rel_of(path, root)


def _rel_of(path: Path, root: Path) -> Optional[Path]:
    """The workspace-relative path of ``path`` — its PARENT resolved (a symlinked folder is judged by where it
    really is), the entry itself not (a link is versioned as a link). None when outside ``root`` or skipped."""
    try:
        real_root = os.path.realpath(root)
        parent = os.path.realpath(path.parent)
    except (OSError, ValueError):
        return None
    if not _inside(parent, real_root) or path.name in ("", ".", ".."):
        return None
    rel = Path(os.path.relpath(os.path.join(parent, path.name), real_root))
    if not rel.parts or rel.parts[0] == ".." or any(p in _SKIP_PARTS for p in rel.parts):
        return None
    return rel


def _home() -> Path:
    home = (os.environ.get("GHOST_HOME") or "").strip()
    return Path(home) if home else Path.home() / "Data" / "AI" / "Data"


def _real_store(store: Path) -> Optional[str]:
    """The real path of ``store`` when no component below GHOST_HOME is a link (else None): every READ of
    the store (list, restore, prune, sweep) checks this, so a planted link never reads or unlinks outside."""
    base = _home()
    try:
        below = store.relative_to(base)
        want = os.path.join(os.path.realpath(base), *below.parts)
        return want if os.path.realpath(store) == want else None
    except (ValueError, OSError):
        return None


def _safe_dir(store: Path, rel_parent: Path) -> Optional[Path]:
    """Create ``store/rel_parent`` one component at a time FROM GHOST_HOME DOWN (`system`, `file_versions`,
    the workspace key, then the file's folders), refusing any component that is a symlink or not a directory,
    and verify the result resolves inside the store. None when unsafe. (GHOST_HOME itself may be a link.)"""
    try:
        base = _home()
        try:
            below = store.relative_to(base)
        except ValueError:
            return None
        if not base.is_dir():
            return None
        real_base = os.path.realpath(base)
        cur = base
        for part in list(below.parts) + list(rel_parent.parts):
            if part in ("", ".", ".."):
                return None
            cur = cur / part
            try:
                st = os.lstat(cur)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                    return None
            except FileNotFoundError:
                os.mkdir(cur, 0o700)
        real_store = os.path.join(real_base, *below.parts)
        if os.path.realpath(store) != real_store or not _inside(os.path.realpath(cur), real_store):
            return None
        return cur
    except OSError:
        return None


def _write_whole(fd: int, buf: bytes) -> None:
    """Every byte of ``buf``: `os.write` may take only a part (§5BB: a 3,000-byte version held 1,000, "kept")."""
    view = memoryview(buf)
    while view:
        n = os.write(fd, view)
        if n <= 0:
            raise OSError(errno.EIO, "the disk took no bytes")
        view = view[n:]


def _copy_one(src: Path, dest: Path, *, src_root=None) -> int:
    """Copy ``src`` (never following it if it is a link) to a NEW ``dest`` in the store. Returns bytes copied;
    raises OSError on failure.

    §4XC r2: ``src_root`` (the workspace's real root) — the source is a SANDBOX file: it is looked at, its
    link text read and its bytes opened through the pinned walk from that root (O_NOFOLLOW at every folder,
    a FIFO refused): a leaf-only O_NOFOLLOW open followed a parent swapped for a link."""
    from ..utils.host_paths import lstat_under, open_regular_under, pinned_parent
    st = lstat_under(src_root, src) if src_root is not None else os.lstat(src)
    if stat.S_ISLNK(st.st_mode):
        if src_root is not None:
            with pinned_parent(src_root, src) as (_pfd, _nm):
                text = os.readlink(_nm, dir_fd=_pfd)
        else:
            text = os.readlink(src)
        os.symlink(text, dest)                      # a link is kept as a link: its target is never read
        return 0
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, "not a regular file")
    flags_w = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    if src_root is not None:
        fi = open_regular_under(src_root, src)
    else:
        fi = os.open(src, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        try:
            from ..utils.host_paths import _block_if_regular
            if not stat.S_ISREG(_block_if_regular(fi).st_mode):
                raise OSError(errno.EINVAL, "not a regular file")
        except BaseException:
            os.close(fi)
            raise
    try:
        fo = os.open(dest, flags_w, 0o600)
        n = 0
        try:
            while True:
                buf = os.read(fi, 1 << 20)
                if not buf:
                    break
                _write_whole(fo, buf)
                n += len(buf)
            bits = stat.S_IMODE(st.st_mode) & 0o777
            os.fchmod(fo, _MODE_PRIVATE if bits == _MODE_NOT_RECORDED else bits)
        except BaseException:
            os.close(fo)
            try:
                os.unlink(dest)
            except OSError:
                pass
            raise
        os.close(fo)
        try:
            os.utime(dest, (st.st_atime, st.st_mtime), follow_symlinks=False)
        except (OSError, NotImplementedError):
            pass
        return n
    finally:
        os.close(fi)


def _prune(folder: Path, name: str) -> List[str]:
    """Hold the versions of ``name`` to the newest ``KEEP_PER_FILE`` — but (§5AT r2 F1) never drop one younger
    than ``MIN_AGE_BEFORE_PRUNE_S`` for the count: it is some request's "before" and the keeps after it may be
    minutes old. Only ``MAX_BYTES_PER_FILE`` drops a young one (oldest first, never the newest); those are
    RETURNED (their stamps) so the result can say NOT kept."""
    forced: List[str] = []
    store = store_root()
    try:
        real = _real_store(store) if store.exists() else None
        if real is None or folder.is_symlink() or not _inside(os.path.realpath(folder), real):
            return forced
        # §4XC r2: listed and unlinked relative to ONE fd on the folder, opened through the pinned walk from
        # GHOST_HOME (a folder swapped for a link after the check is refused, never listed or emptied)
        from ..utils.host_paths import _open_dirs_from, rel_parts_under
        fd = _open_dirs_from(Path(real), rel_parts_under(Path(real), Path(os.path.realpath(folder))))
    except (OSError, ValueError):
        return forced
    try:
        now = time.time()
        olds = sorted(n for n in os.listdir(fd) if _is_version_of(n, name))        # §5AT M1: exact name

        def _young(n: str) -> bool:
            return now - _stamp_time(n, 0.0) < MIN_AGE_BEFORE_PRUNE_S

        def _rm(n: str) -> bool:
            try:
                os.unlink(n, dir_fd=fd)                 # unlink never follows a link
                return True
            except OSError:
                return False
        left = []
        # §5BB: each kind has its own places: a version `at_delete` never pushes out a content from before a request
        over = {kind: sum(at_delete(n) is kind for n in olds) - KEEP_PER_FILE for kind in (False, True)}
        for n in olds:
            kind = at_delete(n)
            over[kind] -= 1
            if over[kind] >= 0 and not _young(n) and _rm(n):
                continue
            left.append(n)
        sizes = {}
        for n in left:
            try:
                sizes[n] = os.stat(n, dir_fd=fd, follow_symlinks=False).st_size
            except OSError:
                sizes[n] = 0
        total = sum(sizes.values())
        for n in left[:-1]:                             # never the newest: what is being overwritten now
            if total <= MAX_BYTES_PER_FILE:
                break
            if _rm(n):
                total -= sizes[n]
                if _young(n):
                    forced.append(n.rsplit("@", 1)[1])
    except OSError:
        pass
    finally:
        os.close(fd)
    return forced


#: §5AT r2 F1: (store key, workspace-relative file) -> [the scope that kept it last, when that scope FIRST kept
#: it (monotonic), the file's real path, the stamp of what that scope left there (None = no file), when a keep
#: last named the file (monotonic; r3), the kept version's stamp, that of its version at a delete ("" = none; §5BB)].
#: ONE entry per file: another scope's keep takes it over. This process only; bounded (oldest entries go first).
_FIRST_KEEP_MAX = 20000
_first_keep: "dict" = {}


def _file_sig(path, st=None) -> Optional[tuple]:
    try:
        st = os.lstat(path) if st is None else st
        return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    except (OSError, ValueError):
        return None


def _scope_now(scope: Optional[str]) -> str:
    """The scope of a keep: the caller's own, else the request being served ("" = none: nothing collapses)."""
    if scope is not None:
        return str(scope or "")
    try:
        from ..utils.logging import request_id_context
        from ..utils.logging import _req_started
        r = str(request_id_context.get() or "")
        if r in ("", "SYSTEM"):
            return ""
        t = _req_started(r)                            # a scheduled task's id is the same on every run
        return r if t is None else f"{r}|{t}"
    except Exception:  # noqa: BLE001
        return ""


def _already_kept(key, who: str, window_s: Optional[float]) -> bool:
    ent = _first_keep.get(key)
    if ent is None or ent[0] != who:
        return False
    if window_s is not None and time.monotonic() - ent[1] >= float(window_s):
        return False
    if ent[3] is None or ent[3] != _file_sig(ent[2]):
        return False
    ent[4] = time.monotonic()                      # this call is about to overwrite it: `own_writes` may note it
    return True


def _mark_kept(key, who: str, path: str, sig, stamp: str = "") -> None:
    if len(_first_keep) >= _FIRST_KEEP_MAX and key not in _first_keep:
        for old in list(_first_keep)[: _FIRST_KEEP_MAX // 4]:
            _first_keep.pop(old, None)
    now = time.monotonic()
    _first_keep[key] = [who, now, path, sig, now, stamp, ""]


@contextlib.contextmanager
def own_writes():
    """§5AT r2 F1: round one TOOL CALL — what the call leaves in a file this request has kept is the request's
    own (its stamp is noted when the call ends), so its next overwrite keeps nothing. Only files a keep named
    DURING this call are noted (r3): a file the request wrote earlier and this call did not name may hold
    anybody's content by now (a script renamed the owner's export onto it, a service saved to it, another
    request made it anew) — noting it lost that content with no version. A missed note costs one more version.
    """
    who = _scope_now(None)
    t0 = time.monotonic()
    try:
        yield
    finally:
        if who:
            for e in list(_first_keep.values()):
                if e[0] == who and e[4] >= t0:
                    e[3] = _file_sig(e[2])


def writes_missing(path, root) -> None:
    """§5AT r3: this call is about to write ``path``, where no file stands (this request, or its command, removed it):
    what the call leaves there is the request's own (`own_writes`). Only for a call that writes ``path``
    itself: a command that merely runs meanwhile says nothing about who made a file. Never raises."""
    try:
        rel = _relative(Path(path), Path(root))
        ent = _first_keep.get((_store(Path(root)).name, rel.as_posix())) if rel is not None else None
        if ent is not None and _file_sig(ent[2]) is None:            # `own_writes` asks whose entry it is
            ent[4] = time.monotonic()
    except Exception as e:  # noqa: BLE001
        logger.debug("file_versions: the write of a removed %s not noted: %s", path, e)


def note_own_write(path, root, scope: str) -> None:
    """§5AT r2 F1: ``scope`` has just written ``path`` (the upload route; `own_writes` does it for a tool call).
    An entry of another scope is dropped: what that request left there is gone. ``scope`` "" = somebody else
    wrote it. Never raises."""
    try:
        rel = _relative(Path(path), Path(root))
        if rel is None:
            return
        key = (_store(Path(root)).name, rel.as_posix())
        ent = _first_keep.get(key)
        if ent is not None:
            if scope and ent[0] == scope:
                ent[3] = _file_sig(ent[2])
            else:
                _first_keep.pop(key, None)
    except Exception as e:  # noqa: BLE001
        logger.debug("file_versions: own write of %s not noted: %s", path, e)


def discard_kept(kept: Iterable[str], root, *, scope: Optional[str] = None) -> int:
    """§5AT r2 F1: take back the versions a keep just made (``kept`` = its ids) — the write they were kept for
    failed and the file is whole, so the request has not changed the file: nothing is added, and a later
    write by the same request keeps again. Returns how many were removed. Never raises."""
    n = 0
    try:
        store = _store(Path(root))
        real = _real_store(store)
        if real is None:
            return 0
        who = _scope_now(scope)
        from ..utils.host_paths import unlink_under
        for vid in list(kept or ()):
            sv = split_version(str(vid))
            if sv is None:
                continue
            if (_first_keep.get((store.name, sv[0])) or [None])[0] == who:
                _first_keep.pop((store.name, sv[0]), None)
            try:
                unlink_under(Path(real), Path(real) / str(vid))
                n += 1
            except (OSError, ValueError):
                pass
    except Exception as e:  # noqa: BLE001
        logger.warning("file_versions: a version of a failed write was not taken back: %s", e)
    return n


def _carry_exec_bits(version_id: str, mode: int, root: Path) -> None:
    """§5BB: `chmod +x run.sh` after this request's version was kept, then an overwrite of the same text: the version
    gets the execute bits too, or a restore brings back a script that does not start. Only for the same text, and
    only where the version may be read (a private file stays private). Never raises."""
    from ..utils.host_paths import open_regular_under
    try:
        src = version_path(version_id, root)
        stored = stat.S_IMODE(os.lstat(src).st_mode) if src is not None else _MODE_NOT_RECORDED
        have = 0o600 if stored == _MODE_PRIVATE else stored
        bits = have | (mode & 0o111 & ((have & 0o444) >> 2))
        if stored != _MODE_NOT_RECORDED and bits != have and _holds_now(version_id, root):
            fd = open_regular_under(_real_store(_store(root)), src)
            try:
                os.fchmod(fd, bits)
            finally:
                os.close(fd)
    except (OSError, ValueError, TypeError):
        pass


def _drop_version(store: Path, version_id: str) -> None:
    """Remove one version of ``store``. Never raises."""
    from ..utils.host_paths import unlink_under
    try:
        real = _real_store(store)
        if real is not None:
            unlink_under(Path(real), Path(real) / version_id)
    except (OSError, ValueError):
        pass


def sweep(now: Optional[float] = None, force: bool = False) -> int:
    """Expire versions older than MAX_AGE_S and hold the store under MAX_STORE_BYTES (oldest first). Returns
    how many were removed. Runs at most once per SWEEP_EVERY_S unless ``force``."""
    global _last_sweep
    now = time.time() if now is None else now
    if not force and now - _last_sweep < SWEEP_EVERY_S:
        return 0
    _last_sweep = now
    store = store_root()
    if not store.is_dir() or _real_store(store) is None:
        return 0
    # §4XC r2: walked with host_paths.walk_fd (every folder O_DIRECTORY|O_NOFOLLOW|O_NONBLOCK) from the store's real path and every entry removed RELATIVE TO ITS
    # FOLDER'S fd (by name, by inode check) — a by-path unlink after a by-path walk followed a folder swapped
    # for a link in between. The fds stay open only during the walk, so the removal re-opens the folder
    # through the pinned walk from the store root.
    from ..utils.host_paths import unlink_under
    real = Path(_real_store(store))
    entries = []
    try:
        from ..utils.host_paths import walk_fd                 # §4XC r2 D: never os.fwalk (plain-open subfolders)
        for d, dirs, names, dfd in walk_fd(str(real), None):
            for n in names + [x for x in dirs if _is_link_at(dfd, x)]:
                try:
                    st = os.stat(n, dir_fd=dfd, follow_symlinks=False)
                except OSError:
                    continue
                entries.append((st.st_mtime if "@" not in n else _stamp_time(n, st.st_mtime), st.st_size,
                                os.path.join(d, n)))
    except OSError:
        return 0

    def _rm(p) -> bool:
        try:
            unlink_under(real, Path(p))
            return True
        except (OSError, ValueError):
            return False
    removed = 0
    keep = []
    for t, size, p in entries:
        if now - t > MAX_AGE_S:
            if _rm(p):
                removed += 1
        else:
            keep.append((t, size, p))
    total = sum(s for _, s, _ in keep)
    for t, size, p in sorted(keep):
        if total <= MAX_STORE_BYTES:
            break
        if _rm(p):
            removed += 1
            total -= size
    return removed


def _is_link_at(dfd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.stat(name, dir_fd=dfd, follow_symlinks=False).st_mode)
    except OSError:
        return False


def _stamp_time(name: str, default: float) -> float:
    try:
        s = name.rsplit("@", 1)[1].rstrip("Zd")
        base, frac = (s.split(".", 1) + ["0"])[:2]
        import calendar
        return calendar.timegm(time.strptime(base, "%Y%m%dT%H%M%S")) + float("0." + frac)
    except (IndexError, ValueError):
        return default


def _carry_outside_row(src, dst) -> None:
    """§4UY N6 (seam review): the outside-file ledger row of ``src`` follows its bytes to ``dst`` — a version
    kept of a downloaded file, and that version restored (`provenance.carry_outside_rows`). Never raises."""
    try:
        from ..utils.provenance import carry_outside_rows
        carry_outside_rows(src, dst)
    except Exception:  # noqa: BLE001
        pass


def _walk_pinned(p: Path, root):
    """§4XC r2: `os.walk(p)` relative to dir fds — ``p`` opened through the pinned walk from the workspace's
    real root, then ``host_paths.walk_fd`` (each folder opened O_DIRECTORY|O_NOFOLLOW|O_NONBLOCK: a folder swapped
    for a link — or a FIFO — is never descended or waited on; os.fwalk opened sub-folders with a plain O_RDONLY). Yields ``(dirpath under p,
    dirnames, filenames, dir fd)``; ``dirnames`` may be edited in place (topdown)."""
    from ..utils.host_paths import pinned_parent
    real_root = Path(os.path.realpath(root))
    rel = _rel_of(p, root)                    # the folder itself is no FILE looked at
    if rel is None:
        return
    target = real_root / rel
    with pinned_parent(real_root, target) as (pfd, name):
        from ..utils.host_paths import walk_fd                 # §4XC r2 D: never os.fwalk (plain-open subfolders)
        for dp, dirs, names, dfd in walk_fd(name, pfd, topdown=True):
            sub = dp[len(name):].lstrip("/")
            yield (os.path.join(str(p), sub) if sub else str(p)), dirs, names, dfd


def keep_previous(paths: Iterable, root, *, scope: Optional[str] = None,
                  window_s: Optional[float] = None, removes: bool = False) -> Tuple[List[str], List[str]]:
    """Version each existing file in ``paths`` (a directory: its files, generated folders skipped) under the
    store. An item may be ``(path, match)``: a walk then keeps only the entries ``match(rel, is_dir)`` accepts
    (a matched folder: all of it) — a narrowed `find … -name '*.py' -delete` (§4UY r2 m4). Returns (kept, skipped): kept = version ids ("<rel>@<stamp>"); skipped = "<file>: why" lines, the
    last one "kept N of M …" when the budget stopped the walk.

    §5AT r2 F1 (the module docstring's invariant): a file this request — or ``scope`` within ``window_s`` —
    has already kept a version of, and that still holds what that request left there, is NOT kept again: its
    kept version is the content from before the request, and that is what `restore` must find. Such a file is
    in neither list (nothing new to say).

    §5BB ``removes``: the paths are about to be deleted. A file of the kind above that has changed since its kept
    version is then kept once more, as it is now (`at_delete`)."""
    kept: List[str] = []
    skipped: List[str] = []
    try:
        root = Path(root)
        if not root.is_dir():
            return kept, skipped
    except (TypeError, OSError):
        return kept, skipped
    try:
        sweep()
    except Exception as e:  # noqa: BLE001
        logger.debug("file_versions sweep: %s", e)
    store = _store(root)
    budget_files, budget_bytes = MAX_FILES_PER_CALL, MAX_BYTES_PER_CALL
    seen = 0
    spent = False
    folder_took: Optional[dict] = None                # §5BB: what this walk of a whole folder takes
    generated: List[str] = []                         # §5AT m2: generated folders the walk did not enter
    stamp = _stamp()
    who = _scope_now(scope)

    def _generated(folder) -> None:
        try:
            rel = _rel_of(Path(folder), root)
            if rel is not None and len(generated) < 50:
                generated.append(rel.as_posix() + "/")
                if folder_took is not None:
                    folder_took["generated"].append(rel.as_posix() + "/")
        except Exception:  # noqa: BLE001
            pass

    def _one(p: Path) -> None:
        nonlocal budget_files, budget_bytes, seen, spent
        rel = _relative(p, root)
        if rel is None:
            return
        try:
            st = os.lstat(p)
        except OSError:
            return
        is_link = stat.S_ISLNK(st.st_mode)
        if not is_link and (not stat.S_ISREG(st.st_mode) or st.st_size == 0):
            if folder_took is not None and stat.S_ISREG(st.st_mode) and len(folder_took["empty"]) < _FOLDER_EMPTY_MAX:
                folder_took["empty"].append([rel.as_posix(), stat.S_IMODE(st.st_mode) & 0o777])
            return                                    # an empty file loses nothing; a FIFO is never read
        mark = (store.name, rel.as_posix())
        mine = _first_keep[mark] if who and _already_kept(mark, who, window_s) else None
        before = f"{rel.as_posix()}@{mine[5]}" if mine and mine[5] else ""
        if mine and removes and mine[6] == stamp + _AT_DELETE:
            before = f"{rel.as_posix()}@{mine[6]}"     # `rm -f d/*.txt; rm -rf d` names it twice in one call
        if before and st.st_mode & 0o111:
            _carry_exec_bits(before, st.st_mode, root)
        if mine and (not removes or (before and _holds_now(before, root))):
            if folder_took is not None and before:
                folder_took["files"].append(before)
            return                                    # §5AT r2 F1: this request's "before" is already kept

        def _not_kept(why: str) -> None:
            if before:
                why += "; it is kept as it was before this request"
                if folder_took is not None:
                    folder_took["files"].append(before)
            skipped.append(f"{rel.as_posix()}: {why}")
        seen += 1
        size = 0 if is_link else st.st_size
        if size > MAX_FILE_BYTES:
            _not_kept(f"{size:,} bytes, over the {MAX_FILE_BYTES // (1024 * 1024)} MB version limit")
            return
        if budget_files <= 0 or size > budget_bytes:
            spent = True
            if before and folder_took is not None:
                folder_took["files"].append(before)
            return
        folder = _safe_dir(store, rel.parent)
        if folder is None:
            _not_kept("the version folder is not safe to write")
            return
        at = stamp + _AT_DELETE if mine else stamp
        dest = folder / f"{rel.name}@{at}"
        real = _real_store(store)
        if real is None or not _inside(os.path.realpath(dest.parent), real):
            _not_kept("the version folder is not safe to write")
            return
        try:
            _copy_one(Path(os.path.realpath(root)) / rel, dest, src_root=Path(os.path.realpath(root)))
        except (OSError, ValueError) as e:
            _not_kept(type(e).__name__)
            return
        _carry_outside_row(p, dest)                     # §4UY N6: a kept version of outside bytes is outside
        budget_files -= 1
        budget_bytes -= size
        kept.append(f"{rel.as_posix()}@{at}")
        if folder_took is not None:
            folder_took["files"].append(kept[-1])
        if mine:
            if mine[6]:                                 # one per request, or a delete-and-write loop fills the slots
                _drop_version(store, f"{rel.as_posix()}@{mine[6]}")
            mine[6] = at
        elif who:
            _mark_kept(mark, who, os.path.join(os.path.realpath(root), str(rel)),
                       _file_sig(None, st), stamp)        # the stamp from BEFORE the copy
        forced = _prune(folder, rel.name)
        if forced:
            skipped.append(f"{rel.as_posix()}: {len(forced)} earlier version(s) dropped ({', '.join(forced[:2])}"
                           f"{' …' if len(forced) > 2 else ''}) — one file's versions are held under "
                           f"{MAX_BYTES_PER_FILE // (1024 * 1024)} MB")

    for raw in paths or ():
        if spent:
            break
        match = None
        if isinstance(raw, tuple):
            raw, match = raw                          # §4UY r2 m4: a narrowed find — only what it can match
        try:
            p = Path(raw)
            if not p.is_absolute():
                p = root / p
            if p.is_dir() and not p.is_symlink():
                if p.name in SKIP_DIRS:
                    _generated(p)
                    continue                          # `rm -rf node_modules build`: rebuilt, never written
                folder_took = ({"files": [], "empty": [], "dirs": [], "generated": [], "not_kept": []}
                               if match is None else None)
                _skips = len(skipped)
                taken: List[str] = []                 # folders the filter matched: everything under them goes
                for d, dirs, names, _dfd in _walk_pinned(p, root):
                    def _is_link(x, _dfd=_dfd):
                        try:
                            return stat.S_ISLNK(os.stat(x, dir_fd=_dfd, follow_symlinks=False).st_mode)
                        except OSError:
                            return False
                    links = sorted(x for x in dirs if _is_link(x) and x not in names)
                    _drel = _rel_of(Path(d), root) if folder_took is not None else None
                    if _drel is not None:
                        if not dirs and not names and len(folder_took["dirs"]) < _FOLDER_EMPTY_MAX:
                            folder_took["dirs"].append(_drel.as_posix())
                        if ".git" in dirs:
                            skipped.append(f"{_drel.as_posix()}/.git/: version control data is not kept")
                    for x in sorted(dirs):
                        if x in SKIP_DIRS and not _is_link(x):
                            _generated(os.path.join(d, x))
                    dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and x not in _SKIP_PARTS
                                     and not _is_link(x))
                    drel = os.path.relpath(d, p)
                    drel = "" if drel == "." else drel
                    whole = match is None or any(d == t or d.startswith(t + os.sep) for t in taken)
                    if not whole:
                        taken += [os.path.join(d, x) for x in dirs if match(os.path.join(drel, x), True)]
                    for n in sorted(names) + links:
                        if not whole and not match(os.path.join(drel, n), False):
                            continue
                        _one(Path(d) / n)
                        if spent:
                            break
                    if spent:
                        break
                if folder_took is not None:
                    folder_took["not_kept"] = skipped[_skips:][:20] + (["the rest: over the version budget of one call"]
                                                                       if spent else [])
                    _note_folder(store, _rel_of(p, root), stamp, folder_took)
                    folder_took = None
            elif os.path.lexists(p) and (match is None or match("", False)):
                _one(p)
        except Exception as e:  # noqa: BLE001 — a version is never a reason to fail the write
            logger.debug("file_versions: %s not kept: %s", raw, e)
    if generated:
        # §5AT m2: said, not silent — a report under out/ or an env/ file went with the folder and no copy
        skipped.append("nothing under " + ", ".join(generated[:4]) + (" …" if len(generated) > 4 else "")
                       + " (generated folders are not versioned)")
    if spent:
        skipped.append(f"kept {len(kept)} of at least {seen} files — the walk stopped at this call's version "
                       f"budget ({MAX_FILES_PER_CALL} files / {MAX_BYTES_PER_CALL // (1024 * 1024)} MB)")
    return kept, skipped


def _note_folder(store: Path, rel: Optional[Path], stamp: str, took: dict) -> None:
    """§5BB: write what the keep of the whole folder ``rel`` took (`_FOLDER_MARK`). Never raises."""
    try:
        if rel is None or not any(took.values()):
            return
        folder = _safe_dir(store, rel)
        if folder is None:
            return
        fd = os.open(folder / f"{_FOLDER_MARK}@{stamp}",
                     os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            _write_whole(fd, json.dumps(took).encode("utf-8", "surrogatepass"))
        finally:
            os.close(fd)
        _prune(folder, _FOLDER_MARK)
    except (OSError, ValueError) as e:
        logger.warning("file_versions: the list of folder %s was not kept: %s", rel, e)


def versions_note(kept: List[str], skipped: List[str], folder: str = "") -> str:
    """The one sentence a result carries about kept versions ("" when there is nothing to say). ``folder``: the
    versions are those of this deleted folder."""
    if not kept and not skipped:
        return ""
    bits = []
    if kept:
        shown = ", ".join(kept[:3]) + (f" (+{len(kept) - 3} more)" if len(kept) > 3 else "")
        bits.append(f"previous version kept: {shown} — file_system(operation='restore', path="
                    + (f"'{folder}') brings the folder back" if folder else "…) brings it back"))
    if skipped:
        bits.append("NOT kept: " + "; ".join(skipped[:3]) + (" …" if len(skipped) > 3 else ""))
    return "[" + "; ".join(bits) + "]"


def _version_folder(path, root) -> Tuple[Optional[Path], Optional[Path]]:
    root = Path(root)
    p = Path(path)
    rel = _relative(p if p.is_absolute() else root / p, root)
    if rel is None:
        return None, None
    store = _store(root)
    folder = store / rel.parent
    try:
        real = _real_store(store)
        if (real is None or not folder.is_dir() or folder.is_symlink()
                or not _inside(os.path.realpath(folder), real)):
            return rel, None
    except OSError:
        return rel, None
    return rel, folder


def list_versions(path, root) -> List[str]:
    """The kept versions of ``path`` (workspace-relative ids "<rel>@<stamp>"), oldest first. §5AT M1: only the
    entries named exactly ``<its name>@<stamp>``; m1: never one past MAX_AGE_S (and a listing sweeps, so the
    expiry does not wait for the next overwrite)."""
    try:
        sweep()
    except Exception as e:  # noqa: BLE001
        logger.debug("file_versions sweep: %s", e)
    try:
        rel, folder = _version_folder(path, root)
        if folder is None:
            return []
        return sorted(f"{(rel.parent / p.name).as_posix()}" for p in folder.iterdir()
                      if _is_version_of(p.name, rel.name) and not _expired(p.name))
    except OSError:
        return []


def other_spellings(path, root) -> List[str]:
    """§5AT m4: the names in ``path``'s version folder that are the same name in another spelling (case,
    Unicode form) and have versions — for the "no kept versions" message. The store keeps a version under
    the spelling the tool was given; a lookup matches that spelling exactly (never a fold: on a
    case-sensitive disk `Readme.md` and `README.md` are two files)."""
    try:
        from ..utils.host_paths import fold_name
        rel, folder = _version_folder(path, root)
        if folder is None:
            return []
        want = fold_name(rel.name)
        names = {sv[0] for sv in (split_version(p.name) for p in folder.iterdir() if not _expired(p.name)) if sv}
        return sorted((rel.parent / n).as_posix() for n in names if n != rel.name and fold_name(n) == want)
    except Exception:  # noqa: BLE001
        return []


def drop_versions(path, root) -> int:
    """§5AT m1: remove every kept version of ``path`` — a file the owner asked to FORGET is not brought back by
    `restore`. Returns how many were removed. Never raises."""
    n = 0
    try:
        rel, folder = _version_folder(path, root)
        real = _real_store(_store(Path(root)))
        if folder is None or real is None:
            return 0
        from ..utils.host_paths import unlink_under
        for p in list(folder.iterdir()):
            if _is_version_of(p.name, rel.name):
                try:
                    unlink_under(Path(real), Path(os.path.realpath(folder)) / p.name)
                    n += 1
                except (OSError, ValueError):
                    pass
    except Exception as e:  # noqa: BLE001
        logger.warning("file_versions: versions of %s not dropped: %s", path, e)
    return n


def version_path(version_id: str, root) -> Optional[Path]:
    """The store path of a version id of the workspace ``root``, verified inside the store (None otherwise)."""
    store = _store(root)
    v = str(version_id or "").strip().lstrip("/")
    if split_version(v) is None or _expired(v):
        return None
    p = store / v
    try:
        real = _real_store(store)
        if real is None or not _inside(os.path.realpath(p.parent), real) or not os.path.lexists(p):
            return None
    except OSError:
        return None
    return p


def _mode_to_restore(stored: int, first: bytes, dfd: int, name: str) -> Tuple[int, str]:
    """§5BB: (permission bits, what to say) for a version stored with the bits ``stored``. An old version has none:
    it gets those of the file it replaces, else 0755 for a script (`#!`) and 0644 for anything else, and that is said."""
    if stored == _MODE_PRIVATE:
        return 0o600, ""
    if stored != _MODE_NOT_RECORDED:
        return stored, ""
    try:
        now = os.stat(name, dir_fd=dfd, follow_symlinks=False)
        if stat.S_ISREG(now.st_mode):
            return stat.S_IMODE(now.st_mode) & 0o777, ""
    except OSError:
        pass
    bits = 0o755 if first == b"#!" else 0o644
    return bits, f"this old version did not record the file's mode: it is {bits:04o} now"


def _restore_into(src: Path, real_root: Path, target: Path) -> str:
    """Write the stored version ``src`` (a host store file, or a kept LINK) to ``target`` in the workspace:
    a link is recreated as a link, a file atomically with the version's mtime and mode — all relative to the
    pinned parent of ``target`` (missing folders created there, never through a link). Returns what to say about
    the mode ("" when it was recorded)."""
    note, first = "", b""
    import secrets
    from ..utils.host_paths import pinned_parent, _block_if_regular
    st = os.lstat(src)
    with pinned_parent(real_root, target, create_dirs=True) as (dfd, name):
        tmp = f".{name}.restore-{os.getpid()}.{secrets.token_hex(4)}"
        try:
            if stat.S_ISLNK(st.st_mode):
                os.symlink(os.readlink(src), tmp, dir_fd=dfd)
            else:
                fi = os.open(src, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
                try:
                    if not stat.S_ISREG(_block_if_regular(fi).st_mode):
                        raise OSError(errno.EINVAL, "not a regular file")
                    fo = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                                 0o600, dir_fd=dfd)
                    try:
                        while True:
                            buf = os.read(fi, 1 << 20)
                            if not buf:
                                break
                            _write_whole(fo, buf)
                            first = first or buf[:2]
                        bits, note = _mode_to_restore(stat.S_IMODE(st.st_mode) & 0o777, first, dfd, name)
                        os.fchmod(fo, bits)
                        os.utime(fo, (st.st_atime, st.st_mtime))
                    finally:
                        os.close(fo)
                finally:
                    os.close(fi)
            os.replace(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
            return note
        except BaseException:
            try:
                os.unlink(tmp, dir_fd=dfd)
            except OSError:
                pass
            raise


def _newest(ids: List[str], stands: bool) -> str:
    """The version `restore` takes by itself: the newest, but for a file that is there now not one `at_delete`."""
    return next((v for v in reversed(ids) if not (stands and at_delete(v))), ids[-1])


def restore_version(path, root, version: str = "") -> Tuple[bool, str]:
    """Put a kept version of ``path`` back (the newest, or ``version`` — a stamp or a full id). The file it
    replaces is kept as a version first. Returns (ok, message)."""
    root = Path(root)
    vs = list_versions(path, root)
    if not vs:
        _rel = _relative(Path(path) if Path(path).is_absolute() else root / path, root)
        _shown = _rel.as_posix() if _rel is not None else Path(str(path)).name     # never a host path
        _other = other_spellings(path, root)
        return False, (f"no kept versions of '{_shown}'"
                       + (f" — versions are kept under another spelling of that name: {', '.join(_other[:3])} "
                          f"(restore with that path)" if _other else ""))
    want = str(version or "").strip()
    if want:
        pick = next((v for v in reversed(vs) if v == want or v.endswith("@" + want)), None) or next(
            (v for v in reversed(vs) if v.rsplit("@", 1)[1].startswith(want)), None)
    else:
        pick = _newest(vs, os.path.lexists(Path(os.path.realpath(root)) / split_version(vs[-1])[0]))
    if pick is None:
        return False, f"no version '{want}' of '{path}' — kept: " + ", ".join(v.rsplit("@", 1)[1] for v in vs)
    ok, kept, said = _put_version_back(pick, root)
    if not ok:
        return False, said
    rel = split_version(pick)[0]
    if at_delete(pick):
        _older = [v for v in vs if v < pick and not at_delete(v)]
        said += " (as it was when it was deleted" + (
            f"; as it was before that request: version='{_older[-1].rsplit('@', 1)[1]}'" if _older else "") + ")"
    return True, (f"restored '{rel}' from version {pick.rsplit('@', 1)[1]}"
                  + (f" (the content it replaced is kept as {kept})" if kept else "") + said)


def _put_version_back(pick: str, root: Path) -> Tuple[bool, str, str]:
    """Write the kept version ``pick`` to its file, keeping what stands there first → (ok, the id that content is
    kept under, what else to say — the reason when not ok)."""
    src = version_path(pick, root)
    if src is None:
        return False, "", f"version '{pick}' is not readable"
    real_root = Path(os.path.realpath(root))
    target = real_root / split_version(pick)[0]       # an id of this store: made from a path inside the root
    if _relative(target, root) != Path(split_version(pick)[0]):
        return False, "", f"a folder on the way to '{split_version(pick)[0]}' is a link now"
    from ..utils.host_paths import lstat_under
    try:
        lstat_under(real_root, target)
        _exists = True
    except (OSError, ValueError):
        _exists = False
    kept, _sk = keep_previous([target], root) if _exists else ([], [])
    # §5AT M2: a current file that could NOT be kept (over the size limit, an unsafe store) is replaced like
    # any other overwrite — and the result says so, as every other overwrite's does (it said nothing)
    _lost = (f" (the content it replaced was NOT kept: {'; '.join(_sk[:3])})" if _sk and not kept else
             " (the content it replaced was this request's own change and was not kept)" if _exists and not kept
             and _file_sig(target) and os.lstat(target).st_size else "")
    if not _exists:
        writes_missing(target, root)                    # what this restore makes is the request's own
    try:
        # §4XC r2: the workspace side — folders made, the version written and renamed — goes through the
        # pinned walk from the workspace's real root (by-path mkdir/os.replace followed a swapped folder)
        _mode = _restore_into(src, real_root, target)
        _carry_outside_row(src, target)                 # §4UY N6: restored outside bytes keep their row
    except (OSError, ValueError) as e:
        return False, "", f"restore failed: {type(e).__name__}: {e}"
    return True, (kept[0] if kept else ""), _lost + (f" ({_mode})" if _mode else "")


# ── a folder (§5BB) ───────────────────────────────────────────────────────────────────────────────────────

def _folder_rel(path, root) -> Tuple[Optional[Path], Optional[Path]]:
    """(the folder's workspace-relative path, its folder in the store or None)."""
    p = Path(path)
    rel, _parent = _version_folder(p if p.is_absolute() else Path(root) / p, root)
    if rel is None:
        return None, None
    store = _store(Path(root))
    real = _real_store(store)
    folder = store / rel
    if real is None or not folder.is_dir() or folder.is_symlink() or not _inside(os.path.realpath(folder), real):
        return rel, None
    return rel, folder


def folder_deletes(path, root) -> List[str]:
    """The stamps of the kept deletes of the whole folder ``path``, oldest first."""
    _rel, folder = _folder_rel(path, root)
    if folder is None:
        return []
    try:
        return sorted(split_version(n)[1] for n in os.listdir(folder)
                      if _is_version_of(n, _FOLDER_MARK) and not _expired(n))
    except OSError:
        return []


def versions_below(path, root) -> dict:
    """``{file: [stamps, oldest first]}`` for every file with kept versions below the folder ``path``."""
    try:
        sweep()
    except Exception as e:  # noqa: BLE001
        logger.debug("file_versions sweep: %s", e)
    rel, folder = _folder_rel(path, root)
    out: dict = {}
    if folder is None:
        return out
    from ..utils.host_paths import walk_fd
    real = os.path.realpath(folder)
    try:
        for d, dirs, names, dfd in walk_fd(real, None):
            below = os.path.relpath(d, real)
            for n in names + [x for x in dirs if _is_link_at(dfd, x)]:
                sv = split_version(n)
                if sv is None or sv[0] == _FOLDER_MARK or _expired(n):
                    continue
                out.setdefault((rel / below / sv[0]).as_posix(), []).append(sv[1])
    except OSError as e:
        logger.warning("file_versions: the versions below %s were not all listed: %s", rel, e)
    return {f: sorted(out[f]) for f in sorted(out)}


def _holds_now(version_id: str, root: Path) -> bool:
    """The file already holds exactly what this version holds (so there is nothing to bring back)."""
    from ..utils.host_paths import read_capped
    src = version_path(version_id, root)
    real_root = Path(os.path.realpath(root))
    try:
        if src is None or src.is_symlink():
            return False
        want = read_capped(src, MAX_FILE_BYTES + 1)
        return read_capped(real_root / split_version(version_id)[0], len(want) + 1, root=real_root) == want
    except (OSError, ValueError):
        return False


def _make_empty(rel: str, bits: int, root: Path) -> bool:
    """An empty file of a deleted folder again, unless something stands at its name. True when it was made."""
    from ..utils.host_paths import pinned_parent
    real_root = Path(os.path.realpath(root))
    with pinned_parent(real_root, real_root / rel, create_dirs=True) as (dfd, name):
        try:
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600, dir_fd=dfd)
        except FileExistsError:
            return False
        try:
            os.fchmod(fd, int(bits) & 0o777)
        finally:
            os.close(fd)
    return True


def _make_dir(rel: str, root: Path) -> bool:
    """An empty folder of a deleted folder again. True when it was made."""
    from ..utils.host_paths import pinned_parent
    real_root = Path(os.path.realpath(root))
    with pinned_parent(real_root, real_root / rel, create_dirs=True) as (dfd, name):
        try:
            os.mkdir(name, 0o755, dir_fd=dfd)
            return True
        except FileExistsError:
            return False


def restore_folder(path, root, version: str = "") -> Tuple[List[str], List[str], str]:
    """§5BB: bring back what the latest delete of the folder ``path`` took and is not there now. With ``version`` (the
    stamp of a delete) all that this delete took: a file that stands there with other content is replaced, and
    that content is kept as a version first. Without a recorded delete (one from before this was written, files
    deleted one by one): the newest version of each file below it that is not there now.
    → (files written and empty folders made (with a `/`), reasons why others were not, the message)."""
    root = Path(root)
    rel, folder = _folder_rel(path, root)
    shown = rel.as_posix() if rel is not None else Path(str(path)).name
    want = str(version or "").strip().rsplit("@", 1)[-1]
    stamps = folder_deletes(path, root)
    pick = next((s for s in reversed(stamps) if s.startswith(want)), None) if stamps else None
    if pick is None and want:
        return [], [], f"no delete '{want}' of the folder '{shown}'" + (
            " — kept: " + ", ".join(stamps) if stamps else " is recorded")
    ids: List[str] = []
    empty: List[list] = []
    failed: List[str] = []
    dirs: List[str] = []
    generated: List[str] = []
    real_root = Path(os.path.realpath(root))
    if pick is not None:
        from ..utils.host_paths import read_capped
        try:
            took = json.loads(read_capped(folder / f"{_FOLDER_MARK}@{pick}", 64 * 1024 * 1024)
                              .decode("utf-8", "surrogatepass"))
            ids = [str(x) for x in took.get("files") or []]
            empty = [x for x in took.get("empty") or [] if isinstance(x, list) and len(x) == 2]
            failed = [f"{x} (not kept at the delete)" for x in took.get("not_kept") or []]
            dirs = [str(x) for x in took.get("dirs") or []]
            generated = [str(x) for x in took.get("generated") or []]
        except (OSError, ValueError, AttributeError) as e:
            return [], [], f"what the delete of '{shown}' took cannot be read ({type(e).__name__})"
    else:
        ids = [f"{f}@{st[-1]}" for f, st in versions_below(path, root).items() if not os.path.lexists(real_root / f)]
    # every id is a file below THIS folder, whatever the list says
    ids = [i for i in ids if split_version(i) and i.startswith(shown + "/") and ".." not in Path(i).parts]
    done: List[str] = []
    replaced: List[str] = []
    said: List[str] = []
    left: List[str] = []
    same = 0
    for i in ids:
        f = split_version(i)[0]
        if _holds_now(i, root):
            same += 1
            continue
        if not want and os.path.lexists(real_root / f):
            left.append(f)                            # only what is missing, unless the delete is named
            continue
        ok, kept, more = _put_version_back(i, root)
        if not ok:
            failed.append(f"{f}: {more}")
            continue
        done.append(f)
        if kept:
            replaced.append(kept)
        if more:
            said.append(f"{f}{more}")
    for f, bits in empty:
        try:
            if str(f).startswith(shown + "/") and ".." not in Path(str(f)).parts and _make_empty(str(f), bits, root):
                done.append(str(f))
        except (OSError, ValueError, TypeError) as e:
            failed.append(f"{f}: {type(e).__name__}")

    made: List[str] = []
    for f in dirs:
        try:
            if (f == shown or f.startswith(shown + "/")) and ".." not in Path(f).parts:
                if _make_dir(f, root):
                    made.append(f + "/")
        except (OSError, ValueError) as e:
            failed.append(f"{f}/: {type(e).__name__}")

    def _some(items: List[str], n: int = 5) -> str:
        return ", ".join(items[:n]) + (f" (+{len(items) - n} more)" if len(items) > n else "")
    if not done and not failed and not same and not left and not dirs and not generated:
        return [], [], f"nothing is kept below the folder '{shown}' that is not there now"
    msg = (f"{len(done)} file(s) of the folder '{shown}' " + (f"from its delete of {pick}" if pick else
           "that were not there, each in its newest version") + (f": {_some(done)}" if done else ""))
    if same:
        msg += f"; {same} already held that content"
    if made:
        msg += f"; {len(made)} empty folder(s): {_some(made)}"
    if left:
        msg += (f"; {len(left)} are there now with other content and were left as they are: {_some(left)} "
                f"(version='{pick}' puts those of the delete in their place)")
    if generated:
        msg += f"; not in it: {_some(generated)} (generated folders are not kept)"
    if replaced:
        msg += f"; newer content was replaced and is kept: {_some(replaced)}"
    if said:
        msg += f"; {_some(said)}"
    if failed:
        msg += f"; NOT restored: {_some(failed)}"
    return done + made, failed, msg
