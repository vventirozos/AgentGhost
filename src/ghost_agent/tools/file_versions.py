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

What is versioned: what a TOOL overwrites or deletes — `file_system` write/replace/download/delete and the
paths a shell command names (`rm`, `>`, `sed -i`, `cp` onto, …). A program writing a file itself (python
`open(…, 'w')`) is not.

Bounds: a file larger than ``MAX_FILE_BYTES`` is not copied; one call keeps at most ``MAX_FILES_PER_CALL``
files / ``MAX_BYTES_PER_CALL`` bytes and STOPS walking when that budget is spent ("kept N of M"); a walk skips
generated folders (``SKIP_DIRS``: dist, build, target, .next, node_modules, venvs, caches); each file keeps its
newest ``KEEP_PER_FILE`` versions; versions older than ``MAX_AGE_S`` (14 days, operator decision) expire, and
the whole store is held under ``MAX_STORE_BYTES`` oldest-first. Never raises: a version that cannot be kept is
reported, never a reason to block the write.
"""

from __future__ import annotations

import errno
import logging
import os
import stat
import time
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger("GhostAgent")

STORE_REL = Path("system") / "file_versions"
KEEP_PER_FILE = 5
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_FILES_PER_CALL = 200
MAX_BYTES_PER_CALL = 50 * 1024 * 1024
MAX_AGE_S = 14 * 86400
MAX_STORE_BYTES = 500 * 1024 * 1024
#: how often (seconds) a keep sweeps the store for expired versions and the total cap
SWEEP_EVERY_S = 3600.0
#: never versioned: the store itself, version control, the services registry
_SKIP_PARTS = frozenset({".ghost_versions", ".git", ".services"})
#: a WALK (a deleted folder) does not descend into generated folders — their content is rebuilt, not written
SKIP_DIRS = frozenset({"node_modules", "dist", "build", "target", ".next", ".nuxt", "out", "__pycache__",
                       ".venv", "venv", "env", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox",
                       ".cache", ".gradle", "coverage", ".parcel-cache", ".turbo"})
_last_sweep = 0.0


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
                os.write(fo, buf)
                n += len(buf)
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


def _prune(folder: Path, name: str) -> None:
    store = store_root()
    try:
        real = _real_store(store) if store.exists() else None
        if real is None or folder.is_symlink() or not _inside(os.path.realpath(folder), real):
            return
        # §4XC r2: listed and unlinked relative to ONE fd on the folder, opened through the pinned walk from
        # GHOST_HOME (a folder swapped for a link after the check is refused, never listed or emptied)
        from ..utils.host_paths import _open_dirs_from, rel_parts_under
        fd = _open_dirs_from(Path(real), rel_parts_under(Path(real), Path(os.path.realpath(folder))))
    except (OSError, ValueError):
        return
    try:
        olds = sorted(n for n in os.listdir(fd) if n.startswith(name + "@"))
        for n in olds[:-KEEP_PER_FILE]:
            try:
                os.unlink(n, dir_fd=fd)                 # unlink never follows a link
            except OSError:
                pass
    except OSError:
        pass
    finally:
        os.close(fd)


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
        s = name.rsplit("@", 1)[1].rstrip("Z")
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


def keep_previous(paths: Iterable, root) -> Tuple[List[str], List[str]]:
    """Version each existing file in ``paths`` (a directory: its files, generated folders skipped) under the
    store. An item may be ``(path, match)``: a walk then keeps only the entries ``match(rel, is_dir)`` accepts
    (a matched folder: all of it) — a narrowed `find … -name '*.py' -delete` (§4UY r2 m4). Returns (kept, skipped): kept = version ids ("<rel>@<stamp>"); skipped = "<file>: why" lines, the
    last one "kept N of M …" when the budget stopped the walk."""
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
    stamp = _stamp()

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
            return                                    # an empty file loses nothing; a FIFO is never read
        seen += 1
        size = 0 if is_link else st.st_size
        if size > MAX_FILE_BYTES:
            skipped.append(f"{rel.as_posix()}: {size:,} bytes, over the {MAX_FILE_BYTES // (1024 * 1024)} MB "
                           "version limit")
            return
        if budget_files <= 0 or size > budget_bytes:
            spent = True
            return
        folder = _safe_dir(store, rel.parent)
        if folder is None:
            skipped.append(f"{rel.as_posix()}: the version folder is not safe to write")
            return
        dest = folder / f"{rel.name}@{stamp}"
        real = _real_store(store)
        if real is None or not _inside(os.path.realpath(dest.parent), real):
            skipped.append(f"{rel.as_posix()}: the version folder is not safe to write")
            return
        try:
            _copy_one(Path(os.path.realpath(root)) / rel, dest, src_root=Path(os.path.realpath(root)))
        except (OSError, ValueError) as e:
            skipped.append(f"{rel.as_posix()}: {type(e).__name__}")
            return
        _carry_outside_row(p, dest)                     # §4UY N6: a kept version of outside bytes is outside
        budget_files -= 1
        budget_bytes -= size
        kept.append(f"{rel.as_posix()}@{stamp}")
        _prune(folder, rel.name)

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
                    continue                          # `rm -rf node_modules build`: rebuilt, never written
                taken: List[str] = []                 # folders the filter matched: everything under them goes
                for d, dirs, names, _dfd in _walk_pinned(p, root):
                    def _is_link(x, _dfd=_dfd):
                        try:
                            return stat.S_ISLNK(os.stat(x, dir_fd=_dfd, follow_symlinks=False).st_mode)
                        except OSError:
                            return False
                    links = sorted(x for x in dirs if _is_link(x) and x not in names)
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
            elif os.path.lexists(p) and (match is None or match("", False)):
                _one(p)
        except Exception as e:  # noqa: BLE001 — a version is never a reason to fail the write
            logger.debug("file_versions: %s not kept: %s", raw, e)
    if spent:
        skipped.append(f"kept {len(kept)} of at least {seen} files — the walk stopped at this call's version "
                       f"budget ({MAX_FILES_PER_CALL} files / {MAX_BYTES_PER_CALL // (1024 * 1024)} MB)")
    return kept, skipped


def versions_note(kept: List[str], skipped: List[str]) -> str:
    """The one sentence a result carries about kept versions ("" when there is nothing to say)."""
    if not kept and not skipped:
        return ""
    bits = []
    if kept:
        shown = ", ".join(kept[:3]) + (f" (+{len(kept) - 3} more)" if len(kept) > 3 else "")
        bits.append(f"previous version kept: {shown} — file_system(operation='restore', path=…) brings it back")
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
    """The kept versions of ``path`` (workspace-relative ids "<rel>@<stamp>"), oldest first."""
    try:
        rel, folder = _version_folder(path, root)
        if folder is None:
            return []
        return sorted(f"{(rel.parent / p.name).as_posix()}" for p in folder.iterdir()
                      if p.name.startswith(rel.name + "@"))
    except OSError:
        return []


def version_path(version_id: str, root) -> Optional[Path]:
    """The store path of a version id of the workspace ``root``, verified inside the store (None otherwise)."""
    store = _store(root)
    v = str(version_id or "").strip().lstrip("/")
    if "@" not in v:
        return None
    p = store / v
    try:
        real = _real_store(store)
        if real is None or not _inside(os.path.realpath(p.parent), real) or not os.path.lexists(p):
            return None
    except OSError:
        return None
    return p


def _restore_into(src: Path, real_root: Path, target: Path) -> None:
    """Write the stored version ``src`` (a host store file, or a kept LINK) to ``target`` in the workspace:
    a link is recreated as a link, a file atomically with the version's mtime — all relative to the pinned
    parent of ``target`` (missing folders created there, never through a link)."""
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
                            os.write(fo, buf)
                        os.utime(fo, (st.st_atime, st.st_mtime))
                    finally:
                        os.close(fo)
                finally:
                    os.close(fi)
            os.replace(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
        except BaseException:
            try:
                os.unlink(tmp, dir_fd=dfd)
            except OSError:
                pass
            raise


def restore_version(path, root, version: str = "") -> Tuple[bool, str]:
    """Put a kept version of ``path`` back (the newest, or ``version`` — a stamp or a full id). The file it
    replaces is kept as a version first. Returns (ok, message)."""
    root = Path(root)
    vs = list_versions(path, root)
    if not vs:
        return False, f"no kept versions of '{path}'"
    want = str(version or "").strip()
    pick = vs[-1] if not want else next((v for v in reversed(vs) if v == want or v.endswith("@" + want)
                                         or v.rsplit("@", 1)[1].startswith(want)), None)
    if pick is None:
        return False, f"no version '{want}' of '{path}' — kept: " + ", ".join(v.rsplit("@", 1)[1] for v in vs)
    src = version_path(pick, root)
    rel = _relative(Path(path) if Path(path).is_absolute() else root / path, root)
    if src is None or rel is None:
        return False, f"version '{pick}' is not readable"
    real_root = Path(os.path.realpath(root))
    target = real_root / rel                          # rel came from _relative: its folder is inside root
    from ..utils.host_paths import lstat_under
    try:
        lstat_under(real_root, target)
        _exists = True
    except (OSError, ValueError):
        _exists = False
    kept, _sk = keep_previous([target], root) if _exists else ([], [])
    try:
        # §4XC r2: the workspace side — folders made, the version written and renamed — goes through the
        # pinned walk from the workspace's real root (by-path mkdir/os.replace followed a swapped folder)
        _restore_into(src, real_root, target)
        _carry_outside_row(src, target)                 # §4UY N6: restored outside bytes keep their row
    except (OSError, ValueError) as e:
        return False, f"restore failed: {type(e).__name__}: {e}"
    return True, (f"restored '{rel.as_posix()}' from version {pick.rsplit('@', 1)[1]}"
                  + (f" (the content it replaced is kept as {kept[0]})" if kept else ""))
