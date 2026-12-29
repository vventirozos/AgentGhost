"""§4XC: the ONE place the host decides where the sandbox ends.

Everything under the bind mount (`$GHOST_HOME/sandbox` → `/workspace`) is
written by code running as root in the container, so any directory in it —
including `projects/` and the active project's own folder — can be swapped for
a symbolic link between two host operations. Two rules follow, and every host
path the agent derives from the sandbox goes through this module:

* **The boundary is the OUTER sandbox root, resolved.** A project-scoped dir
  `<root>/projects/<id>` is a convenience anchor, never a boundary: a check
  "is the target inside the RESOLVED scoped dir" passes for anything once that
  dir is a link to `/` (§4XC C1, reproduced: `file_system` read and wrote host
  files outside the sandbox). `within_sandbox` and `sandbox_boundary` say
  inside-or-not against the outer root only.
* **A planted link at `projects/` or `projects/<id>` is removed, never
  followed** (`repair_scoped_dir`). Unlinking a symlink removes the link, not
  its target, and nothing legitimate keeps a project folder as a link.

Reads of files the sandbox can write go through `read_capped`: no symlink at
the final component (and at none of the components below ``root`` when one is
given), regular files only (a FIFO, `/dev/zero` or a device is refused), and
never more than ``max_bytes`` — a sparse 64 GB `.pid` file or a link to
`/dev/zero` used to be read whole into host memory (§4XC M2).
"""
from __future__ import annotations

import errno as _errno
import os
import stat as _stat
from pathlib import Path
from typing import Optional

#: name of the per-project folder parent inside the sandbox root
PROJECTS_DIR = "projects"


def fold_name(name) -> str:
    """The comparison form of a path component: APFS folds case AND Unicode
    compatibility forms (`Projects`, `projectſ` open `projects/`), so every
    name-based boundary compares NFKC + casefold."""
    import unicodedata
    return unicodedata.normalize("NFKC", str(name)).casefold()


def is_project_scope(sandbox_dir) -> bool:
    """True for a project workspace: ``<root>/projects/<12-hex id>`` (the
    folder name compared folded). A sandbox whose parent merely happens to be
    called "projects" is a root, not a scope."""
    import re as _re
    sd = Path(str(sandbox_dir))
    return (fold_name(sd.parent.name) == PROJECTS_DIR
            and _re.fullmatch(r"[0-9a-f]{12}", fold_name(sd.name)) is not None)


def outer_root(sandbox_dir) -> Path:
    """The outer sandbox root for ``sandbox_dir`` (unresolved): the scope's
    grandparent for a project workspace, else ``sandbox_dir`` itself. THE one
    definition (§4XC r1: `file_system._outer_root` and this disagreed)."""
    sd = Path(str(sandbox_dir))
    return sd.parent.parent if is_project_scope(sd) else sd


def sandbox_boundary(sandbox_dir) -> Path:
    """The resolved outer root: the only directory a host path derived from
    the sandbox may lie inside."""
    return outer_root(sandbox_dir).resolve()


def resolve_path(path) -> Path:
    """``Path.resolve()`` that raises RuntimeError on a symlink loop on every Python. Since 3.13 the stdlib call
    returns the looped path instead, so a check that read the error as "cannot tell, refuse" passed it."""
    p = Path(path)
    try:
        return p.resolve(strict=True)
    except OSError as e:                     # (3.10-3.12 raise the RuntimeError themselves)
        if e.errno == _errno.ELOOP:
            raise RuntimeError(f"Symlink loop from {str(p)!r}") from e
    real = p.resolve()
    try:
        os.stat(real)                        # `missing/../loop`: the strict call stopped at the missing part
    except OSError as e:
        if e.errno == _errno.ELOOP:
            raise RuntimeError(f"Symlink loop from {str(p)!r}") from e
    return real


#: where the container mounts the outer sandbox root (`sandbox.docker.CONTAINER_WORKDIR`; no import from here)
_CONTAINER_ROOT = "workspace"
_MAX_LINKS = 40                              # Linux gives up there too (ELOOP)


def resolve_in_sandbox(path, sandbox_dir) -> Path:
    """`resolve_path` for a path under the outer sandbox root, reading the links on it as the container does: a link
    to ``/workspace/x`` made there names the sandbox root's ``x`` (§5BB: every read of such a link was refused as
    "outside sandbox"). Every other link resolves as on this machine. The result has no link left in it, so a
    containment check on it holds; it may lie OUTSIDE, which is the caller's to refuse. RuntimeError on a loop."""
    p, root = Path(str(path)), sandbox_boundary(sandbox_dir)
    for base in (outer_root(sandbox_dir), root):
        try:
            todo = list(p.relative_to(base).parts)
            break
        except ValueError:
            continue
    else:
        return resolve_path(p)
    todo.reverse()                           # the next component is the last
    done: list = []                          # real components below the root
    links = 0
    while todo:
        part = todo.pop()
        if part == "..":
            if not done:                     # above the root: this machine's reading decides
                return resolve_path(Path(root, "..", *reversed(todo)))
            done.pop()
            continue
        here = os.path.join(str(root), *done, part)
        try:
            target = os.readlink(here)
        except OSError:                      # not a link, or nothing there
            done.append(part)
            continue
        links += 1
        if links > _MAX_LINKS:
            raise RuntimeError(f"Symlink loop from {str(p)!r}")
        parts = [c for c in target.split("/") if c not in ("", ".")]
        if target.startswith("/"):
            if parts[:1] != [_CONTAINER_ROOT]:
                return resolve_path(Path("/", *parts, *reversed(todo)))
            done, parts = [], parts[1:]
        todo.extend(reversed(parts))
    return Path(root, *done)


def within_sandbox(path, sandbox_dir) -> bool:
    """True when ``path`` resolves inside the outer sandbox root (or is it).
    Never raises; an unresolvable path is outside."""
    try:
        root = sandbox_boundary(sandbox_dir)
        real = resolve_path(str(path))
    except (OSError, ValueError, RuntimeError):
        return False
    return real == root or root in real.parents


def _is_link_or_not_dir(p: Path) -> Optional[str]:
    try:
        st = os.lstat(str(p))
    except FileNotFoundError:
        return None
    except OSError as e:
        return f"cannot be inspected ({e.__class__.__name__})"
    if _stat.S_ISLNK(st.st_mode):
        return "is a symbolic link"
    if not _stat.S_ISDIR(st.st_mode):
        return "is not a directory"
    return None


def scoped_dir_refusal(sandbox_dir) -> Optional[str]:
    """A refusal sentence when the scope's own folders are not real
    directories (``projects/`` or ``projects/<id>`` is a link or a file);
    None when sound or when ``sandbox_dir`` is not a project scope. A missing
    folder is sound (it is created on demand)."""
    sd = Path(str(sandbox_dir))
    if fold_name(sd.parent.name) != PROJECTS_DIR:
        return None
    for p in (sd.parent, sd):
        why = _is_link_or_not_dir(p)
        if why:
            return (f"Security Error: the project folder '{p.parent.name}/{p.name}' {why} — "
                    "a project folder inside the sandbox must be a real directory, so file "
                    "operations there were refused (nothing was changed).")
    return None


def repair_scoped_dir(base, pid: str) -> bool:
    """Remove a symbolic link planted at ``<base>/projects`` or
    ``<base>/projects/<pid>`` (the link only — never its target). Returns True
    when it removed one. A non-directory that is not a link is left alone
    (`scoped_dir_refusal` refuses it at use). Never raises."""
    removed = False
    for p in (Path(str(base)) / PROJECTS_DIR, Path(str(base)) / PROJECTS_DIR / str(pid)):
        try:
            if os.path.islink(str(p)):
                os.unlink(str(p))
                removed = True
        except OSError:
            pass
    if removed:
        try:
            from .logging import Icons, pretty_log
            pretty_log("Sandbox Paths",
                       f"removed a symbolic link planted at the project folder ({pid}) — "
                       "a project folder must be a real directory inside the sandbox",
                       level="WARNING", icon=Icons.SHIELD)
        except Exception:  # noqa: BLE001
            pass
    return removed


def _block_if_regular(fd: int, st: Optional[os.stat_result] = None) -> os.stat_result:
    """§4SD: clear O_NONBLOCK once ``fd`` is known to be a regular file (the
    flag only keeps a planted FIFO from wedging the open)."""
    st = st if st is not None else os.fstat(fd)
    if _stat.S_ISREG(st.st_mode):
        os.set_blocking(fd, True)
    return st


#: §4XC r2 D: O_NONBLOCK too — a name swapped for a link to (or for) a FIFO must fail, never wait
_DIR_FLAGS = (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
              | getattr(os, "O_NONBLOCK", 0))


def _open_dirs_from(root: Path, rel_parts, *, create: bool = False) -> int:
    """An fd on ``root/rel_parts…`` opened component by component with
    O_DIRECTORY|O_NOFOLLOW, each relative to its parent's fd. ``create``
    makes a missing component (0o755) relative to its parent's fd first —
    never through a link."""
    fd = os.open(str(root), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        for part in rel_parts:
            if create:
                try:
                    os.mkdir(part, 0o755, dir_fd=fd)
                except FileExistsError:
                    pass
            nfd = os.open(part, _DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = nfd
    except BaseException:
        os.close(fd)
        raise
    return fd


def open_scope_dir(sandbox_dir) -> int:
    """An fd on the sandbox directory ``sandbox_dir`` (a root, or a project
    scope ``<root>/projects/<id>``) opened from the RESOLVED outer root with
    O_NOFOLLOW at every component below it — a scope swapped for a link is
    refused (ELOOP/ENOTDIR), never followed. The caller closes it."""
    sd = Path(str(sandbox_dir))
    parts = (PROJECTS_DIR, sd.name) if is_project_scope(sd) else ()
    return _open_dirs_from(sandbox_boundary(sd), parts)


def rel_parts_under(root, path) -> tuple:
    """The components of ``path`` below ``root`` — refused (ValueError) when
    ``path`` is not under ``root``, is ``root`` itself, or carries ``..``.
    Neither side is resolved here: callers pass the RESOLVED outer root and a
    resolved target, and the walk itself is what refuses a link."""
    r, p = Path(str(root)), Path(str(path))
    try:
        rel = p.relative_to(r)
    except ValueError:
        try:
            rel = p.relative_to(r.resolve())
        except ValueError:
            # §4XC r2: the target spelled through an alias of the root's own
            # ancestors (macOS /var → /private/var): the HIGHEST ancestor of
            # ``path`` that resolves to the root is the root. Nothing below the
            # root is resolved — the walk itself refuses a link there.
            rr = r.resolve()
            for a in reversed(p.parents):
                if a.resolve() == rr:
                    rel = p.relative_to(a)
                    break
            else:
                raise                              # outside
    if not rel.parts or ".." in rel.parts or "." in rel.parts:
        raise ValueError(f"{path!r} is not an entry under {root!r}")
    return rel.parts


class pinned_parent:
    """§4XC r1 (the check-then-use class): the ONE chokepoint every host
    operation on a sandbox entry goes through. Opens the parent directory of
    ``path`` from ``root`` (the resolved OUTER sandbox root, never a project
    scope) component by component with O_NOFOLLOW and yields ``(dir_fd,
    leaf_name)``; every operation is then done relative to that fd, so a
    parent swapped for a link between the caller's check and the use cannot
    move the operation onto the host (reproduced before: reads returned host
    files, deletes removed host folders, writes replaced host files).

        with pinned_parent(root, path) as (dfd, name):
            os.unlink(name, dir_fd=dfd)
    """

    def __init__(self, root, path, *, create_dirs: bool = False):
        self._parts = rel_parts_under(root, path)
        self._root = Path(str(root))
        self._create = create_dirs
        self._fd = None

    def __enter__(self):
        self._fd = _open_dirs_from(self._root, self._parts[:-1], create=self._create)
        return self._fd, self._parts[-1]

    def __exit__(self, *exc):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        return False


def lstat_under(root, path) -> os.stat_result:
    """``lstat`` of the entry, its parents walked without following a link."""
    with pinned_parent(root, path) as (dfd, name):
        return os.stat(name, dir_fd=dfd, follow_symlinks=False)


def open_regular_under(root, path) -> int:
    """A read-only fd on the REGULAR file at ``path`` (no link at any
    component, FIFOs/devices/dirs refused with EINVAL — opened O_NONBLOCK so a
    FIFO cannot wedge the open, blocking restored once it is known regular).
    The caller closes it."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with pinned_parent(root, path) as (dfd, name):
        fd = os.open(name, flags, dir_fd=dfd)
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            raise OSError(_errno.EINVAL, f"{name}: not a regular file")
        _block_if_regular(fd, st)
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_capped(path, max_bytes: int, *, tail: bool = False, root=None) -> bytes:
    """Read at most ``max_bytes`` of ``path`` (the head; the END with
    ``tail=True``), refusing a symlink at the final component, any
    non-regular file, and — when ``root`` is given — a symlink at every
    directory between ``root`` and the file. Raises ``OSError`` (ELOOP,
    ENOTDIR, ENOENT, EINVAL for a non-regular file) or ``ValueError`` (the
    path is not under ``root``); callers treat both as "no readable file"."""
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("read_capped needs a positive max_bytes")
    p = Path(str(path))
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if root is not None:
        with pinned_parent(root, p) as (dfd, name):
            fd = os.open(name, flags, dir_fd=dfd)
    else:
        fd = os.open(str(p), flags)
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            raise OSError(_errno.EINVAL, f"{p.name}: not a regular file")
        _block_if_regular(fd, st)
        if tail and st.st_size > max_bytes:
            os.lseek(fd, st.st_size - max_bytes, os.SEEK_SET)
        chunks, left = [], max_bytes
        while left > 0:
            b = os.read(fd, min(1 << 20, left))
            if not b:
                break
            chunks.append(b)
            left -= len(b)
        return b"".join(chunks)
    finally:
        os.close(fd)


def canonical_fd_path(fd: int) -> Optional[str]:
    """The kernel's own path for an open fd (macOS F_GETPATH; Linux
    /proc/self/fd). None when neither answers."""
    try:
        import fcntl as _fcntl
        if hasattr(_fcntl, "F_GETPATH"):
            raw = _fcntl.fcntl(fd, _fcntl.F_GETPATH, b"\0" * 1024)
            return raw.split(b"\0", 1)[0].decode("utf-8", "surrogateescape")
    except (OSError, ImportError, ValueError):
        pass
    try:
        return os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        return None


def _open_verified(path):
    """``(fd, stat)`` of the REGULAR file at ``path``, opened O_NOFOLLOW|O_NONBLOCK
    and checked to be AT ``path`` by the kernel's own path for the fd (EXDEV
    otherwise); blocking restored once it is known regular. Caller closes."""
    p = Path(str(path))
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(p), flags)
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            raise OSError(_errno.EINVAL, f"{p.name}: not a regular file")
        canon = canonical_fd_path(fd)
        if canon is None or fold_name(canon) != fold_name(str(p)):
            raise OSError(_errno.EXDEV, f"{p.name}: the file is not at the path that was checked")
        _block_if_regular(fd, st)
    except BaseException:
        os.close(fd)
        raise
    return fd, st


def read_capped_verified(path, max_bytes: int, *, tail: bool = False) -> bytes:
    """`read_capped` for a caller with no root to walk from: the file is
    opened O_NOFOLLOW|O_NONBLOCK and then the KERNEL's path for the open fd
    must equal ``path`` (compared folded) — a parent swapped for a link before
    the open puts the fd somewhere else, which is refused (EXDEV) instead of
    read. ``path`` must be the RESOLVED path the caller checked; an fd whose
    path cannot be read is refused too. ``tail``: the LAST ``max_bytes``.

    §4XC r2 D: NOT for sandbox paths — no caller in src uses it any more
    (`read_agent_path` walks from the path's scope instead). Handing it
    ``realpath(p)`` computed at the moment of use makes the check vacuous;
    the enumeration flags that shape."""
    return tail_verified(path, max_bytes)[1] if tail else _read_verified(path, max_bytes)


def _read_verified(path, max_bytes: int) -> bytes:
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("read_capped_verified needs a positive max_bytes")
    fd, _st = _open_verified(path)
    try:
        chunks, left = [], max_bytes
        while left > 0:
            b = os.read(fd, min(1 << 20, left))
            if not b:
                break
            chunks.append(b)
            left -= len(b)
        return b"".join(chunks)
    finally:
        os.close(fd)


def tail_verified(path, max_bytes: int) -> tuple:
    """``(size, last max_bytes)`` of the regular file at ``path`` — opened as
    `read_capped_verified` opens it (no link, no FIFO, the fd AT the path)."""
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("tail_verified needs a positive max_bytes")
    fd, st = _open_verified(path)
    try:
        if st.st_size > max_bytes:
            os.lseek(fd, st.st_size - max_bytes, os.SEEK_SET)
        chunks, left = [], max_bytes
        while left > 0:
            b = os.read(fd, min(1 << 20, left))
            if not b:
                break
            chunks.append(b)
            left -= len(b)
        return st.st_size, b"".join(chunks)
    finally:
        os.close(fd)


def read_text_capped(path, max_bytes: int, *, tail: bool = False, root=None,
                     encoding: str = "utf-8", errors: str = "replace") -> str:
    """`read_capped` decoded."""
    return read_capped(path, max_bytes, tail=tail, root=root).decode(encoding, errors)


def write_bytes_atomic_under(root, path, data: bytes, *, mode: Optional[int] = None,
                             create_dirs: bool = False, keep_mode: bool = True) -> None:
    """Atomically replace ``path`` (under ``root``) with ``data`` without
    following a symlink at any directory between ``root`` and the file: the
    parent is pinned (`pinned_parent`), the temp file is created
    O_CREAT|O_EXCL|O_NOFOLLOW relative to it, and the rename is done relative
    to the same fd — a parent swapped for a link cannot move the write onto
    the host. A LINK at the leaf is replaced by the file (the link itself, never
    its target). ``keep_mode`` keeps an existing regular file's permission
    bits; ``mode`` (default 0o644) applies to a new file. ``data`` may be an open
    binary file: it is written piece by piece, never held whole (§5BA). Raises
    ``OSError``/``ValueError`` on refusal."""
    import secrets as _secrets
    with pinned_parent(root, path, create_dirs=create_dirs) as (dfd, name):
        want = 0o644 if mode is None else mode
        if keep_mode:
            try:
                old = os.stat(name, dir_fd=dfd, follow_symlinks=False)
                if _stat.S_ISREG(old.st_mode):
                    want = _stat.S_IMODE(old.st_mode) & 0o777   # §4XC r2 D: never setuid/setgid/sticky
            except FileNotFoundError:
                pass
        tmp = f".{name}.{os.getpid()}.{_secrets.token_hex(6)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp, flags, 0o600, dir_fd=dfd)
        try:
            try:
                for piece in iter(lambda: data.read(1 << 20), b"") if hasattr(data, "read") else (data,):
                    view = memoryview(piece)
                    while view:
                        n = os.write(fd, view)
                        view = view[n:]
                os.fchmod(fd, want)
                tmp_id = (os.fstat(fd).st_dev, os.fstat(fd).st_ino)
            finally:
                os.close(fd)
            try:
                os.replace(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
            except OSError as e:
                # §4SD on virtiofs: a rename can be reported failed (EAGAIN/EBUSY/
                # ENOENT) and still have happened — the tmp's inode now stands at
                # the name. That is DONE: raising would make the caller's retry
                # write the payload again (an append landed twice).
                if e.errno in _LANDED_ERRNOS and _rename_landed(dfd, tmp, name, tmp_id):
                    return
                raise
        except BaseException:
            try:
                os.unlink(tmp, dir_fd=dfd)
            except OSError:
                pass
            raise


_LANDED_ERRNOS = frozenset({_errno.EAGAIN, _errno.EBUSY, _errno.ENOENT})


def _rename_landed(dfd: int, tmp: str, name: str, tmp_id: tuple) -> bool:
    """True when ``tmp`` is gone and ``name`` IS the tmp's inode (the rename
    happened though it was reported failed)."""
    try:
        os.stat(tmp, dir_fd=dfd, follow_symlinks=False)
        return False
    except FileNotFoundError:
        pass
    except OSError:
        return False
    try:
        st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
    except OSError:
        return False
    return (st.st_dev, st.st_ino) == tmp_id


def write_text_atomic_under(root, path, text: str, *, encoding: str = "utf-8",
                            create_dirs: bool = False) -> None:
    """`write_bytes_atomic_under` for text."""
    write_bytes_atomic_under(root, path, text.encode(encoding), create_dirs=create_dirs)


def append_bytes_under(root, path, data: bytes) -> None:
    """Append ``data`` to the REGULAR file at ``path`` through a pinned parent:
    no link at any component, a FIFO/device refused (opened O_NONBLOCK first),
    a missing file created O_EXCL."""
    flags = (os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0))
    with pinned_parent(root, path) as (dfd, name):
        fd = os.open(name, flags, 0o644, dir_fd=dfd)
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            raise OSError(_errno.EINVAL, f"{name}: not a regular file")
        _block_if_regular(fd, st)
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]
    finally:
        os.close(fd)


def unlink_under(root, path) -> bool:
    """Remove the non-directory entry at ``path`` (a link is removed, never
    followed) through a pinned parent. False when missing; IsADirectoryError
    for a directory."""
    with pinned_parent(root, path) as (dfd, name):
        try:
            st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if _stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(_errno.EISDIR, f"{name}: is a directory")
        os.unlink(name, dir_fd=dfd)
        return True


def readlink_under(root, path) -> str:
    """§4XE r4: the TEXT of the link at ``path`` (read through a pinned parent; the link is never followed).
    OSError (EINVAL) when it is not a link."""
    with pinned_parent(root, path) as (dfd, name):
        return os.readlink(name, dir_fd=dfd)


def symlink_under(root, path, target: str) -> None:
    """§4XE r4: create the link ``path`` → ``target`` (the text as given; nothing is opened or followed) through a
    pinned parent; its parent folders are created (never through a link). An existing entry is refused
    (FileExistsError)."""
    with pinned_parent(root, path, create_dirs=True) as (dfd, name):
        os.symlink(str(target), name, dir_fd=dfd)


def rmdir_under(root, path) -> bool:
    """§4XE r5: remove the EMPTY folder ``path`` through a pinned parent (a link is never followed; a folder with
    anything in it stays). False when it is missing or not empty."""
    with pinned_parent(root, path) as (dfd, name):
        try:
            os.rmdir(name, dir_fd=dfd)
        except (FileNotFoundError, OSError):
            return False
        return True


def rename_under(root, src, dst, *, overwrite: bool = False) -> None:
    """Rename ``src`` to ``dst`` (both under ``root``) with both parents
    pinned; ``dst``'s parent folders are created (never through a link). An
    existing ``dst`` is refused (FileExistsError) unless ``overwrite``."""
    with pinned_parent(root, src) as (sfd, sname):
        with pinned_parent(root, dst, create_dirs=True) as (dfd, dname):
            os.stat(sname, dir_fd=sfd, follow_symlinks=False)     # FileNotFoundError
            if not overwrite:
                try:
                    os.stat(dname, dir_fd=dfd, follow_symlinks=False)
                    raise FileExistsError(_errno.EEXIST, f"{dname}: exists")
                except FileNotFoundError:
                    pass
            os.replace(sname, dname, src_dir_fd=sfd, dst_dir_fd=dfd)


def _copy_fd_into(src_fd: int, dfd: int, name: str, st: os.stat_result) -> None:
    import secrets as _secrets
    tmp = f".{name}.{os.getpid()}.{_secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    out = os.open(tmp, flags, 0o600, dir_fd=dfd)
    try:
        try:
            while True:
                b = os.read(src_fd, 1 << 20)
                if not b:
                    break
                view = memoryview(b)
                while view:
                    n = os.write(out, view)
                    view = view[n:]
            os.fchmod(out, _stat.S_IMODE(st.st_mode))
            try:
                os.utime(out, ns=(st.st_atime_ns, st.st_mtime_ns))
            except OSError:
                pass
        finally:
            os.close(out)
        os.replace(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=dfd)
        except OSError:
            pass
        raise


#: deepest tree `copytree_under`/`rmtree_under` will walk — deeper is refused
#: (an fd per level is held open; a planted 10,000-level tree must not exhaust
#: the agent's descriptors or the recursion limit).
MAX_TREE_DEPTH = 64
#: §4XC r2: the most entries `rmtree_under` removes in one call (a planted
#: huge tree is refused with E2BIG instead of tying a host thread up for minutes)
MAX_TREE_ENTRIES = 200_000


def copy_file_under(root, src, dst, *, overwrite: bool = False) -> None:
    """Copy the REGULAR file ``src`` to ``dst`` (both under ``root``; mode and
    times kept, like ``shutil.copy2``) with both parents pinned and the source
    opened O_NOFOLLOW|O_NONBLOCK (FIFOs/devices refused)."""
    sfd = open_regular_under(root, src)
    try:
        st = os.fstat(sfd)
        with pinned_parent(root, dst, create_dirs=True) as (dfd, dname):
            if not overwrite:
                try:
                    os.stat(dname, dir_fd=dfd, follow_symlinks=False)
                    raise FileExistsError(_errno.EEXIST, f"{dname}: exists")
                except FileNotFoundError:
                    pass
            _copy_fd_into(sfd, dfd, dname, st)
    finally:
        os.close(sfd)


def _rmtree_fd(top_fd: int) -> None:
    """Remove everything inside the directory open at ``top_fd`` without ever
    following a link: entries are lstat'ed relative to their directory's fd,
    sub-dirs opened O_NOFOLLOW|O_DIRECTORY relative to it. Iterative and
    depth-bounded (MAX_TREE_DEPTH): a planted very deep tree is refused
    (ELOOP) instead of exhausting descriptors or the recursion limit.
    ``top_fd`` stays owned by the caller.

    §4XC r2 (M2): LINEAR — each folder is listed ONCE (its names kept with the
    frame, resumed after a sub-folder is done; the old walk re-listed the
    parent after every sub-folder: 30k empty folders took ~700 s), at most
    one fd per level open, and at most MAX_TREE_ENTRIES entries in all
    (E2BIG past it — a planted million-entry tree is refused, not ground
    through)."""
    # frames: [dir fd, name in parent or None, parent fd or None, names, next index]
    stack = [[top_fd, None, None, os.listdir(top_fd), 0]]
    seen = len(stack[0][3])
    if seen > MAX_TREE_ENTRIES:
        raise OSError(_errno.E2BIG, f"tree has more than {MAX_TREE_ENTRIES} entries")
    try:
        while stack:
            fr = stack[-1]
            dfd, names = fr[0], fr[3]
            descended = False
            while fr[4] < len(names):
                name = names[fr[4]]
                fr[4] += 1
                try:
                    st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if _stat.S_ISDIR(st.st_mode):
                    if len(stack) > MAX_TREE_DEPTH:
                        raise OSError(_errno.ELOOP, "tree deeper than MAX_TREE_DEPTH")
                    sub = os.open(name, _DIR_FLAGS, dir_fd=dfd)
                    try:
                        sub_names = os.listdir(sub)
                    except BaseException:
                        os.close(sub)
                        raise
                    seen += len(sub_names)
                    if seen > MAX_TREE_ENTRIES:
                        os.close(sub)
                        raise OSError(_errno.E2BIG, f"tree has more than {MAX_TREE_ENTRIES} entries")
                    stack.append([sub, name, dfd, sub_names, 0])
                    descended = True
                    break
                os.unlink(name, dir_fd=dfd)
            if descended:
                continue
            stack.pop()
            if fr[1] is not None:
                os.close(dfd)
                os.rmdir(fr[1], dir_fd=fr[2])
    except BaseException:
        for fr in stack:
            if fr[1] is not None:
                try:
                    os.close(fr[0])
                except OSError:
                    pass
        raise


def rmtree_under(root, path) -> bool:
    """Delete the directory ``path`` (under ``root``) and everything in it
    with every step relative to a directory fd opened component by component
    with O_NOFOLLOW — a parent swapped for a link between a caller's check
    and the delete cannot move the delete onto the host (§4XC leftovers:
    `purge_state` checked, then `shutil.rmtree`'d the path). A link at
    ``path`` itself is refused (False), a missing path is False. Raises
    ``OSError``/``ValueError`` on a refused parent."""
    with pinned_parent(root, path) as (dfd, name):
        try:
            st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not _stat.S_ISDIR(st.st_mode):
            return False
        sub = os.open(name, _DIR_FLAGS, dir_fd=dfd)
        try:
            _rmtree_fd(sub)
        finally:
            os.close(sub)
        os.rmdir(name, dir_fd=dfd)
        return True


#: §4XC: PIL's MAX_IMAGE_PIXELS for every host decode. PIL WARNS above it and
#: REFUSES (DecompressionBombError) above twice it, so the hard limit is 40M px
#: — an 8K photo is 33M. The default (89.5M, refused only past 179M) let a
#: planted PNG cost ~0.5–0.7 GB of host memory per decode.
MAX_DECODE_PIXELS = 20_000_000


def cap_image_pixels() -> None:
    """Lower ``PIL.Image.MAX_IMAGE_PIXELS`` to MAX_DECODE_PIXELS, process-wide
    (never raises it). Idempotent; called at `tools.file_system` import, which
    every host decode path imports first."""
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001 — no PIL, nothing to cap
        return
    cur = Image.MAX_IMAGE_PIXELS
    if cur is None or cur > MAX_DECODE_PIXELS:
        Image.MAX_IMAGE_PIXELS = MAX_DECODE_PIXELS

def _ensure_outer_root(sandbox_dir) -> None:
    """Create a MISSING outer root (the agent's own folder — never a name the
    sandbox controls: a project scope's root is its grandparent, which exists
    whenever the scope does). Shipped behaviour for an absent sandbox dir was
    `mkdir(parents=True)`; the creating helpers keep it."""
    outer = outer_root(sandbox_dir)
    if not os.path.isabs(str(outer)):
        # §4XC r2 C: a relative root (a test's MagicMock, an unset path) was created RELATIVE TO THE AGENT'S
        # CWD — `<MagicMock id=…>` folders appeared in the repo root. A sandbox root is always absolute.
        raise ValueError(f"the sandbox root is not an absolute path: {str(outer)[:80]!r}")
    if not os.path.lexists(str(outer)):
        os.makedirs(str(outer), exist_ok=True)


def _under_boundary(sandbox_dir, path):
    """``(boundary, the same path spelled under it)`` for a path the caller
    built from ``sandbox_dir`` (unresolved) or from its resolved form; raises
    ``PermissionError`` with the scope refusal when the project's own folders
    are links, ``ValueError`` when the path is outside."""
    refusal = scoped_dir_refusal(sandbox_dir)
    if refusal:
        raise PermissionError(refusal)
    outer = outer_root(sandbox_dir)
    boundary = outer.resolve()
    p = Path(str(path))
    try:
        rel = p.relative_to(outer)
    except ValueError:
        rel = p.relative_to(boundary)
    return boundary, boundary / rel


def write_into_sandbox(sandbox_dir, path, data: bytes, *, mode: Optional[int] = None) -> Path:
    """§4XC r1: a host write of a file the agent itself makes in the sandbox
    (a render, a joined reference): missing folders created and the file
    replaced through the pinned walk from the OUTER root, never by path.
    Returns the path as written (under the resolved root)."""
    _ensure_outer_root(sandbox_dir)
    boundary, target = _under_boundary(sandbox_dir, path)
    write_bytes_atomic_under(boundary, target, data, mode=mode, create_dirs=True)
    return target


def makedirs_in_sandbox(sandbox_dir, path=None) -> None:
    """§4XC r1: `mkdir(parents=True, exist_ok=True)` for ``path`` (default:
    the sandbox dir itself), every component created and opened relative
    to its parent's fd with O_NOFOLLOW — a folder swapped for a link is
    refused (ENOTDIR/ELOOP), never created through."""
    _ensure_outer_root(sandbox_dir)
    boundary, target = _under_boundary(sandbox_dir, path if path is not None else sandbox_dir)
    if target == boundary:
        return
    fd = _open_dirs_from(boundary, rel_parts_under(boundary, target), create=True)
    os.close(fd)


def open_regular_in_sandbox(sandbox_dir, path) -> int:
    """`open_regular_under` from the OUTER root of ``sandbox_dir``."""
    boundary, target = _under_boundary(sandbox_dir, path)
    return open_regular_under(boundary, target)


def read_in_sandbox(sandbox_dir, path, max_bytes: int, *, tail: bool = False) -> bytes:
    """§4XC r1b: `read_capped` of a path built from ``sandbox_dir`` (a root or a
    project scope, resolved or not), walked from the OUTER root with O_NOFOLLOW
    at every folder. PermissionError when the scope's own folders are links,
    ValueError when the path is outside, OSError for a link/FIFO/missing file."""
    boundary, target = _under_boundary(sandbox_dir, path)
    return read_capped(target, max_bytes, tail=tail, root=boundary)


def lstat_in_sandbox(sandbox_dir, path) -> os.stat_result:
    """`lstat_under` from the OUTER root of ``sandbox_dir``."""
    boundary, target = _under_boundary(sandbox_dir, path)
    return lstat_under(boundary, target)


class PinnedFile:
    """§4XC r1b: an fd on a regular sandbox file opened through the pinned walk,
    usable where a PATH is expected by a child process (ffprobe/ffmpeg): its
    ``str()``/``os.fspath()`` is ``/dev/fd/<n>`` and ``pass_fds`` names the fd to
    hand down, so the child reads THIS inode — never whatever the path names by
    the time the child opens it. ``name``/``suffix`` keep the file's own name for
    messages. ``rewind()`` before each child: on macOS /dev/fd/<n> shares the
    offset with the parent's fd."""

    def __init__(self, fd: int, name: str):
        self.fd = fd
        self.name = str(name)
        self.pass_fds = (fd,)

    @property
    def suffix(self) -> str:
        return Path(self.name).suffix

    def __fspath__(self) -> str:
        return f"/dev/fd/{self.fd}"

    def __str__(self) -> str:
        return self.__fspath__()

    def rewind(self) -> None:
        os.lseek(self.fd, 0, os.SEEK_SET)

    def size(self) -> int:
        return os.fstat(self.fd).st_size

    def close(self) -> None:
        if self.fd is not None and self.fd >= 0:
            try:
                os.close(self.fd)
            finally:
                self.fd = -1
                self.pass_fds = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def open_pinned_file(sandbox_dir, path) -> PinnedFile:
    """A `PinnedFile` on the regular file at ``path`` (walked from the OUTER root
    of ``sandbox_dir``; link/FIFO/device refused). The caller closes it."""
    fd = open_regular_in_sandbox(sandbox_dir, path)
    return PinnedFile(fd, Path(str(path)).name)


#: errors that mean the HOST ran out of something — never "this entry was swapped"
_RESOURCE_ERRNOS = frozenset(e for e in (getattr(_errno, "EMFILE", None), getattr(_errno, "ENFILE", None),
                                         getattr(_errno, "ENOMEM", None)) if e is not None)


def iter_regular_files(top_fd: int, *, keep_dir=None, keep_file=None, max_files: int = 4000,
                       max_bytes: int = 2 << 20, max_depth: int = MAX_TREE_DEPTH, on_skip=None):
    """§4XC r1b: ``(relative_posix_path, bytes)`` for every REGULAR file under the
    directory ``top_fd`` (not closed here), walked relative to dir fds: each
    folder opened O_DIRECTORY|O_NOFOLLOW from its parent's fd, each file opened
    O_NOFOLLOW|O_NONBLOCK and read through its fd (at most ``max_bytes``). A
    folder or file swapped for a link mid-walk is skipped, never followed; a
    FIFO cannot wedge the walk. ``keep_dir(name)``/``keep_file(name)`` filter by
    name; at most ``max_files`` files and ``max_depth`` levels. Entries are
    visited in name order (a folder's files, then its sub-folders).

    §4XC r2 (M3): DEPTH-FIRST — a sub-folder is opened only when the walk goes
    into it, so at most depth-many fds are open (the old walk opened every
    sibling before descending: 400 siblings under an fd limit of 256 ran out
    and SILENTLY dropped files). An entry that cannot be read is never dropped
    silently: a host resource error (EMFILE/ENFILE/ENOMEM) RAISES, and any
    other skip (a link, a swap, a vanished entry) is reported to
    ``on_skip(rel_path, reason)`` when given."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)

    def _skip(rel, why):
        if on_skip is not None:
            on_skip("/".join(rel), why)

    def _fatal(e):
        return isinstance(e, OSError) and e.errno in _RESOURCE_ERRNOS

    # frames: [dir fd, rel parts, pending sub-folder names (popped from the end)]
    stack = []
    n = 0

    def _enter(dfd, rel):
        """List ``dfd``: return its files, keep its sub-folders for later (the
        frame is pushed FIRST, so ``dfd`` is closed even when the listing raises)."""
        frame = [dfd, rel, []]
        stack.append(frame)
        try:
            with os.scandir(dfd) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as e:
            if _fatal(e):
                raise
            _skip(rel, f"unlistable: {e.strerror or e}")
            entries = []
        subdirs, files = [], []
        for e in entries:
            try:
                is_dir = e.is_dir(follow_symlinks=False)
                is_file = (not is_dir) and e.is_file(follow_symlinks=False)
            except OSError as err:
                if _fatal(err):
                    raise
                _skip(rel + (e.name,), "unreadable entry")
                continue
            if is_dir:
                if len(rel) + 1 > max_depth:
                    _skip(rel + (e.name,), "deeper than the depth limit")
                elif keep_dir is None or keep_dir(e.name):
                    subdirs.append(e.name)
                continue
            if is_file and (keep_file is None or keep_file(e.name)):
                files.append(e.name)
        frame[2] = list(reversed(subdirs))
        return files

    try:
        pending_files = _enter(os.dup(top_fd), ())
        while stack:
            dfd, rel, subs = stack[-1]
            for name in pending_files:
                try:
                    fd = os.open(name, flags, dir_fd=dfd)
                except OSError as e:
                    if _fatal(e):
                        raise
                    _skip(rel + (name,), f"not opened: {e.strerror or e}")
                    continue
                try:
                    st = os.fstat(fd)
                    if not _stat.S_ISREG(st.st_mode):
                        _skip(rel + (name,), "not a regular file")
                        continue
                    _block_if_regular(fd, st)
                    chunks, left = [], max_bytes
                    while left > 0:
                        b = os.read(fd, min(1 << 20, left))
                        if not b:
                            break
                        chunks.append(b)
                        left -= len(b)
                except OSError as e:
                    if _fatal(e):
                        raise
                    _skip(rel + (name,), f"not read: {e.strerror or e}")
                    continue
                finally:
                    os.close(fd)
                yield "/".join(rel + (name,)), b"".join(chunks)
                n += 1
                if n >= max_files:
                    return
            pending_files = []
            if subs:
                name = subs.pop()                       # name order
                try:
                    sfd = os.open(name, _DIR_FLAGS, dir_fd=dfd)
                except OSError as e:
                    if _fatal(e):
                        raise
                    _skip(rel + (name,), "swapped for a link or gone")   # never followed
                    continue
                pending_files = _enter(sfd, rel + (name,))
                continue
            stack.pop()
            os.close(dfd)
    finally:
        for fr in stack:
            try:
                os.close(fr[0])
            except OSError:
                pass


def scope_of(path) -> Optional[Path]:
    """§4XC r2 D/E: the project scope (``…/projects/<12 hex>``) a path is SPELLED
    under — never resolved — or None. §4XC E: the OUTERMOST match. The innermost
    one can sit under names the sandbox controls (``ws/x/projects/<hex>/…`` with
    ``x`` a planted link), and walking "from" it resolved the link."""
    import re as _re
    parts = Path(os.path.abspath(str(path))).parts
    for i in range(1, len(parts)):                       # §4XC G: on the parts (no Path per ancestor)
        if fold_name(parts[i - 1]) == PROJECTS_DIR and _re.fullmatch(r"[0-9a-f]{12}", fold_name(parts[i])):
            return Path(*parts[:i + 1])
    return None


#: §4XC E: the sandbox roots this process KNOWS (registered at startup by the agent and every project store):
#: ``(folded parts of the spelling, trusted resolved root)``. A path lexically under one is only ever read
#: through the pinned walk from that root, whatever sandbox the caller did (or did not) hand over.
_KNOWN_ROOTS: list = []
#: §4XC G: ``str(real root) → (st_dev, st_ino)``, taken once at registration (the alias check compares every
#: path component by identity; re-stat'ing 50 roots per call cost 31 ms on the event loop)
_ROOT_IDS: dict = {}


def _root_ident(real: Path):
    k = str(real)
    if k not in _ROOT_IDS:
        try:
            st = os.stat(k)
            _ROOT_IDS[k] = (st.st_dev, st.st_ino)
        except OSError:
            return None                                   # not there (yet): nothing can be inside it
    return _ROOT_IDS[k]


def _folded_parts(p) -> tuple:
    return tuple(fold_name(x) for x in _canon_top(Path(os.path.abspath(str(p)))).parts)


def register_sandbox_root(root) -> None:
    """§4XC E: record a sandbox root (resolved ONCE, here, from configuration — never from a path the
    sandbox handed over). Idempotent; never raises."""
    try:
        if root is None or not os.path.isabs(str(root)):
            return
        real = Path(os.path.realpath(str(root)))
        for spelled in (Path(os.path.abspath(str(root))), real):
            key = _folded_parts(spelled)
            if all(k != key for k, _r in _KNOWN_ROOTS):
                _KNOWN_ROOTS.append((key, real))
        _ROOT_IDS.pop(str(real), None)
        _root_ident(real)
    except Exception:  # noqa: BLE001
        pass


def unregister_sandbox_root(root) -> None:
    """§4XC F: forget a root (an isolation fork's workspace, at its cleanup) — both spellings. Never raises."""
    try:
        if root is None:
            return
        real = Path(os.path.realpath(str(root)))
        keys = {_folded_parts(Path(os.path.abspath(str(root)))), _folded_parts(real)}
        _KNOWN_ROOTS[:] = [(k, r) for k, r in _KNOWN_ROOTS if r != real and k not in keys]
        _ROOT_IDS.pop(str(real), None)
    except Exception:  # noqa: BLE001
        pass


def known_sandbox_roots() -> list:
    return [r for _k, r in _KNOWN_ROOTS]


def _trusted_boundary(root) -> Path:
    """The resolved form of a root the CALLER derived (not a registered one): refused when its spelling
    crosses a link below the top-level system alias — resolving it would hand the walk a host folder."""
    for key, real in _KNOWN_ROOTS:
        if key == _folded_parts(root):
            return real
    spelled = _canon_top(Path(os.path.abspath(str(root))))
    real = Path(os.path.realpath(str(spelled)))
    if tuple(fold_name(x) for x in real.parts) != tuple(fold_name(x) for x in spelled.parts):
        raise OSError(_errno.EXDEV, f"{spelled.name}: the sandbox folder is reached through a link")
    return real


def read_agent_path(path, max_bytes: int, *, sandbox_dir=None, tail: bool = False) -> bytes:
    """§4XC r2 D/E: read a file the agent was HANDED a path to, without ever resolving it at the moment of
    use (``read_capped_verified(realpath(p))`` re-resolved: a leaf or folder swapped for a link after the
    caller's check was followed).

    The roots it may walk from: every REGISTERED sandbox root (`register_sandbox_root`), the outer root of
    ``sandbox_dir`` and of the OUTERMOST project scope in its spelling, and of the outermost scope in the
    path's own spelling. A path lexically under any of them (case and Unicode folded, root alias
    normalised) is read through the pinned walk from the OUTERMOST such root — O_NOFOLLOW at every folder
    and at the leaf, a FIFO refused, capped — so a wrong or too-deep ``sandbox_dir``, a case-variant
    prefix, or a planted ``ws/x → elsewhere/projects/<hex>`` can never pick the root. A root the caller
    derived must itself be spelled without a link (`_trusted_boundary`). A path under none of them: when
    some sandbox is known it is host-owned (read with the leaf O_NOFOLLOW) unless it RESOLVES into one
    (refused, EXDEV); with nothing known, the fd must be AT the path as spelled (`read_capped_verified`)."""
    p = Path(os.path.abspath(str(path)))
    found = _agent_root_for(p, sandbox_dir)
    if found is not None:
        boundary, rel = found
        if not rel:
            raise IsADirectoryError(_errno.EISDIR, f"{p.name}: the sandbox root is not a file")
        return read_capped(boundary.joinpath(*rel), max_bytes, tail=tail, root=boundary)
    if _refuse_alias_into_sandbox(p, sandbox_dir):
        return read_capped(p, max_bytes, tail=tail)  # outside every known sandbox: host-owned
    # Nothing known: the kernel's path for the opened fd must equal the path AS SPELLED (only a root-level
    # system alias normalised) — a folder swapped for a link anywhere below is refused (EXDEV).
    return read_capped_verified(_canon_top(p), max_bytes, tail=tail)


def _refuse_alias_into_sandbox(p: Path, sandbox_dir=None, *, leaf: bool = True) -> bool:
    """For a path spelled under NO sandbox root: raise EXDEV when it reaches a sandbox anyway — through a link
    (`/alias → sandbox`, then `work/L → host`), a firmlink spelling (`/System/Volumes/Data/<sandbox>/…`, whose
    realpath keeps the prefix) or a case variant. True when some sandbox is known (the path is host-owned),
    False when none is (the caller then takes its strict no-root mode).

    §4XC G: ONE pass over the components — each joined to the RESOLVED form of the ones before it and
    lstat'ed; its ``(st_dev, st_ino)`` compared with the roots' (cached at registration, deduped by real
    path). A component that is a link is resolved there, and its target and every folder above the target
    are compared too (a folder's identity is the same whatever spelling reached it). ``leaf=False`` (a stat,
    which never follows the last component) leaves the last component out: a HOST link pointing into a
    sandbox is lstat'ed as the link it is."""
    reals = {r for _k, r in _KNOWN_ROOTS}
    ids = {i for i in (_root_ident(r) for r in reals) if i is not None}
    if sandbox_dir is not None:
        try:
            try:
                d = _trusted_boundary(outer_root(sandbox_dir))
            except OSError:
                d = Path(os.path.realpath(str(outer_root(sandbox_dir))))
            reals.add(d)
            if str(d) in _ROOT_IDS:
                ids.add(_ROOT_IDS[str(d)])
            else:
                ds = os.stat(str(d))                      # a derived root: never cached (it may be remade)
                ids.add((ds.st_dev, ds.st_ino))
        except Exception:  # noqa: BLE001
            pass
    if not reals:
        return False
    if not ids:
        return True

    def _refuse():
        raise OSError(_errno.EXDEV, f"{p.name}: reaches the sandbox through a link")
    parts = _canon_top(p).parts
    if not leaf:
        parts = parts[:-1]
    cur = parts[0] if parts else "/"
    for c in parts[1:]:
        nxt = os.path.join(cur, c)
        try:
            st = os.lstat(nxt)
        except OSError:
            return True                                   # missing below here: the caller's own call answers
        if _stat.S_ISLNK(st.st_mode):
            nxt = os.path.realpath(nxt)
            q = nxt
            while True:
                try:
                    qs = os.stat(q)
                    if (qs.st_dev, qs.st_ino) in ids:
                        _refuse()
                except (FileNotFoundError, NotADirectoryError, PermissionError):
                    pass
                up = os.path.dirname(q)
                if up == q:
                    break
                q = up
        elif (st.st_dev, st.st_ino) in ids:
            _refuse()
        cur = nxt
    return True


def _agent_root_for(p: Path, sandbox_dir=None):
    """``(trusted boundary, parts under it)`` of the OUTERMOST known/derived sandbox root ``p`` is spelled
    under (as `read_agent_path` picks it), or None. A registered root matches by either of its spellings
    and walks from the real folder recorded at registration; a derived root must be spelled link-free."""
    cands = [(key, real) for key, real in _KNOWN_ROOTS]
    derived = []
    if sandbox_dir is not None:
        derived.append(outer_root(sandbox_dir))
        sc = scope_of(sandbox_dir)
        if sc is not None:
            derived.append(outer_root(sc))
    sc = scope_of(p)
    if sc is not None:
        derived.append(outer_root(sc))
    cands += [(_folded_parts(r), r) for r in derived]
    pp = _canon_top(Path(os.path.abspath(str(p)))).parts
    fp = tuple(fold_name(x) for x in pp)                  # §4XC G: folded once, not once per root
    best = None
    for key, r in cands:
        if len(pp) < len(key) or fp[:len(key)] != key:
            continue
        rest = tuple(pp[len(key):])
        if ".." in rest:
            continue
        if best is None or len(key) < len(best[0]):  # pylint: disable=unsubscriptable-object  # None-checked first
            best = (key, r, rest)
    if best is None:
        return None
    key, r, rest = best
    for k2, real in _KNOWN_ROOTS:
        if k2 == key:
            return real, rest
    return _trusted_boundary(r), rest


def stat_agent_path(path, sandbox_dir=None) -> os.stat_result:
    """§4XC E: the LSTAT of a path the agent was handed — through the pinned walk from the outermost
    sandbox root it is spelled under (registered roots, ``sandbox_dir``'s, the path's own outermost scope),
    so a folder swapped for a link reports ENOTDIR/ELOOP instead of a HOST file's size and mtime. Outside
    every sandbox: refused (EXDEV) when it reaches one anyway — alias link, firmlink spelling, case variant
    (§4XC F, as `read_agent_path`) — else a plain ``os.lstat`` (host-owned). Raises OSError like ``os.lstat``."""
    p = Path(os.path.abspath(str(path)))
    found = _agent_root_for(p, sandbox_dir)
    if found is None:
        _refuse_alias_into_sandbox(p, sandbox_dir, leaf=False)   # §4XC G: the leaf is lstat'ed, not followed
        return os.lstat(str(p))
    boundary, rel = found
    if not rel:
        return os.lstat(str(boundary))
    return lstat_under(boundary, boundary.joinpath(*rel))


def is_regular_agent_path(path, sandbox_dir=None) -> bool:
    """§4XC E: True for a REGULAR file reached without following a link (`stat_agent_path`)."""
    try:
        return _stat.S_ISREG(stat_agent_path(path, sandbox_dir).st_mode)
    except (OSError, ValueError):
        return False


def is_dir_agent_path(path, sandbox_dir=None) -> bool:
    """§4XC E: True for a real FOLDER reached without following a link."""
    try:
        return _stat.S_ISDIR(stat_agent_path(path, sandbox_dir).st_mode)
    except (OSError, ValueError):
        return False


def _canon_top(p: Path) -> Path:
    """``p`` with only its FIRST component resolved (macOS /var, /tmp, /etc are
    links at the filesystem root, which nothing the model runs can create)."""
    parts = p.parts
    if len(parts) < 2:
        return p
    return Path(os.path.realpath(os.path.join(parts[0], parts[1]))).joinpath(*parts[2:])


class WalkBudget:
    """§4XC F: entries + seconds shared by every listing of one look (a glob, every glob word of one command).
    `spend` counts an entry; both return False — and set ``exhausted`` — once either limit is passed."""

    def __init__(self, max_entries: int = 20_000, max_seconds: float = 1.0):
        import time as _time
        self._clock = _time.monotonic
        self.left = int(max_entries)
        self.deadline = self._clock() + float(max_seconds)
        self.exhausted = False

    def check(self) -> bool:
        if not self.exhausted and self._clock() > self.deadline:
            self.exhausted = True
        return not self.exhausted

    def spend(self, n: int = 1) -> bool:
        self.left -= n
        if self.left < 0:
            self.exhausted = True
        return self.check()


def walk_fd(name, dir_fd: int, *, topdown: bool = True, max_depth: int = MAX_TREE_DEPTH, onerror=None,
            budget=None):
    """§4XC r2 D: ``os.fwalk(name, dir_fd=dir_fd, follow_symlinks=False)``
    WITHOUT its hole: CPython's ``_fwalk`` opens every sub-folder with a plain
    ``O_RDONLY`` (no O_NOFOLLOW, no O_NONBLOCK), so a folder swapped for a link
    to a FIFO between the listing and the open WEDGED the thread (and a route
    calling it, the whole API). Here every folder is opened
    O_DIRECTORY|O_NOFOLLOW|O_NONBLOCK relative to its parent's fd — a link, a
    FIFO or a vanished entry is skipped, never followed or waited on.

    Yields ``(dirpath, dirnames, filenames, dirfd)`` like ``os.fwalk``:
    ``dirpath`` is ``name`` joined with the relative folders; ``dirnames`` holds
    the entries that are directories — §4XC E: by lstat, so a link (to anything)
    is listed among the files, never a folder (classifying it by its target
    told the model what exists on the host); with ``topdown`` it may be edited in place to prune.
    Depth-first, one fd per level; deeper than ``max_depth`` is not entered.
    ``onerror`` (as os.walk's) is called with the OSError of a folder that
    cannot be LISTED or entered for want of permission (a link, a FIFO or a
    vanished entry is skipped silently). ``budget`` (a `WalkBudget`): every
    entry LISTED is spent as it is read (a 25k-entry folder stops mid-listing),
    and nothing more is entered once it is spent."""
    flags = _DIR_FLAGS
    try:
        top = os.open(name, flags, dir_fd=dir_fd)
    except OSError as e:
        if onerror is not None and e.errno in (_errno.EACCES, _errno.EPERM):
            onerror(e)
        return
    yield from _walk_fd_from(top, str(name), topdown, max_depth, onerror, budget)


def _walk_fd_from(fd: int, path: str, topdown: bool, depth_left: int, onerror=None, budget=None):
    try:
        try:
            entries = []
            with os.scandir(fd) as it:
                for e in it:
                    if budget is not None and not budget.spend():
                        return                    # §4XC F: spent while LISTING, not after the whole folder
                    entries.append(e)
        except OSError as e:
            if onerror is not None:
                onerror(e)
            return
        dirs, files = [], []
        for e in entries:
            try:
                is_dir = e.is_dir(follow_symlinks=False)  # §4XC E: a link is NEVER a folder (no existence oracle)
            except OSError:
                is_dir = False
            (dirs if is_dir else files).append(e.name)
        if topdown:
            yield path, dirs, files, fd
        if depth_left > 0:
            for d in list(dirs):
                if budget is not None and not budget.check():
                    break
                try:
                    sub = os.open(d, _DIR_FLAGS, dir_fd=fd)   # a link / FIFO / file: refused, never waited on
                except OSError as e:
                    if onerror is not None and e.errno in (_errno.EACCES, _errno.EPERM):
                        onerror(e)
                    continue
                yield from _walk_fd_from(sub, os.path.join(path, d), topdown, depth_left - 1, onerror, budget)
        if not topdown:
            yield path, dirs, files, fd
    finally:
        os.close(fd)


def _sandbox_dir_fd(sandbox_dir, path):
    """An fd on the FOLDER ``path`` (spelled under ``sandbox_dir``), opened
    through the pinned walk from the outer root (O_DIRECTORY|O_NOFOLLOW|
    O_NONBLOCK at every component). The caller closes it.

    §4XC F: the root is picked by the ONE selector of `read_agent_path` /
    `stat_agent_path` (`_agent_root_for`: case/Unicode folded, outermost
    root) — the path must still be spelled under ``sandbox_dir``'s outer root
    (folded) or its resolved form; anything else raises ValueError as before."""
    refusal = scoped_dir_refusal(sandbox_dir)
    if refusal:
        raise PermissionError(refusal)
    pth = Path(os.path.abspath(str(path)))
    outer = outer_root(sandbox_dir)
    pk = _folded_parts(pth)
    okeys = [_folded_parts(outer)]
    try:
        okeys.append(_folded_parts(_trusted_boundary(outer)))
    except OSError:
        pass
    found = _agent_root_for(pth, sandbox_dir) if any(pk[:len(k)] == k for k in okeys) else None
    if found is not None:
        boundary, rel = found
        if not rel:
            return os.open(str(boundary), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        with pinned_parent(boundary, boundary.joinpath(*rel)) as (dfd, name):
            return os.open(name, _DIR_FLAGS, dir_fd=dfd)
    boundary, target = _under_boundary(sandbox_dir, path)
    if target == boundary:
        return os.open(str(boundary), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    with pinned_parent(boundary, target) as (dfd, name):
        return os.open(name, _DIR_FLAGS, dir_fd=dfd)


def walk_in_sandbox(sandbox_dir, path=None, *, topdown: bool = True, max_depth: int = MAX_TREE_DEPTH,
                    with_fd: bool = False, onerror=None, budget=None):
    """§4XC r2 D: ``os.walk(path)`` for a folder in the sandbox — opened through
    the pinned walk from the outer root and listed with :func:`walk_fd` (every
    folder O_DIRECTORY|O_NOFOLLOW|O_NONBLOCK relative to its parent's fd). A
    folder swapped for a link mid-walk is never listed, so no HOST name ever
    comes back. Yields ``(dirpath, dirnames, filenames)`` spelled under
    ``path`` as os.walk did (``dirnames`` editable in place with ``topdown``);
    ``with_fd`` adds the folder's fd (valid until the next step) for
    ``dir_fd=`` stats. Nothing (no error) when the folder is missing or refused."""
    path = Path(str(path if path is not None else sandbox_dir))
    try:
        fd = _sandbox_dir_fd(sandbox_dir, path)
    except (OSError, ValueError) as e:
        if onerror is not None and isinstance(e, OSError) and e.errno in (_errno.EACCES, _errno.EPERM):
            onerror(e)
        return
    try:
        for dp, dirs, files, _dfd in walk_fd(".", fd, topdown=topdown, max_depth=max_depth, onerror=onerror,
                                             budget=budget):
            rel = dp[2:] if dp.startswith("./") else ("" if dp == "." else dp)
            dpath = str(path / rel) if rel else str(path)
            yield (dpath, dirs, files, _dfd) if with_fd else (dpath, dirs, files)
    finally:
        os.close(fd)


def listdir_in_sandbox(sandbox_dir, path=None) -> list:
    """§4XC r2 D: ``os.listdir`` of a sandbox folder opened through the pinned
    walk (a folder swapped for a link: OSError, never a host listing)."""
    fd = _sandbox_dir_fd(sandbox_dir, path if path is not None else sandbox_dir)
    try:
        return os.listdir(fd)
    finally:
        os.close(fd)


def rglob_in_sandbox(sandbox_dir, path, pattern: str = "*", *, files_only: bool = False,
                     max_depth: int = MAX_TREE_DEPTH) -> list:
    """§4XC r2 D: ``Path(path).rglob(pattern)`` (name match at any depth) over
    :func:`walk_in_sandbox` — Paths spelled under ``path``; folders entered
    O_NOFOLLOW relative to fds, so a link is listed (as rglob lists it) and
    never entered. ``files_only``: non-folder names only."""
    import fnmatch
    out = []
    for dp, dirs, files in walk_in_sandbox(sandbox_dir, path, max_depth=max_depth):
        names = files if files_only else dirs + files
        for n in names:
            if fnmatch.fnmatchcase(n, pattern):
                out.append(Path(dp) / n)
    return out


def regular_files_named(sandbox_dir, root, pattern: str = "*", *, max_depth: int = MAX_TREE_DEPTH) -> list:
    """§4XC E: ``[(path, lstat)]`` of the REGULAR files under ``root`` whose name matches ``pattern`` —
    listed and stat'ed through fds of the pinned walk (`m.is_file()` / `m.stat()` by path followed a link
    and told the model a host file existed, and its mtime)."""
    import fnmatch
    out = []
    for dp, _dirs, files, dfd in walk_in_sandbox(sandbox_dir, root, max_depth=max_depth, with_fd=True):
        for n in files:
            if not fnmatch.fnmatchcase(n, pattern):
                continue
            try:
                st = os.stat(n, dir_fd=dfd, follow_symlinks=False)
            except OSError:
                continue
            if _stat.S_ISREG(st.st_mode):
                out.append((Path(dp) / n, st))
    return out


#: §4XC E: the most entries one glob looks at, and the most seconds it spends (a model-supplied pattern on a
#: model-built tree is input, not a promise)
GLOB_MAX_ENTRIES = 20_000
GLOB_MAX_SECONDS = 1.0


def _link_stays_in(link: Path, base: Path, sandbox_dir) -> bool:
    """§4XC G: a link found by the pinned walk whose target exists INSIDE ``base`` (`bin/tool → ../src/tool.py`)
    — resolved (realpath of both) only to answer yes/no; nothing of the target is read or returned."""
    try:
        tgt = resolve_in_sandbox(link, sandbox_dir)
        rb = Path(os.path.realpath(str(base)))
        return rb in tgt.parents and os.path.exists(str(tgt))
    except (OSError, ValueError, RuntimeError):
        return False


def glob_in_sandbox(sandbox_dir, root, pattern: str, *, limit: int = 10_000, recursive: bool = True,
                    max_entries: int = GLOB_MAX_ENTRIES, max_seconds: float = GLOB_MAX_SECONDS,
                    budget=None, skip_links: bool = False) -> list:
    """§4XC r2 D: ``Path(root).glob(pattern)`` (or ``glob.glob(root/pattern)``)
    over the pinned walk: ``pattern`` is matched segment by segment (``*`` never
    crosses ``/``; ``**`` is any depth), folders entered O_NOFOLLOW relative to
    fds — no host name comes back. Paths spelled under ``root``.

    §4XC E: ``recursive=False`` is ``glob.glob``'s default — ``**`` is a plain
    ``*``. Consecutive ``**`` collapse to one and the matcher is memoised (it was
    exponential in repeated ``**``: 8 of them on a 40-deep chain ran past a
    minute, on the event loop); the walk stops after ``max_entries`` entries or
    ``max_seconds`` (what was found so far is returned).

    §4XC F: ``budget`` (a `WalkBudget`) is shared with the caller's other
    globs — and spent while each folder is LISTED; its ``exhausted`` says the
    answer is partial. ``skip_links``: a matched leaf that is a link is left
    out (lstat through the folder's fd) unless its target exists inside
    ``root`` (§4XC G: `bin/tool → ../src/tool.py` is the project's own)."""
    import fnmatch
    raw = [x for x in str(pattern).split("/") if x and x != "."]
    segs = []
    for x in raw:
        if x == "**" and not recursive:
            x = "*"
        if x == "**" and segs and segs[-1] == "**":
            continue
        segs.append(x)
    if not segs:
        return []
    deep = "**" in segs
    fixed = segs.index("**") if deep else len(segs)
    max_depth = MAX_TREE_DEPTH if deep else len(segs) - 1
    base = Path(str(root))
    if budget is None:
        budget = WalkBudget(max_entries, max_seconds)

    def _match(rel_parts) -> bool:
        memo = {}

        def m(i, j):
            key = (i, j)
            if key in memo:
                return memo[key]
            if i == len(segs):
                r = j == len(rel_parts)
            elif segs[i] == "**":
                r = any(m(i + 1, k) for k in range(j, len(rel_parts) + 1))
            else:
                r = j < len(rel_parts) and fnmatch.fnmatchcase(rel_parts[j], segs[i]) and m(i + 1, j + 1)
            memo[key] = r
            return r
        return m(0, 0)
    out = []
    for dp, dirs, files, dfd in walk_in_sandbox(sandbox_dir, base, max_depth=max_depth, budget=budget,
                                                with_fd=True):
        rel = Path(dp).relative_to(base).parts if dp != str(base) else ()
        names = dirs + files
        if len(rel) < fixed:
            # §4XC F: above the first `**` a folder that cannot match its segment is never entered (an
            # anchored `d5/*.py` lists d5, not the whole tree)
            dirs[:] = [d for d in dirs if fnmatch.fnmatchcase(d, segs[len(rel)])]
        for n in names:
            if not budget.check():
                return out
            if _match(tuple(rel) + (n,)):
                if skip_links and n in files:
                    try:
                        if _stat.S_ISLNK(os.stat(n, dir_fd=dfd, follow_symlinks=False).st_mode) and \
                                not _link_stays_in(Path(dp) / n, base, sandbox_dir):
                            continue
                    except OSError:
                        continue
                out.append(Path(dp) / n)
                if len(out) >= limit:
                    return out
    return out

__all__ = [
    "walk_fd", "WalkBudget", "unregister_sandbox_root", "stat_agent_path", "is_regular_agent_path", "is_dir_agent_path", "regular_files_named", "register_sandbox_root", "known_sandbox_roots", "glob_in_sandbox", "walk_in_sandbox", "listdir_in_sandbox", "rglob_in_sandbox", "scope_of", "read_agent_path", "read_in_sandbox", "lstat_in_sandbox", "PinnedFile", "open_pinned_file", "iter_regular_files",
    "write_into_sandbox", "makedirs_in_sandbox", "open_regular_in_sandbox",
    "pinned_parent", "rel_parts_under", "open_scope_dir", "canonical_fd_path", "read_capped_verified", "fold_name", "is_project_scope", "lstat_under", "open_regular_under",
    "write_bytes_atomic_under", "append_bytes_under", "unlink_under", "rename_under",
    "copy_file_under", "MAX_TREE_DEPTH", "MAX_TREE_ENTRIES", "tail_verified",
    "outer_root", "sandbox_boundary", "resolve_in_sandbox", "within_sandbox", "scoped_dir_refusal",
    "repair_scoped_dir", "read_capped", "rmtree_under", "read_text_capped", "write_text_atomic_under", "cap_image_pixels", "MAX_DECODE_PIXELS",
]
