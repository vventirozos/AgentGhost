"""§5BA: what "delete everything" took, kept 7 days so that it can be undone.

What failed: an owner asked for ONE conversation to be removed, the model called `erase_all`, and 2,483 files were gone.
So the erase MOVES (a rename on the same disk, no second copy) into ``<data folder>/erased_copies/<time>/``. Nothing
reads that folder: it is outside `system/` (recall, dashboard, backups) and outside `sandbox/` (the container, the file
tools), and only the account can open it. After 7 days it is deleted, once
the agent has run for an hour.

``<time>/manifest.json``; ``data/`` holds each file under its own path; ``edited/projects.db`` is the project database
before the history was taken out of it (the live one stays when the owner's files stay).

NOTHING IS DELETED THAT IS NOT IN THE COPY (only ``for_good`` deletes at once). What cannot be moved (a workspace on
another disk while Docker cannot be reached, an unreadable file, a full disk) is renamed where it is, into
``.not_erased_yet-<time>/`` beside it: out of use, still there, moved into the copy at a later start (`settle`), and
deleted with it. What cannot even be renamed stays in use. The owner is told about both.

Undo (`run_restore`) also runs at the next start, before any store opens. The data the agent made SINCE the erase is
never thrown away: it is moved into a copy of its own first, then the old data goes back, then everything new that has a
place of its own (conversations, records, rows of a log) joins it. Stores that cannot be joined file by file (the memory
folder; the workspace when it was erased too) are the old ones again, and the newer ones stay in that second copy, which
has no end date: undoing with ITS id puts them in use instead."""
from __future__ import annotations

import asyncio
import calendar
import contextlib
import errno
import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import time
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("GhostAgent")

FOLDER = "erased_copies"
KEEP_S = 7 * 86400
PURGE_EVERY_S = 3600.0
RESTORE_NAME = "restore_request.json"      # not the erase's own file: an older version would read it as "erase"
MANIFEST = "manifest.json"
#: deleted at once: the model server's saved state, gigabytes that are made again, and (§5BD) the browser's profile:
#: its logins are secrets and lie in no copy
NOT_KEPT = ("system/head_saves", "sandbox/.browser_profile")
#: rows are only ever added: old and new rows are joined
ROWS = (".jsonl", ".log")
_ID = re.compile(r"(\d{8}T\d{6}Z)(?:-\d+)?\Z")
_GOING = ".deleting"
#: folders beside what could not be moved into the copy ``<id>``: ".not_erased_yet-<id>"
PARKED = ".not_erased_yet-"
_TAILS = ("-wal", "-shm", "-journal")
#: folders of the data folder that may themselves be links to another disk
_ROOTS = ("system", "system/memory", "sandbox")


def _write(path: Path, data: dict) -> None:
    from ..utils.json_store import write_json_atomic
    write_json_atomic(path, data)


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


# ── the copies ─────────────────────────────────────────────────────────

def new_id(home: Path, at: float) -> str:
    base = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(at))
    n, cid = 1, base
    while any(os.path.lexists(home / FOLDER / (cid + tail)) for tail in ("", _GOING)):
        n += 1
        cid = f"{base}-{n}"
    return cid


def valid_id(cid) -> bool:
    return bool(_ID.match(str(cid or "")))


def open_copy(home: Path, cid: str, *, kind: str, files: bool, expires: Optional[float]) -> Path:
    """The folder of one copy; made, with its manifest, before the first file goes in. A second start goes on in it."""
    root = home / FOLDER
    root.mkdir(mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    folder = root / cid
    folder.mkdir(mode=0o700, exist_ok=True)
    _stamp(folder, kind, files, expires)
    return folder


def _stamp(folder: Path, kind: str, files: bool, expires: Optional[float]) -> None:
    if not (folder / MANIFEST).is_file():
        try:
            _write(folder / MANIFEST, {"id": folder.name, "kind": kind, "files": bool(files), "at": time.time(),
                                       "expires": expires})
        except OSError as exc:                  # a full disk: a rename needs no room; tried again when all is moved
            logger.warning("erase: the kept copy has no manifest (%s)", exc)


def _is_time(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x < 4e10


def _facts(folder: Path) -> dict:
    """What is known of a copy. A missing or damaged manifest gives no end date and no kind: such a copy is never deleted
    by itself and never picked by itself; the owner is told (`start_purging`)."""
    m = _read(folder / MANIFEST)
    at, end, kind = m.get("at"), m.get("expires"), m.get("kind")
    if _is_time(at) and ((kind == "since" and end is None)
                         or (kind in ("erase", "since") and _is_time(end) and end >= at + KEEP_S - 60)):
        in_use = m.get("in_use") if isinstance(m.get("in_use"), list) else []
        return dict(m, id=folder.name, files=m.get("files") is True, in_use=[str(x) for x in in_use])
    from .erase_all import SANDBOX_RECORDS
    try:
        at = calendar.timegm(time.strptime(_ID.match(folder.name).group(1), "%Y%m%dT%H%M%SZ"))
        work = {p.name for p in (folder / "data" / "sandbox").iterdir()} - set(SANDBOX_RECORDS)
    except (OSError, ValueError, OverflowError):
        work = ()
    return {"id": folder.name, "kind": "unknown", "damaged": True, "at": at if _is_time(at) else 0, "expires": None,
            "files": bool(work) and not (folder / "edited").is_dir(), "in_use": []}


def copies(home: Path, now: Optional[float] = None) -> List[dict]:
    """The copies that can still be put back, newest first."""
    now = time.time() if now is None else now
    try:
        found = [_facts(p) for p in (Path(home) / FOLDER).iterdir() if _ID.match(p.name) and p.is_dir()]
    except OSError:
        return []
    return sorted((m for m in found if m.get("expires") is None or m["expires"] > now),
                  key=lambda m: (m.get("at") or 0, m["id"]), reverse=True)


def until(m: dict) -> str:
    return ("until it is deleted by hand or by the next erase" if m.get("expires") is None
            else "until " + time.strftime("%Y-%m-%d %H:%M", time.localtime(m["expires"])))


def describe(m: dict) -> str:
    what = ("newer data that was set aside by an undo" if m.get("kind") == "since"
            else "erased or set-aside data whose own record is damaged" if m.get("damaged")
            else "an erase" + (", projects and files included" if m.get("files") else ""))
    return f"{m['id']}: {what}, {time.strftime('%Y-%m-%d %H:%M', time.localtime(m.get('at') or 0))}, kept {until(m)}"


def parked(home: Path, cid: Optional[str] = None) -> List[tuple]:
    """``(folder, base)`` of what could not be moved into a copy yet (of ``cid``, or of any)."""
    out = []
    for base in ("", *_ROOTS):
        try:
            found = sorted(p for p in (home / base).iterdir() if p.name.startswith(PARKED))
        except OSError:
            continue
        out += [(p, base) for p in found if valid_id(p.name[len(PARKED):]) and cid in (None, p.name[len(PARKED):])
                and p.is_dir() and not p.is_symlink()]
    return out


def choose(home: Path, name: str = "") -> tuple:
    """``(copy or None, every copy)`` for an undo. Without a name: the latest ERASE. Newer data that an undo set aside is
    put in use only by its id: a second "undo the erase" after a finished one took everything back again."""
    have = copies(home)
    pick = [m for m in have if (m["id"] == name if name else m.get("kind") == "erase")]
    return (pick[0] if pick else None), have


# ── moving ─────────────────────────────────────────────────────────────

def _only_files(folder, names):
    """Pipes and sockets are not copied to another disk (reading a pipe never ends)."""
    out = set()
    for n in names:
        try:
            mode = os.lstat(os.path.join(folder, n)).st_mode
        except OSError:
            continue
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode) or stat.S_ISLNK(mode)):
            out.add(n)
    return out


def _drop(p: Path) -> None:
    """Delete ``p``, protected or not. Only for what is in the copy."""
    from .erase_all import _unlock
    if p.is_dir() and not p.is_symlink():
        _unlock(p)
        shutil.rmtree(p)
    else:
        if getattr(os.lstat(p), "st_flags", 0) and hasattr(os, "lchflags"):
            os.lchflags(p, 0)
        p.unlink()


def _within(a: Path, b: Path) -> bool:
    """Is all of ``a`` also in ``b``? (A move to another disk that was cut while it removed the original.)"""
    x, y = os.lstat(a).st_mode, os.lstat(b).st_mode
    if not (stat.S_ISREG(x) or stat.S_ISDIR(x) or stat.S_ISLNK(x)):
        return True                             # a pipe or a socket holds nothing
    if stat.S_IFMT(x) != stat.S_IFMT(y):
        return False
    if stat.S_ISLNK(x):
        return os.readlink(a) == os.readlink(b)
    if stat.S_ISREG(x):
        return os.lstat(a).st_size == os.lstat(b).st_size and _same_part(a, b, 0)
    return all(os.path.lexists(b / c.name) and _within(c, b / c.name) for c in a.iterdir())


def _bring(src: Path, to: Path, lift: bool = True) -> None:
    """``src`` into a copy at ``to``. What an earlier start took to that place is the owner's data: the same thing is not
    kept twice, another thing gets a name of its own."""
    if os.path.lexists(to):
        if lift and _within(src, to):
            return _drop(src)
        n = 2
        while os.path.lexists(to.with_name(f"{to.name}.{n}")):
            n += 1
        to = to.with_name(f"{to.name}.{n}")
    move(src, to, lift)


def move(src: Path, dst: Path, lift: bool = True, across: bool = True) -> None:
    """``src`` whole to ``dst`` (which does not exist). A write-protected entry keeps its protection. ``lift``: False
    while a program may still run in the workspace: then nothing is changed by path and nothing is copied. ``across``: False
    never copies."""
    st = os.lstat(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    folder, flags = stat.S_ISDIR(st.st_mode), getattr(st, "st_flags", 0) if hasattr(os, "lchflags") else 0
    closed = folder and st.st_mode & 0o700 != 0o700
    if lift and flags:
        os.lchflags(src, 0)
    if lift and closed:
        os.chmod(src, stat.S_IMODE(st.st_mode) | 0o700)
    at = src
    try:
        try:
            os.rename(src, dst)
            at = dst
        except OSError as exc:
            if exc.errno != errno.EXDEV or not lift or not across:
                raise
            part = dst.with_name(dst.name + ".partial")       # another disk: copied, whole or not at all
            try:
                if os.path.lexists(part):
                    _drop(part)
                if folder:
                    shutil.copytree(src, part, symlinks=True, ignore=_only_files)
                else:
                    shutil.copy2(src, part, follow_symlinks=False)
                os.rename(part, dst)
            except OSError:
                if os.path.lexists(part):       # half a copy only takes the room
                    _drop(part)
                raise
            at = dst
            _drop(src)
    finally:
        try:
            if lift and closed:
                os.chmod(at, stat.S_IMODE(st.st_mode))
            if lift and flags:
                os.lchflags(at, flags)
        except OSError:
            pass


def _same_part(a: Path, b: Path, start: int) -> bool:
    """Do the bytes of ``b`` from ``start`` on begin with the whole of ``a``?"""
    with open(a, "rb") as x, open(b, "rb") as y:
        y.seek(start)
        while True:
            c = x.read(1 << 20)
            if not c:
                return True
            if y.read(len(c)) != c:
                return False


def join_rows(old: Path, new: Path, live: Path) -> None:
    """``live`` (one of the two) becomes the old rows followed by the new ones; the other file goes. A crash after the
    write and before the removal does not write the rows twice."""
    other = old if live == new else new
    size = other.stat().st_size
    start = 0 if other == old else live.stat().st_size - size
    if not (start >= 0 and live.stat().st_size >= size and _same_part(other, live, start)):
        tmp = live.with_name(live.name + ".joining")
        with open(tmp, "wb") as out:
            for part in (old, new):
                with open(part, "rb") as fh:
                    shutil.copyfileobj(fh, out, 1 << 20)
                    if fh.tell():
                        fh.seek(-1, os.SEEK_END)
                        if fh.read(1) != b"\n":
                            out.write(b"\n")
            out.flush()
            os.fsync(out.fileno())
        os.chmod(tmp, stat.S_IMODE(live.stat().st_mode))
        os.replace(tmp, live)
    other.unlink()


def reopen_log(path: Path) -> None:
    """The log handlers of this process hold the file that was moved: they open the path again at the next line."""
    names = [logging.getLogger()] + [x for x in logging.Logger.manager.loggerDict.values() if isinstance(x, logging.Logger)]
    real = os.path.realpath(path)
    for h in {h for lg in names for h in lg.handlers if isinstance(h, logging.FileHandler)}:
        if os.path.realpath(h.baseFilename) == real:
            with h.lock:
                if h.stream is not None:
                    h.stream.close()
                    h.stream = None


class Aside:
    """Moves what an erase takes into one copy. ``er`` (erase_all._Eraser) says what is kept. ``waiting``: could not be
    moved, but is out of use; ``stuck``: still where it was; ``changed``, ``others``: the same, and no later start tries it."""

    def __init__(self, er, folder: Path, spare=()):
        self.er, self.folder, self.data, self.spare = er, folder, folder / "data", set(spare)
        self.waiting, self.stuck, self.others, self.changed = [], [], [], []

    def _put(self, p: Path, rel: str, lift: bool = True) -> bool:
        try:
            _bring(p, self.data / rel, lift)
            return True
        except OSError as exc:
            if os.path.lexists(p):
                self._park(p, rel, lift, exc)
            return False

    def _park(self, p: Path, rel: str, lift: bool, why: OSError) -> None:
        base = next((b for b in reversed(_ROOTS) if rel.startswith(b + "/")), "")
        inner = Path(rel[len(base) + 1:] if base else rel)
        hold = self.er.home / base / (PARKED + self.folder.name)
        try:
            with contextlib.suppress(FileExistsError):
                hold.mkdir(mode=0o700)
            fd = os.open(hold, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                if os.path.lexists(hold / inner):
                    raise FileExistsError(errno.EEXIST, "already there")
                if base == "sandbox":           # a program may still run there: into the folder that was opened
                    os.rename(p, str(inner), dst_dir_fd=fd)
                else:
                    move(p, hold / inner, lift, across=False)
            finally:
                os.close(fd)
            self.waiting.append(rel)
            logger.warning("erase: %s could not be moved into the copy (%s): put out of use, tried again", rel, why)
        except OSError as exc:
            self.stuck.append(rel)
            logger.warning("erase: %s could not be moved (%s; %s): it stays in use", rel, why, exc)
            with contextlib.suppress(OSError):
                hold.rmdir()

    def _skips(self, p: Path, rel: str) -> bool:
        return self.er.kept(rel) or rel in NOT_KEPT or rel in self.spare or p.name.startswith(PARKED)

    def take(self, p: Path) -> None:
        """One entry of the data folder, file by file: something below it may be kept."""
        er, rel = self.er, self.er._rel(p)
        if self._skips(p, rel):
            return
        try:
            st = os.lstat(p)
            if er.is_stream(st):                # this process writes to it: it stays, its content is copied
                self.copy(p)
                return
            if stat.S_ISDIR(st.st_mode):
                to = self.data / rel
                if not os.access(p, os.W_OK | os.X_OK | os.R_OK):
                    os.chmod(p, 0o700)
                if to.is_dir():
                    os.chmod(to, 0o700)
                for child in sorted(p.iterdir()):
                    self.take(child)
                to.mkdir(parents=True, exist_ok=True)         # an empty one too, with its permissions
                os.chmod(to, stat.S_IMODE(st.st_mode))
                return                          # the empty folder is removed by the eraser
            linked = stat.S_ISLNK(st.st_mode) and p.exists()
            if self._put(p, rel):
                er.gone += 1
                if linked:
                    er.failed.append(f"{rel} (a link: what it points to was left)")
        except FileNotFoundError:
            pass
        except OSError as exc:
            if not p.is_dir() or not self._below(rel):
                self.stuck.append(rel)
            logger.warning("erase: %s could not be moved (%s)", rel, exc)

    def _below(self, rel: str) -> bool:
        return any(x.startswith(rel + "/") for x in self.waiting + self.stuck)

    def again(self, rel: str, since: float, lift: bool) -> None:
        """A later start, for one path that is still in use: only when nothing in it changed since."""
        from .erase_all import _CHANGED_NOTE, _MOVED_NOTE
        p = self.er.home / rel
        base = next((b for b in reversed(_ROOTS) if rel.startswith(b + "/")), "")
        root = os.path.realpath(self.er.home / base)
        inner = os.path.dirname(rel[len(base) + 1:] if base else rel)
        if not os.path.lexists(p):
            return
        if os.path.realpath(p.parent) != os.path.normpath(os.path.join(root, inner)):
            self.er.failed.append(rel + _MOVED_NOTE)
            self.changed.append(rel)
            return
        seen = [p] + [Path(top) / n for top, dirs, names in os.walk(p) for n in names] if p.is_dir() else [p]
        if any(os.lstat(q).st_ctime > since for q in seen if os.path.lexists(q) and not stat.S_ISDIR(os.lstat(q).st_mode)):
            self.er.failed.append(rel + _CHANGED_NOTE)
            self.changed.append(rel)
        elif base == "sandbox":
            self.entry(p, lift)
        else:
            self.take(p)

    def stream(self, fd: int) -> bool:
        """What this process prints may go to a file, with the same text again: copied before it is emptied."""
        path, st = _path_of(fd), os.fstat(fd)
        try:
            if not path or not os.path.samestat(os.stat(path), st):
                raise OSError("its path is not known")
            to = self.folder / "output" / f"{fd}-{os.path.basename(path)}"
            if st.st_size and not to.exists():
                to.parent.mkdir(mode=0o700, exist_ok=True)
                _copy_whole(Path(path), to)
            return True
        except OSError as exc:
            self.others.append(f"the output file {path or fd}")
            logger.warning("erase: the output file %s was not copied (%s): not emptied", path or fd, exc)
            return False

    def entry(self, p: Path, lift: bool) -> None:
        """One entry of the workspace, whole: one rename, no walk that a running program could lead elsewhere."""
        er, rel, n, out = self.er, self.er._rel(p), 1, []
        if self._skips(p, rel):
            return
        try:
            if stat.S_ISDIR(os.lstat(p).st_mode):
                n = 0
                for top, dirs, names in os.walk(p):
                    n += len(names)
                    out += [q for q in (os.path.join(top, d) for d in dirs) if er._leads_out(q)]
            elif er._leads_out(str(p)):
                out = [str(p)]
        except FileNotFoundError:
            return
        if self._put(p, rel, lift):
            er.gone += n
            er.failed += [f"{er._rel(Path(q))} (a link: what it points to was left)" for q in out]

    def log(self, path: Path) -> None:
        if path.is_file() and path.stat().st_size and (self._put(path, self.er._rel(path)) or not path.exists()):
            reopen_log(path)
            path.touch()

    def copy(self, path: Path) -> bool:
        """A small file that stays in use but loses its content. False: it could not be copied, so nothing may go."""
        to = self.data / self.er._rel(path)
        try:
            if path.is_file() and not os.path.lexists(to):
                to.parent.mkdir(parents=True, exist_ok=True)
                _copy_whole(path, to)
            return True
        except OSError as exc:
            logger.warning("erase: %s could not be copied (%s)", path, exc)
            return False

    def database(self, db: Path) -> bool:
        """The project database stays in use without its history: this is the one real copy, and it is small. False: it
        could not be made, so the history stays."""
        to = self.folder / "edited" / db.name
        if not db.is_file() or to.exists():
            return True
        try:
            to.parent.mkdir(mode=0o700, exist_ok=True)
            part = to.with_name(to.name + ".partial")
            part.unlink(missing_ok=True)
            src, dst = sqlite3.connect(db, timeout=5), sqlite3.connect(part, timeout=5)
            try:
                src.backup(dst)
            finally:
                src.close()
                dst.close()
            os.rename(part, to)
            return True
        except (OSError, sqlite3.Error) as exc:
            with contextlib.suppress(OSError):
                to.with_name(to.name + ".partial").unlink(missing_ok=True)
            logger.warning("erase: the history in %s could not be copied (%s)", db.name, exc)
            return False


def _copy_whole(path: Path, to: Path) -> None:
    part = to.with_name(to.name + ".partial")
    try:
        shutil.copy2(path, part)
        os.rename(part, to)
    except OSError:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        raise


def _path_of(fd: int) -> str:
    try:
        import fcntl
        if hasattr(fcntl, "F_GETPATH"):
            return fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0").decode()
        return os.readlink(f"/proc/self/fd/{fd}")
    except (ImportError, OSError, ValueError):
        return ""


RETRY = "retry"          # in a copy: how the part that waits in the workspace looked at the last try


def _look(folder: Path, copy: Path) -> str:
    """What a try to move ``folder`` into ``copy`` depends on: its files, who may read them, and whether there is room.
    Looked at from open folders: a program may still run in the workspace."""
    import hashlib
    from ..tools.file_system import walk_nofollow
    h, size = hashlib.sha256(), 0
    for top, names, fd in walk_nofollow(folder):
        own = os.fstat(fd)
        rows = [(os.path.relpath(top, folder), own.st_mode, own.st_uid, getattr(own, "st_flags", 0))]
        for n in names:
            with contextlib.suppress(OSError):
                st = os.lstat(n, dir_fd=fd)
                size += st.st_size
                rows.append((n, st.st_mode, st.st_uid, getattr(st, "st_flags", 0)))
        h.update(repr(rows).encode("utf-8", "surrogatepass"))
    return f"{h.hexdigest()} {shutil.disk_usage(copy).free > size}"


def _worth_a_try(folder: Path, copy: Path) -> bool:
    """A try throws the sandbox container away (nothing may write there meanwhile), so after the first one it needs a
    reason: something is different."""
    try:
        return (copy / RETRY).read_text() != _look(folder, copy)
    except (OSError, ValueError):
        return True


def settle(home: Path) -> List[str]:
    """Every start, before the stores open: what an erase could not move goes into its copy now. Returns what went.
    Nothing is deleted here: a part whose copy has ended goes with the next `purge`."""
    from . import erase_all as EA
    done, quiet = [], None
    for folder, base in parked(home):
        copy = home / FOLDER / folder.name[len(PARKED):]
        if not copy.is_dir() or (base == "sandbox" and not _worth_a_try(folder, copy)):
            continue
        if base == "sandbox":
            if quiet is None:
                try:
                    EA._discard_container(home / "sandbox")
                    quiet = True
                except OSError as exc:
                    quiet = False
                    logger.warning("erase: %s stays for now (%s)", folder.name, exc)
            if not quiet:
                continue

        def up(src: Path, rel: str) -> None:
            for child in sorted(src.iterdir()):
                r = f"{rel}/{child.name}".lstrip("/")
                try:
                    if base != "sandbox" and child.is_dir() and not child.is_symlink():
                        up(child, r)
                        child.rmdir()
                    else:
                        _bring(child, copy / "data" / r)
                        done.append(r)
                except OSError as exc:
                    logger.warning("erase: %s still not moved into the copy (%s)", r, exc)
        try:
            up(folder, base)
            folder.rmdir()
        except OSError as exc:
            logger.warning("erase: %s stays for now (%s)", folder.name, exc)
            if base == "sandbox":
                with contextlib.suppress(OSError):
                    (copy / RETRY).write_text(_look(folder, copy))
    return done


# ── deleting for good ──────────────────────────────────────────────────

def purge(home: Path, now: Optional[float] = None, everything: bool = False) -> List[str]:
    """Delete the copies whose time is over (``everything``: all of them). Returns what is still there."""
    from .erase_all import _unlock
    home, left = Path(home), []
    now = time.time() if now is None else now
    wanted = _read(home / "system" / RESTORE_NAME)
    # what an undo works on stays, also when all of them are to go (`unfinished`; the callers say so)
    in_use = (wanted.get("copy"), wanted.get("aside")) if not everything or unfinished(home) else ()
    try:
        found = sorted((home / FOLDER).iterdir())
    except OSError:
        found = []
    for p in found:
        name = p.name.removesuffix(_GOING)
        if not _ID.match(name) or p.is_symlink() or not p.is_dir():
            continue
        if name in in_use:
            continue
        if p.name == name:
            if not everything:
                end = _facts(p).get("expires")
                if end is None or end > now:
                    continue
            try:
                p = p.rename(p.with_name(name + _GOING))      # from here on it is no copy to put back
            except OSError:
                pass
        try:
            _unlock(p)
        except OSError as exc:
            logger.warning("erase: %s not unlocked (%s)", p, exc)
        shutil.rmtree(p, onerror=lambda _f, path, exc: left.append(os.path.relpath(path, home)))
    for q, base in parked(home):                # what never got into a copy goes with it
        if q.name[len(PARKED):] in in_use or (home / FOLDER / q.name[len(PARKED):]).exists():
            continue
        if base != "sandbox":                   # (in the workspace a program may run: no protection is lifted by path)
            with contextlib.suppress(OSError):
                _unlock(q)
        shutil.rmtree(q, onerror=lambda _f, path, exc: left.append(os.path.relpath(path, home)))
    return left


def _ticks() -> float:
    """Seconds that pass whether the clock is set or not, sleep included."""
    return time.clock_gettime(getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC))


def follow_clock(home: Path, by: float, now: float) -> None:
    """The computer's clock was set ``by`` seconds forward (or back) to ``now`` while the agent ran. The dates of a copy
    move with it when they were written by the clock as it was; they do not when that clock was the wrong one. A copy
    dated later than the clock it is read by shows which: the seven days never get shorter by a correction."""
    for p in [home / FOLDER / m["id"] / MANIFEST for m in copies(home, now=0) if not m.get("damaged")]:
        m = _read(p)
        moved = m.get("moved") if isinstance(m.get("moved"), (int, float)) else 0.0
        if by > 0:
            step = by if m["at"] <= now - by + 60 else 0.0
        else:
            step = by if m["at"] > now + 60 else -min(-by, max(0.0, moved))
        if not step:
            continue
        try:
            _write(p, dict(m, at=m["at"] + step, moved=moved + step,
                           **({"expires": m["expires"] + step} if m.get("expires") is not None else {})))
        except OSError as exc:
            logger.warning("erase: the dates of %s were not moved with the clock (%s)", p.parent.name, exc)


def _tell_damaged(home: Path, log) -> None:
    """A copy without a readable record is never deleted by itself: said once."""
    from .autonomous_activity import SEVERITY_NOTIFY
    for m in copies(home):
        told = home / FOLDER / m["id"] / "told"
        if m.get("damaged") and not told.exists() and log.record(
                "erase_all", f"The record of the kept copy {m['id']} is missing or damaged, so I cannot tell when its 7 days end. "
                f"It stays until you say 'delete the erased copy for good'; 'undo the erase {m['id']}' puts it back.",
                severity=SEVERITY_NOTIFY):
            with contextlib.suppress(OSError):
                told.touch()


def start_purging(context) -> bool:
    """main, once the activity ledger is open: every hour, the first time after one hour. A copy that cannot be deleted is said once."""
    from .erase_all import home_of
    from ..utils.logging import spawn_bg
    home = home_of(getattr(context, "memory_dir", None))
    if home is None:
        return False

    async def loop():
        said, wall, ticks = False, time.time(), _ticks()
        log = getattr(context, "activity_log", None)
        while True:
            try:
                if log is not None:
                    await asyncio.to_thread(_tell_damaged, home, log)
            except Exception:  # noqa: BLE001 — the next hour tries again
                logger.exception("erase: the kept copies were not looked at")
            # never at a start: a computer that starts with a wrong clock has corrected it an hour later
            await asyncio.sleep(PURGE_EVERY_S)
            try:
                now, t = time.time(), _ticks()
                jump, wall, ticks = (now - wall) - (t - ticks), now, t
                if abs(jump) > PURGE_EVERY_S:
                    await asyncio.to_thread(follow_clock, home, jump, now)
                left = await asyncio.to_thread(purge, home)
            except Exception:  # noqa: BLE001 — the next hour tries again
                logger.exception("erase: the kept copies were not looked at")
                left = []
            if left and not said and log is not None:
                from .autonomous_activity import SEVERITY_NOTIFY
                said = bool(log.record("erase_all", f"The kept copy of what you erased should be deleted by now, but {len(left)} "
                                       f"item(s) of it could not be removed: {', '.join(left[:3])}", severity=SEVERITY_NOTIFY))
    spawn_bg(loop(), name="erased-copies", service=True)
    return True


# ── putting it back ────────────────────────────────────────────────────

def unfinished(home: Path) -> dict:
    """The undo that has begun and not ended, or {}."""
    m = _read(home / "system" / RESTORE_NAME)
    return m if m.get("phase") in ("aside", "back", "join") and m.get("home") == str(home.resolve()) else {}


def request_restore(home: Path, cid: str) -> str:
    """Returns the copy the next start puts back: the one asked for, or the one of an undo that has begun. Starting that
    one over took the half it had put back for new data and swapped the two."""
    from .erase_all import REQUEST_NAME
    (home / "system").mkdir(parents=True, exist_ok=True)
    (home / "system" / REQUEST_NAME).unlink(missing_ok=True)      # the later word counts
    begun = unfinished(home)
    if begun:
        return str(begun.get("copy"))
    now = time.time()
    _write(home / "system" / RESTORE_NAME, {"home": str(home.resolve()), "copy": cid, "aside": new_id(home, now),
                                            "at": now, "phase": "asked"})
    return cid


def drop_request(home: Path) -> None:
    for p in (home / "system").glob(RESTORE_NAME + "*"):
        p.unlink(missing_ok=True)


def _has_files(folder: Path) -> bool:
    """A folder that cannot be read (a path too long for this system) counts as one with files: nothing is lost by it."""
    bad: list = []
    return any(names or any(os.path.islink(os.path.join(top, d)) for d in dirs)
               for top, dirs, names in os.walk(folder, onerror=bad.append)) or any(
                   not isinstance(e, FileNotFoundError) for e in bad)


class _Restore:
    def __init__(self, home: Path, req: dict, folder: Path, streams=()):
        from .erase_all import _Eraser
        self.home, self.req = home, req
        facts = _facts(folder) if folder.is_dir() else {}
        # (what the erase could not move was in use all the time: it is not "newer data")
        self.old, self.in_use = folder, facts.get("in_use") or req.get("in_use") or []
        self.files = req["files"] if isinstance(req.get("files"), bool) else facts.get("files") is True
        self.new = home / FOLDER / req["aside"]
        self.er, self.back, self.left = _Eraser(home, self.files, streams), 0, []

    def _step(self, name: str) -> Path:
        return self.home / "system" / f"{RESTORE_NAME}.{name}"

    def begin(self) -> None:
        """Every later step is written down before the first file moves: going on to it is then one rename, which a full
        disk does not stop. Without that the agent ran on, and the next start did the step before over again."""
        self.req.update(units=self._units(), files=self.files, in_use=self.in_use)
        for name in ("back", "join"):
            _write(self._step(name), dict(self.req, phase=name))
        self.req["phase"] = "aside"
        _write(self.home / "system" / RESTORE_NAME, self.req)

    def phase(self, name: str) -> None:
        os.replace(self._step(name), self.home / "system" / RESTORE_NAME)
        self.req["phase"] = name

    def set_aside(self) -> None:
        """1: what the agent holds now, by the same rule as the erase."""
        from . import erase_all as EA
        er, system, box = self.er, self.home / "system", self.home / "sandbox"
        aside = Aside(er, open_copy(self.home, self.req["aside"], kind="since", files=self.files, expires=None),
                      spare=self.in_use)
        quiet = True
        if self.files:
            n = len(er.failed)
            er.attempt("the sandbox container", EA._discard_container, box)
            quiet = len(er.failed) == n
        for p in er.listing(system):
            if p.name not in (EA.REPORT_NAME, EA.LOG_NAME, "memory") and not p.name.startswith(RESTORE_NAME):
                aside.take(p)
        for p in er.listing(system / "memory") + [self.home / n for n in EA.TOP_LEVEL]:
            aside.take(p)
        for p in er.listing(box) if self.files else [box / n for n in EA.SANDBOX_RECORDS]:
            aside.entry(p, quiet)

    def _units(self) -> List[str]:
        """What only makes sense together: the old ones go back whole, the new ones stay aside."""
        from .erase_all import KEEP_WITH_FILES
        memory = ["system/memory"]
        work = ["sandbox"] + [k for k in KEEP_WITH_FILES if not k.startswith("system/memory/")]

        def held(rels):
            places = [self.old / "data" / r for r in rels]
            for folder, base in parked(self.home, self.old.name):
                places += [folder / r[len(base):].lstrip("/") for r in rels if (r + "/").startswith(base + "/")]
                places += [folder for r in rels if base.startswith(r + "/")]
            return any(os.path.lexists(p) and (not p.is_dir() or _has_files(p)) for p in places)
        return (memory if held(memory) else []) + (work if self.files and held(work) else [])

    def put_back(self, src: Path, rel: str = "") -> None:
        """2: every file of the copy to its own path. A place that is taken is not written over."""
        for child in sorted(src.iterdir()):
            r = f"{rel}/{child.name}".lstrip("/")
            d = self.home / r
            try:
                real = child.is_dir() and not child.is_symlink()
                if not os.path.lexists(d) and r not in _ROOTS:
                    n = sum(len(names) for _t, _d, names in os.walk(child)) if real else 1
                    move(child, d)
                    self.back += n
                elif real and (r in _ROOTS or (d.is_dir() and not d.is_symlink())):
                    d.mkdir(exist_ok=True)
                    mode = stat.S_IMODE(os.lstat(child).st_mode)
                    if mode & 0o700 != 0o700:
                        os.chmod(child, 0o700)
                    self.put_back(child, r)
                    if not any(child.iterdir()):
                        child.rmdir()
                    if r not in _ROOTS:
                        os.chmod(d, mode)
                elif r.endswith(ROWS) and d.is_file() and not d.is_symlink():
                    join_rows(child, d, live=d)
                    self.back += 1
                else:
                    self.left.append(r)
            except OSError as exc:
                self.left.append(r)
                logger.warning("undo: %s not put back (%s)", r, exc)

    def join(self, src: Path, rel: str = "") -> None:
        """3: what is new and has a place of its own."""
        from ..utils.provenance import OWNER_FILES_REL, join_owner_files
        units = self.req.get("units") or []
        for child in sorted(src.iterdir()):
            r = f"{rel}/{child.name}".lstrip("/")
            if r in units:
                continue
            d = self.home / r
            try:
                real = child.is_dir() and not child.is_symlink()
                tail = next((t for t in _TAILS if r.endswith(t)), "")
                if tail and os.path.lexists(str(child)[:-len(tail)]):
                    continue                    # belongs to a database that stays aside
                if not os.path.lexists(d):
                    move(child, d)
                elif real and d.is_dir() and (r in _ROOTS or not d.is_symlink()):
                    self.join(child, r)
                    if not any(child.iterdir()):
                        child.rmdir()
                elif r.endswith(ROWS) and d.is_file() and child.is_file():
                    join_rows(d, child, live=d)
                elif r == OWNER_FILES_REL and d.is_file() and child.is_file():
                    join_owner_files(d, child)
                elif r.startswith("system/sessions/") and r.endswith(".json"):
                    self._join_conversation(d, child)
            except OSError as exc:
                logger.warning("undo: %s stays in the second copy (%s)", r, exc)

    def _join_conversation(self, live: Path, newer: Path) -> None:
        """The same conversation before and after the erase: its messages in one row. A page may have sent the end of the
        old one again since, and a start after a crash finds it joined already: what the two share is there once."""
        from .sessions import _msg_key
        a, b = _read(live), _read(newer)
        if a.get("id") != b.get("id") or not isinstance(a.get("messages"), list) or not isinstance(b.get("messages"), list):
            return
        old, new = a["messages"], b["messages"]
        x, y = ([_msg_key(m) if isinstance(m, dict) else m for m in rows] for rows in (old, new))
        shared = next(k for k in range(min(len(x), len(y)), -1, -1) if x[len(x) - k:] == y[:k])
        a["messages"] = old + new[shared:]
        a["updated_at"] = max(a.get("updated_at") or 0, b.get("updated_at") or 0)
        _write(live, a)
        newer.unlink()

    def projects(self) -> None:
        """4: the history goes back into a project database that stayed in use."""
        old, live = self.old / "edited" / "projects.db", self.home / "system" / "memory" / "projects.db"
        if not old.is_file():
            return
        if live.is_file():
            _rejoin_projects(live, old)
            try:
                _render_projects(self.home)
            except Exception as exc:  # noqa: BLE001 — the next change of a project writes both files anew
                logger.warning("undo: the project log files were not written again (%s)", exc)
        else:
            move(old, live)
        shutil.rmtree(old.parent)

    def run(self) -> dict:
        system = self.home / "system"
        if self.req.get("phase") == "asked":
            self.begin()
        if self.req.get("phase") == "aside":
            self.set_aside()
            self.phase("back")
        if self.req.get("phase") == "back":
            if (self.old / "data").is_dir():
                self.put_back(self.old / "data")
            for folder, base in parked(self.home, self.old.name):         # what never got into the copy
                self.put_back(folder, base)
                with contextlib.suppress(OSError):
                    folder.rmdir()
            reopen_log(system / "ghost-agent.log")
            self.phase("join")
        if (self.new / "data").is_dir():
            self.join(self.new / "data")
        self.er.attempt("the history of the projects", self.projects)
        for folder in (self.old, self.new):
            if not _has_files(folder / "data") and not (folder / "edited").is_dir() and not parked(self.home, folder.name):
                shutil.rmtree(folder, ignore_errors=True)
        return {"ok": True, "undo": True, "copy": self.old.name, "back": self.back, "files": self.files,
                "failed": list(dict.fromkeys(self.left + [f for f in self.er.failed if "(a link: " not in f])),
                "aside": self.new.name if self.new.is_dir() else None}


def _rejoin_projects(live: Path, old: Path) -> None:
    from .erase_all import _ADDED_ROW
    conn = sqlite3.connect(live, timeout=5, isolation_level=None)
    try:
        conn.execute("ATTACH DATABASE ? AS was", (str(old),))
        conn.execute("BEGIN IMMEDIATE")

        def cols(table):
            a, b = ([r[1] for r in conn.execute(f"PRAGMA {db}.table_info({table})")] for db in ("main", "was"))
            return [c for c in a if c in b]
        for table, where in (
                ("project_events", "o.project_id IN (SELECT id FROM main.projects)"),
                ("conversation_focus", "o.project_id IN (SELECT id FROM main.projects)"),
                ("workspace_paths", "1"),
                ("deleted_projects", "NOT EXISTS (SELECT 1 FROM main.deleted_projects d WHERE d.id = o.id AND "
                                     "d.deleted_at = o.deleted_at)")):
            names = ", ".join(cols(table))
            if names:
                conn.execute(f"INSERT OR IGNORE INTO main.{table} ({names}) SELECT {names} FROM was.{table} o WHERE {where}")
        if cols("project_changes"):
            for c in ("ask", "summary"):
                conn.execute(f"UPDATE main.project_changes SET {c} = (SELECT o.{c} FROM was.project_changes o WHERE "
                             f"o.id = main.project_changes.id) WHERE {c} = '' AND id IN (SELECT id FROM was.project_changes)")
        for pid, raw in conn.execute("SELECT id, metadata_json FROM was.projects").fetchall():
            got = conn.execute("SELECT metadata_json FROM main.projects WHERE id = ?", (pid,)).fetchone()
            try:
                was, now = json.loads(raw or "{}"), json.loads(got[0] or "{}") if got else {}
                rows, mine = was.get("file_manifest") or {}, now.get("file_manifest") or {}
                changed = False
                for path, row in rows.items():
                    text = str(row.get("desc") or "")
                    if path in mine and _ADDED_ROW.sub(r"\1", text) != text and mine[path].get("desc") == _ADDED_ROW.sub(r"\1", text):
                        mine[path]["desc"], changed = text, True
            except (ValueError, AttributeError):
                continue
            if changed:
                conn.execute("UPDATE main.projects SET metadata_json = ? WHERE id = ?", (json.dumps(now), pid))
        conn.execute("COMMIT")
    finally:
        conn.close()                            # an open transaction is rolled back


def _render_projects(home: Path) -> None:
    from ..memory.projects import ProjectStore
    store = ProjectStore(home / "system" / "memory", sandbox_root=home / "sandbox")
    with sqlite3.connect(store.db_path) as c:
        ids = [r[0] for r in c.execute("SELECT id FROM projects")]
        logged = {r[0] for r in c.execute("SELECT DISTINCT project_id FROM project_changes")}
    c.close()
    for pid in ids:
        if pid in logged:
            store.render_changelog(pid)
        if (home / "sandbox" / "projects" / pid / "PROJECT_MAP.md").is_file():
            store.render_project_map(pid)


def run_restore(home: Path, streams=()) -> Optional[dict]:
    """erase_all.run_if_requested, first thing: put a copy back when that was asked. Each step can be repeated; the
    step reached is on disk, so a start after a crash never sets the old data aside as if it were new."""
    from .erase_all import REPORT_NAME, _finish
    marker = home / "system" / RESTORE_NAME
    if not os.path.lexists(marker):
        return None
    req = _read(marker)
    folder = home / FOLDER / str(req.get("copy") or "")
    if (req.get("home") != str(home.resolve()) or not valid_id(req.get("copy")) or not valid_id(req.get("aside"))
            or not (folder.is_dir() or req.get("phase") == "join")):
        return _finish(home / "system", {"ok": False, "undo": True, "failed": []}, marker=RESTORE_NAME)
    try:
        report = _Restore(home, req, folder, streams).run()
    except Exception as exc:  # noqa: BLE001 — an error here would end every start; the request stays, nothing is lost
        logger.exception("undo: stopped halfway")
        report = {"ok": False, "undo": True, "halfway" if unfinished(home) else "not_begun": f"{type(exc).__name__}: {exc}",
                  "failed": []}
        try:
            _write(home / "system" / REPORT_NAME, report)
        except OSError:
            pass
        return report
    _finish(home / "system", report, marker=RESTORE_NAME)
    with contextlib.suppress(OSError):
        drop_request(home)
    return report


def after_erase(home: Path, aside: Optional[Aside]) -> dict:
    """What the owner is told about the copy. A copy an earlier undo set aside has no end date: an erase gives it one,
    and an erase for good deletes every copy."""
    if aside is None:
        return {"still_kept": len(purge(home, everything=True))}
    out = {"not_yet": aside.waiting, "in_use": aside.stuck + aside.others}
    now = time.time()
    _stamp(aside.folder, "erase", aside.er.files, now + KEEP_S)
    for m in copies(home):
        folder = home / FOLDER / m["id"]
        try:
            if m.get("expires") is None and m["id"] != aside.folder.name:
                _write(folder / MANIFEST, {"id": m["id"], "kind": "since" if m.get("damaged") else m["kind"], "files": m["files"],
                                           "at": min(m["at"], now), "expires": now + KEEP_S})
            elif m["id"] == aside.folder.name and not m.get("damaged") and m["in_use"] != aside.stuck + aside.changed:
                _write(folder / MANIFEST, dict(m, in_use=aside.stuck + aside.changed))
        except OSError as exc:                  # a full disk: it is kept longer, never a start that ends here
            logger.warning("erase: the end date of %s was not written (%s)", m["id"], exc)
    if not _has_files(aside.folder / "data") and not (aside.folder / "edited").is_dir() and not aside.waiting:
        shutil.rmtree(aside.folder, ignore_errors=True)
        return out
    return dict(out, until=_facts(aside.folder)["expires"], copy=aside.folder.name)


def how_to_undo(report: dict) -> str:
    out = ""
    if report.get("copy"):
        out = (" It can be undone " + (until({"expires": report["until"]}) if report.get("until") else
                                       "(its end date could not be written, so the copy stays until you have it deleted)")
               + ": say 'undo the erase', or run scripts/undo_erase.py. Until then the erased data lies in a folder nothing of "
                 "mine reads. To delete it now, say 'delete the erased copy for good'.")
    elif "still_kept" in report:
        out = " Deleted for good, with every kept copy of an earlier erase: it cannot be undone."
        if report["still_kept"]:
            out += f" {report['still_kept']} item(s) of an earlier copy could not be deleted; I try again every hour."
    return out


def not_erased(report: dict) -> str:
    """Said first: an owner who erased for privacy must not read "erased" over what is still there."""
    wait, use = report.get("not_yet") or [], report.get("in_use") or []
    out = ""
    if wait:
        out += (f" NOT ERASED YET ({len(wait)}): {', '.join(wait)}. This is still on the disk where it was: it could not be moved "
                "into the kept copy, and nothing is deleted that is not in it. I put it out of use and try again at every start; it "
                "is deleted together with the copy.")
    if use:
        out += (f" NOT ERASED AND STILL IN USE ({len(use)}): {', '.join(use)}. This could not be moved at all"
                + ("; I try it again at my next start." if report.get("final", True) is False else ", and I stop trying.")
                + " Asking me to delete everything for good removes it without a copy.")
    return out


def summary(report: dict) -> str:
    if report.get("not_begun"):
        return (f"The undo of the erase could not begin ({report['not_begun']}). Nothing was changed; I try it at my next start.")
    if report.get("halfway"):
        return (f"The undo of the erase stopped halfway ({report['halfway']}). Nothing was deleted; I go on with it at my next "
                "start.")
    if not report["ok"]:
        return "Nothing was put back: the copy of the erased data was not found, or the request was made for another data folder."
    out = (f"The erase was undone ({report['back']} files put back): conversations, memories, profile, diary, tasks, skills, "
           "backups and logs" + (", your projects and files too." if report.get("files") else ", and the history in your projects."))
    if report.get("aside"):
        out += (" Nothing you did since the erase was lost: new conversations and records were joined with the old ones. What "
                "could not be joined (what I learned, tasks and settings since the erase) is kept aside and is not in use, "
                f"as copy {report['aside']}; undoing with that id puts it in use instead.")
    if report["failed"]:
        out += f" NOT put back, still in copy {report['copy']} ({len(report['failed'])}): {', '.join(report['failed'])}."
    return out
