"""§5BA: what "delete everything" took, kept 7 days so that it can be undone.

What failed: an owner asked for ONE conversation to be removed, the model called `erase_all`, and 2,483 files were gone.
So the erase MOVES (a rename on the same disk, no second copy) into ``<data folder>/erased_copies/<time>/``. Nothing
reads that folder: it is outside `system/` (recall, dashboard, backups) and outside `sandbox/` (the container, the file
tools), and only the account can open it. After 7 days it is deleted, at the next start when the agent was down.

``<time>/manifest.json``; ``data/`` holds each file under its own path; ``edited/projects.db`` is the project database
before the history was taken out of it (the live one stays when the owner's files stay).

Undo (`run_restore`) also runs at the next start, before any store opens. The data the agent made SINCE the erase is
never thrown away: it is moved into a copy of its own first, then the old data goes back, then everything new that has a
place of its own (conversations, records, rows of a log) joins it. Stores that cannot be joined file by file (the memory
folder; the workspace when it was erased too) are the old ones again, and the newer ones stay in that second copy, which
has no end date: undoing with ITS id puts them in use instead."""
from __future__ import annotations

import asyncio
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
#: deleted at once: the model server's saved state, gigabytes that are made again
NOT_KEPT = ("system/head_saves",)
#: rows are only ever added: old and new rows are joined
ROWS = (".jsonl", ".log")
_ID = re.compile(r"(\d{8}T\d{6}Z)(?:-\d+)?\Z")
_GOING = ".deleting"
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
    if not (folder / MANIFEST).is_file():
        try:
            _write(folder / MANIFEST, {"id": cid, "kind": kind, "files": bool(files), "at": time.time(), "expires": expires})
        except OSError as exc:                  # a full disk: a rename needs no room, and the name holds the date
            logger.warning("erase: the kept copy has no manifest (%s)", exc)
    return folder


def _facts(folder: Path) -> dict:
    m = _read(folder / MANIFEST)
    if not m:                                   # unreadable: dated by its name, never kept for ever
        import calendar
        at = calendar.timegm(time.strptime(_ID.match(folder.name).group(1), "%Y%m%dT%H%M%SZ"))
        m = {"kind": "erase", "files": (folder / "data" / "sandbox").is_dir(), "at": at, "expires": at + KEEP_S}
    return dict(m, id=folder.name)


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
            else "an erase" + (", projects and files included" if m.get("files") else ""))
    return f"{m['id']}: {what}, {time.strftime('%Y-%m-%d %H:%M', time.localtime(m.get('at') or 0))}, kept {until(m)}"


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


def move(src: Path, dst: Path, lift: bool = True) -> None:
    """``src`` whole to ``dst`` (which does not exist). A write-protected entry keeps its protection. ``lift``: False
    while a program may still run in the workspace: then nothing is changed by path and nothing is copied."""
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
            if exc.errno != errno.EXDEV or not lift:
                raise
            part = dst.with_name(dst.name + ".partial")       # another disk: copied, whole or not at all
            if part.is_dir() and not part.is_symlink():
                shutil.rmtree(part)
            else:
                part.unlink(missing_ok=True)
            if folder:
                shutil.copytree(src, part, symlinks=True, ignore=_only_files)
            else:
                shutil.copy2(src, part, follow_symlinks=False)
            os.rename(part, dst)
            at = dst
            if folder:
                shutil.rmtree(src)
            else:
                src.unlink()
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
    """Moves what an erase takes into one copy. ``er`` (erase_all._Eraser) says what is kept; what cannot be moved is
    left for it to delete and named in ``lost``."""

    def __init__(self, er, folder: Path):
        self.er, self.folder, self.data, self.lost = er, folder, folder / "data", []

    def _put(self, p: Path, rel: str, lift: bool = True) -> bool:
        to = self.data / rel
        if os.path.lexists(to):                 # a second start: what the first one took is the owner's data
            return False
        try:
            move(p, to, lift)
            return True
        except OSError as exc:
            self.lost.append(rel)
            logger.warning("erase: %s could not be kept for an undo (%s)", rel, exc)
            return False

    def take(self, p: Path) -> None:
        """One entry of the data folder, file by file: something below it may be kept."""
        er, rel = self.er, self.er._rel(p)
        if er.kept(rel) or rel in NOT_KEPT:
            return
        try:
            mode = os.lstat(p).st_mode
            if stat.S_ISDIR(mode):
                if not os.access(p, os.W_OK | os.X_OK | os.R_OK):
                    os.chmod(p, 0o700)
                for child in sorted(p.iterdir()):
                    self.take(child)
                return                          # the empty folder is removed by the eraser
            linked = stat.S_ISLNK(mode) and p.exists()
            if self._put(p, rel):
                er.gone += 1
                if linked:
                    er.failed.append(f"{rel} (a link: what it points to was left)")
        except FileNotFoundError:
            pass
        except OSError as exc:
            self.lost.append(rel)
            logger.warning("erase: %s could not be kept for an undo (%s)", rel, exc)

    def entry(self, p: Path, lift: bool) -> None:
        """One entry of the workspace, whole: one rename, no walk that a running program could lead elsewhere."""
        er, rel, n, out = self.er, self.er._rel(p), 1, []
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
        rel = self.er._rel(path)
        if path.is_file() and not os.path.lexists(self.data / rel):
            self._put(path, rel)
            reopen_log(path)
            path.touch()

    def copy(self, path: Path) -> None:
        """A small file that stays in use but loses its content."""
        to = self.data / self.er._rel(path)
        try:
            if path.is_file() and not os.path.lexists(to):
                to.parent.mkdir(parents=True, exist_ok=True)
                part = to.with_name(to.name + ".partial")
                shutil.copy2(path, part)
                os.rename(part, to)
        except OSError as exc:
            self.lost.append(self.er._rel(path))
            logger.warning("erase: %s could not be kept for an undo (%s)", path, exc)

    def database(self, db: Path) -> None:
        """The project database stays in use without its history: this is the one real copy, and it is small."""
        to = self.folder / "edited" / db.name
        if not db.is_file() or to.exists():
            return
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
        except (OSError, sqlite3.Error) as exc:
            self.lost.append(self.er._rel(db))
            logger.warning("erase: the history in %s could not be kept for an undo (%s)", db.name, exc)


# ── deleting for good ──────────────────────────────────────────────────

def purge(home: Path, now: Optional[float] = None, everything: bool = False) -> List[str]:
    """Delete the copies whose time is over (``everything``: all of them). Returns what is still there."""
    from .erase_all import _unlock
    home, left = Path(home), []
    now = time.time() if now is None else now
    wanted = _read(home / "system" / RESTORE_NAME)
    in_use = () if everything else (wanted.get("copy"), wanted.get("aside"))
    try:
        found = sorted((home / FOLDER).iterdir())
    except OSError:
        return []
    for p in found:
        name = p.name.removesuffix(_GOING)
        if not _ID.match(name) or p.is_symlink() or not p.is_dir():
            continue
        if p.name == name:
            if not everything:
                end = _facts(p).get("expires")
                if name in in_use or end is None or end > now:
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
    return left


def start_purging(context) -> bool:
    """main, once the activity ledger is open: now and every hour. A copy that cannot be deleted is said once."""
    from .erase_all import home_of
    from ..utils.logging import spawn_bg
    home = home_of(getattr(context, "memory_dir", None))
    if home is None:
        return False

    async def loop():
        said = False
        while True:
            left = await asyncio.to_thread(purge, home)
            log = getattr(context, "activity_log", None)
            if left and not said and log is not None:
                from .autonomous_activity import SEVERITY_NOTIFY
                said = bool(log.record("erase_all", f"The kept copy of what you erased should be deleted by now, but {len(left)} "
                                       f"item(s) of it could not be removed: {', '.join(left[:3])}", severity=SEVERITY_NOTIFY))
            await asyncio.sleep(PURGE_EVERY_S)
    spawn_bg(loop(), name="erased-copies", service=True)
    return True


# ── putting it back ────────────────────────────────────────────────────

def request_restore(home: Path, cid: str) -> None:
    from .erase_all import REQUEST_NAME
    (home / "system").mkdir(parents=True, exist_ok=True)
    (home / "system" / REQUEST_NAME).unlink(missing_ok=True)      # the later word counts
    now = time.time()
    _write(home / "system" / RESTORE_NAME, {"home": str(home.resolve()), "copy": cid, "aside": new_id(home, now),
                                            "at": now, "phase": "aside"})


def _has_files(folder: Path) -> bool:
    return any(names or any(os.path.islink(os.path.join(top, d)) for d in dirs) for top, dirs, names in os.walk(folder))


class _Restore:
    def __init__(self, home: Path, req: dict, folder: Path):
        from .erase_all import _Eraser
        self.home, self.req = home, req
        self.old, self.files = folder, bool(_facts(folder).get("files"))
        self.new = home / FOLDER / req["aside"]
        self.er, self.back, self.left = _Eraser(home, self.files), 0, []

    def phase(self, name: str, **more) -> None:
        self.req.update(more, phase=name)
        _write(self.home / "system" / RESTORE_NAME, self.req)

    def set_aside(self) -> None:
        """1: what the agent holds now, by the same rule as the erase."""
        from . import erase_all as EA
        er, system, box = self.er, self.home / "system", self.home / "sandbox"
        aside = Aside(er, open_copy(self.home, self.req["aside"], kind="since", files=self.files, expires=None))
        quiet = True
        if self.files:
            n = len(er.failed)
            er.attempt("the sandbox container", EA._discard_container, box)
            quiet = len(er.failed) == n
        for p in er.listing(system):
            if p.name not in (RESTORE_NAME, EA.REPORT_NAME, EA.LOG_NAME, "memory"):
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
            return any(os.path.lexists(p) and (not p.is_dir() or _has_files(p))
                       for p in (self.old / "data" / r for r in rels))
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
                    self.put_back(child, r)
                    if not any(child.iterdir()):
                        child.rmdir()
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
        if self.req.get("phase") == "aside":
            self.set_aside()
            self.phase("back", units=self._units())
        if self.req.get("phase") == "back":
            if (self.old / "data").is_dir():
                self.put_back(self.old / "data")
            reopen_log(system / "ghost-agent.log")
            self.phase("join")
        if (self.new / "data").is_dir():
            self.join(self.new / "data")
        self.er.attempt("the history of the projects", self.projects)
        for folder in (self.old, self.new):
            if not _has_files(folder / "data") and not (folder / "edited").is_dir():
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


def run_restore(home: Path) -> Optional[dict]:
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
        report = _Restore(home, req, folder).run()
    except Exception as exc:  # noqa: BLE001 — an error here would end every start; the request stays, nothing is lost
        logger.exception("undo: stopped halfway")
        report = {"ok": False, "undo": True, "halfway": f"{type(exc).__name__}: {exc}", "failed": []}
        try:
            _write(home / "system" / REPORT_NAME, report)
        except OSError:
            pass
        return report
    return _finish(home / "system", report, marker=RESTORE_NAME)


def after_erase(home: Path, aside: Optional[Aside]) -> dict:
    """What the owner is told about the copy. A copy an earlier undo set aside has no end date: an erase gives it one,
    and an erase for good deletes every copy."""
    if aside is None:
        return {"still_kept": len(purge(home, everything=True))}
    for m in copies(home):
        if m.get("expires") is None:
            _write(home / FOLDER / m["id"] / MANIFEST, dict(m, expires=time.time() + KEEP_S))
    if not _has_files(aside.folder / "data") and not (aside.folder / "edited").is_dir():
        shutil.rmtree(aside.folder, ignore_errors=True)
        return {"not_kept": aside.lost}
    return {"until": _facts(aside.folder)["expires"], "not_kept": aside.lost}


def how_to_undo(report: dict) -> str:
    out = ""
    if report.get("until"):
        out = (f" It can be undone {until({'expires': report['until']})}: say 'undo the erase', or run scripts/undo_erase.py. "
               "Until then the erased data lies in a folder nothing of mine reads. To delete it now, say 'delete the "
               "erased copy for good'.")
    elif "still_kept" in report:
        out = " Deleted for good, with every kept copy of an earlier erase: it cannot be undone."
        if report["still_kept"]:
            out += f" {report['still_kept']} item(s) of an earlier copy could not be deleted; I try again every hour."
    if report.get("not_kept"):
        n = report["not_kept"]
        out += f" Deleted without a copy, so not part of an undo ({len(n)}): {', '.join(n[:5])}{' …' if len(n) > 5 else ''}."
    return out


def summary(report: dict) -> str:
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
