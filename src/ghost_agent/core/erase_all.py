"""§4ZY: "delete everything you have on record" (knowledge_base action='erase_all').

What failed (friend's Studio, 2026-12-24): the owner asked for exactly that. The model had `reset_all`, which clears the
documents and the learned facts, and said "the wipe went through"; the turn records, the diary, the model recordings,
seven daily backups and both logs still held every conversation. They were removed by hand with the agent stopped.

Why it runs at BOOT and not in the tool call: a running agent holds copies of its stores in memory and open databases,
and the end of the very turn that asks writes the request down again (turn record, diary, log, recording). So the call
only leaves a request on disk; when no request is running the agent restarts itself, and the next start erases BEFORE
any store is opened, under the single-writer lock. A crash or a power cut in between resumes at the next start.

Why a KEEP list and not a list of stores: a store added next month is erased without anyone remembering this file. Only
what is named below stays. In the data folder's TOP level it is the other way round (only known names are touched): the
owner may keep things of their own there.

§5BA: before anything is deleted it is MOVED into `erased_copies/` (core/erased_copies.py) and kept 7 days, so an erase
the owner did not mean can be undone; ``for_good`` skips that. Nothing that is not in that copy is deleted, except on
``for_good``: what could not be moved stays, is said, and is tried again (`_Eraser.aside` is the one gate)."""
from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import os
import re
import shutil
import signal
import sqlite3
import stat
import sys
import time
import unicodedata
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("GhostAgent")

REQUEST_NAME = "erase_request.json"
REPORT_NAME = "erase_report.json"         # what was erased, until the owner has been told
LOG_NAME = "ghost-agent.log"

#: never erased: not about the owner, and the agent needs them to start (paths under the data folder)
KEEP_ALWAYS = frozenset({
    "system/model_profiles", "system/self",          # model settings; the copy of the agent's own code
    "system/earn_keep",                              # which subsystems are switched off
    "system/eval/bench",                             # the model's own test runs
    f"system/{REQUEST_NAME}", "system/memory/store.writer.lock",
})
KEEP_ALWAYS_PREFIXES = ("system/tokenizer",)         # tokenizer/, tokenizers-*/: downloaded, no network at boot
#: kept unless the owner said their files go too: the work itself, and the records without which it is unusable or
#: unsafe (`outside_files.json` is what marks a downloaded file as untrusted)
KEEP_WITH_FILES = frozenset({
    "outside_files.json", "outside_files.json.lock", "system/member_files.json", "system/file_versions",
    "system/sandbox_job_launches.json", "system/sandbox_job_nonces.json", "system/sandbox_job_inflight.json",
    "system/projects_digest.json",
    "system/agent_screenshots.json", "system/turn_scratch_pending.json",   # §5AT r2: which files are the agent's check files
    *(f"system/memory/{db}{tail}" for db in ("projects.db", "runs.db", "lab_inventory.db")
      for tail in ("", "-wal", "-shm")),
})
#: records that sit inside the workspace: they go even when the files stay. `acquired_skills` is the old skill store,
#: which a boot with an empty store copies back.
SANDBOX_RECORDS = (".browser_profile", "acquired_skills")
TOP_LEVEL = ("outside_files.json", "outside_files.json.lock", "quarantine")
#: reading positions in the activity ledger: set to 0, not deleted. A reader without one starts at the END of the
#: ledger, and the message saying what was erased would never be delivered.
OFFSET_FILES = ("activity_digest.json", "notify_consumers.json")

NOT_REACHED = ("copies outside this agent: chat history kept by a browser, an app or Slack, the Slack bot's own files, the "
               "model server's cache and log, the web page's log, sites deployed on the labs machine, and backups made by other programs")

IDLE_POLLS = 3              # seconds without any request before the restart (the end of a turn still writes)
WAIT_MAX_S = 600.0          # after this the restart no longer waits; shutdown lets a running request finish (bounded)

_serving = False            # set by main._serve: only a real server process may restart itself
_restarting = False


def home_of(memory_dir) -> Optional[Path]:
    """The data folder of ``<home>/system/memory``; None for any other layout (never guess what to erase)."""
    if not isinstance(memory_dir, (str, Path)):
        return None
    p = Path(memory_dir)
    return p.parent.parent if p.name == "memory" and p.parent.name == "system" else None


#: Chinese and Japanese are written without spaces: each character counts as a word
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
_WORD = re.compile(rf"[{_CJK}]|[^\W{_CJK}]+(?:'[^\W{_CJK}]+)*")


def _sentences(text) -> List[List[str]]:
    """The words of each sentence or line. Case, spacing, punctuation and the kind of apostrophe do not count."""
    t = unicodedata.normalize("NFKC", str(text or "")).casefold().replace("\u2019", "'").replace("\u2018", "'")
    return [w for w in (_WORD.findall(part) for part in re.split(r"[.!?;\n\u3002\u2026]+", t)) if w]


def quotes_the_owner(quote, message) -> bool:
    """``quote`` is one or more WHOLE sentences of the owner's message, in a row, of at least two words.
    A part is not enough: "delete everything" also stands in "do not delete everything", and one common word stands in
    any message. It is no confirmation, and it is no proof: a page the agent reads can still tell it to quote what the
    owner really wrote. It stops a call that answers nothing the owner said."""
    said = _sentences(message)
    q = [w for s in _sentences(quote) for w in s]
    if len(q) < 2:
        return False
    words = [w for s in said for w in s]
    edges, n = {0}, 0                           # where a sentence starts or ends, counted in words
    for s in said:
        n += len(s)
        edges.add(n)
    return any(i + len(q) in edges and words[i:i + len(q)] == q for i in edges)


def request(home: Path, include_files: bool, for_good: bool = False) -> None:
    from ..utils.json_store import write_json_atomic
    from . import erased_copies as EC
    if for_good or not EC.unfinished(home):     # the later word counts; an undo that has begun is finished first
        EC.drop_request(home)
    now = time.time()
    write_json_atomic(home / "system" / REQUEST_NAME,
                      {"home": str(home.resolve()), "include_files": bool(include_files), "at": now,
                       "for_good": bool(for_good), "copy": EC.new_id(home, now)})


# ── the erasing, at boot ───────────────────────────────────────────────

class _Eraser:
    def __init__(self, home: Path, include_files: bool, streams=()):
        self.home, self.files, self.gone, self.failed = home, include_files, 0, []
        self.aside = None                       # §5BA: with a copy for an undo, only what is in it may be deleted
        self.streams = set()                    # files this process prints to: they stay, and are emptied
        for fd in streams:
            with contextlib.suppress(OSError):
                self.streams.add(self._ident(os.fstat(fd)))

    @staticmethod
    def _ident(st) -> tuple:
        return st.st_dev, st.st_ino

    def is_stream(self, st) -> bool:
        return stat.S_ISREG(st.st_mode) and self._ident(st) in self.streams

    def _rel(self, p: Path) -> str:
        return p.relative_to(self.home).as_posix()

    def kept(self, rel: str) -> bool:
        return (rel in KEEP_ALWAYS or rel.startswith(KEEP_ALWAYS_PREFIXES)
                or (not self.files and rel in KEEP_WITH_FILES))

    def remove(self, p: Path) -> None:
        """Remove ``p`` whole, except what is kept below it. A link is removed, never followed."""
        rel = self._rel(p)
        if self.kept(rel):
            return
        try:
            st = os.lstat(p)
            mode = st.st_mode
            if self.is_stream(st):
                return
            if self.aside is not None and not self._may_go(p, rel, mode):
                return
            if not stat.S_ISDIR(mode):
                linked = stat.S_ISLNK(mode) and p.exists()
                p.unlink()
                self.gone += 1
                if linked:
                    self.failed.append(f"{rel} (a link: what it points to was left)")
                return
            if not os.access(p, os.W_OK | os.X_OK | os.R_OK):
                os.chmod(p, 0o700)              # a folder the agent's own programs made read-only
            self.inside(p)
            if not any(k.startswith(rel + "/") for k in KEEP_ALWAYS):     # e.g. eval/ around eval/bench
                p.rmdir()
        except FileNotFoundError:
            pass
        except OSError as exc:
            if self.aside is not None and exc.errno in (errno.ENOTEMPTY, errno.EEXIST):
                return                          # what is left in it is named by the copy (`not_erased`)
            # a folder that is not empty because something inside it failed was already named
            if not any(f.startswith(rel + "/") for f in self.failed):
                self.failed.append(rel)
                logger.warning("erase: %s not removed (%s)", rel, exc)

    def _may_go(self, p: Path, rel: str, mode: int) -> bool:
        """With a copy: folders (removed only when empty) and what is never kept. Anything else is not in the copy."""
        from .erased_copies import NOT_KEPT, PARKED
        if p.name.startswith(PARKED):
            return False
        if stat.S_ISDIR(mode) or any((rel + "/").startswith(k + "/") for k in NOT_KEPT):
            return True
        if rel not in self.aside.stuck:
            self.aside.stuck.append(rel)
        return False

    def inside(self, folder: Path) -> None:
        for child in sorted(folder.iterdir()):
            self.remove(child)

    def attempt(self, what: str, step, *args):
        """One step of the erase. What fails is named and the rest goes on: an error here would end every start."""
        try:
            return step(*args)
        except (OSError, sqlite3.Error) as exc:
            self.failed.append(what)
            logger.warning("erase: %s failed (%s: %s)", what, type(exc).__name__, exc)
            return None

    def listing(self, folder: Path) -> list:
        """The folder itself may be a link to another disk."""
        return (self.attempt(self._rel(folder), lambda: sorted(folder.iterdir())) or []) if folder.is_dir() else []

    def _leads_out(self, p: str) -> bool:
        """A link to something that exists outside the workspace: removing the link leaves that."""
        box = os.path.realpath(self.home / "sandbox")
        to = os.path.realpath(p)
        return os.path.islink(p) and os.path.exists(to) and not (to + os.sep).startswith(box + os.sep)

    def again(self, rel: str, since: float, flags: bool) -> None:
        """§5AS r2 (F2-M1, F2-M2): one path of an earlier start's list, at a later start. The owner has worked in
        between, so this removes the NAMED entry and nothing else: a file only when it did not change since that
        start ended (``since``), a folder only when it is empty, never anything below a folder. Its parent is
        opened from the real data folder (the workspace for a sandbox path) without following a link: a folder
        that was swapped for a link since is not walked through, and the path is reported, not touched.
        ``flags``: the immutable flag may be lifted by path (the container is gone, or the path is not in the
        workspace)."""
        from ..utils.host_paths import pinned_parent
        if self.kept(rel):
            return
        in_box = rel.startswith("sandbox/")
        root = os.path.realpath(self.home / "sandbox" if in_box else self.home)
        parts = Path(rel).parts[1:] if in_box else Path(rel).parts
        path = os.path.join(root, *parts)
        if os.path.realpath(os.path.dirname(path)) != os.path.dirname(path):
            self.failed.append(rel + _MOVED_NOTE)
            logger.warning("erase: %s not touched: a folder on its way is a link now", rel)
            return
        try:
            with pinned_parent(root, path) as (dfd, name):
                st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
                folder = stat.S_ISDIR(st.st_mode)
                if not folder and st.st_ctime > since:
                    self.failed.append(rel + _CHANGED_NOTE)
                    return
                linked = stat.S_ISLNK(st.st_mode) and (self._leads_out(path) if in_box else os.path.exists(path))
                with _freed(dfd, path, st, flags):
                    if folder:
                        os.rmdir(name, dir_fd=dfd)
                    else:
                        os.unlink(name, dir_fd=dfd)
                        self.gone += 1
                if linked:
                    self.failed.append(rel + _LINK_NOTE)
        except FileNotFoundError:
            pass
        except OSError as exc:
            below = [f for f in self.failed if f.startswith(rel + "/")]
            if exc.errno in (errno.ENOTEMPTY, errno.EEXIST) and not below and _unreadable(path):
                # §5AS r3 (T3-m4): it was called "not empty: what it holds was not on the list of the erase and
                # stays" — but what it holds was never READ (a folder without permissions), old data included
                self.failed.append(rel + _UNREAD_NOTE)
            elif exc.errno in (errno.ENOTEMPTY, errno.EEXIST) and all(f.endswith(FINAL_NOTES) for f in below):
                self.failed.append(rel + _NOT_EMPTY_NOTE)       # what it holds is newer, or was never on the list
            else:
                self.failed.append(rel)
            logger.warning("erase: %s not removed (%s)", rel, exc)

    def workspace(self, p: Path) -> None:
        """One entry of the sandbox. A program may still run in the container (it outlives a restart), so a folder
        could become a link to the host between a look and the delete: `shutil.rmtree` works from open folders."""
        def failed(_fn, path, exc_info):
            if not issubclass(exc_info[0], FileNotFoundError):
                self.failed.append(self._rel(Path(path)))
                logger.warning("erase: %s not removed (%s)", path, exc_info[1])
        try:
            if stat.S_ISDIR(os.lstat(p).st_mode):
                before = len(self.failed)
                n, out = 0, []
                for top, dirs, names in os.walk(p):
                    n += len(names)
                    out += [q for q in (os.path.join(top, d) for d in dirs) if self._leads_out(q)]
                shutil.rmtree(p, onerror=failed)
                self.gone += n if len(self.failed) == before else 0
                self.failed += [f"{self._rel(Path(q))} (a link: what it points to was left)" for q in out]
            else:
                linked = self._leads_out(str(p))
                p.unlink()
                self.gone += 1
                if linked:
                    self.failed.append(f"{self._rel(p)} (a link: what it points to was left)")
        except OSError as exc:
            failed(None, p, (type(exc), exc, None))


@contextlib.contextmanager
def _freed(dfd: int, path: str, st, flags: bool):
    """The write protection of a released project (mode bits and, on macOS, the immutable flag), lifted for the
    removal of ONE entry and put back on what stays. The mode goes through the open folder; a flag can only be
    changed by path, hence ``flags``."""
    undo, parent = [], os.fstat(dfd)
    try:
        if flags and hasattr(os, "lchflags"):
            for p, s in ((os.path.dirname(path), parent), (path, st)):
                if getattr(s, "st_flags", 0):
                    os.lchflags(p, 0)
                    undo.append(lambda p=p, f=s.st_flags: os.lchflags(p, f))
        if parent.st_mode & 0o300 != 0o300:
            os.fchmod(dfd, stat.S_IMODE(parent.st_mode) | 0o700)
            undo.append(lambda: os.fchmod(dfd, stat.S_IMODE(parent.st_mode)))
        yield
    finally:
        for step in reversed(undo):
            try:
                step()
            except OSError:                     # the entry itself is gone
                pass


def _discard_container(workspace: Path) -> None:
    """The sandbox container outlives a restart: its programs still write to the workspace, and it holds files of its
    own. The next start makes a new one from the image."""
    from ..sandbox.docker import DockerSandbox
    try:
        box = DockerSandbox(workspace)
    except Exception as exc:  # noqa: BLE001 — Docker's own error types; without Docker the container cannot be reached
        raise OSError(f"no Docker: {type(exc).__name__}") from exc
    try:
        box._close_container(True)
        try:
            box.client.containers.get(box.container_name)
        except box.NotFound:
            return
        raise OSError("the container is still there")
    except OSError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise OSError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        box.close(True)


def _unlock(folder: Path) -> None:
    """A released project is write-protected (mode bits and, on macOS, the immutable flag): nothing in it could be
    removed. Only with the container gone: nothing can swap a folder for a link meanwhile."""
    def free(p: str, st) -> None:
        try:
            if getattr(st, "st_flags", 0) and hasattr(os, "lchflags"):
                os.lchflags(p, 0)
            if stat.S_ISDIR(st.st_mode) and st.st_mode & 0o700 != 0o700:
                os.chmod(p, 0o700)
        except OSError as exc:
            logger.warning("erase: %s stays write-protected (%s)", p, exc)     # the removal then names it
    root, shared = str(folder.resolve()), {}
    free(root, os.lstat(root))
    for top, dirs, names in os.walk(root):
        for p in (os.path.join(top, name) for name in dirs + names):
            try:
                st = os.lstat(p)
            except OSError as exc:              # e.g. a path too long for the host: the removal works from open folders
                logger.warning("erase: %s not looked at (%s)", p[-200:], exc)
                continue
            if stat.S_ISDIR(st.st_mode) or st.st_nlink == 1:
                free(p, st)
            else:
                shared.setdefault((st.st_dev, st.st_ino), []).append((p, st))
    for same in shared.values():
        if len(same) == same[0][1].st_nlink:    # otherwise the file has a name outside the workspace: left alone
            free(*same[0])


#: what the project store itself reads back to know a project's state. Every other event is history: what was asked,
#: what was answered, conversation summaries, the agent's private notes (put back when a project is opened).
PROJECT_STATE_EVENTS = ("project_created", "project_updated", "project_auto_rollup", "project_reopened",
                        "project_closed", "hold_claimed", "hold_claim_ended", "task_edits", "kind_changed",
                        "autoadvance_needs_user")


def _strip_projects(db: Path, until: Optional[float] = None) -> None:
    """The project database stays with the files, but not what it holds of the conversations. Titles, goals, tasks and
    their results are the work and stay. ``until`` (§5AS r2, a later start): only rows written up to then — what
    the owner asked for since the erase stays."""
    if not db.is_file():
        return
    conn = sqlite3.connect(db, timeout=5, isolation_level=None)
    try:
        have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        marks = ",".join("?" * len(PROJECT_STATE_EVENTS))
        for table, sql, args, when in (
                ("project_events", f"DELETE FROM project_events WHERE type NOT IN ({marks})", PROJECT_STATE_EVENTS, "ts"),
                ("project_changes", "UPDATE project_changes SET ask = '', summary = '' WHERE 1", (), "ts"),
                ("conversation_focus", "DELETE FROM conversation_focus WHERE 1", (), "last_used_at"),
                ("workspace_paths", "DELETE FROM workspace_paths WHERE 1", (), "ts"),
                ("deleted_projects", "DELETE FROM deleted_projects WHERE 1", (), "deleted_at")):
            if table in have:
                if until is not None:
                    sql, args = f"{sql} AND {when} <= ?", (*args, float(until))
                conn.execute(sql, args)
        if "projects" in have:
            _strip_added_rows(conn, until)
        conn.execute("VACUUM")                  # the freed pages still hold the text
        if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
            raise sqlite3.OperationalError("another program has it open: a copy of the text stays in the -wal file")
    finally:
        conn.close()


#: §5AT S-M2: a file-map row the change log wrote for an added file: "added in change #N: <text>". Until §5AT the
#: text was the owner's request whenever the reply was streamed; since, the change's summary. Both are what
#: `_strip_projects` empties in the change log itself, so the row keeps its number and loses the text.
_ADDED_ROW = re.compile(r"(added in change #\d+): .*\Z", re.S)
_ADDED_MAP_LINE = re.compile(r"^(- `[^`\n]*` \[added\] — added in change #\d+): .*$", re.M)


def _strip_added_rows(conn, until: Optional[float] = None) -> None:
    """The file map of each project (``projects.metadata_json`` → ``file_manifest``): the rows of role "added"
    lose the text after their change number. ``until``: only rows written up to then."""
    for pid, raw in conn.execute("SELECT id, metadata_json FROM projects").fetchall():
        try:
            meta = json.loads(raw or "{}")
            rows = meta.get("file_manifest") if isinstance(meta, dict) else None
        except ValueError:
            continue
        if not isinstance(rows, dict):
            continue
        changed = False
        for row in rows.values():
            if not isinstance(row, dict) or row.get("role") != "added":
                continue
            if until is not None and float(row.get("ts") or 0) > float(until):
                continue
            new = _ADDED_ROW.sub(r"\1", str(row.get("desc") or ""))
            if new != row.get("desc"):
                row["desc"], changed = new, True
        if changed:
            conn.execute("UPDATE projects SET metadata_json = ? WHERE id = ?", (json.dumps(meta), pid))


def _rewrite_protected(box: Path, path: Path, data: Optional[bytes]) -> None:
    """§5AT r2 (R2-S7): replace the file ``path`` of the workspace (``data`` None: remove it, r3) when it, or its folder, is write-protected (a
    RELEASED project: mode bits and, on macOS, the immutable flag — `ProjectStore._chmod_tree`). The protection
    is lifted for this one write and put back, on the folder and on the new file. Everything through the pinned
    folder (its descriptor), never by path: a program may still run in the container."""
    from ..memory.projects import _set_flags_at
    from ..utils.host_paths import pinned_parent, write_bytes_atomic_under
    with pinned_parent(box, path) as (dfd, name):
        st, parent = os.stat(name, dir_fd=dfd, follow_symlinks=False), os.fstat(dfd)
        undo = []
        try:
            if getattr(parent, "st_flags", 0):
                _set_flags_at(dfd, ".", 0)
                undo.append(lambda: _set_flags_at(dfd, ".", parent.st_flags))
            if parent.st_mode & 0o300 != 0o300:
                os.fchmod(dfd, stat.S_IMODE(parent.st_mode) | 0o700)
                undo.append(lambda: os.fchmod(dfd, stat.S_IMODE(parent.st_mode)))
            if getattr(st, "st_flags", 0):
                _set_flags_at(dfd, name, 0)
                undo.append(lambda: _set_flags_at(dfd, name, st.st_flags))      # the new file, or the old one
            if data is None:
                os.unlink(name, dir_fd=dfd)
            else:
                write_bytes_atomic_under(box, path, data)       # keeps the file's permission bits
        finally:
            for step in reversed(undo):
                try:
                    step()
                except FileNotFoundError:
                    if data is not None:
                        logger.warning("erase: %s is gone, its write protection was not put back", path)
                except OSError as exc:
                    logger.warning("erase: the write protection of %s was not put back (%s)", path, exc)


def _strip_project_maps(home: Path, until: Optional[float] = None) -> None:
    """The agent's own PROJECT_MAP.md in each project folder shows the same rows: the same text goes from its
    lines (a file of that name without the agent's first line is the owner's and is not read further).
    §5AT r2 (R2-S7): a step of its own (``MAPS_STEP``), tried again at a later start when a map could not be
    written; ``until`` (a later start): only a map not written since — what a change added since stays."""
    from ..memory.projects import MAP_FILE_HEADER
    from ..utils.host_paths import lstat_under, read_capped, walk_in_sandbox
    home = Path(os.path.realpath(home))         # r3: a data folder behind a link was listed as empty
    box, stuck = home / "sandbox", []
    names: Optional[list] = None
    for _top, dirs, _files in walk_in_sandbox(box, box / "projects"):       # listed pinned: no link followed
        names = sorted(dirs)
        break
    if names is None and os.path.lexists(box / "projects"):
        stuck.append("sandbox/projects: could not be listed")       # said, never a silent "nothing to do"
    for folder in (box / "projects" / n for n in names or ()):
        path = folder / "PROJECT_MAP.md"
        try:
            try:
                if until is not None and lstat_under(box, path).st_mtime > float(until):
                    continue
                text = read_capped(path, 4 * 1024 * 1024, root=box).decode("utf-8", "replace")
            except (OSError, ValueError):
                continue                        # none, or not a regular file (a link, a folder): not the agent's map
            new = _ADDED_MAP_LINE.sub(r"\1", text) if text.startswith(MAP_FILE_HEADER) else text
            if new != text:
                _rewrite_protected(box, path, new.encode("utf-8"))
        except (OSError, ValueError) as exc:
            stuck.append(f"{path.relative_to(home)}: {exc}")
    if stuck:
        raise OSError("; ".join(stuck))


def _remove_change_logs(home: Path, failed: Optional[list] = None, keep=None) -> None:
    """The agent's own PROJECT_CHANGES.md in each project folder quotes every request; the next change writes it anew.
    Its earlier versions go too. A file of that name without the agent's header is the owner's and stays. In the
    workspace through the pinned walk: a program in the container may still run.
    ``failed`` (§5AS r2): a file that could not be removed is named there by its own path, so a later start
    tries that file and no other (a second pass over every project would take what was written since).
    ``keep``: called with an earlier version before it goes (the log itself is written anew from the database)."""
    from ..memory.projects import CHANGES_FILE_HEADER, ProjectStore
    from ..utils.host_paths import read_capped, unlink_under
    box, kept, name, stuck = home / "sandbox", home / "system" / "file_versions", ProjectStore.CHANGELOG_NAME, []
    found = [(box, f / name) for f in (sorted((box / "projects").iterdir()) if (box / "projects").is_dir() else [])]
    for top, _dirs, names in os.walk(kept, onerror=lambda e: None if isinstance(e, FileNotFoundError)
                                     else stuck.append(str(e))):
        found += [(kept, Path(top) / n) for n in names if n.startswith(name + "@")]
    for root, log in found:
        ours = False
        try:
            ours = os.path.lexists(log) and read_capped(log, 4096, root=root).startswith(CHANGES_FILE_HEADER.encode())
            if ours and root == box:
                _rewrite_protected(box, log, None)      # r3: a RELEASED project's log is write-protected
            elif ours:
                if keep and not keep(log):
                    raise OSError("it could not be copied first")
                unlink_under(root, log)
        except (OSError, ValueError) as exc:
            if ours and failed is not None:     # known to be the agent's own file: by its path
                failed.append(log.relative_to(home).as_posix())
                logger.warning("erase: %s not removed (%s)", log.relative_to(home), exc)
            else:
                stuck.append(f"{log.relative_to(home)}: {exc}")
    if stuck:
        raise OSError("; ".join(stuck))


def _empty_log(path: Path) -> None:
    """The live log is open in this process: emptied in place (its handler appends)."""
    if path.is_file():
        os.truncate(path, 0)


def _empty_streams(fds) -> None:
    """The start-up program may write what the agent prints to a file (launchd, `> log`): the same text again."""
    for fd in fds:
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
        except OSError as exc:
            logger.warning("erase: output stream %s not emptied (%s)", fd, exc)


def _reset_offsets(system: Path) -> None:
    from ..utils.json_store import write_json_atomic
    for name in OFFSET_FILES:
        try:
            data = json.loads((system / name).read_text(encoding="utf-8"))
            write_json_atomic(system / name, {str(k): 0 for k in data}, indent=None)
        except (OSError, ValueError, TypeError):
            (system / name).unlink(missing_ok=True)


#: §5AS (F7): how many starts try an erase before it stops and the owner is told what is still there
MAX_STARTS = 3
_LINK_NOTE = " (a link: what it points to was left)"          # the link itself went: nothing to try again
# §5AS r2 (F2-M1, F2-M2): the owner works between two starts. A later start removes only what the first one named
# and found unchanged; everything else is SAID and left ("an erase that says what it left" over "new work lost").
_CHANGED_NOTE = " (changed since the erase: left as it is)"
_MOVED_NOTE = " (a folder on its way is a link now: not touched)"
_NOT_EMPTY_NOTE = " (a folder that is not empty: what it holds was not on the list of the erase and stays)"
_NEWER_NOTE = " (not tried again: it now also holds what you did since the erase)"
#: nothing a later start may try again
#: §5AS r3 (T3-m4): a folder that cannot be opened — no later start can do more; the summary says "by hand"
_UNREAD_NOTE = " (a folder that could not be read: what it holds was NOT removed)"
FINAL_NOTES = (_LINK_NOTE, _CHANGED_NOTE, _MOVED_NOTE, _NOT_EMPTY_NOTE, _NEWER_NOTE, _UNREAD_NOTE)


def _unreadable(path: str) -> bool:
    """Is ``path`` a folder this process may not open (nothing is followed, nothing is changed)?"""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except PermissionError:
        return True
    except OSError:
        return False
    os.close(fd)
    return False


#: steps that work on whatever is there NOW (a whole folder, the live log): never run a second time
CHANGE_LOGS_STEP = "some PROJECT_CHANGES.md files, which quote past requests"
#: §5AT r2 (R2-S7): the file maps, under their own name — and tried again (it reads each map anew and leaves one
#: written since the erase alone), so it is NOT in NOT_AGAIN
MAPS_STEP = "some PROJECT_MAP.md files, which quote past requests"
#: §5BA: all of the above, when the database could not be copied first
HISTORY_STEP = "the history of what you asked for in your projects"
NOT_AGAIN = ("system", "system/memory", "sandbox", f"system/{LOG_NAME}", CHANGE_LOGS_STEP)


def _finish(system: Path, report: dict, again: Optional[dict] = None, marker: str = REQUEST_NAME) -> dict:
    """The report is on disk before the request is taken off: a start that ends in between loses neither.
    ``again``: the request for the next start (what failed, and how many starts have tried) — written in
    place of the old one, which is otherwise removed."""
    from ..utils.json_store import write_json_atomic
    try:
        write_json_atomic(system / REPORT_NAME, report)
    except OSError as exc:                      # a full disk must not end every start
        logger.error("erase: the report of the erase was not written down (%s)", exc)
    if again:
        try:
            write_json_atomic(system / REQUEST_NAME, again)
            return report
        except OSError as exc:
            # §5AS r2 (F2-m6): the old request would stay, and it asks for EVERYTHING: erased again at every start
            logger.error("erase: what is left could not be noted for the next start, so it is not tried again (%s)", exc)
    try:
        (system / marker).unlink(missing_ok=True)
    except OSError as exc:
        logger.error("erase: the request could not be taken off (%s)", exc)
    return report


def _safe_rel(name: str) -> bool:
    p = Path(str(name))
    return bool(str(name)) and not p.is_absolute() and ".." not in p.parts


def run_if_requested(home, streams=()) -> Optional[dict]:
    """Called by main once the single-writer lock is held and before any store is opened. ``streams``: this process's
    output descriptors. Returns the report, None when nothing was asked.

    §5AS (F7): what could not be removed is TRIED AGAIN at the next start, and only that: the request stays on
    disk with the failed paths (a second full erase would take what the owner did since). After ``MAX_STARTS``
    starts it stops, and the report names every path that is still there."""
    from . import erased_copies as EC
    home = Path(home)
    system = home / "system"
    marker = system / REQUEST_NAME
    try:
        settled = EC.settle(home)
    except Exception:  # noqa: BLE001 — it would end every start
        logger.exception("erase: what waits for its copy was not looked at")
        settled = []
    undone = EC.run_restore(home, streams)
    if undone is not None and (undone.get("halfway") or undone.get("not_begun") or not marker.exists()):
        return undone
    if settled and not marker.exists():
        return _say_settled(system, settled)
    try:
        req = json.loads(marker.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        req = None
    # a request belongs to ONE data folder: a copy of it (a test tree, a restored backup) erases nothing
    if not isinstance(req, dict) or req.get("home") != str(home.resolve()):
        return _finish(system, {"ok": False, "gone": 0, "failed": [], "files": False})
    files = req.get("include_files") is True
    retry = req.get("retry")
    retry = [str(x) for x in retry] if isinstance(retry, list) else None
    try:
        starts = max(0, int(req.get("starts") or 0)) + 1
        gone_before = max(0, int(req.get("gone") or 0))
    except (TypeError, ValueError):
        starts, gone_before = 1, 0
    try:
        # when the FIRST start ended. Without it nothing counts as unchanged: a retry then removes no file.
        since = float(req.get("tried_at")) if retry is not None else None
    except (TypeError, ValueError):
        since = 0.0
    er = _Eraser(home, files, streams)
    box = home / "sandbox"
    aside = None                                # §5BA: where this erase puts what it takes; None: deleted at once
    if req.get("for_good") is not True:
        cid = str(req.get("copy") or "")
        try:
            aside = er.aside = EC.Aside(er, EC.open_copy(
                home, cid if EC.valid_id(cid) else EC.new_id(home, time.time()), kind="erase", files=files,
                expires=time.time() + EC.KEEP_S))
        except OSError as exc:                  # nothing is deleted that is not in the copy: so nothing at all
            logger.warning("erase: the folder for the copy could not be made (%s)", exc)
            final = starts >= MAX_STARTS
            return _finish(system, {"ok": False, "no_copy": str(exc), "gone": gone_before, "failed": [], "files": files,
                                    "starts": starts, "final": final}, None if final else dict(req, starts=starts))
    spared = {system / n for n in (*OFFSET_FILES, LOG_NAME)} | {system / "memory"}

    def sweep_system():
        for child in er.listing(system):
            if child not in spared:
                er.remove(child)

    def sweep_memory():
        for child in er.listing(system / "memory"):
            er.remove(child)

    def sweep_box():
        if aside is not None:                   # what is still there is not in the copy: only what never has one goes
            for name in (k for k in EC.NOT_KEPT if k.startswith("sandbox/")):
                if os.path.lexists(home / name):
                    er.workspace(home / name)
            return
        for p in ([q for q, base in EC.parked(home) if base == "sandbox"] if not files else []):
            er.workspace(p)
        for p in er.listing(box) if files else [box / n for n in SANDBOX_RECORDS]:
            er.workspace(p)

    quiet = []                                  # the container was discarded by THIS start

    def container():
        n = len(er.failed)
        er.attempt("the sandbox container", _discard_container, box)
        if len(er.failed) == n:
            quiet.append(True)
        if aside is not None and retry is None:                   # before the protection is lifted: the kept copy keeps it
            if quiet and box.is_dir() and not os.access(box, os.R_OK | os.W_OK | os.X_OK):
                er.attempt("sandbox", os.chmod, box, 0o700)
            for p in er.listing(box):
                aside.entry(p, bool(quiet))
        if quiet:
            # a later start lifts the protection of each listed path only (`_Eraser.again`), not of the whole
            # workspace: a project released since stays protected
            if retry is None and aside is None and box.is_dir():
                er.attempt("the write protection in the workspace", _unlock, box)

    def history():
        """The project database keeps the work and loses the history, which must be in the copy first."""
        if aside is not None and not aside.database(system / "memory" / "projects.db"):
            er.failed.append(HISTORY_STEP + " (could not be copied first: NOT removed)" * (starts >= MAX_STARTS))
            return
        steps["the requests noted in system/memory/projects.db"]()
        steps[MAPS_STEP]()
        steps[CHANGE_LOGS_STEP]()

    # every step that is not the removal of one path, by the name it is reported under
    steps = {
        "the reading positions": lambda: er.attempt("the reading positions", _reset_offsets, system),
        f"system/{LOG_NAME}": lambda: er.attempt(f"system/{LOG_NAME}", _empty_log, system / LOG_NAME),
        "system": sweep_system,
        "system/memory": sweep_memory,
        "sandbox": sweep_box,
        "the sandbox container": container,
        "the write protection in the workspace": container,
        "the requests noted in system/memory/projects.db": lambda: er.attempt(
            "the requests noted in system/memory/projects.db", _strip_projects, system / "memory" / "projects.db",
            since),
        CHANGE_LOGS_STEP: lambda: er.attempt(CHANGE_LOGS_STEP, _remove_change_logs, home, er.failed,
                                             aside.copy if aside is not None else None),
        MAPS_STEP: lambda: er.attempt(MAPS_STEP, _strip_project_maps, home, since),
        HISTORY_STEP: history,
    }
    if retry is None:
        if aside is not None:
            for name in OFFSET_FILES:
                aside.copy(system / name)
            aside.log(system / LOG_NAME)
            for p in [q for q in er.listing(system) if q not in spared] + er.listing(system / "memory") + [
                    home / name for name in TOP_LEVEL]:
                aside.take(p)
            if not files:
                for name in SANDBOX_RECORDS:
                    aside.entry(box / name, False)
        steps["the reading positions"]()
        if aside is None:                       # (with a copy it was moved, and the new one is empty)
            steps[f"system/{LOG_NAME}"]()
        _empty_streams([fd for fd in streams if aside is None or not _is_file(fd) or aside.stream(fd)])
        sweep_system()
        sweep_memory()
        for name in TOP_LEVEL:
            er.remove(home / name)
        if files:
            container()
        else:
            history()
        sweep_box()
    else:
        er.aside = None                         # the listed names only: what never has a copy, or has one by now
        # §5AS r2 (F2-M1): the owner has worked since the first start. Every step first (only with the container
        # gone may a flag in the workspace be lifted), then the paths, the deepest first: a folder goes only when
        # the listed files in it went and nothing else is in it.
        again_steps = ("the sandbox container", "the write protection in the workspace", "the reading positions",
                       "the requests noted in system/memory/projects.db", MAPS_STEP, HISTORY_STEP)
        ran, paths = set(), []
        for name in retry:
            if name in NOT_AGAIN:
                er.failed.append(name + _NEWER_NOTE)
            elif name in again_steps:
                if steps[name] not in ran:
                    ran.add(steps[name])
                    steps[name]()
            elif not _safe_rel(name):
                er.failed.append(name)          # not a path of this data folder: never guessed at, still said
            else:
                paths.append(name)
        for name in sorted(paths, key=lambda n: -len(Path(n).parts)):
            old = home / name
            if (aside is not None and name.startswith("system/") and old.is_file() and not old.is_symlink()
                    and not any((name + "/").startswith(k + "/") for k in EC.NOT_KEPT) and not aside.copy(old)):
                er.failed.append(name)
                continue
            er.again(Path(name).as_posix(), since, bool(quiet) or not name.startswith("sandbox/"))
        stuck = [str(x) for x in req.get("stuck") or [] if _safe_rel(x)] if isinstance(req.get("stuck"), list) else []
        if stuck and aside is not None:
            if any(x.startswith("sandbox/") for x in stuck) and not quiet:
                n = len(er.failed)
                er.attempt("the sandbox container", _discard_container, box)
                quiet += [True] * (len(er.failed) == n)
                del er.failed[n:]
            for name in stuck:
                aside.again(name, since, bool(quiet) or not name.startswith("sandbox/"))
    er.gone += gone_before
    failed = list(dict.fromkeys(er.failed))
    left = [f for f in failed if not f.endswith(FINAL_NOTES) and f not in NOT_AGAIN]
    stuck = aside.stuck if aside is not None else []
    final = not (left or stuck) or starts >= MAX_STARTS
    report = {"ok": True, "gone": er.gone, "failed": failed, "files": files, "starts": starts, "final": final}
    try:
        report.update(EC.after_erase(home, aside) if retry is None or aside is not None else {})
    except Exception:  # noqa: BLE001 — it would end every start, and the erase itself is done
        logger.exception("erase: the kept copy was not finished")
    if settled:
        report["settled"] = settled
    again = None if final else {"home": req["home"], "include_files": files, "at": req.get("at"),
                                "retry": left, "starts": starts, "gone": er.gone, "stuck": stuck, "for_good": req.get("for_good") is True,
                                "copy": aside.folder.name if aside is not None else "",
                                "tried_at": time.time() if retry is None else since}
    return _finish(system, report, again)


def _is_file(fd: int) -> bool:
    try:
        return stat.S_ISREG(os.fstat(fd).st_mode)
    except OSError:
        return False


def _say_settled(system: Path, settled: list) -> dict:
    """What an earlier erase could not move went into its copy at this start. A report the owner has not read yet stays."""
    try:
        old = json.loads((system / REPORT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    if isinstance(old, dict) and isinstance(old.get("not_yet"), list) and not old.get("told"):
        report = dict(old, not_yet=[x for x in old["not_yet"] if x not in settled], settled=settled)
    else:
        report = {"ok": True, "only_settled": True, "settled": settled, "gone": len(settled), "failed": [], "files": False}
    from ..utils.json_store import write_json_atomic
    try:
        write_json_atomic(system / REPORT_NAME, report)
    except OSError as exc:
        logger.warning("erase: the report was not written down (%s)", exc)
    return report


def _settled_text(report: dict) -> str:
    done = report.get("settled") or []
    return (f" What I could not erase before is now out of the way too ({len(done)}): {', '.join(done[:20])}"
            f"{' …' if len(done) > 20 else ''}. It lies in the kept copy and is deleted with it.") if done else ""


def summary(report: dict) -> str:
    from . import erased_copies as EC
    if report.get("undo"):
        return EC.summary(report)
    if report.get("only_settled"):
        return _settled_text(report).strip()
    if report.get("no_copy"):
        return (f"NOTHING was erased: everything is still there. The folder for the copy that makes an undo possible could not be "
                f"made ({report['no_copy']}). " + ("I try again at my next start." if report.get("final") is False else
                                                  "I stop trying. Ask again when that is solved, or ask me to delete everything "
                                                  "for good, which needs no copy."))
    if not report["ok"]:
        return ("Nothing was erased: the erase request found at start-up was damaged or made for another data folder. "
                "Ask again if you still want it.")
    part = report.get("not_yet") or report.get("in_use")
    out = (f"{'Not everything' if part else 'Everything'} on record was erased ({report['gone']} files): conversations, memories, profile, diary, tasks, "
           "skills, backups and logs. " + ("Your projects and files too." if report["files"]
                                          else "Your projects and files were kept, without the "
                                          "history of what you asked for in them."))
    out += EC.not_erased(report) + _settled_text(report) + EC.how_to_undo(report)
    if report["failed"]:
        # §5AS (F7): every one of them (it named four of N, and the report was deleted once that was said)
        n, starts = len(report["failed"]), int(report.get("starts") or 1)
        out += f" NOT removed ({n}): {', '.join(report['failed'])}."
        if report.get("final", True) is False:
            out += f" I try these again at my next start (start {starts} of {MAX_STARTS} tried)."
        elif any(not f.endswith(_LINK_NOTE) for f in report["failed"]):
            # §5AS r2: "by hand" only for what the erase itself was to remove: a folder or file that holds what
            # the owner did since is theirs to judge, and its own note says why it stays
            by_hand = any(not f.endswith((_LINK_NOTE, _CHANGED_NOTE, _NOT_EMPTY_NOTE)) for f in report["failed"])
            out += f" {starts} start{'s' if starts != 1 else ''} tried and I stop here" + (
                # §5AS r3 (T3-m4): …and which of them that is
                ": what could not be read or removed is still there — remove it by hand with the agent stopped."
                if by_hand else ".")
    return out


def _told_in_parts(text: str, size: int) -> List[str]:
    """The message cut at commas or spaces into parts the activity ledger keeps whole."""
    parts, rest = [], " ".join(str(text).split())
    while len(rest) > size:
        cut = max(rest.rfind(", ", 0, size), rest.rfind(" ", 0, size))
        cut = cut + 1 if cut > size // 2 else size
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    return parts + [rest] if rest else parts


def tell_owner(context) -> None:
    """After the activity ledger opened: what was erased, as a notification and in the next reply. The report
    stays on disk until ALL of it is in the ledger (§5AS F7: the ledger cuts a record at 600 characters, so a
    long list of what is still there goes in as many records as it takes)."""
    home, log = home_of(getattr(context, "memory_dir", None)), getattr(context, "activity_log", None)
    if home is None or log is None:
        return
    path = home / "system" / REPORT_NAME
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    from ..utils.json_store import write_json_atomic
    from ..utils.logging import Icons, pretty_log
    from .autonomous_activity import SEVERITY_NOTIFY, _MAX_SUMMARY_CHARS
    text = summary(report)
    parts = _told_in_parts(text, _MAX_SUMMARY_CHARS - 20)
    try:
        told = max(0, min(int(report.get("told") or 0), len(parts)))
    except (TypeError, ValueError):
        told = 0
    for k in range(told, len(parts)):
        part = parts[k] if len(parts) == 1 else f"({k + 1}/{len(parts)}) {parts[k]}"
        if not log.record("erase_all", part, severity=SEVERITY_NOTIFY):
            break                               # not recorded: the next start goes on from here
        told = k + 1
    if told >= len(parts):
        path.unlink(missing_ok=True)
    elif told != report.get("told"):
        try:
            write_json_atomic(path, dict(report, told=told))
        except OSError as exc:
            logger.warning("erase: how much of the report was told could not be noted (%s)", exc)
    pretty_log("Erase All", text, icon=Icons.MEM_WIPE,
               level="WARNING" if report["failed"] or not report["ok"] else "INFO")


# ── the restart ────────────────────────────────────────────────────────

def _busy(context) -> bool:
    return int(getattr(getattr(context, "llm_client", None), "foreground_requests", 0) or 0) > 0


async def _restart_when_idle(context) -> None:
    global _restarting
    idle, t0 = 0, time.monotonic()
    while idle < IDLE_POLLS and time.monotonic() - t0 < WAIT_MAX_S:
        await asyncio.sleep(1.0)
        idle = 0 if _busy(context) else idle + 1
    _restarting = True
    os.kill(os.getpid(), signal.SIGTERM)        # the ordinary shutdown; `main._serve` then starts the agent again


def schedule_restart(context) -> bool:
    """False: this process is no server of its own, so the erase waits for the next start."""
    if not _serving:
        return False
    from ..utils.logging import spawn_bg
    spawn_bg(_restart_when_idle(context), name="erase-all-restart", service=True)
    return True


def _on_term(sig, _frame) -> None:
    """uvicorn stops on SIGTERM and then raises it again, which ends the process. Ours must outlive that to restart;
    any other SIGTERM ends it as before."""
    if not _restarting:
        signal.signal(sig, signal.SIG_DFL)
        signal.raise_signal(sig)


def serving() -> None:
    """main._serve, right before the server runs."""
    global _serving
    _serving = True
    signal.signal(signal.SIGTERM, _on_term)


def restart_if_asked() -> None:
    """main._serve, after the server ended. The same process image again (as the RSS watchdog does): no supervisor
    is needed, and under one the pid does not change."""
    if _restarting:
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, "-m", __name__.replace(".core.erase_all", ".main"), *sys.argv[1:]])
