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
owner may keep things of their own there."""
from __future__ import annotations

import asyncio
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
    "system/sandbox_job_launches.json", "system/sandbox_job_nonces.json", "system/projects_digest.json",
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


def request(home: Path, include_files: bool) -> None:
    from ..utils.json_store import write_json_atomic
    write_json_atomic(home / "system" / REQUEST_NAME,
                      {"home": str(home.resolve()), "include_files": bool(include_files), "at": time.time()})


# ── the erasing, at boot ───────────────────────────────────────────────

class _Eraser:
    def __init__(self, home: Path, include_files: bool):
        self.home, self.files, self.gone, self.failed = home, include_files, 0, []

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
            mode = os.lstat(p).st_mode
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
            # a folder that is not empty because something inside it failed was already named
            if not any(f.startswith(rel + "/") for f in self.failed):
                self.failed.append(rel)
                logger.warning("erase: %s not removed (%s)", rel, exc)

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


def _strip_projects(db: Path) -> None:
    """The project database stays with the files, but not what it holds of the conversations. Titles, goals, tasks and
    their results are the work and stay."""
    if not db.is_file():
        return
    conn = sqlite3.connect(db, timeout=5, isolation_level=None)
    try:
        have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        marks = ",".join("?" * len(PROJECT_STATE_EVENTS))
        for table, sql, args in (
                ("project_events", f"DELETE FROM project_events WHERE type NOT IN ({marks})", PROJECT_STATE_EVENTS),
                ("project_changes", "UPDATE project_changes SET ask = '', summary = ''", ()),
                ("conversation_focus", "DELETE FROM conversation_focus", ()),
                ("workspace_paths", "DELETE FROM workspace_paths", ()),
                ("deleted_projects", "DELETE FROM deleted_projects", ())):
            if table in have:
                conn.execute(sql, args)
        conn.execute("VACUUM")                  # the freed pages still hold the text
        if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
            raise sqlite3.OperationalError("another program has it open: a copy of the text stays in the -wal file")
    finally:
        conn.close()


def _remove_change_logs(home: Path) -> None:
    """The agent's own PROJECT_CHANGES.md in each project folder quotes every request; the next change writes it anew.
    Its earlier versions go too. A file of that name without the agent's header is the owner's and stays. In the
    workspace through the pinned walk: a program in the container may still run."""
    from ..memory.projects import CHANGES_FILE_HEADER, ProjectStore
    from ..utils.host_paths import read_capped, unlink_under
    box, kept, name, stuck = home / "sandbox", home / "system" / "file_versions", ProjectStore.CHANGELOG_NAME, []
    found = [(box, f / name) for f in (sorted((box / "projects").iterdir()) if (box / "projects").is_dir() else [])]
    for top, _dirs, names in os.walk(kept, onerror=lambda e: None if isinstance(e, FileNotFoundError)
                                     else stuck.append(str(e))):
        found += [(kept, Path(top) / n) for n in names if n.startswith(name + "@")]
    for root, log in found:
        try:
            if os.path.lexists(log) and read_capped(log, 4096, root=root).startswith(CHANGES_FILE_HEADER.encode()):
                unlink_under(root, log)
        except (OSError, ValueError) as exc:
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


def _finish(system: Path, report: dict) -> dict:
    """The report is on disk before the request is taken off: a start that ends in between loses neither."""
    from ..utils.json_store import write_json_atomic
    for step in (lambda: write_json_atomic(system / REPORT_NAME, report),
                 lambda: (system / REQUEST_NAME).unlink(missing_ok=True)):
        try:
            step()
        except OSError as exc:                  # a full disk must not end every start
            logger.error("erase: the end of the erase was not written down (%s)", exc)
    return report


def run_if_requested(home, streams=()) -> Optional[dict]:
    """Called by main once the single-writer lock is held and before any store is opened. ``streams``: this process's
    output descriptors. Returns the report, None when nothing was asked."""
    home = Path(home)
    system = home / "system"
    marker = system / REQUEST_NAME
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
    er = _Eraser(home, files)
    er.attempt("the reading positions", _reset_offsets, system)
    er.attempt(f"system/{LOG_NAME}", _empty_log, system / LOG_NAME)
    _empty_streams(streams)
    spared = {system / n for n in (*OFFSET_FILES, LOG_NAME)} | {system / "memory"}
    for child in er.listing(system):
        if child not in spared:
            er.remove(child)
    for child in er.listing(system / "memory"):
        er.remove(child)
    for name in TOP_LEVEL:
        er.remove(home / name)
    box = home / "sandbox"
    if files:
        n = len(er.failed)
        er.attempt("the sandbox container", _discard_container, box)
        if len(er.failed) == n and box.is_dir():
            er.attempt("the write protection in the workspace", _unlock, box)
    else:
        er.attempt("the requests noted in system/memory/projects.db", _strip_projects, system / "memory" / "projects.db")
        er.attempt("some PROJECT_CHANGES.md files, which quote past requests", _remove_change_logs, home)
    for p in er.listing(box) if files else [box / n for n in SANDBOX_RECORDS]:
        er.workspace(p)
    return _finish(system, {"ok": True, "gone": er.gone, "failed": er.failed, "files": files})


def summary(report: dict) -> str:
    if not report["ok"]:
        return ("Nothing was erased: the erase request found at start-up was damaged or made for another data folder. "
                "Ask again if you still want it.")
    out = (f"Everything on record was erased ({report['gone']} files): conversations, memories, profile, diary, tasks, "
           "skills, backups and logs. " + ("Your projects and files too." if report["files"]
                                          else "Your projects and files were kept, without the "
                                          "history of what you asked for in them."))
    if report["failed"]:
        n = len(report["failed"])
        out += f" NOT removed ({n}): {', '.join(report['failed'][:4])}{' …' if n > 4 else ''}."
    return out


def tell_owner(context) -> None:
    """After the activity ledger opened: what was erased, as a notification and in the next reply."""
    home, log = home_of(getattr(context, "memory_dir", None)), getattr(context, "activity_log", None)
    if home is None or log is None:
        return
    path = home / "system" / REPORT_NAME
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    from ..utils.logging import Icons, pretty_log
    from .autonomous_activity import SEVERITY_NOTIFY
    text = summary(report)
    if log.record("erase_all", text, severity=SEVERITY_NOTIFY):
        path.unlink(missing_ok=True)            # not recorded: the next start tries again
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
