"""§4NY (2026-10-12, operator): "the agent doesn't seem to clean up its own
tests, screenshots etc. look at sandbox/webos/ — I want it to clean up after
itself."

Live: request 1c343374 left seven verification screenshots next to the
`webos/index.html` it built (screenshot.png, calculator_result.png, …); its
reply named none of them.

The rule, deterministic and reversible:

* A file THIS interactive turn created only to check its own work — a
  browser screenshot, or a NEW `file_system` script named `test_*` /
  `debug_*` / `*_test.*` (code extensions only) — is noted when created.
* At the end of the turn a noted file is KEPT when the reply or the user's
  message names it (path or file name, URL-decoded — covers
  `/api/download/<rel>` links and "save it as x.png"). Screenshots are also
  kept when the user asked for a screenshot and the reply links none of
  them (when it links one, that is the one asked for); test scripts when the user
  asked for tests, or when they live under `projects/` (a project's tests
  are part of its codebase). Otherwise the file is MOVED — never deleted —
  to the HOST trash `<system>/scratch_trash/<YYYYMMDD>/<request>/<rel>`.
* Nothing moves at turn end: the late verifier still reads these files
  after the reply (the visual check judges the turn's screenshot; FILE-
  ARTIFACT and the audit's source read the scripts it wrote — review r2
  MAJOR). Each is queued and moved 30 min later, and only if it is
  unmodified (no later turn re-took or edited it) and no later turn named it.
* A path another turn writes again before this turn ends is no longer this
  turn's to move. Trash days older than 7 are purged.

§5AT: a queued file is also KEPT when the move is due if it is part of the
work by then (`files_in_use`): registered or named by its project, or
mentioned by a source file beside it (a README that embeds the screenshot, a
module that imports the test file). That is asked ONCE per sweep for all due
files together, bounded, off the event loop and outside `_LOCK` (round 2: it
was asked per file at the end of every turn, a full read of the project tree
on the event loop). The end of a turn reads no tree. And every screenshot
the browser tool writes is recorded in a host-side list
(`agent_screenshots.json`): the project cleaners take away a picture ONLY
when that list says the agent took it (`is_agent_screenshot`), never because
it is a picture nobody registered. A screenshot the turn keeps because the
user asked for it or the reply names it leaves that list: it is the owner's.

The trash and the pending list live in the HOST data dir, never in the
sandbox: code running in the sandbox could otherwise plant a `.trash`
symlink that turns the move into a write outside the sandbox and the purge
into an `rmtree` of a host folder (review r1 CRITICAL), or list the owner's
files for removal (the §4NS forged-registry lesson).
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat as _stat
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger("GhostAgent")

TRASH_DIRNAME = "scratch_trash"
LEDGER_NAME = "turn_scratch_pending.json"
DELAY_S = 30 * 60
TEST_DELAY_S = DELAY_S          # (name kept for the tests' readability)
TRASH_KEEP_DAYS = 7
_MAX_OPEN_TURNS = 64

#: a NEW file with one of these names is a throwaway check, not a deliverable
#: (review: tmp_/check_/verify_/probe_/scratch_ and data extensions caught
#: real deliverables — check_site.py, temp_converter.py, test_data.json)
_SCRATCH_NAME_RE = re.compile(
    r"^(?:test|debug)_[\w.\-]*\.(?:py|js|mjs|ts|html?|sh)$"
    r"|^[\w.\-]+_test\.(?:py|js|mjs|ts)$",
    re.IGNORECASE)
_ASKS_FOR_TESTS_RE = re.compile(r"\b(?:tests?|testing|pytest|unit[\s-]?tests?|test\s*suite)\b", re.IGNORECASE)
_ASKS_FOR_SHOT_RE = re.compile(r"\b(?:screenshots?|screen\s*shots?|screen\s*caps?|capture|snapshot)\b",
                               re.IGNORECASE)

_LOCK = threading.Lock()

#: §5AT: the host-side record of the screenshots the agent took —
#: {path key: when the browser tool noted it}. Under GHOST_HOME, never in the
#: sandbox (code running there could otherwise list the owner's pictures).
SHOTS_LEDGER_REL = Path("system") / "agent_screenshots.json"
SHOTS_MAX = 4000
#: the browser writes the picture right after the note; a file at that path
#: last written outside this window is NOT that screenshot (an upload or the
#: owner's own picture took the name) and is nobody's to clean up
SHOT_WRITE_WINDOW_S = 600.0
_SHOT_LOCK = threading.Lock()
#: request id → {host path: kind}; filled during the turn
_NOTED: Dict[str, Dict[str, str]] = {}


def is_scratch_test_name(name: str) -> bool:
    return bool(_SCRATCH_NAME_RE.match(str(name or "")))


def _safe_id(req_id) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", str(req_id or ""))[:16] or "turn"


def _shots_ledger() -> Path:
    from .file_versions import _home
    return _home() / SHOTS_LEDGER_REL


def _shot_key(host_path) -> str:
    p = Path(host_path)
    try:
        parent = os.path.realpath(str(p.parent))
    except OSError:
        parent = str(p.parent)
    return os.path.join(parent, p.name).casefold()


def _load_shots(for_write: bool = False) -> Dict[str, float]:
    """The record. A reader gets {} for a record it cannot use (no screenshot
    is taken away). A WRITER (``for_write``, under `_SHOT_LOCK`) must not
    replace such a record with its one row (round 2): a record that does not
    parse is set aside under a new name, one that cannot be read raises."""
    ledger = _shots_ledger()
    try:
        raw = ledger.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError:
        if for_write:
            raise
        return {}
    try:
        data = json.loads(raw.decode("utf-8"))      # R3-W2: bad UTF-8 is a record that does not parse
        if not isinstance(data, dict):
            raise ValueError("not a table")
    except ValueError:
        if for_write:
            aside = ledger.with_name(f"{ledger.name}.corrupt-{time.time_ns()}")
            os.replace(ledger, aside)
            logger.warning("turn scratch: the screenshot record could not be read and was set aside as %s; "
                           "the screenshots it listed are never cleaned up", aside.name)
        return {}
    return {str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))}


def note_agent_screenshot(host_path, t: Optional[float] = None) -> None:
    """§5AT: the browser tool is about to write a screenshot at ``host_path``.
    Never raises."""
    try:
        key = _shot_key(host_path)
        with _SHOT_LOCK:
            rows = _load_shots(for_write=True)
            rows.pop(key, None)                       # re-noted = newest
            rows[key] = float(time.time() if t is None else t)
            while len(rows) > SHOTS_MAX:
                rows.pop(next(iter(rows)))
            _save(_shots_ledger(), rows)
    except Exception:  # noqa: BLE001 — bookkeeping never breaks a screenshot
        logger.warning("turn scratch: the screenshot at %s was not recorded (it will never be cleaned up)",
                       host_path, exc_info=True)


def forget_agent_screenshot(host_path) -> None:
    """§5AT: this picture is the owner's now (asked for, or named in a reply):
    no cleaner takes it. Never raises."""
    try:
        key = _shot_key(host_path)
        with _SHOT_LOCK:
            rows = _load_shots(for_write=True)
            if rows.pop(key, None) is not None:
                _save(_shots_ledger(), rows)
    except Exception:  # noqa: BLE001
        logger.warning("turn scratch: %s stays on the agent's screenshot list", host_path, exc_info=True)


def agent_screenshot_times() -> Dict[str, float]:
    """{path key: noted time} — read once per cleanup pass."""
    with _SHOT_LOCK:
        return _load_shots()


def is_agent_screenshot(host_path, mtime: float, shots: Optional[Dict[str, float]] = None) -> bool:
    """True when the file at ``host_path`` (last written at ``mtime``) is a
    screenshot the agent took: the browser tool noted this path, and the file
    was last written inside the window right after that note."""
    shots = agent_screenshot_times() if shots is None else shots
    t = shots.get(_shot_key(host_path))
    return t is not None and t - 2.0 <= float(mtime) <= t + SHOT_WRITE_WINDOW_S


def files_in_use(files: Dict[str, str], root, store=None) -> set:
    """§5AT m1, round 2: which of these check files ({host path: kind}) are
    part of the work — registered by their project, named by a change entry or
    a task, or mentioned by a source file beside them (a screenshot by file
    name, a script by module name: the README that embeds `preview.png`, the
    `orders.py` that imports `test_orders`).

    ONE bounded pass for all of them (`workspace_cleanup.mentioned_in_sources`
    with one budget for the projects, one for the loose folders): a project's own tree is read once, dependency and
    cache folders never; outside a project only the file's own folder. When
    there is no answer (budget spent, unreadable source, unreadable project
    record) a file inside a project is IN USE — it stays; a file outside a
    project is not (it moves to the 7-day trash, as it always did: "too much
    to read" at the sandbox root must not keep every check file for good).
    Reads files: call it off the event loop and outside `_LOCK`."""
    from ..core import workspace_cleanup as _wc
    used: set = set()
    by_project: Dict[str, Dict[str, str]] = {}
    by_folder: Dict[str, Dict[str, str]] = {}
    own: set = set()                    # the check files themselves are not evidence for one another
    try:
        rroot = Path(root).resolve()
    except OSError:
        return set(files)
    for key in files:
        try:
            rp = Path(key).resolve()
            parts = rp.relative_to(rroot).parts
        except (OSError, ValueError):
            used.add(key)
            continue
        own.add(str(rp))
        if len(parts) > 2 and parts[0] == "projects":
            by_project.setdefault(parts[1], {})[key] = "/".join(parts[2:])
        else:
            by_folder.setdefault(str(rp.parent), {})[key] = rp.name
    # one budget for the projects and one for the loose folders (R3-W3: a big project spent it all, and a
    # root file that WAS in use moved)
    budget, loose_budget = _wc.new_mention_budget(), _wc.new_mention_budget()

    def needle(key: str) -> str:
        return Path(key).name if files[key] == "screenshot" else Path(key).stem

    for pid, rels in by_project.items():
        try:
            left = dict(rels)
            if store is not None:
                keep = _wc._keep_set(store, pid)
                if keep is None:
                    raise ValueError("the project's record cannot be read")
                keep_low = _wc._lower_keys(keep)
                names, paths = _wc._named_tokens(_wc._project_texts(store, pid))
                for key, prel in rels.items():
                    if prel.lower() in keep_low or _wc._words_name(prel, names, paths):
                        used.add(key)
                        left.pop(key)
            if left:
                hit, complete = _wc.mentioned_in_sources(
                    rroot / "projects" / pid, {k: needle(k) for k in left}, budget, recursive=True, skip=own)
                used |= hit if complete else set(left)
        except Exception:  # noqa: BLE001 — no answer: inside a project the file stays
            logger.warning("turn scratch: could not tell which check files of project %s are in use; "
                           "they stay", pid, exc_info=True)
            used |= set(rels)
    for folder, names_here in by_folder.items():
        try:
            hit, _complete = _wc.mentioned_in_sources(
                Path(folder), {k: needle(k) for k in names_here}, loose_budget, recursive=False, skip=own)
            used |= hit
        except Exception:  # noqa: BLE001
            logger.warning("turn scratch: could not read %s to see which check files are in use", folder,
                           exc_info=True)
    return used


def note_created(host_path, kind: str, req_id: Optional[str] = None) -> None:
    """Record a file this request is about to write. A path that already
    exists is not created by this call — unless another open turn noted it
    as its check file: then THIS turn re-takes it and owns it from now on
    (verify: dropping it from the first turn left it uncleaned forever)."""
    if kind == "screenshot":
        note_agent_screenshot(host_path)          # §5AT: whoever's turn it is, new file or a re-take
    try:
        p = Path(host_path)
        key = str(p)
        if req_id is None:
            from ..utils.logging import request_id_context
            req_id = str(request_id_context.get() or "")
        with _LOCK:
            if p.exists() or p.is_symlink():
                prior = None
                for rid, files in _NOTED.items():
                    if rid != req_id and key in files:
                        prior = files.pop(key)
                if prior and req_id and not p.is_symlink():
                    _NOTED.setdefault(req_id, {})[key] = prior
                return
            if not req_id:
                return
            _NOTED.setdefault(req_id, {})[key] = kind
            while len(_NOTED) > _MAX_OPEN_TURNS:      # a cancelled turn never finishes
                _NOTED.pop(next(iter(_NOTED)))
        try:    # §4UM round 2/3: a NEW screenshot / check file is the system's, never a project change
            from ..memory.projects import note_system_path
            note_system_path(p)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001 — bookkeeping never breaks a tool
        pass


def drop_notes(req_id) -> None:
    with _LOCK:
        _NOTED.pop(str(req_id or ""), None)


def _haystack(texts) -> str:
    raw = "\n".join(str(t or "") for t in texts)
    return (raw + "\n" + urllib.parse.unquote(raw)).lower()


def _named(path: Path, root: Path, hay: str) -> bool:
    try:
        rel = path.relative_to(root).as_posix()
    except ValueError:
        rel = path.name
    return path.name.lower() in hay or rel.lower() in hay


def _inside(path: Path, root: Path) -> bool:
    try:
        return Path(root).resolve() in Path(path).resolve().parents
    except OSError:
        return False


def _move_to_trash(path: Path, root: Path, trash: Path, req_id: str) -> Optional[Path]:
    """Move one regular file from the sandbox into the host trash; None when
    it was not moved.

    §4XC: the move is made relative to a directory fd opened component by
    component from ``root`` with O_NOFOLLOW. The old resolve-then-`os.replace`
    re-walked the path, so a parent folder swapped for a link in between
    moved a HOST file into the trash (deleted after 7 days)."""
    from ..utils.host_paths import _open_dirs_from
    p, base = Path(path), Path(root)
    try:
        rel = p.relative_to(base)
    except ValueError:
        try:
            base = base.resolve()
            rel = p.relative_to(base)
        except (OSError, ValueError):
            return None
    if not rel.parts or ".." in rel.parts:
        return None
    try:
        dfd = _open_dirs_from(base, rel.parts[:-1])
    except OSError:
        return None
    try:
        try:
            st = os.stat(rel.parts[-1], dir_fd=dfd, follow_symlinks=False)
        except OSError:
            return None
        if not _stat.S_ISREG(st.st_mode):
            return None
        dest = Path(trash) / time.strftime("%Y%m%d") / _safe_id(req_id) / rel
        try:
            from ..memory.projects import note_system_path
            note_system_path(base / rel)  # §4UM round 2: the sweep's move is not the owner's removal
        except Exception:  # noqa: BLE001
            pass
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                dest = dest.with_name(f"{dest.stem}.{int(time.time() * 1000)}{dest.suffix}")
            os.replace(rel.parts[-1], str(dest), src_dir_fd=dfd)
            return dest
        except OSError as e:
            logger.info("turn scratch: could not move %s: %s", path, e)
            return None
    finally:
        os.close(dfd)


def purge_old_trash(trash, now: Optional[float] = None) -> int:
    """Delete trash day folders older than TRASH_KEEP_DAYS (host-only dir;
    a symlinked trash or day folder is never followed)."""
    trash = Path(trash)
    try:
        if _stat.S_ISLNK(os.lstat(trash).st_mode) or not trash.is_dir():
            return 0
    except OSError:
        return 0
    now = time.time() if now is None else now
    n = 0
    for d in trash.iterdir():
        if d.is_symlink() or not d.is_dir() or not re.fullmatch(r"\d{8}", d.name):
            continue
        try:
            day = time.mktime(time.strptime(d.name, "%Y%m%d"))
        except ValueError:
            continue
        if now - day > (TRASH_KEEP_DAYS + 1) * 86400:
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n


def _load(ledger: Path) -> list:
    try:
        data = json.loads(Path(ledger).read_text(encoding="utf-8"))
        return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _save(ledger: Path, rows: list) -> None:
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    # round 2: a name of its own per write — two writers shared `<name>.tmp` and one replaced the other's
    # half-written file into place
    tmp = ledger.with_name(f"{ledger.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(rows), encoding="utf-8")
        os.replace(tmp, ledger)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def finish_turn(req_id: str, reply_text, user_text, root, system_dir,
                now: Optional[float] = None, store=None) -> dict:
    """End of an interactive turn: keep what is named or asked for, queue the
    rest for the deferred move; release queued files this turn names. Reads
    no file and walks no folder (round 2): whether a queued file became part
    of the work is asked when the move is due (`sweep_due`). ``store`` is
    accepted and unused.
    Returns {"kept", "queued"} (paths relative to `root`)."""
    out = {"kept": [], "queued": []}
    with _LOCK:
        noted = _NOTED.pop(str(req_id or ""), {})
    if not root or not system_dir:
        return out
    root, system_dir = Path(root), Path(system_dir)
    ledger = system_dir / LEDGER_NAME
    now = time.time() if now is None else now
    hay = _haystack((reply_text, user_text))
    wants_tests = bool(_ASKS_FOR_TESTS_RE.search(str(user_text or "")))
    wants_shot = bool(_ASKS_FOR_SHOT_RE.search(str(user_text or "")))
    queue = []
    # a screenshot the user asked for is the one the reply shows; only when
    # the reply shows none are they all kept (probe: the failed first try
    # stayed next to the linked one)
    if wants_shot and any(k == "screenshot" and _named(Path(ps), root, hay)
                          for ps, k in noted.items() if Path(ps).is_file()):
        wants_shot = False
    for p_str, kind in noted.items():
        p = Path(p_str)
        if not p.is_file() or not _inside(p, root):
            continue
        rel = p.resolve().relative_to(root.resolve()).as_posix()
        if (_named(p, root, hay)
                or (kind == "screenshot" and wants_shot)
                or (kind == "test" and (wants_tests or rel.startswith("projects/")))):
            out["kept"].append(rel)
            if kind == "screenshot":
                forget_agent_screenshot(p)        # §5AT: asked for or shown — the owner's picture now
            continue
        try:
            from ..utils.host_paths import stat_agent_path as _sap   # §4XC E: pinned lstat
            mtime = _sap(p, root).st_mtime
        except (OSError, ValueError):
            continue
        queue.append({"path": str(p), "req": _safe_id(req_id), "kind": kind,
                      "due": now + DELAY_S, "mtime": mtime})
        out["queued"].append(rel)
    with _LOCK:
        rows = _load(ledger)
        # a later turn that NAMES a queued script is using it — release it
        kept_rows = [r for r in rows if not _named(Path(str(r.get("path") or "")), root, hay)]
        for r in rows:
            if r not in kept_rows and r.get("kind") == "screenshot":
                forget_agent_screenshot(str(r.get("path") or ""))     # §5AT: a later turn names it
        if queue or len(kept_rows) != len(rows):
            _save(ledger, (kept_rows + queue)[-500:])
    return out


def sweep_due(root, system_dir, now: Optional[float] = None, store=None) -> list:
    """Move queued check files whose delay has passed, that nobody has
    modified since and that are not in use by now (`files_in_use` —
    registered or mentioned in the 30 minutes since); purge old trash. Returns
    the moved relative paths.

    Reads project files: the caller runs it off the event loop. `_LOCK` is
    held only around the pending list — never during the read (round 2)."""
    moved = []
    if not root or not system_dir:
        return moved
    root, system_dir = Path(root), Path(system_dir)
    trash, ledger = system_dir / TRASH_DIRNAME, system_dir / LEDGER_NAME
    now = time.time() if now is None else now

    def unchanged(r) -> bool:
        try:
            from ..utils.host_paths import stat_agent_path as _sap   # §4XC E: pinned lstat
            _pst = _sap(Path(str(r.get("path") or "")), root)
            return _stat.S_ISREG(_pst.st_mode) and abs(_pst.st_mtime - float(r.get("mtime") or 0)) < 1e-3
        except (OSError, ValueError):
            return False

    with _LOCK:
        due = [r for r in _load(ledger) if float(r.get("due") or 0) <= now]
    if due:
        cands = {str(r.get("path") or ""): str(r.get("kind") or "") for r in due if unchanged(r)}
        used = files_in_use(cands, root, store) if cands else set()
        with _LOCK:
            rows = _load(ledger)                  # again: a turn that ended meanwhile may have released a row
            keep = []
            for r in rows:
                if r not in due:
                    keep.append(r)
                    continue
                key = str(r.get("path") or "")
                p = Path(key)
                if (key in cands and key not in used and unchanged(r)
                        and _move_to_trash(p, root, trash, str(r.get("req") or ""))):
                    try:
                        moved.append(p.resolve().relative_to(root.resolve()).as_posix())
                    except (OSError, ValueError):
                        moved.append(p.name)
            if len(keep) != len(rows):
                _save(ledger, keep)
    try:
        purge_old_trash(trash, now)
    except OSError:
        pass
    return moved
