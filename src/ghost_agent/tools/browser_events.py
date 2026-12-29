"""§5BD: what happened around the steps of a browser call, for the host: files a click brought into the workspace,
files a step sends out of it, and the lines that name tabs, questions, files and frames in the result. The runner
records them (`browser_runner._Watch`); `browser.py` only places the lines."""
import asyncio
import re
import urllib.parse
from pathlib import Path

from .browser_support import _BROWSER_PROFILE_DIR

_STAGED_RE = re.compile(r"/\.downloads/(\d{1,4})$")
RENDER_NOT_CHECKED = ("\nRENDER_CHECK: NOT DONE (this picture could not be measured; a very tall one is too large: "
                      "full_page=false gives one that can be). Nothing here says that the page renders: look at it.")
NO_TEXT_NOTE = ("NO TEXT YET: the page showed no text when it was read. If a script fills it in, read it again with "
                "wait_until='networkidle', or in one interact: goto, sleep, extract_text.")


def _one_line(value, limit=300) -> str:
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))[:limit]


def _all_events(parsed):
    """Every event a step set off (not what the page did by itself), in order."""
    out = [e for e in parsed.get("events") or [] if isinstance(e, dict)]
    for r in parsed.get("actions") or []:
        out += [e for e in (r.get("events") or [] if isinstance(r, dict) else []) if isinstance(e, dict)]
    return out


# ── files a click brought ──────────────────────────────────────────────

def _free_name(sandbox_dir, name: str) -> str:
    """The name, or the next free one beside it: a file from a page never replaces a file."""
    from .file_system import _get_safe_path
    p = Path(name)
    for n in range(1, 1000):
        cand = name if n == 1 else f"{p.stem}-{n}{p.suffix}"
        try:
            path = _get_safe_path(sandbox_dir, cand)
        except ValueError:
            return ""
        if not path.exists() and not path.is_symlink():
            return cand
    return ""


async def _whole(data: bytes):
    for i in range(0, len(data), 1 << 20):
        yield data[i:i + (1 << 20)]


async def _land(ev: dict, sandbox_dir, page_url: str) -> None:
    """One file from the runner's folder into the workspace, under the rules of `file_system download`: an onion
    file never goes there, no name a toolchain loads, the first bytes against what the name promises."""
    from . import file_system as FS
    from .quarantine import is_darkweb_url
    from ..utils.content_check import landing_name
    from ..utils.host_paths import pinned_parent, read_capped
    from .outcome import append_note
    root = FS._pin_root(sandbox_dir)
    staged = root / _BROWSER_PROFILE_DIR / ".downloads" / _STAGED_RE.search(str(ev.get("staged") or ""))[1]
    url = str(ev.get("url") or "")
    try:
        if any(is_darkweb_url(str(u).removeprefix("blob:")) for u in [url, page_url, *(ev.get("pages") or [])]):
            ev["state"] = "darkweb"
            return
        name = landing_name(FS.download_target_name(None, "https://x/" + urllib.parse.quote(str(ev.get("name") or ""))))
        name = _free_name(sandbox_dir, name)
        target = FS._get_safe_path(sandbox_dir, name) if name else None
        wall = FS.probe_write_refusal(sandbox_dir, target) if target else "no free name for it"
        if wall:
            ev.update(state="refused", why=str(wall))
            return
        data = await asyncio.to_thread(read_capped, staged, FS._DOWNLOAD_MAX_BYTES + 1, root=root)
        total, too_big, head = await FS._save_download_stream(target, _whole(data), root=root)
        if too_big:
            ev["state"] = "too_big"
            return
        FS.note_project_write_hook(sandbox_dir, target)             # in a project's folder: a change of that project
        unpacked = FS._as_sent(name) and total and head[:2] != b"\x1f\x8b"     # Chromium does it when the server says gzip
        inner = Path(name).stem if unpacked else ""               # data.csv.gz: judged as the .csv it now is
        if "." not in inner or (head.lstrip()[:14].lower().startswith((b"<!doctype html", b"<html"))
                                and not inner.lower().endswith((".html", ".htm"))):
            inner = ""                                                      # a sign-in page stays "not the file"
        receipt = FS._download_receipt(url, name, target, total, None, head, holds=inner)
        if unpacked:
            receipt = append_note(receipt, f" [The browser unpacked it on arrival: '{name}' holds the content itself, "
                                           "it is NOT packed. Use it as it is, without unpacking.]")
        ev.update(state="saved", saved_as=name, receipt=str(receipt),
                  suspect=getattr(receipt, "status", None) is not None and "PARTIAL" in str(receipt)[:12])
    except Exception as exc:  # noqa: BLE001 — the click's own result must not be lost with the file
        ev.update(state="refused", why=f"{type(exc).__name__}: {exc}")
    finally:
        def _drop():
            with pinned_parent(root, staged) as (dfd, leaf):
                import os
                os.unlink(leaf, dir_fd=dfd)
        try:
            await asyncio.to_thread(_drop)
        except (OSError, ValueError):
            pass


async def land_files(parsed: dict, sandbox_dir) -> bool:
    """Bring in every file the steps of this call caused. True: one of them is not (or not surely) there."""
    from ..utils.logging import Icons, pretty_log
    short = False
    page = str(parsed.get("final_url") or parsed.get("url") or "")
    for ev in _all_events(parsed):
        short = short or ev.get("kind") == "files_left"
        if ev.get("kind") != "file":
            continue
        if ev.get("state") == "here" and _STAGED_RE.search(str(ev.get("staged") or "")):
            await _land(ev, sandbox_dir, page)
        short = short or ev.get("state") != "saved" or bool(ev.get("suspect"))
        pretty_log("Browser Download", f"{ev.get('saved_as') or ev.get('name')}: {ev.get('state')}", icon=Icons.TOOL_DOWN)
    return short


# ── files a step sends ─────────────────────────────────────────────────

def upload_source(sandbox_dir, path) -> tuple:
    """(path in the container, "") for an `upload` step's file, or ("", why not). Only a regular file of the
    workspace: no link, no folder, nothing hidden (keys, the agent's own records)."""
    from .file_system import _get_safe_path, _to_container_path
    from ..utils.host_paths import is_regular_agent_path, outer_root
    name = str(path or "").strip()
    if not name:
        return "", "upload needs 'path': the workspace file to send"
    try:
        host = _get_safe_path(sandbox_dir, name)
        inside = host.relative_to(outer_root(Path(sandbox_dir)).resolve()).parts
    except ValueError as exc:
        return "", str(exc)
    if any(part.startswith(".") for part in inside):
        return "", f"'{name}' is a hidden file or in a hidden folder: it is never uploaded"
    if not is_regular_agent_path(host, sandbox_dir):
        return "", f"'{name}' is not a file of the workspace (missing, a folder or a link): nothing was uploaded"
    return _to_container_path(sandbox_dir, host), ""


# ── the lines of the result ────────────────────────────────────────────

def _question_line(e: dict, own: bool) -> str:
    text, kind = _one_line(e.get("text")), e.get("type")
    times = f" ({e['times']} times)" if e.get("times") else ""
    if kind == "alert":
        return f"MESSAGE FROM THE PAGE{times}: \"{text}\""
    said = "yes" if e.get("answer") == "yes" else "no"
    if kind == "prompt":
        said = (f"\"{_one_line(e.get('gave'))}\"" if said == "yes" else
                "nothing (dismissed)" + ("; to answer it, give the step prompt_text" if own else ""))
    if own:
        return f"THE PAGE ASKED{times}: \"{text}\" and was answered: {said}"
    return f"THE PAGE ASKED BY ITSELF{times}: \"{text}\" and was answered: {said if kind == 'prompt' else 'no'}"


def _file_line(e: dict, own: bool) -> str:
    name, url, state = _one_line(e.get("name"), 120), _one_line(e.get("url"), 300), e.get("state")
    if state == "saved":
        return f"FILE SAVED: {_one_line(e.get('receipt'), 900)}"
    if not own:
        how = ("it did not come within half a second of a step, and its address works only inside that page"
               if url.startswith(("blob:", "data:")) else
               "if you need it: file_system(operation='download') with that address")
        return f"THE PAGE STARTED A DOWNLOAD BY ITSELF: '{name}' from {url[:200]}, not saved ({how})"
    why = {
        "too_big": f"it is larger than {int(e.get('limit') or 50_000_000) / 1e6:.0f} MB, the limit for one file. Look "
                   "for a smaller version or a part of it, or tell the user",
        "too_much": f"the files of this call are together larger than {int(e.get('limit') or 0) / 1e6:.0f} MB. Get "
                    "this one in a call of its own",
        "too_slow": f"it had not arrived after {e.get('waited_s')} s. Do it again with a larger timeout_ms",
        "arriving": "it had not arrived when the call ended. Do it again with a larger timeout_ms",
        "darkweb": "a dark-web file never goes to the workspace. file_system(operation='download') with its address "
                   "puts it in the quarantine",
        "broken": f"the connection broke ({_one_line(e.get('why'), 120)}). One more try may work",
    }.get(state, _one_line(e.get("why"), 300) or "it could not be stored")
    return f"FILE NOT SAVED: '{name}' from {url}: {why}"


def event_line(e: dict, own: bool = True) -> str:
    kind, url = e.get("kind"), _one_line(e.get("url"), 300)
    if kind == "question":
        line = _question_line(e, own)
    elif kind == "file":
        line = _file_line(e, own)
    elif kind == "files_left":
        names = ", ".join(_one_line(n, 80) for n in e.get("names") or [])
        line = (f"FILES NOT SAVED: {e.get('count')} more ({names}): one call takes {e.get('limit')} files. Get the "
                "others one by one")
    elif kind == "tab" and own and not e.get("followed"):
        line = f"NEW TAB: this also opened {url}, the browser is not on it (goto it if you need it)"
    elif kind == "tab_back":
        line = (f"BACK TO THE TAB BEFORE: '{_one_line(e.get('selector'), 120)}' is not on "
                f"{_one_line(e.get('left'))}, so the next step worked on {url}")
    elif kind == "tab":
        line = (f"NEW TAB: this opened {url}, and the browser is on it now" if own else
                f"THE PAGE OPENED A TAB BY ITSELF: {url}, not followed (goto it if you need it)")
    elif kind == "tab_closed":
        line = f"THE TAB CLOSED: the browser is back on {url}"
    elif kind == "failed_page" and e.get("sent"):
        line = (f"THE NEXT PAGE HAS NOT ANSWERED: {url} ({_one_line(e.get('why'), 120)}). The step WAS done and its "
                "request was sent: doing it again may order, pay or delete twice. Look first (open the list or the "
                "account page) whether it took effect")
    elif kind == "late_page":
        line = f"THE NEXT PAGE CAME LATE: {url} ({_one_line(e.get('why'), 120)}, then it came)"
    elif kind == "failed_page":
        line = f"THE NEXT PAGE DID NOT LOAD: {url} ({_one_line(e.get('why'), 120)})"
    else:
        return ""
    return line + (f" (and {e['more']} more like it)" if e.get("more") else "")


def event_lines(events, own: bool = True, indent: str = "") -> str:
    """The events as result lines, each with a leading line break; "" when nothing happened."""
    return "".join(f"\n{indent}{line}" for line in (event_line(e, own) for e in events or [] if isinstance(e, dict))
                   if line)


def frame_lines(p: dict, indent: str = "") -> str:
    rows = [f for f in p.get("unread_frames") or [] if isinstance(f, dict)]
    if not rows:
        return ""
    named = "; ".join(f"{_one_line(f.get('frame'), 200)} "
                      + (f"({f['chars']} characters)" if f.get("chars") else "(not loaded yet, could not be read)")
                      for f in rows)
    return (f"\n{indent}NOT IN THIS TEXT: the page shows text in embedded frames: {named}. Read one with interact: "
            "{\"action\":\"extract_text\",\"frame\":\"<its name or address>\"}")


def around(parsed: dict) -> str:
    """For a single operation: what its step set off, what the page did by itself, what the text leaves out."""
    return event_lines(parsed.get("events")) + event_lines(parsed.get("page_events"), own=False) + frame_lines(parsed)


def no_text_line(p: dict, indent: str = "") -> str:
    """§5BD: an empty page read as a success without a word. ``length`` is there only when the text was asked for."""
    if p.get("length") != 0 or p.get("truncated") or p.get("unread_frames"):
        return ""
    if p.get("selector"):
        return f"\n{indent}The element is there and holds no text."
    return f"\n{indent}{NO_TEXT_NOTE}"


# ── the page an interact ended on ──────────────────────────────────────

def landed_view(parsed: dict, action_results: list, goto) -> dict:
    """What `blocked_page_reason` needs of the page an interact ENDED on, when a step (not a goto) led there: a click
    to a 403 and a form answered with a 500 read STATUS: OK, only a goto was looked at. None: still the goto's page."""
    status, url = parsed.get("final_status"), str(parsed.get("final_url") or "")
    if status is None or not goto or (url == str(goto.get("url") or "") and status == goto.get("status")):
        return None
    view = {"status": status, "title": parsed.get("final_title"), "url": url}
    last = action_results[-1] if action_results else {}
    if last.get("action") == "extract_text" and last.get("ok") and not last.get("selector") \
            and isinstance(last.get("text"), str):
        view.update(text=last["text"], length=last.get("length"))
    return view


def ended_on_nothing(parsed: dict) -> bool:
    """A step led to an address that did not load, or has not answered."""
    return (str(parsed.get("final_url") or parsed.get("url") or "").startswith("chrome-error:")
            or any(e.get("kind") == "failed_page" for e in _all_events(parsed)))


def unfinished_line(parsed: dict) -> str:
    """The click was done and something after it failed: it must not read as a click that did not happen."""
    if not parsed.get("unfinished"):
        return ""
    return (f"\nTHE CLICK WAS DONE, only what followed failed ({_one_line(parsed['unfinished'], 240)}). Do not click it "
            "again before you have looked at the page: it may order, pay or delete twice.")


def landed_hint(reason: str) -> str:
    return (f"The page your last step led to answered with an error ({reason}); the text read after it is that error "
            "page. Do not take the step as done: what a form sent may not have been saved. The pages before it are "
            "real. Tell the user what the page says, or go on from an earlier page.")
