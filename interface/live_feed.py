"""The live feed (§5CB): what happens in the owner's conversation, told to every window that shows it.

A window opens the WebSocket ``/live`` and names itself (`client`). It gets one ``hello`` with the current
conversation and the requests that run, then one event per thing that happens. No event carries a reply: a
window reads the reply itself, from ``/api/chat/resume/{task}``. Nothing is replayed after a gap; a window that
was away compares its conversation with the agent's copy at the next ``hello``.

A WebSocket and not an endless HTTP answer: at a restart the web server waits for open answers without a limit,
and closes WebSockets itself.

Two feeds: the owner's, and one for requests marked as a probe's, so a live test never moves the owner's windows.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path

logger = logging.getLogger("ghost.interface.live")

MAX_SOCKETS = 32                # over both feeds, with a key
MAX_KNOCKING = 16               # whose first frame has not come yet: they cannot use up the places of the owner's windows
MAX_WAITING = 64                # events a slow window may be behind
MAX_FRAME = 4096
HELLO_S = 5.0                   # for the first frame, which carries the key
SILENT_S = 150.0                # a window pings every 25 s, a hidden one about once a minute; one that went to sleep never says goodbye
SEND_S = 10.0
MAX_CLEARED = 100
RECENT_S = 15.0                 # the agent stores a reply a moment after its stream ended
MAX_TEXT = 256 * 1024

BAD_KEY, TOO_SLOW, TOO_MANY, BAD_HELLO = 4401, 4408, 4429, 4400

_SID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_CLIENT = re.compile(r"[A-Za-z0-9_-]{1,64}")


def client_name(v) -> "str | None":
    v = str(v or "").strip()
    return v if _CLIENT.fullmatch(v) else None


def store_path() -> Path:
    return Path(os.environ.get("GHOST_LIVE_FILE") or Path.home() / "Data" / "AI" / ".ghost_live.json")


def question(payload) -> "str | None":
    """The question of a chat request as the window shows it; None when it is not plain text."""
    msgs = payload.get("messages") if isinstance(payload, dict) else None
    last = msgs[-1] if isinstance(msgs, list) and msgs else None
    text = last.get("content") if isinstance(last, dict) and last.get("role") == "user" else None
    return text if isinstance(text, str) and text.strip() and len(text) <= MAX_TEXT else None


def ask_marks(raw) -> dict:
    """The `live` field of a chat body, cleaned: `n` = messages before the question, `cut` = the earlier
    message this one replaces ({text, nth}, the nth question with that text)."""
    raw = raw if isinstance(raw, dict) else {}
    whole = lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0      # noqa: E731
    cut = raw.get("cut")
    good = (isinstance(cut, dict) and isinstance(cut.get("text"), str) and len(cut["text"]) <= MAX_TEXT
            and whole(cut.get("nth")))
    return {"n": raw["n"] if whole(raw.get("n")) else None,
            "cut": {"text": cut["text"], "nth": cut["nth"]} if good else None}


class Feed:
    def __init__(self, path=None):
        self._path = path               # a function: the file is looked up when it is used
        self._sid = None
        self._read = path is None
        self.queues: set = set()
        self.cleared: dict = {}         # conversation -> when it was last cleared, for a window that was away

    @property
    def current(self) -> "str | None":
        if not self._read:
            self._read = True
            try:
                sid = json.loads(self._path().read_text(encoding="utf-8")).get("current")
                self._sid = sid if isinstance(sid, str) and _SID.fullmatch(sid) else None
            except FileNotFoundError:
                pass
            except Exception as e:  # noqa: BLE001: a broken file costs the pointer, not the page
                logger.warning("the current conversation could not be read: %s", type(e).__name__)
        return self._sid

    def move(self, sid: str, by: "str | None") -> None:
        if sid == self.current:
            return
        self._sid = sid
        if self._path:
            try:
                path = self._path()
                path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump({"current": sid}, f)
                    os.replace(tmp, path)
                except BaseException:
                    os.unlink(tmp)
                    raise
            except OSError as e:        # it still holds until the next restart
                logger.warning("the current conversation could not be saved: %s", e)
        self.tell("current", by, sid=sid)

    def tell(self, kind: str, by: "str | None", **fields) -> None:
        if kind == "cleared":
            fields["at"] = int(time.time() * 1000)
            self.cleared.pop(fields["sid"], None)
            self.cleared[fields["sid"]] = fields["at"]
            while len(self.cleared) > MAX_CLEARED:
                self.cleared.pop(next(iter(self.cleared)))
        event = json.dumps({"t": kind, "from": by, **fields})
        for q in list(self.queues):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                self.queues.discard(q)
                q.behind.set()


OWNER, PROBE = Feed(store_path), Feed()
_open = _knocking = 0


def feed(probe) -> Feed:
    return PROBE if probe else OWNER


# ── what a chat task tells ───────────────────────────────────────────────

def _entry(task_id: str, task: dict) -> dict:
    live = task["live"]
    return {"task": task_id, "sid": live["sid"], "text": live["text"], "at": live["at"], "n": live["n"], "cut": live["cut"],
            "over": over(task)}


def over(task: dict) -> bool:
    return bool(task.get("done") or task.get("saw_done") or task.get("cancelled"))


def running(tasks: dict, probe=False, recent: bool = True) -> list:
    """The feed's requests that run, and those that ended a moment ago: the agent's copy may not have them yet."""
    now, out = time.time(), []
    for tid, t in list(tasks.items()):
        if not t.get("live") or bool(t.get("probe")) != bool(probe) or t.get("cancelled"):
            continue
        if t.get("done") and not (recent and now - float(t.get("finished_at") or now) < RECENT_S):
            continue
        out.append(_entry(tid, t))
    return out


def busy_with(tasks: dict, sid: "str | None", probe=False) -> "dict | None":
    """The request that runs in this conversation, or None."""
    if not sid:
        return None
    return next((_entry(tid, t) for tid, t in list(tasks.items())
                 if t.get("live") and t["live"]["sid"] == sid and bool(t.get("probe")) == bool(probe) and not over(t)), None)


def began(task_id: str, task: dict, sid: str, text: "str | None", marks: dict, by: "str | None") -> None:
    """The feed never costs a reply: a mistake here leaves the request outside it."""
    try:
        task["live"] = {"id": task_id, "sid": sid, "text": text, "at": int(time.time() * 1000), **marks}
        feed(task.get("probe")).tell("turn", by, **_entry(task_id, task))
    except Exception:  # noqa: BLE001
        task.pop("live", None)
        logger.exception("a request could not be told to the other windows")


def ended(task: dict) -> None:
    """Called wherever a task can end; the first call tells."""
    live = task.get("live")
    if not live or live.get("told"):
        return
    live["told"] = True
    stopped = bool(task.get("cancelled"))
    ok = bool(task.get("saw_done")) and not (stopped or task.get("agent_failed") or task.get("error") or task.get("truncated"))
    try:
        feed(task.get("probe")).tell("ended", None, task=live["id"], sid=live["sid"], ok=ok, stopped=stopped)
    except Exception:  # noqa: BLE001: what follows (the alert) must still happen
        logger.exception("the end of a request could not be told to the other windows")


# ── the socket ───────────────────────────────────────────────────────────

class _Waiting(asyncio.Queue):
    def __init__(self):
        super().__init__(MAX_WAITING)
        self.behind = asyncio.Event()


async def _frame(ws, seconds: float) -> "dict | None":
    """The next frame as an object; {} for one that is not; None when the window is gone or silent."""
    get = asyncio.ensure_future(ws.receive())
    done, _ = await asyncio.wait({get}, timeout=seconds)
    if not done:
        get.cancel()
        return None
    msg = get.result()
    if msg["type"] == "websocket.disconnect":
        return None
    text = msg.get("text")
    if not isinstance(text, str) or len(text) > MAX_FRAME:
        return {}
    try:
        d = json.loads(text)
    except ValueError:
        return {}
    return d if isinstance(d, dict) else {}


async def serve(ws, key_ok, tasks: dict) -> None:
    """One window, from its first frame to its end."""
    global _open, _knocking
    await ws.accept()
    if _open >= MAX_SOCKETS or _knocking >= MAX_KNOCKING:
        await ws.close(code=TOO_MANY)
        return
    _knocking += 1
    try:
        first = await _frame(ws, HELLO_S)
    finally:
        _knocking -= 1
    if not first or not key_ok(first.get("key")):
        await _close(ws, BAD_KEY if first else BAD_HELLO)
        return
    if _open >= MAX_SOCKETS:            # others came in while this one was asked
        await _close(ws, TOO_MANY)
        return
    _open += 1
    mine, q, jobs = None, _Waiting(), []
    try:
        probe = first.get("probe") is True
        mine = feed(probe)
        mine.queues.add(q)              # no await between this and the hello: nothing is missed or told twice
        q.put_nowait(json.dumps({"t": "hello", "current": mine.current, "cleared": mine.cleared, "running": running(tasks, probe)}))

        async def send():
            while True:
                await asyncio.wait_for(ws.send_text(await q.get()), SEND_S)

        async def listen():
            while (f := await _frame(ws, SILENT_S)) is not None:
                if f.get("t") == "ping" and not q.full():
                    q.put_nowait('{"t":"pong"}')
                elif f.get("t") == "look" and not q.full():      # it opened another conversation: what runs there?
                    q.put_nowait(json.dumps({"t": "running", "running": running(tasks, probe)}))

        jobs = [asyncio.ensure_future(c) for c in (send(), listen(), q.behind.wait())]
        await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
        await _close(ws, TOO_SLOW if q.behind.is_set() else 1000)
    finally:
        _open -= 1
        if mine:
            mine.queues.discard(q)
        for j in jobs:
            j.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


async def _close(ws, code: int) -> None:
    try:
        await asyncio.wait_for(ws.close(code=code), SEND_S)
    except Exception:  # noqa: BLE001: it is gone already
        pass
