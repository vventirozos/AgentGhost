"""§5BI: where a profile value came from, so that deleting it removes exactly that and nothing that only looks like it.

What failed: "forget the boat, its name and its berth" removed the profile entry; the history, the note, the past request, the
diary and the stored conversation still said it, and a new conversation answered with it. A first version looked for texts that
say the same by their words, and took "Paris is the largest city in France" with ``city = Paris``. So it goes by ORIGIN: each
time a value is stored, one row says which request said it, which message that was and which of its sentences. No text is kept,
only fingerprints (sha256, to compare and not to hide: a number can be guessed).

``fact_origins.db`` beside the profile: ``origin`` (above), ``deletion`` (one per deleted entry; it is finished when the request
ends, or at the next start) and ``left_out`` (sentences of stored conversations that recall does not quote: that message of
that conversation, never the same words elsewhere)."""
from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Iterable, List, Optional

logger = logging.getLogger("GhostAgent")

FILENAME = "fact_origins.db"
ARCHIVE = "deleted_rows.jsonl"          # what a deletion took out of notes, history, diary and queue; purged after KEEP_DAYS
KEEP_DAYS = 30
_LOCK = threading.RLock()
#: ``(request id, the owner's message, when it was said)`` a background reader is on: it runs outside that request
message_read = contextvars.ContextVar("origins_message_read", default=("", "", 0.0))
_HEAD = 80                              # the diary keeps this much of a message (`SelfModel.capture_turn`)
_SPLIT = re.compile(r"((?<=[.!?])(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bSt\.)(?<!\bNo\.)\s+|\n+)")


# ── fingerprints ─────────────────────────────────────────────────────────────
def _fp(text) -> str:
    return hashlib.sha256(str(text).encode("utf-8", "replace")).hexdigest()[:24]


def _words(text) -> List[str]:
    from .profile import _fold
    # one letter keeps its case: the blood type A is not the article
    return [w if len(w) == 1 else _fold(w) for w in re.findall(r"[^\W_]+", str(text or ""))]


def text_fp(text) -> str:
    return _fp(" ".join(str(text or "").split()))


def message_fp(text) -> str:
    """A message by its first 500 characters: a waiting message and a past request are stored cut there."""
    return text_fp(str(text or "")[:500])


def head_fp(text) -> str:
    """The same message by what the diary keeps of it."""
    return text_fp(_flat(text)[:_HEAD])


def value_fp(value) -> list:
    """``[fingerprint, number of words]``; ``["", 0]`` when it has no word to look for."""
    ws = _words(value)
    return [_fp(" ".join(ws)), len(ws)] if ws else ["", 0]


def holds(text, vals: Iterable) -> bool:
    """Does ``text`` hold one of the values, all its words one after the other?"""
    ws = _words(text)
    for fp, n in vals:
        if n and any(_fp(" ".join(ws[i:i + n])) == fp for i in range(len(ws) - n + 1)):
            return True
    return False


def _parts(text) -> List[tuple]:
    """``[(sentence, the space after it)]``."""
    got = _SPLIT.split(str(text or ""))
    return [(got[i], got[i + 1] if i + 1 < len(got) else "") for i in range(0, len(got), 2) if got[i].strip()]


def _cut(text, goes) -> str:
    """``text`` without the sentences ``goes(number, sentence)`` is true for; unchanged when none goes."""
    parts = _parts(text)
    left = [p for i, p in enumerate(parts) if not goes(i, p[0])]
    return str(text or "") if len(left) == len(parts) else "".join(a + b for a, b in left).strip()


def _holders(text, vals) -> set:
    """The numbers of the sentences that hold a value (two neighbours when it stands across them)."""
    parts = [p[0] for p in _parts(text)]
    one = {i for i, s in enumerate(parts) if holds(s, vals)}
    return one or {j for i in range(len(parts) - 1) if holds(parts[i] + " " + parts[i + 1], vals) for j in (i, i + 1)}


def without_values(text, vals) -> str:
    gone = _holders(text, vals)
    return _cut(text, lambda i, _s: i in gone)


def without_sentences(text, sents) -> str:
    return _cut(text, lambda _i, s: text_fp(s) in sents)


def without_numbers(text, numbers) -> str:
    return _cut(text, lambda i, _s: i in numbers)


def _flat(text) -> str:
    from ..selfhood.autobiographical import redact_pii
    return redact_pii(str(text or "")).strip().replace("\n", " ")


def message_marks(message, vals, said: str = "") -> dict:
    """What identifies the message a value was said in, and which of its sentences said it: those with the owner's clause
    ``said`` when it is known, else those that hold the value."""
    def saying(text) -> set:
        clause = " ".join(_words(str(said or "").rstrip("…")))
        parts = [f' {" ".join(_words(p[0]))} ' for p in _parts(text)]
        got = {i for i, s in enumerate(parts) if clause and (f" {clause} " in s or (len(s.split()) >= 3 and s in f" {clause} "))}
        return got or _holders(text, vals)
    numbers, flat = saying(message), _flat(message)
    return {"msg": message_fp(message), "head": head_fp(message),
            "sents": [text_fp(p[0]) for i, p in enumerate(_parts(message)) if i in numbers], "flat": sorted(saying(flat))}


# ── the store ────────────────────────────────────────────────────────────────
def _path(profile_memory) -> Optional[Path]:
    fp = getattr(profile_memory, "file_path", None)
    return Path(fp).with_name(FILENAME) if isinstance(fp, (str, Path)) else None


def _conn(path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(str(path), timeout=10)
    c.row_factory = sqlite3.Row
    c.executescript("""
        CREATE TABLE IF NOT EXISTS origin (id INTEGER PRIMARY KEY, category TEXT, key TEXT, value TEXT, n INTEGER,
            rid TEXT, at REAL, marks TEXT);
        CREATE INDEX IF NOT EXISTS origin_entry ON origin(category, key);
        CREATE TABLE IF NOT EXISTS deletion (id INTEGER PRIMARY KEY, at REAL, rid TEXT, category TEXT, key TEXT, whole INTEGER,
            vals TEXT, msgs TEXT, done INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS left_out (session TEXT, msg TEXT, sents TEXT, vals TEXT, at REAL,
            PRIMARY KEY (session, msg));""")
    return c


def texts_of(value) -> List[str]:
    """Every text of a stored value: plain, stamped, a list, and the replaced one beside it."""
    if isinstance(value, dict):
        if "v" in value:
            return texts_of(value.get("v")) + texts_of(value.get("previous"))
        return [t for x in value.values() for t in texts_of(x)]
    if isinstance(value, (list, tuple)):
        return [t for x in value for t in texts_of(x)]
    return [str(value)] if value is not None and str(value).strip() else []


def note(profile_memory, category, key, value, source=None) -> None:
    """The value was stored, or said again: remember by which message. Never raises (the write it describes stands)."""
    try:
        path = _path(profile_memory)
        source = dict(source or {})
        if path is None or not path.parent.is_dir():
            return
        from ..utils.logging import request_id_context
        from ..utils.provenance import added_user_messages
        from .request_text import current_request
        rid, message, _at = message_read.get()
        if source.get("via") != "extractor":
            rid = source.get("req_id") or str(request_id_context.get() or "")
            said = [str(current_request.get() or ""), *added_user_messages()]
            message = next((m for m in said if holds(m, [value_fp(v) for v in texts_of(value)])), said[0])
        if not rid or not str(message or "").strip():
            return
        with _LOCK, closing(_conn(path)) as c, c:
            for text in texts_of(value):
                fp, n = value_fp(text)
                c.execute("INSERT INTO origin(category, key, value, n, rid, at, marks) VALUES (?,?,?,?,?,?,?)",
                          (str(category).strip().lower(), str(key).strip().lower(), fp, n, str(rid)[:64], time.time(),
                           json.dumps(message_marks(message, [[fp, n]], source.get("said")))))
    except Exception as exc:  # noqa: BLE001
        logger.warning("origin of a profile value not noted (%s: %s)", type(exc).__name__, exc)


def _row(r) -> dict:
    return {**dict(r), "vals": json.loads(r["vals"]), "msgs": json.loads(r["msgs"])}


def begin(profile_memory, category, key, values, whole: bool, rid: str = "", message: str = "",
          session: str = "") -> Optional[dict]:
    """Write down that the entry is being deleted, with the messages its values came from and the one that asks for it.
    Raises when it cannot be written: the caller says so. None without a place to write."""
    path = _path(profile_memory)
    if path is None:
        return None
    cat, k = str(category).strip().lower(), str(key).strip().lower()
    vals = [v for v in map(value_fp, dict.fromkeys(values)) if v[1]]
    with _LOCK, closing(_conn(path)) as c, c:
        rows = c.execute("SELECT * FROM origin WHERE category = ? AND key = ? ORDER BY id", (cat, k)).fetchall()
        msgs = {(r["rid"], json.loads(r["marks"])["msg"], r["value"]): {"rid": r["rid"], "value": r["value"], **json.loads(r["marks"])}
                for r in rows if whole or [r["value"], r["n"]] in vals}
        msgs = list(msgs.values())
        if rid and str(message or "").strip():
            msgs.append({"rid": rid, "value": "", "asks": True, "session": str(session or ""), **message_marks(message, vals)})
        cur = c.execute("INSERT INTO deletion(at, rid, category, key, whole, vals, msgs) VALUES (?,?,?,?,?,?,?)",
                        (time.time(), str(rid or ""), cat, k, int(bool(whole)), json.dumps(vals), json.dumps(msgs)))
        return _row(c.execute("SELECT * FROM deletion WHERE id = ?", (cur.lastrowid,)).fetchone())


def deletions(profile_memory, open_only: bool = False) -> List[dict]:
    """The deletions of the last ``KEEP_DAYS`` days, or those not finished. Raises what sqlite raises."""
    path = _path(profile_memory)
    if path is None or not path.exists():
        return []
    with _LOCK, closing(_conn(path)) as c:
        return [_row(r) for r in c.execute("SELECT * FROM deletion WHERE " + (
            "done != 1" if open_only else f"at > {time.time() - KEEP_DAYS * 86400}") + " ORDER BY id")]


def decided(profile_memory, d: dict, msgs) -> None:
    """It is a deletion, not a change, and these are its messages: from here on nothing of them is stored again
    (`without_deleted`, `strip_item`). Finished only when every store is done."""
    with _LOCK, closing(_conn(_path(profile_memory))) as c, c:
        c.execute("UPDATE deletion SET done = 2, msgs = ? WHERE id = ?", (json.dumps(msgs), d["id"]))


def written_after(profile_memory, d: dict) -> List[str]:
    """The requests that stored a value in the deleted entry after it was deleted."""
    with _LOCK, closing(_conn(_path(profile_memory))) as c:
        return [r["rid"] for r in c.execute("SELECT rid FROM origin WHERE category = ? AND key = ? AND at > ?",
                                            (d["category"], d["key"], d["at"]))]


def finish(profile_memory, d: dict, moved_to=None, kept: bool = False) -> None:
    """``moved_to``: the value stands under another key now, and its origins with it. ``kept``: the same key was written again,
    so it was a change. Otherwise the origins go with the entry. Old deletions are dropped here."""
    with _LOCK, closing(_conn(_path(profile_memory))) as c, c:
        entry = (d["category"], d["key"])
        for fp, _n in d["vals"]:
            if moved_to is not None:
                c.execute("UPDATE origin SET category = ?, key = ? WHERE category = ? AND key = ? AND value = ?",
                          (*moved_to, *entry, fp))
            elif not kept:
                c.execute("DELETE FROM origin WHERE category = ? AND key = ? AND value = ?", (*entry, fp))
        if moved_to is not None or kept:                     # nothing was forgotten: nothing is held back either
            c.execute("DELETE FROM deletion WHERE id = ?", (d["id"],))
        else:
            c.execute("UPDATE deletion SET done = 1 WHERE id = ?", (d["id"],))
        c.execute("DELETE FROM deletion WHERE done = 1 AND at < ?", (time.time() - KEEP_DAYS * 86400,))


def entries_from(profile_memory, rid: str, fp: str) -> List[dict]:
    """The entries whose value ``fp`` was said in request ``rid``: ``{category, key, sents}``."""
    with _LOCK, closing(_conn(_path(profile_memory))) as c:
        return [{"category": r["category"], "key": r["key"], "sents": json.loads(r["marks"])["sents"]}
                for r in c.execute("SELECT * FROM origin WHERE rid = ? AND value = ?", (rid, fp))]


def archive(profile_memory, d: dict, store: str, rows: Iterable) -> None:
    """Write rows to the undo file BEFORE they go. Raises: then nothing is removed."""
    rows = list(rows)
    if not rows:
        return
    import os
    path = _path(profile_memory).with_name(ARCHIVE)
    with _LOCK:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({"removed_at": time.time(), "deletion": d.get("id"), "entry": f"{d.get('category')}.{d.get('key')}",
                                     "store": store, "row": r}, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


# ── what is read or written after a deletion ─────────────────────────────────
def leave_out(profile_memory, session: str, msg: str, sents, vals) -> None:
    """Recall quotes these sentences of this message of this conversation no more, nor the reply's that hold ``vals``."""
    with _LOCK, closing(_conn(_path(profile_memory))) as c, c:
        had = c.execute("SELECT sents, vals FROM left_out WHERE session = ? AND msg = ?", (session, msg)).fetchone()
        s, v = (json.loads(had["sents"]), json.loads(had["vals"])) if had else ([], [])
        c.execute("INSERT OR REPLACE INTO left_out(session, msg, sents, vals, at) VALUES (?,?,?,?,?)",
                  (session, msg, json.dumps(s + [x for x in sents if x not in s]),
                   json.dumps(v + [list(x) for x in vals if list(x) not in v]), time.time()))


def session_view(profile_memory):
    """``view(session id, messages) -> messages`` as recall may quote them, or None when nothing is left out. Never raises."""
    try:
        path = _path(profile_memory)
        if path is None or not path.exists():
            return None
        out: dict = {}
        with _LOCK, closing(_conn(path)) as c:
            for r in c.execute("SELECT * FROM left_out"):
                out.setdefault(r["session"], {})[r["msg"]] = (set(json.loads(r["sents"])), json.loads(r["vals"]))
    except Exception as exc:  # noqa: BLE001
        logger.warning("sentences left out of recall: not read (%s: %s)", type(exc).__name__, exc)
        return None

    def view(session, messages) -> list:
        marks = out.get(str(session))
        if not marks:
            return messages
        shown, reply = [], None
        for m in messages:
            text = m.get("content")
            if isinstance(text, str) and m.get("role") == "user":
                sents, reply = marks.get(message_fp(text), (None, None))
                m = {**m, "content": without_sentences(text, sents)} if sents else m
            elif isinstance(text, str) and m.get("role") == "assistant":
                own = marks.get("reply:" + message_fp(text))
                for vals in (reply, own[1] if own else None):
                    if vals:
                        m = {**m, "content": without_values(m["content"], vals)}
            shown.append(m)
        return shown
    return view if out else None


def strip_item(profile_memory_dir, item: dict) -> Optional[dict]:
    """A waiting message without the sentences whose value was deleted after it was said; None when nothing is left.
    Bound to the messages the value came from and the one that asked for the deletion. Never raises."""
    data = item.get("data") if isinstance(item, dict) else None
    try:
        rid = str(data.get("req_id") or "") if isinstance(data, dict) else ""
        for d in deletions(_At(profile_memory_dir)) if rid else ():
            for m in d["msgs"]:
                if m["rid"] == rid and m["sents"]:
                    left = without_sentences(data.get("user"), m["sents"])
                    if not left:
                        return None
                    # (the arc's copy of the message: its lines carry "USER: " in front)
                    text = _cut(data.get("text"), lambda _i, s, _m=m: text_fp(
                        re.sub(r"^\s*USER:\s*", "", s, flags=re.IGNORECASE)) in _m["sents"])
                    if "USER:" in str(data.get("text")) and "USER:" not in text:
                        text = "USER: " + text
                    data = {**data, "user": left, "text": text}
                    item = {**item, "data": data}
    except Exception as exc:  # noqa: BLE001
        logger.warning("waiting message not checked for deletions (%s: %s)", type(exc).__name__, exc)
    return item


class _At:
    """A profile's folder, where only the path is needed."""

    def __init__(self, folder):
        self.file_path = Path(folder) / "profile"


def deleted_since(profile_memory, rid: str, at, text, field: str = "") -> bool:
    """Is this what a reader took out of a message, and may it not be stored any more? Yes when it holds a deleted value and comes
    from the message that value came from (or the one that asked), or when an OLDER message fills the very entry that was
    deleted (``field``, "category.key"). Never raises."""
    try:
        return any(holds(text, d["vals"]) and (
            (bool(rid) and any(m["rid"] == str(rid) for m in d["msgs"]))
            or (field == f"{d['category']}.{d['key']}" and float(at or 0) <= d["at"])) for d in deletions(profile_memory))
    except Exception as exc:  # noqa: BLE001
        logger.warning("deletions not read (%s: %s)", type(exc).__name__, exc)
        return False


def without_deleted(profile_memory, rid: str, text) -> str:
    """What the request ``rid`` said, as its own diary row and past request may hold it: without the sentences that hold a value
    it had deleted. Never raises."""
    try:
        for d in deletions(profile_memory) if rid else ():
            if d["done"] and d["rid"] == str(rid):          # (not decided yet: the rows are cut when it is)
                text = without_values(text, d["vals"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("deletions not read (%s: %s)", type(exc).__name__, exc)
    return str(text or "")
