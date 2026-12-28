"""§5BA: no NUL character in stored text, and the repair of a store that already holds some.

Text taken out of a PDF can hold NUL characters. chroma stored them, and its full-text index then failed
`PRAGMA integrity_check` ("malformed inverted index for FTS5 table") for as long as the row stood: every backup was
refused, for ever. A NUL is stored as a SPACE, so the words on both sides of it stay two words and the text keeps its
length.

* `clean` is the one replacement. The vector store's collection (`vector._WatchedCollection`) puts every write and
  every lookup through it.
* `repair` rewrites the rows an older version stored: same row, same id, same vector (the vectors are not touched at
  all), same metadata. It runs once per store (`MARKER`), at the next start and before the next backup, and again only
  when a backup fails on that index.
* A memory's id is the md5 of its text. A repaired row keeps its old id, so the marker also holds
  ``{md5 of the cleaned text: [the ids rows have]}``: the same fact stated again finds its row.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from contextlib import closing
from pathlib import Path

logger = logging.getLogger("GhostAgent")

MARKER = "nul_text.json"
_FTS = "embedding_fulltext_search"
#: the texts of the index. Written directly: an UPDATE of the index itself first takes the OLD text's words out of it,
#: and a damaged index that holds fewer than the row has raises "database disk image is malformed"
_FTS_TEXT = _FTS + "_content"
_DOC_KEY = "chroma:document"
_IDS: dict = {}          # marker path → (mtime_ns, ids)


def clean(value):
    """``value`` with every NUL inside its strings replaced by a space (lists and dicts included). What holds none is
    returned as the same object."""
    if isinstance(value, str):
        return value.replace("\x00", " ") if "\x00" in value else value
    if isinstance(value, dict):
        new = {clean(k): clean(v) for k, v in value.items()}
        return new if any(a is not b or value[a] is not new[b] for a, b in zip(value, new)) else value
    if isinstance(value, (list, tuple)):
        new = [clean(v) for v in value]
        return type(value)(new) if any(a is not b for a, b in zip(value, new)) else value
    return value


def _read(memory_dir) -> dict:
    try:
        data = json.loads((Path(memory_dir) / MARKER).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _write(memory_dir, done: bool, ids: dict) -> None:
    from ..utils.json_store import write_json_atomic
    write_json_atomic(Path(memory_dir) / MARKER, {"done": done, "ids": ids}, indent=0)


def other_ids(memory_dir, text_id: str) -> list:
    """The ids of the repaired rows whose text has the md5 ``text_id`` (they kept the id they had); [] for any other."""
    try:
        path = os.path.join(str(memory_dir), MARKER)
        mt = os.stat(path).st_mtime_ns
    except (OSError, ValueError):
        return []
    if _IDS.get(path, (None,))[0] != mt:
        ids = _read(memory_dir).get("ids")
        _IDS[path] = (mt, ids if isinstance(ids, dict) else {})
    got = _IDS[path][1].get(text_id)
    return list(got) if isinstance(got, list) else []


def _index_sound(c) -> bool:
    try:
        c.execute(f"INSERT INTO {_FTS}({_FTS}, rank) VALUES('integrity-check', 0)")
        return True
    except sqlite3.DatabaseError as e:
        if isinstance(e, sqlite3.OperationalError) and "locked" in str(e):
            raise
        return False


def repair(memory_dir, force: bool = False) -> dict:
    """Clean the chroma store under ``memory_dir``. The caller is the only writer (the store's writer lock at a
    start, its write lock around the backup's child process). Returns ``{"rows": rewritten, "rebuilt": bool, "ok":
    bool}``, or {} when there was nothing to look at. One transaction: every row is there afterwards or nothing
    changed. Raises on a database error."""
    db = Path(memory_dir) / "chroma.sqlite3"
    seen = _read(memory_dir)
    if not db.is_file() or (seen.get("done") is True and not force):
        return {}
    ids = dict(seen.get("ids")) if isinstance(seen.get("ids"), dict) else {}
    with closing(sqlite3.connect(str(db), timeout=30, isolation_level=None)) as c:
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"embeddings", "embedding_metadata", _FTS, _FTS_TEXT} <= tables:
            return {}
        held = ["embeddings"] + [t for t in ("embedding_metadata", "embedding_metadata_array", _FTS_TEXT) if t in tables]

        def _counts():
            return [c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in held]
        c.execute("BEGIN IMMEDIATE")
        try:
            before, rows, changed = _counts(), set(), 0
            # SQL's replace() takes char(0) for an empty pattern and changes nothing: the text is cleaned here
            for t in held[1:]:
                key, col = ("rowid, rowid, ''", "c0") if t == _FTS_TEXT else ("rowid, id, key", "string_value")
                bad = c.execute(f"SELECT {key}, {col} FROM {t} WHERE instr({col}, char(0))").fetchall()
                for rowid, row, name, text in bad:
                    if name == _DOC_KEY:
                        got = c.execute("SELECT embedding_id FROM embeddings WHERE id = ?", (row,)).fetchone()
                        old = got[0] if got else ""
                        new = hashlib.md5(clean(text).encode("utf-8")).hexdigest()
                        if old == hashlib.md5(text.encode("utf-8")).hexdigest() and old not in ids.setdefault(new, []):
                            ids[new].append(old)
                    c.execute(f"UPDATE {t} SET {col} = ? WHERE rowid = ?", (clean(text), rowid))
                    rows.add(row)
                    changed += 1
            rebuilt = bool(changed) or not _index_sound(c)
            if rebuilt:
                c.execute(f"INSERT INTO {_FTS}({_FTS}) VALUES('rebuild')")
            sound = not rebuilt or _index_sound(c)
            if _counts() != before:
                raise sqlite3.IntegrityError("the row counts changed during the repair")
            if ids:
                _write(memory_dir, False, ids)        # before the commit: the ids cannot be read back after it
            c.execute("COMMIT")
        except BaseException:
            if c.in_transaction:
                c.execute("ROLLBACK")
            raise
        if rebuilt:
            sound = sound and c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    if sound:
        _write(memory_dir, True, ids)
    if changed or rebuilt:
        logger.warning("vector store: %d row(s) held NUL characters and were cleaned%s", len(rows),
                       "" if not rebuilt else ", text index rebuilt" if sound else ", text index STILL malformed")
    return {"rows": len(rows), "rebuilt": rebuilt, "ok": sound}
