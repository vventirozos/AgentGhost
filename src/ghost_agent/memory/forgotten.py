"""§5BI: what the owner had deleted stays deleted, in every place that is read later.

What failed: "forget the boat, its name and its berth" removed the profile entry. The fact history, a past request and the
stored conversation still said it, and a new conversation answered with it ("a past value").

``forgotten.json`` beside the profile holds one RULE per deleted entry: which words together say it. A text says it when one
sentence holds the VALUE and enough words of the entry's own name ("sister_boat_berth": boat and berth, or sister and berth).
So "41" elsewhere, a bakery at berth 41 and another boat of that name are other things. The words are kept as salted
fingerprints, not as text (that is no secret-keeping: a number can be guessed).

Two readers: the purge (`tools/forget_said.py`), and the places that quote text which stays on disk (`recall`'s past
conversations, `introspect`). A rule ends when the profile holds the value again, or when a new note says it again: the
owner has told it anew. A REPLACED value has no rule: it stays a past value."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Iterable, List, Optional

logger = logging.getLogger("GhostAgent")

FILENAME = "forgotten.json"
MAX_RULES = 2000                 # oldest first
_LOCK = threading.RLock()

#: words of an entry's name that say nothing about what it is
_GENERIC = frozenset("""name info note value detail data current main my the of number is general other misc type user owner
a an and in on at to for id""".split())
#: categories that only sort entries; any other category ("pet", "car") is a part of the entry's name
_SORTING = frozenset("""root relationship asset preference interest project personal work health family profile fact misc
general other contact hobby""".split())
_POINTS_BACK = frozenset("it its she her he his they them their there this that".split())
_NO_OWNER = frozenset("it that what there here who let he she where how".split())      # "it's", "let's": nobody's
_SHORT_SENTENCE = 6              # "Berth 41." says of what only together with the question before it


def _words(text) -> List[str]:
    from .profile import _fold
    out = []
    for w in re.findall(r"[^\W_]+", _fold(text)):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if len(w) >= 2 or w.isdigit():
            out.append(w)
    return out


def _sentences(text) -> List[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+|\n+", str(text or "")) if s.strip()]


def _relations() -> frozenset:
    from .attribution import _FIELD_SUBJECTS
    return frozenset(_words(" ".join(w for ws in _FIELD_SUBJECTS.values() for w in ws)))


_RELATION_WORDS = _relations()


def entry_words(category, key) -> set:
    """The words that say what a profile entry is about."""
    ks = {w for w in _words(str(key or "").replace("_", " ").replace("-", " ")) if w not in _GENERIC}
    cs = {w for w in _words(str(category or "").replace("_", " ")) if w not in _GENERIC}
    return ks | (cs - _SORTING if ks else cs)


def _value_words(value) -> List[str]:
    ws = _words(value)
    return [w for w in ws if w not in ("the", "a", "an", "of", "and", "in", "at")] or ws


def _texts_of(value) -> List[str]:
    """Every text value of a stored entry: plain, stamped, a list, and the `previous` one."""
    if isinstance(value, dict):
        if "v" in value or "value" in value:
            return _texts_of(value.get("v", value.get("value"))) + _texts_of(value.get("previous"))
        return [t for x in value.values() for t in _texts_of(x)]
    if isinstance(value, (list, tuple)):
        return [t for x in value for t in _texts_of(x)]
    return [str(value)] if value not in (None, "") and str(value).strip() else []


class _Said:
    """One sentence, as fingerprints."""

    def __init__(self, sentence: str, fp):
        plain = _words(sentence)
        self.folded = " ".join(plain)
        self.count = len(plain)
        self.have = {fp(w) for w in plain}
        self.back = bool(_POINTS_BACK & set(plain))
        whose = {w for m in re.findall(r"([^\W_]+)['’]s\b", sentence) for w in _words(m)} - _NO_OWNER
        self.others = {fp(w) for w in whose | (_RELATION_WORDS & set(plain))}      # persons and things it names an owner by


def _holds(value: list, have: set) -> bool:
    if not value:
        return False
    n = sum(1 for w in value if w in have)
    return n == len(value) if len(value) <= 3 else n >= 0.7 * len(value)


class Forgotten:
    """The rules that stand now. ``bool``: is there any."""

    def __init__(self, salt: str = "", rules: Iterable[dict] = ()):
        self.salt, self.rules, self._memo = salt, list(rules), {}

    def __bool__(self) -> bool:
        return bool(self.rules)

    def fp(self, word: str) -> str:
        got = self._memo.get(word)
        if got is None:
            got = self._memo[word] = hashlib.sha256(f"{self.salt}:{word}".encode("utf-8", "replace")).hexdigest()[:16]
        return got

    def entries(self) -> "Forgotten":
        """The rules of deleted ENTRIES. A deleted note's rule goes by likeness: right for what was said about it, too
        wide for other notes ("allergic to beef" beside "allergic to chicken")."""
        return Forgotten(self.salt, [r for r in self.rules if not r.get("fact")])

    def only(self, ids) -> "Forgotten":
        ids = set(ids)
        return Forgotten(self.salt, [r for r in self.rules if r["id"] in ids])

    def says(self, text, about: str = "") -> bool:
        """Does ``text`` say a deleted entry? ``about``: what it answers (the question before a reply)."""
        return bool(self.rules) and self._judge(text, about)[0]

    def unsure(self, text, about: str = "") -> bool:
        """It holds a deleted value and something of the entry's name, or a value that is a word, and does not say it."""
        if not self.rules:
            return False
        said, near = self._judge(text, about)
        return near and not said

    def without(self, text: str) -> str:
        """``text`` without the sentences that say it."""
        before, out = "", []
        for s in _sentences(text):
            if not self.says(s, before):
                out.append(s)
            before = s
        return " ".join(out)

    def _judge(self, text, about) -> tuple:
        before = [_Said(s, self.fp) for s in _sentences(about)][-1:]
        near = False
        for s in _sentences(text):
            now = _Said(s, self.fp)
            for r in self.rules:
                got = self._rule_said(r, now, before[-1] if before else None)
                if got:
                    return True, True
                near = near or got is None
            before = [now]
        return False, near

    def _rule_said(self, r: dict, s: _Said, before: Optional[_Said]):
        """True, False, or None: the value is there and it is not clear that it is this one."""
        if r.get("fact"):
            f = r["fact"]
            return all(w in s.have for w in r.get("numbers") or ()) and sum(1 for w in f if w in s.have) >= 0.75 * len(f)
        hit = next((v for v in r["values"] if _holds(v["w"], s.have)), None)
        if hit is None:
            return False
        if self._enough(r, hit, s.have, s.others, s.folded):
            return True
        if before is not None and (s.back or s.count <= _SHORT_SENTENCE) and self._enough(
                r, hit, s.have | before.have, s.others | before.others, s.folded + " " + before.folded):
            return True
        return None if not hit["n"] or self._covered(r, s.have) else False

    @staticmethod
    def _covered(r: dict, have: set) -> set:
        """Which words of the entry's name are said, themselves or by another entry of the same thing: "Vesper" (the
        boat's name) says "sister" and "boat" for the entry of its berth. A number says it only beside its own word."""
        key = set(r["key"])
        got = key & have
        for e in r.get("near") or ():
            if _holds(e["w"], have) and (not e["n"] or set(e["own"]) & have):
                got |= key & set(e["key"])
        return got

    def _enough(self, r: dict, hit: dict, have: set, others: set, folded: str) -> bool:
        key, things = set(r["key"]), set(r["things"])
        covered = self._covered(r, have)
        known = key | {w for v in r["values"] for w in v["w"]} | {w for e in r.get("near") or () for w in e["w"]}
        if others - known:                                       # "my neighbour's boat": another one's, unless all of it is said
            return bool(key) and covered == key and bool(others & key)
        if r.get("cue") and re.search(r["cue"], folded):
            return True
        if hit["n"] and key and not key & have:                  # "Vesper sold 41 tickets": a number beside its thing's name
            return False
        need = 1 if len(things) <= 1 and not (hit["n"] and len(key) >= 2) else 2
        return len(covered) >= min(need, max(1, len(key))) and (not things or bool(covered & things))


def path_beside(profile_memory) -> Optional[Path]:
    fp = getattr(profile_memory, "file_path", None)
    return Path(fp).with_name(FILENAME) if isinstance(fp, (str, Path)) else None


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if isinstance(data, dict) and isinstance(data.get("rules", []), list):
            return {"salt": str(data.get("salt") or uuid.uuid4().hex),
                    "rules": [r for r in data.get("rules") or [] if isinstance(r, dict) and r.get("id")
                              and (r.get("fact") or (isinstance(r.get("values"), list) and isinstance(r.get("key"), list)))]}
        raise ValueError("not a rules file")
    except (OSError, ValueError) as exc:
        logger.warning("forgotten things: %s could not be read (%s); it is set aside", path.name, exc)
        try:
            os.replace(path, path.with_name(f"{FILENAME}.corrupt-{int(time.time())}"))
        except OSError:
            pass
        return {"salt": uuid.uuid4().hex, "rules": []}


def _save(path: Path, data: dict) -> None:
    from ..utils.json_store import write_json_atomic
    data["rules"] = data["rules"][-MAX_RULES:]
    write_json_atomic(path, data)


def _entries(profile_memory) -> list:
    """``[(category, key, [texts])]`` of the profile now; None when it cannot be read."""
    raw = profile_memory.load_raw() or {}
    if getattr(profile_memory, "_degraded", False) is True:
        return None
    out = []
    for cat, sub in raw.items():
        for key, held in (sub.items() if isinstance(sub, dict) else ()):
            items = held if isinstance(held, list) else [held]
            now = [t for x in items for t in _texts_of({**x, "previous": None} if isinstance(x, dict) else x)]
            out.append((str(cat), str(key), now))
    return out


def _entry(f: Forgotten, category, key) -> str:
    return f.fp(f"{str(category).strip().lower()}.{str(key).strip().lower()}")


def _is_number(words) -> bool:
    return all(w.isdigit() for w in words)


def add(profile_memory, fields=(), facts=(), rid: str = "", settled: bool = True) -> List[Optional[str]]:
    """One rule per deleted entry (``(category, key, [values])``), then one per deleted note (its text). Their ids in that
    order, None for one that says too little. Raises when the file cannot be written: the caller says so."""
    path = path_beside(profile_memory)
    if path is None or not (fields or facts):
        return [None] * (len(fields) + len(facts))
    from .attribution import PREDICATE_CUES, cue_for_field
    from .request_text import content_words
    with _LOCK:
        data = _load(path)
        f = Forgotten(data["salt"])
        short = [any(not _value_words(v) for v in vs) for _c, _k, vs in fields]       # "A", "+": in no text to be told apart
        fields = [(c, k, [v for v in dict.fromkeys(vs) if _value_words(v)]) for c, k, vs in fields]
        around = list(_entries(profile_memory) or ())
        around += _lately_deleted(profile_memory) + fields       # the name of the boat went a moment before its berth
        ids = []
        for (cat, key, values), too_short in zip(fields, short):
            own = entry_words(cat, key)
            if not values and not too_short:
                ids.append(None)
                continue
            near = []
            for c, k, vs in around:
                theirs = entry_words(c, k)
                shared = own & theirs
                if (c, k) == (cat, key) or not shared or len(shared) < min(2, len(own), len(theirs)):
                    continue
                near += [{"w": [f.fp(w) for w in _value_words(v)], "n": _is_number(_value_words(v)),
                          "key": [f.fp(w) for w in shared], "own": [f.fp(w) for w in theirs - own or theirs]}
                         for v in vs if _value_words(v)]
            things = own - _RELATION_WORDS
            cue = "" if own & _RELATION_WORDS else cue_for_field(cat, key)
            rule = {"id": uuid.uuid4().hex[:12], "at": time.time(), "rid": str(rid or ""), "settled": bool(settled),
                    "entry": _entry(f, cat, key), "short": too_short, "key": sorted(f.fp(w) for w in own), "things": sorted(f.fp(w) for w in things),
                    "values": [{"w": [f.fp(w) for w in _value_words(v)], "n": _is_number(_value_words(v))} for v in values],
                    "near": [n for i, n in enumerate(near) if n not in near[:i]],
                    "cue": cue if cue != PREDICATE_CUES.get("HAS_NAME") else ""}      # "called" is said of anything
            data["rules"].append(rule)
            ids.append(rule["id"])
        for text in facts:
            words = {w for x in content_words(text) for w in _words(x)} - _GENERIC
            if len(words) < 3:
                ids.append(None)
                continue
            rule = {"id": uuid.uuid4().hex[:12], "at": time.time(), "rid": str(rid or ""), "settled": bool(settled),
                    "fact": sorted(map(f.fp, words)),
                    "numbers": sorted(f.fp(w) for w in words if w.isdigit())}
            data["rules"].append(rule)
            ids.append(rule["id"])
        if any(ids):
            _save(path, data)
        return ids


def _lately_deleted(profile_memory) -> list:
    from .recall_rules import _removed
    raw: list = []
    try:
        _removed(profile_memory, raw)
    except Exception:  # noqa: BLE001 — it only helps to recognise more
        return []
    got: dict = {}
    for cat, key, v in raw:
        got.setdefault((cat, key), []).append(str(v))
    return [(c, k, vs) for (c, k), vs in got.items()]


def standing(profile_memory) -> Forgotten:
    """The rules that stand: without a value the profile holds again for the same thing, and without an entry that was
    written again in the request that deleted it (then it was a change, not a deletion). Never raises."""
    path = path_beside(profile_memory)
    try:
        if path is None or not path.exists():
            return Forgotten()
        with _LOCK:
            data = _load(path)
            f = Forgotten(data["salt"], data["rules"])
            entries = _entries(profile_memory) if f else []
            if entries is None:
                return f
            left = []
            held = [({f.fp(w) for w in entry_words(c, k)}, [[f.fp(w) for w in _value_words(v)] for v in vs])
                    for c, k, vs in entries]
            written = {_entry(f, c, k) for c, k, _vs in entries}
            for r in f.rules:
                if r.get("fact"):
                    left.append(r)
                    continue
                key = set(r["key"])
                if not r.get("settled") and r.get("entry") in written:
                    continue
                again = [v for k, vs in held if len(k & key) >= max(1, min(2, len(k), len(key))) or k == key for v in vs]
                values = [v for v in r["values"] if v["w"] not in again]
                if values or not r["values"]:
                    left.append(r if len(values) == len(r["values"]) else {**r, "values": values})
            if left != f.rules:
                _save(path, {**data, "rules": list(left)})
            return Forgotten(data["salt"], left)
    except Exception as exc:  # noqa: BLE001
        logger.warning("forgotten things: not read (%s: %s)", type(exc).__name__, exc)
        return Forgotten()


def settle(profile_memory, ids) -> None:
    """The request that deleted these is over: a value saved from now on is a new one."""
    path = path_beside(profile_memory)
    if path is None or not path.exists():
        return
    ids = set(ids)
    with _LOCK:
        data = _load(path)
        for r in data["rules"]:
            if r["id"] in ids:
                r["settled"] = True
        _save(path, data)


def deleted_in(folder, rid, text) -> bool:
    """Is ``text`` the owner's message of the request that deleted what it says ("forget that the boat is called …")?
    It is no fact to learn. Never raises."""
    try:
        path = Path(folder) / FILENAME
        if not rid or not path.exists():
            return False
        with _LOCK:
            data = _load(path)
        return Forgotten(data["salt"], [r for r in data["rules"] if r.get("rid") == str(rid)]).says(text)
    except Exception as exc:  # noqa: BLE001
        logger.warning("forgotten things: %s: %s", type(exc).__name__, exc)
        return False


def told_again(profile_memory, text) -> int:
    """A note that says it was stored after the deletion: the owner told it anew, so its rules end. How many. Never raises."""
    try:
        path = path_beside(profile_memory)
        if path is None or not path.exists():
            return 0
        with _LOCK:
            data = _load(path)
            left = [r for r in data["rules"] if not Forgotten(data["salt"], [r]).says(text)]
            n = len(data["rules"]) - len(left)
            if n:
                _save(path, {**data, "rules": left})
            return n
    except Exception as exc:  # noqa: BLE001
        logger.warning("forgotten things: %s: %s", type(exc).__name__, exc)
        return 0
