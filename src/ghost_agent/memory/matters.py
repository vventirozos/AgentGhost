"""§4YT: what is GOING ON in the owner's life, so that the agent can ask about it later — and about the right person.

What failed: the owner told of one relative's bad news, and hours later was asked how ANOTHER relative was doing with
it (the examples in the tests and docs are invented).

There is no store here. A matter is a TAG on the remembered facts (`type: auto`) that already passed every gate of
the extractor: ``matter`` (the id its facts share, made from the first of them), ``matter_at`` (when the owner said
it) and ``matter_stored`` (when it was stored). So a forget, a backup, an isolated turn and the privacy rules treat
a matter exactly as they treat the fact, and no second copy of the owner's words exists. The first fact names the
person: once it is gone (forgotten, replaced), the rest is no longer shown as a matter. Nothing is ever closed or deleted by a model: "she is home now" is one more dated fact of
the same matter, and a matter nobody mentions for ``KEEP_DAYS`` is no longer shown (the facts stay)."""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("GhostAgent")

#: a matter is shown until this many days after the owner last spoke of it
KEEP_DAYS = 21.0
#: at most this many matters are shown and offered to the worker, the most recently mentioned ones
MAX_OPEN = 5
#: facts of one matter that are shown: the first (it names the person) and the newest ones
_MAX_NOTES = 3
_NOTE_CHARS = 200
#: a matter is put before the agent as something to ask about once in this many hours, not at every "how are you"
ASK_AGAIN_H = 18.0


def matter_id(first_fact: str) -> str:
    return hashlib.md5(str(first_fact).encode("utf-8")).hexdigest()[:12]


def follow_first_note(memory_system, old_text: str, new_text: str) -> int:
    """§5AS (F4): the FIRST note of a matter was reworded (POST /api/memory/correct). A matter's id is made from
    its first note and every note carries it; the corrected row kept the old id while its own text now makes
    another, so no note "is" the first any more and `open_matters` stopped showing the matter. Every row of the
    matter takes the id of the new wording. Returns the rows retagged (0: ``old_text`` was not a first note).
    Raises what the store raises: the caller says the matter is not shown."""
    old, new = matter_id(old_text), matter_id(new_text)
    if old == new:
        return 0
    lock = memory_system._get_lock() if hasattr(memory_system, "_get_lock") else None
    if lock is not None:
        lock.acquire()
    try:
        got = memory_system.collection.get(where={"matter": old}, include=["metadatas"])
        ids = [i for i in (got.get("ids") or []) if isinstance(i, str)]
        if ids:
            memory_system.collection.update(ids=ids, metadatas=[{"matter": new} for _ in ids])
        return len(ids)
    finally:
        if lock is not None:
            lock.release()


PROMPT = """You keep a short list of what is GOING ON in the user's life, so that a friend would know what to ask about later.
You get ONE new fact the user stated and the OPEN list. Answer two questions.

1. "same_as": the number of the open item this fact continues, updates or ends (the same person and the same situation), or 0. A pronoun ("she is home now") points at the open item it fits.
2. "ongoing": true only when the fact is a situation in the life of the user or of their family, friends or pets that is not settled yet and will change in the coming days or weeks: an illness or a hospital stay, a pregnancy, an exam, a job search, a house move, a coming trip, a legal case, a loss.
   false for everything that simply IS so (names, birth dates, where they live, what they own, what they like, their job), for opinions, for computers, software, AI models and the assistant, and for what they ask the assistant to do.

Return ONLY JSON: {{"same_as": 0, "ongoing": false}}

OPEN list:
{open}

NEW FACT:
{fact}
"""


def open_matters(memory_system, now: Optional[float] = None) -> List[dict]:
    """The matters still shown, the most recently mentioned first: ``{"id", "notes": [(at, text), …], "stored",
    "shown"}`` with the notes oldest first, when its newest note was stored and when it was last shown (0: never). [] when the store cannot be read (never a guess)."""
    now = time.time() if now is None else float(now)
    try:
        got = memory_system.collection.get(where={"matter_at": {"$gt": 0}}, include=["documents", "metadatas"])
        rows = list(zip(got.get("documents") or [], got.get("metadatas") or []))
    except Exception as exc:  # noqa: BLE001
        logger.debug("open matters not read: %s: %s", type(exc).__name__, exc)
        return []
    groups: Dict[str, List[Tuple[float, str]]] = {}
    stored: Dict[str, float] = {}
    shown: Dict[str, float] = {}
    for text, meta in rows:
        meta = meta or {}
        mid = str(meta.get("matter") or "")
        if not mid or meta.get("type") != "auto" or meta.get("superseded"):
            continue
        try:
            groups.setdefault(mid, []).append((float(meta["matter_at"]), str(text or "")))
            stored[mid] = max(stored.get(mid, 0.0), float(meta.get("matter_stored") or 0.0))
            shown[mid] = max(shown.get(mid, 0.0), float(meta.get("matter_shown") or 0.0))
        except (KeyError, TypeError, ValueError):
            continue
    out = [{"id": mid, "notes": sorted(notes), "stored": stored.get(mid, 0.0), "shown": shown.get(mid, 0.0)}
           for mid, notes in groups.items() if any(matter_id(t) == mid for _at, t in notes)]
    out = [m for m in out if m["notes"][-1][0] >= now - KEEP_DAYS * 86400.0]
    return sorted(out, key=lambda m: m["notes"][-1][0], reverse=True)[:MAX_OPEN]


def build_prompt(fact: str, matters: List[dict]) -> str:
    listed = "\n".join(f"{i}. " + " / ".join(t[:_NOTE_CHARS] for _at, t in _shown(m))
                       for i, m in enumerate(matters, 1))
    return PROMPT.format(open=listed or "(empty)", fact=fact)


def restated(fact: str, matters: List[dict], said_at: float) -> dict:
    """The tag of a fact that already IS a note of an open matter, {} otherwise. Its date never moves back (an older
    journal item read late)."""
    for m in matters:
        for at, text in m["notes"]:
            if text == fact:
                return _tag(m["id"], max(at, float(said_at)))
    return {}


def _tag(mid: str, said_at: float) -> dict:
    return {"matter": mid, "matter_at": float(said_at), "matter_stored": time.time()}


def tag_for(fact: str, answer: Any, matters: List[dict], said_at: float) -> dict:
    """The metadata the fact is stored with ({} when it is no matter). ``answer``: the worker's parsed JSON; anything
    that is not a clear answer tags nothing."""
    if not isinstance(answer, dict):
        return {}
    same = answer.get("same_as")
    if isinstance(same, int) and not isinstance(same, bool) and 1 <= same <= len(matters):
        return _tag(matters[same - 1]["id"], said_at)
    if answer.get("ongoing") is True:
        return _tag(matter_id(fact), said_at)
    return {}


def _shown(m: dict) -> List[Tuple[float, str]]:
    """The first fact (whatever its date: it names the person) and the newest of the others."""
    first = [n for n in m["notes"] if matter_id(n[1]) == m["id"]][:1]
    return first + [n for n in m["notes"] if n not in first][-(_MAX_NOTES - 1):]


def _mark_shown(memory_system, m: dict, now: float) -> None:
    """Written on the first fact's own row; a store that cannot take it means the matter may be raised once more."""
    try:
        first = _shown(m)[0][1]
        memory_system.collection.update(ids=[hashlib.md5(first.encode("utf-8")).hexdigest()],
                                        metadatas=[{"matter_shown": now}])
    except Exception as exc:  # noqa: BLE001
        logger.debug("matter not marked as shown: %s: %s", type(exc).__name__, exc)


def _ago(seconds: float) -> str:
    hours = max(0.0, seconds) / 3600.0
    if hours < 1:
        return "within the last hour"
    n, unit = (int(hours), "hour") if hours < 24 else (int(hours // 24), "day")
    return f"{n} {unit}{'' if n == 1 else 's'} ago"


#: said on a matter that was already shown to the agent since its newest note was stored
ASKED = "      (I have had my chance to ask about this today: I do not bring it up again unless the owner does.)"


def render(memory_system, now: Optional[float] = None, hidden: Optional[Callable[[str], bool]] = None) -> str:
    """The overview's section, "" when nothing is going on. PRIVATE: only for the owner's own private request.
    ``hidden(text)``: does the text hold a value the profile keeps out of prompts (it may have become hidden after
    the fact was stored)? A matter shown less than ``ASK_AGAIN_H`` hours ago says so: the owner says "how are you"
    several times a day, and was asked about the same matter in five replies out of six."""
    now = time.time() if now is None else float(now)
    lines = []
    for m in open_matters(memory_system, now):
        notes = _shown(m)
        if hidden is not None:
            if hidden(notes[0][1]):
                continue                           # without its first note nobody is named
            notes = [n for n in notes if not hidden(n[1])]
        for i, (at, text) in enumerate(notes):
            cut = text if len(text) <= _NOTE_CHARS else text[:_NOTE_CHARS].rstrip() + "…"
            lines.append(("  - " if i == 0 else "      later: ") + f"{cut} (said {_ago(now - at)})")
        if m["shown"] > m["stored"] and now - m["shown"] < ASK_AGAIN_H * 3600.0:
            lines.append(ASKED)
        else:
            _mark_shown(memory_system, m, now)
    if not lines:
        return ""
    return ("Going on in the owner's life (what they told me; it may have changed since. Who it is about is written "
            "here: never name anyone else for it):\n" + "\n".join(lines))


#: §4YU: asked before the extractor files a value in the PROFILE, which has no end date
LASTING_PROMPT = '''A profile keeps LASTING facts about a user. Someone wants to file one value in it. Decide whether it belongs there.

"lasting": true when it will most likely still be true a year from now: a name, a birth date, a relation, a home, a job, studies, a possession or how it is set up, a taste or a preference, a habit or a regular schedule, a standing instruction, a chronic illness, an allergy, an event that is over, however recent (died, was operated on, got divorced).
"lasting": false when it is how things are at the moment and will change by itself within weeks: being in or back from a hospital, feeling better or worse, a cold, a broken arm, an exam or a match next week, a trip, being busy, waiting for something, anything still under way (is dying, is getting divorced, is recovering).

Judge the VALUE, not the sentence around it: in "my son Leo has a cold", son = "Leo" is lasting and son = "has a cold" is not.

Return ONLY JSON: {"lasting": true}

'''


def build_lasting_prompt(said: str, field: str, value: str) -> str:
    return f"{LASTING_PROMPT}THE USER SAID:\n{str(said)[:400]}\n\nVALUE TO FILE:\n{field} = {str(value)[:200]}\n"


def is_passing(answer: Any) -> bool:
    """Only a clear "no" keeps a value out of the profile."""
    return isinstance(answer, dict) and answer.get("lasting") is False
