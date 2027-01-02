"""§5BI: deleting a profile entry removes what was written for it, everywhere, and nothing else.

What goes is decided by origin (`memory/origins.py`), never by likeness: the entry's graph relations and history with every
earlier value; the notes written with this key or from the message the value came from; and of that message only the sentence
that said it, in the past request, the diary, the tone log, the waiting messages and in what recall quotes of the
conversation. Rows are copied to an undo file first. Any other text that holds the value is NAMED in the result, with the
call that removes it: whether it belongs to the same thing only a reader can tell.

`update_profile` with ``forget=true`` does it when the request ends: only then is the request's own row known, and whether the
same value was saved again. Without it an empty value means "no longer true": the old value stays known as a past one. A
deletion a crash cut short is finished at the next start."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import List, Optional

from ..memory import origins as O

logger = logging.getLogger("GhostAgent")

_SHOWN, _QUOTE = 3, 90
_NOT_NOTES = ["document", "document_summary", "skill", "acquired_skill", "episode"]
_DAY = 86400.0
SAID_STORES = ("self_model", "journal", "session_store", "experience_memory")
OWN_TEXT = "This conversation keeps its own text until it is cleared or deleted."


def yes(flag) -> bool:
    return str(flag if flag is not None else "").strip().lower() in ("true", "1", "yes")


def values_of(profile_memory, category, key) -> List[str]:
    """Every value the entry holds or held: now, the replaced one, and those its history knows."""
    out = O.texts_of(((profile_memory.load_raw() or {}).get(category) or {}).get(key))
    led = getattr(profile_memory, "ledger", None)
    if hasattr(led, "history"):
        out += [x for r in led.history(category, key, limit=1000) if r["store"] == "profile" for x in (r["value"], r["prev_value"])]
    return [v for v in dict.fromkeys(str(x).strip() for x in out) if v and v.lower() != "user"]


def _live(profile_memory) -> dict:
    """``{(category, key): fingerprints of its values}`` now. Raises when the profile cannot be read."""
    raw = profile_memory.load_raw() or {}
    if getattr(profile_memory, "_degraded", False) is True:
        raise OSError("the profile cannot be read")
    return {(str(c).lower(), str(k).lower()): {O.value_fp(t)[0] for t in O.texts_of(v)}
            for c, sub in raw.items() if isinstance(sub, dict) for k, v in sub.items()}


class _Trace:
    """What was written for one deletion. Every question is one of identity."""

    def __init__(self, d: dict, profile_memory):
        self.d, self.vals, self.entry = d, d["parts"], (d["category"], d["key"])
        self.entries = {self.entry, *map(tuple, d["also"])}
        self.fps = {fp for fp, _n in d["vals"]}
        live = _live(profile_memory)
        self.whole = bool(d["whole"]) and self.entry not in live         # a new value was saved here since: it stays
        led = getattr(profile_memory, "ledger", None)
        old = {m["rid"] for m in d["msgs"] if m.get("old") and m["rid"]} if hasattr(led, "rows_of_request") else ()
        backed = {(rid, O.value_fp(r["value"])[0]) for rid in old for r in led.rows_of_request(rid)       # …before origins were noted
                  if (r["category"], r["key"]) not in self.entries and O.value_fp(r["value"])[0] in live.get((r["category"], r["key"]), ())}

        def backs_another(m) -> bool:        # the same sentence is still what another entry was made from
            fps = {m["value"], *(p[0] for p in d["parts"])}
            return bool(m.get("old") and {(m["rid"], fp) for fp in fps} & backed) or any(
                (e["category"], e["key"]) not in self.entries and fp in live.get((e["category"], e["key"]), ())
                and set(e["sents"]) & set(m["sents"]) for fp in fps for e in O.entries_from(profile_memory, m["rid"], fp))
        self.msgs = [m for m in d["msgs"] if m.get("asks") or not backs_another(m)]
        self.rids = {m["rid"] for m in self.msgs if m["rid"] and not m.get("asks")}
        self.known = any(m["sents"] for m in self.msgs if not m.get("asks"))
        self.sents: dict = {}
        self.heads: dict = {}
        self.by_msg: dict = {}
        for m in self.msgs:
            if m["rid"]:
                self.sents.setdefault(m["rid"], set()).update(m["sents"])
            self.by_msg.setdefault(m["msg"], set()).update(m["sents"])
            self.heads.setdefault(m["head"], set()).update(m["flat"])

    def of_entry(self, text) -> bool:
        return self.whole or O.value_fp(text)[0] in self.fps

    # each returns the row as it stays; the same object when nothing of it goes
    def note(self, text: str, meta: dict) -> str:
        from ..memory.conversation_notes import written_from
        mine = str(meta.get("field") or "").lower() in {".".join(e) for e in self.entries} or (
            bool(written_from(meta) & self.rids))
        return O.without_values(text, self.vals) if mine else text

    def episode(self, row: dict) -> Optional[dict]:
        rid = str(row.get("req_id") or "")
        if rid not in self.sents:
            return row
        new = {**row, "trigger": O.without_sentences(row["trigger"], self.sents[rid], self.vals),
               **{f: O.without_values(row[f], self.vals) if row[f] else row[f] for f in ("context", "outcome", "lesson", "topic")},
               "actions": [{**a, "tool_args": "", "result": ""} if a["tool_name"] in ("update_profile", "knowledge_base")
                           and O.holds(f"{a['tool_args']} {a['result']}".replace("\\", " "), self.vals) else a for a in row["actions"]]}
        return new if new["trigger"].strip() else None

    def diary(self, row: dict) -> dict:
        flat = self.heads.get(O.text_fp(row.get("user_first_words")))
        if flat is None or row.get("outcome") == "boot" or not row.get("user_first_words"):
            return row
        return _cut_diary(row, lambda t: O.without_numbers(t, flat, self.vals), self.vals)

    def said(self, text: str) -> str:
        return O.without_sentences(text, self.by_msg.get(O.message_fp(text), ()), self.vals)


def _cut_diary(row: dict, cut, vals) -> dict:
    """A diary row whose message is ``cut`` and whose reply loses the sentences that hold a value."""
    from ..selfhood.autobiographical import FORGOTTEN_SUMMARY
    new = {**row, "user_first_words": cut(row.get("user_first_words") or ""),
           "answer_gist": O.without_values(row.get("answer_gist") or "", vals)}
    if row.get("user_first_words") and not new["user_first_words"]:
        return {**new, "summary": FORGOTTEN_SUMMARY, "answer_gist": "", "cluster": None}
    m = re.match(r'(I worked on ")(.*)("\. I .*)$', str(row.get("summary") or ""), re.DOTALL)
    new["summary"] = m.group(1) + (cut(m.group(2)) or new["user_first_words"]) + m.group(3) if m else row.get("summary")
    return new


async def _leg(out: list, name: str, fn) -> None:
    try:
        n, what = await asyncio.to_thread(fn)
        if n:
            out.append((True, f"{what}: {n}"))
    except Exception as exc:  # noqa: BLE001 — a store that failed is said, never hidden
        logger.warning("forget: %s not cleaned (%s: %s)", name, type(exc).__name__, exc)
        out.append((False, f"{name}: NOT cleaned ({type(exc).__name__})"))


async def _remove(d: dict, stores: dict, said: dict) -> list:
    """Take out what was written for the entry of ``d``. ``[(ok, "store: how many")]``."""
    pm = stores["profile_memory"]
    gm, ms, em = (stores.get(k) for k in ("graph_memory", "memory_system", "episodic_memory"))
    led, journal, talks, xp = getattr(pm, "ledger", None), said.get("journal"), said.get("session_store"), said.get("experience_memory")
    autobio = getattr(said.get("self_model"), "autobio", None)
    t = await asyncio.to_thread(_Trace, d, pm)
    cat, key = t.entry
    await asyncio.to_thread(O.decided, pm, d, t.msgs)
    from ..memory.profile import mirror_name
    predicates = {"has_" + mirror_name(*e).lower().replace(" ", "_") for e in t.entries}

    def keep(store):
        return lambda rows: O.archive(pm, d, store, rows)

    def _graph():
        edges = [e for entry in t.entries for e in gm.edges_of_entry(*entry) if t.of_entry(e[2])]
        if hasattr(led, "history"):          # relations the reader took from the same message
            edges += [("user", r["key"].upper(), r["value"]) for r in led.history("graph", limit=5000)
                      if r["req_id"] in t.rids and O.value_fp(r["value"])[0] in t.fps]
        return sum(gm.delete_edge(*e, mirror=True) for e in dict.fromkeys(edges)), "graph"

    def _history():
        return led.forget_entry(
            lambda r: ((r["category"], r["key"]) in t.entries and t.of_entry(r["value"]))
            or (r["store"] == "graph" and r["key"] in predicates and t.of_entry(r["value"]))
            or (r["store"] == "graph" and r["req_id"] in t.rids and O.value_fp(r["value"])[0] in t.fps),
            lambda r: ((r["category"], r["key"]) in t.entries or r["req_id"] in t.sents) and O.holds(r["said"], t.vals),
            lambda r: (r["category"], r["key"]) in t.entries and O.value_fp(r["prev_value"])[0] in t.fps, keep("history")), "history"

    def _notes():
        n = 0
        for rid, text, meta in _note_rows(ms, pm):
            n += _cut_note(ms, rid, text, meta, t.note(text, meta), keep("notes"))
        return n, "notes"

    def _requests():
        return em.rewrite_episodes(t.episode, ms, reason=f"deleted {cat}.{key}"), "past requests"

    def _diary():
        return autobio.rewrite_rows(t.diary, keep("diary")), "diary"

    def _tone():
        from ..selfhood.sentiment import forget_texts

        def cut(text):
            left = t.said(text)
            if left != text:
                O.archive(pm, d, "tone log", [text])
            return left
        return forget_texts(autobio.root, cut), "tone log"

    def _queue():
        def cut(item):
            left = O.strip_item(pm.file_path.parent, item)
            if left != item:
                O.archive(pm, d, "waiting messages", [item])
            return left, left != item
        return journal.edit_pending(cut), "waiting messages"

    def _talks():
        n = 0
        for m in t.msgs:                     # the request that asked is stored after it ends
            if m.get("asks") and m.get("session"):
                O.leave_out(pm, m["session"], m["msg"], m["sents"], t.vals)
        origin = {m["msg"]: m["sents"] for m in t.msgs if not m.get("asks")}
        for meta in talks.list(limit=100_000) if origin else ():           # recall reads the newest 50, `expand` any of them
            for msg in getattr(talks.get(meta["id"]), "messages", None) or ():
                fp = O.message_fp(msg.get("content")) if msg.get("role") == "user" and isinstance(msg.get("content"), str) else ""
                if fp in origin:
                    O.leave_out(pm, meta["id"], fp, [O.text_fp(s) for s, _gap in O._parts(msg["content"])
                                                     if O.text_fp(s) in origin[fp] and not O.spared(s, t.vals)], t.vals)
                    n += 1
        return n, "left out of recall, in past conversations"

    def _graded():
        tids = [r["tid"] for r in xp._rows() if t.said(str(r.get("request") or "")) != str(r.get("request") or "")]
        return xp.set_excluded(tids, note="forgotten") if tids else 0, "graded past turns"
    out: list = []
    for name, there, fn in (
            ("graph", hasattr(gm, "edges_of_entry"), _graph), ("history", hasattr(led, "forget_entry"), _history),
            ("notes", getattr(ms, "collection", None) is not None, _notes),
            ("past requests", hasattr(em, "rewrite_episodes"), _requests),
            ("diary", hasattr(autobio, "rewrite_rows"), _diary), ("tone log", autobio is not None, _tone),
            ("waiting messages", hasattr(journal, "edit_pending"), _queue),
            ("past conversations", hasattr(talks, "_cached_messages"), _talks),
            ("graded past turns", hasattr(xp, "set_excluded"), _graded)):
        if there:
            await _leg(out, name, fn)
    return out


def _note_rows(memory_system, profile_memory) -> list:
    """The stored notes: no documents, skills, past requests, nor the copies of what the profile holds now."""
    from .memory import _NullCM, _profile_mirror_texts, _scan_rows
    mirrors = _profile_mirror_texts(profile_memory)
    with memory_system._get_lock() if hasattr(memory_system, "_get_lock") else _NullCM():
        return [(i, t, m or {}) for i, t, m in _scan_rows(memory_system.collection, {"type": {"$nin": _NOT_NOTES}})
                if not ((m or {}).get("type") == "identity" and str(t).strip() in mirrors)]


def _cut_note(ms, rid, text, meta, left, archive) -> int:
    if left == text:
        return 0
    archive([{"id": rid, "text": text, "metadata": meta}])
    if len(left) >= 5 and ms.correct_fragment(text, left)[0]:
        return 1
    ms.collection.delete(ids=[rid])
    return 1


# ── what else holds the value ────────────────────────────────────────────────
def _elsewhere(d: dict, values, stores: dict, said: dict) -> tuple:
    """``(items, others)``: the texts that will still hold the value and name something of the entry, for the forget tool's
    numbered list; and how many more only hold the value. When it is not known where the value was told, all of them are items."""
    from ..core.agent import _holds_hidden_value
    pm = stores["profile_memory"]
    t = _Trace(d, pm)
    from ..memory.profile import _fold
    first = {_fold(O._words(p)[0]) for v in values for p in [v, *re.split(r"[,;/()|]+|\s+(?:and|&|–|—)\s+", str(v))] if O._words(p)}
    about = {w for _c, k in t.entries for w in O._words(k.replace("_", " ")) if len(w) > 2 and w not in ("name", "the")}

    def has(text) -> bool:
        low = _fold(str(text or ""))
        return any(w in low for w in first) and O.holds(text, t.vals)

    turns: dict = {}                         # one turn stands in the diary, the past requests and the conversation: one line

    def turn(asked, reply, where, ref, at=""):
        if has(asked) or has(reply):
            x = turns.setdefault(O.head_fp(asked), {"asked": "", "reply": "", "at": "", "ref": {"diary": [], "episodes": [], "talks": [], "queue": []}})
            x["asked"] = max(x["asked"], str(asked or ""), key=len)
            x["reply"] = x["reply"] or str(reply or "")
            x["at"] = x["at"] or str(at or "")[:10]
            x["ref"][where].append(ref)
    found = []
    ms, em, gm = stores.get("memory_system"), stores.get("episodic_memory"), stores.get("graph_memory")
    if getattr(ms, "collection", None) is not None:
        for rid, text, meta in _note_rows(ms, pm):
            if meta.get("type") != "identity" and has(t.note(text, meta)):
                found.append((text, {"kind": "fact", "ref": {"id": rid, "text": text}, "label": f"note: {_quote(text)}"}))
    autobio = getattr(said.get("self_model"), "autobio", None)
    for e in autobio.iter_experiences() if autobio is not None else ():
        row = t.diary(e.to_dict())
        if row.get("outcome") != "boot":
            turn(row.get("user_first_words"), row.get("answer_gist"), "diary", e.id, e.timestamp)
    if hasattr(em, "every_row"):
        for r in em.every_row():
            row = t.episode(r)
            if row is not None:
                turn(row["trigger"], row["outcome"], "episodes", r["id"], time.strftime("%Y-%m-%d", time.localtime(r["timestamp"] or 0)))
    if hasattr(said.get("journal"), "edit_pending"):
        waiting: list = []
        said["journal"].edit_pending(lambda item: (waiting.append(item) or item, False))          # read only
        for item in waiting:
            item = O.strip_item(pm.file_path.parent, item)
            if item and isinstance(item.get("data"), dict):
                turn(item["data"].get("user"), "", "queue", str(item["data"].get("req_id") or ""))
    talks = said.get("session_store")
    if hasattr(talks, "_cached_messages"):
        view = O.session_view(pm)
        for meta in talks.list(limit=talks._SEARCH_MAX_SESSIONS):
            asked = asked_fp = ""
            messages = talks._cached_messages(meta["id"])
            for m in view(meta["id"], messages) if view else messages:
                text = m.get("content") if isinstance(m.get("content"), str) else ""
                if m.get("role") == "user":
                    asked, asked_fp = t.said(text), O.message_fp(text)
                    turn(asked, "", "talks", (meta["id"], asked_fp))
                elif m.get("role") == "assistant" and asked_fp not in t.by_msg:
                    turn(asked, text, "talks", (meta["id"], "reply:" + O.message_fp(text)))
    for x in turns.values():
        words = " → ".join(_quote(s) for s in (x["asked"], x["reply"] if has(x["reply"]) else "") if s)
        found.append((f"{x['asked']} {x['reply']}", {"kind": "said", "ref": {**x["ref"], "vals": t.vals},
                                                     "label": f"request{' of ' + x['at'] if x['at'] else ''}: {words}"}))
    if hasattr(gm, "every_edge"):
        own = {e for entry in t.entries for e in gm.edges_of_entry(*entry)}
        for s, p, o in gm.every_edge():
            if (s, p, o) not in own and str(s).lower() != "user" and has(f"{s} {o}"):
                found.append((f"{s} {p} {o}".replace("_", " "), {"kind": "graph_edge", "ref": {"s": s, "p": p, "o": o},
                                                                 "label": f"graph {s} {p} {o}"}))
    found = [(text, it) for text, it in found if not _holds_hidden_value(pm, text)]
    rank = [(len(about & {w.lower() for w in O._words(text)}), it) for text, it in found]
    near = [it for n, it in sorted((x for x in rank if x[0] or not t.known), key=lambda x: -x[0])]
    return near, len(found) - len(near)


def _in_other_words(d: dict, stores: dict) -> List[str]:
    """The messages the entry came from in which no sentence was found that says its value ("the fifth of May" for a date)."""
    from ..core.agent import _holds_hidden_value
    rids = {m["rid"] for m in d["msgs"] if not m.get("asks") and not m["sents"]}
    em = stores.get("episodic_memory")
    rows = em.every_row() if rids and hasattr(em, "every_row") else ()
    return [r["trigger"] for r in rows if str(r.get("req_id") or "") in rids
            and not _holds_hidden_value(stores["profile_memory"], r["trigger"])]


def _quote(text) -> str:
    text = " ".join(str(text or "").split())
    return f'"{text if len(text) <= _QUOTE else text[:_QUOTE - 1] + "…"}"'


def _still_stored(gone, stores, said, rid) -> List[str]:
    """``gone``: ``(deletion, values, private)``. The lines that name what else holds the values."""
    merged, others, out = {}, 0, []
    try:
        for d, values, private in gone:
            for text in _in_other_words(d, stores):
                out.append("Kept: the message it was told in, which says it in other words" + (
                    "" if private else f": {_quote(text)}") + ". Tell the owner; deleting that conversation removes it.")
            near, more = _elsewhere(d, values, stores, said)
            others += more
            for it in near:
                if private:
                    it["label"] = it["label"].split(":")[0] + " (holds the private value)"
                merged.setdefault(json.dumps({k: v for k, v in it["ref"].items() if k != "vals"}, default=str), []).append(it)
    except Exception as exc:  # noqa: BLE001
        logger.warning("forget: other texts not looked for (%s: %s)", type(exc).__name__, exc)
        return [f"Not checked: whether other texts still hold it ({type(exc).__name__})."]
    near = []
    for same in merged.values():
        ref = dict(same[0]["ref"])
        if "vals" in ref:
            ref["vals"] = [v for it in same for v in it["ref"]["vals"]]
        near.append({**same[0], "ref": ref, "default": True, "n": len(same)})
    near.sort(key=lambda it: -it.pop("n"))
    if near:
        out.append(offer(near, rid))
    if others:
        out.append(f"{others} other text(s) hold the same words but do not name this entry: kept.")
    return out


def offer(items: list, rid: str) -> str:
    """The first few of ``items`` and the call that removes them. Only those shown are behind its token; the next ones are
    offered when it is used (`forget_execute`), so "all" never takes a text nobody has seen."""
    from .memory import _store_plan
    shown, rest = items[:_SHOWN], items[_SHOWN:]
    token = _store_plan({"target": "", "items": shown, "rest": rest, "rid": rid, "ts": time.time(), "kind": "forget"})
    return ("STILL STORED, may be about it: " + "; ".join(f"{n}. {it['label']}" for n, it in enumerate(shown, 1))
            + (f" (and {len(rest)} more, shown after these)" if rest else "")
            + f". Remove those the owner's words cover: knowledge_base(action='forget', confirm='{token}', "
            f"items='<their numbers>'). Tell the owner about the others.")


async def remove_said(ref: dict, stores: dict, said: dict) -> tuple:
    """The forget tool was given a turn from that list: the sentences that hold the value go from exactly these rows."""
    pm, vals = stores["profile_memory"], ref["vals"]
    d = {"id": None, "category": "", "key": "said"}
    out: list = []
    autobio = getattr(said.get("self_model"), "autobio", None)

    def cut(text):
        return O.without_values(text, vals)
    if ref["diary"] and autobio is not None:
        await _leg(out, "diary", lambda: (autobio.rewrite_rows(
            lambda r: _cut_diary(r, cut, vals) if r.get("id") in ref["diary"] else r, lambda rows: O.archive(pm, d, "diary", rows)), "diary"))
    if ref["episodes"]:
        def edit(r):
            if r["id"] not in ref["episodes"]:
                return r
            new = {**r, **{f: cut(r[f]) if r[f] else r[f] for f in ("trigger", "context", "outcome", "lesson", "topic")}}
            return new if new["trigger"].strip() else None
        await _leg(out, "past requests", lambda: (stores["episodic_memory"].rewrite_episodes(
            edit, stores.get("memory_system"), reason="forget"), "past requests"))

    def _queue():
        def edit(item):
            data = item.get("data") if isinstance(item, dict) else None
            if not isinstance(data, dict) or str(data.get("req_id") or "") not in ref["queue"] or cut(data.get("user")) == data.get("user"):
                return item, False
            O.archive(pm, d, "waiting messages", [item])
            left = cut(data["user"])
            return ({**item, "data": {**data, "user": left, "text": f"USER: {left}"}} if left else None), True
        return said["journal"].edit_pending(edit), "waiting messages"
    if ref.get("queue") and said.get("journal") is not None:
        await _leg(out, "waiting messages", _queue)

    def _talks():
        talks = said["session_store"]
        for sid, fp in ref["talks"]:
            own = [m for m in talks._cached_messages(sid) if m.get("role") == "user" and O.message_fp(m.get("content")) == fp]
            gone = O._holders(own[0]["content"], vals) if own else ()
            sents = [O.text_fp(p[0]) for i, p in enumerate(O._parts(own[0]["content"])) if i in gone] if own else []
            O.leave_out(pm, sid, fp, sents, vals if fp.startswith("reply:") else [])
        return len({s for s, _f in ref["talks"]}), "left out of recall, in conversations"
    if ref["talks"]:
        await _leg(out, "past conversations", _talks)
    return ", ".join(text for _ok, text in out), all(ok for ok, _t in out)


# ── the two ways in ──────────────────────────────────────────────────────────
#: request id → deletions that are finished when it ends
_WAITING: dict = {}


async def _finish(d: dict, stores: dict, said: dict) -> tuple:
    """``("gone" | "kept", lines)``; kept: the same value was saved again."""
    pm = stores["profile_memory"]
    entry = (d["category"], d["key"])
    live = await asyncio.to_thread(_live, pm)
    back = live.get(entry, set()) & {fp for fp, _n in d["vals"]}
    if back:
        old = {m["rid"] for m in d["msgs"] if not m.get("asks") and m["rid"] != d["rid"]}
        by = set(await asyncio.to_thread(O.written_after, pm, d))
        if not by or by - old:
            await asyncio.to_thread(O.finish, pm, d, True)
            return "kept", []
        # only the reader of an old message put it back, while the request ran
        from .memory import _profile_field_value, sync_owner_mirrors
        held = await asyncio.to_thread(_profile_field_value, pm, *entry)
        for text in [x for x in O.texts_of(held) if O.value_fp(x)[0] in back]:
            await asyncio.to_thread(pm.remove_item, *entry, text)
        await sync_owner_mirrors(*entry, pm, stores.get("graph_memory"), stores.get("memory_system"), previous=held)
    # a new value under this key stays, and with it every part of the old one that it repeats
    new = await asyncio.to_thread(lambda: O.texts_of(((pm.load_raw() or {}).get(entry[0]) or {}).get(entry[1])))
    d["parts"] = [p for p in d["parts"] if not any(O.holds(x, [p]) for x in new)]
    out = await _remove(d, stores, said)
    if all(ok for ok, _t in out):
        await asyncio.to_thread(O.finish, pm, d)                 # else it stays open: the next start tries again
    return "gone", out


def _lines(out: list) -> List[str]:
    done = [text for ok, text in out if ok]
    return ([f"✅ Removed with it: {', '.join(done)} (undo copy: {O.KEEP_DAYS} days)."] if done else []) + [
        f"⚠️ {text}. It is tried again at the next start." for ok, text in out if not ok]


def entry_of(it: dict, profile_memory) -> Optional[tuple]:
    """``(category, key, values, whole, private)`` of a listed profile item, read before it goes; None for anything else."""
    if it.get("kind") not in ("profile_field", "profile_item", "profile_previous") or profile_memory is None:
        return None
    from ..memory.profile import ProfileMemory
    from .memory import _hidden_unopened
    cat, key = str(it["ref"]["category"]), str(it["ref"]["key"])
    held = ((profile_memory.load_raw() or {}).get(cat) or {}).get(key)
    values = {"profile_field": lambda: values_of(profile_memory, cat, key), "profile_item": lambda: [str(it["ref"]["item"])],
              "profile_previous": lambda: O.texts_of(held.get("previous")) if isinstance(held, dict) else []}[it["kind"]]()
    private = profile_memory.is_on_demand(cat, key, value=values[0] if values else None) is True \
        or bool(ProfileMemory._HOME_ADDRESS_KEY.search(key)) or _hidden_unopened(profile_memory, cat, key)
    return cat, key, values, it["kind"] == "profile_field", private


async def forget_now(entries, stores: dict, said: dict, rid: str) -> List[str]:
    """The forget tool removed ``entries`` (`entry_of`) from the profile: the rest, at once."""
    lines, gone, done = [], [], {}
    for cat, key, values, whole, private in entries:
        try:
            d = await asyncio.to_thread(_begin, (cat, key), values, whole, rid, stores, said)
            if d is not None:
                gone.append((d, values, private))
                for ok, text in (await _finish(d, stores, said))[1]:
                    name, _s, n = text.rpartition(": ")
                    done[(ok, name if ok else text)] = done.get((ok, name if ok else text), 0) + (int(n) if ok else 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("forget: %s.%s (%s: %s)", cat, key, type(exc).__name__, exc)
            lines.append(f"⚠️ {cat}.{key}: only the profile entry is gone ({type(exc).__name__}); older texts may still say it.")
    lines += _lines([(ok, f"{name}: {n}" if ok else name) for (ok, name), n in done.items()])
    return lines + [f"ℹ️ {ln}" for ln in await asyncio.to_thread(_still_stored, gone, stores, said, rid) + [OWN_TEXT] if gone]


def _from_history(entry, values, stores, said, rids) -> List[dict]:
    """The messages of an entry stored before origins were noted (or whose origin was lost): its history rows know the request and
    the owner's clause; the message itself is looked up in the past requests, else in the conversation or the diary of that day."""
    led, em = getattr(stores["profile_memory"], "ledger", None), stores.get("episodic_memory")
    if not hasattr(led, "history"):
        return []
    fps, out = {O.value_fp(v)[0] for v in values}, []
    rows = [r for r in led.history(*entry, limit=1000) if r["store"] == "profile" and r["event"] != "removed"
            and O.value_fp(r["value"])[0] in fps and not (r["req_id"] and r["req_id"] in rids)]
    asked = {str(r.get("req_id") or ""): r["trigger"] for r in em.every_row()} if rows and hasattr(em, "every_row") else {}
    for r in rows:
        clause = [O.value_fp(str(r["said"] or "").rstrip("…"))]
        text = asked.get(r["req_id"]) if r["req_id"] else None
        texts = [text] if text else [t for t in _said_that_day(r["at"], said) if clause[0][1] and any(
            O.holds(p[0], clause) and (clause[0][1] >= 3 or len(O._words(p[0])) == clause[0][1]) for p in O._parts(t))]
        for text in dict.fromkeys(texts):
            m = O.message_marks(text, [r["value"]], r["said"])
            if m["sents"]:
                out.append({"rid": r["req_id"], "value": O.value_fp(r["value"])[0], "old": True, **m})
    return out


def _said_that_day(at: float, said: dict) -> List[str]:
    """The owner's messages of the conversations that were open then, and of the diary's day."""
    from ..memory.fact_ledger import _epoch
    out: list = []
    talks, autobio = said.get("session_store"), getattr(said.get("self_model"), "autobio", None)
    if hasattr(talks, "list"):
        for meta in talks.list(limit=100_000):
            if meta["created_at"] - _DAY <= at <= meta["updated_at"] + _DAY:
                out += [m["content"] for m in getattr(talks.get(meta["id"]), "messages", None) or ()
                        if m.get("role") == "user" and isinstance(m.get("content"), str)]
    for e in autobio.iter_experiences() if autobio is not None else ():
        when = _epoch(e.timestamp)
        if when is not None and abs(when - at) <= _DAY and e.user_first_words:
            out.append(e.user_first_words)
    return out


def _begin(entry, values, whole: bool, rid: str, stores: dict, said: dict) -> Optional[dict]:
    from ..memory.request_text import current_request
    from ..utils.logging import active_session_context
    pm = stores["profile_memory"]
    also = O.moved_from(pm, *entry, values)
    known = O.requests_of(pm, [entry, *also])
    found = [m for e in [entry, *also] for m in _from_history(e, values, stores, said, known)]
    return O.begin(pm, *entry, values, whole, rid, str(current_request.get() or ""), str(active_session_context.get() or ""),
                   also=also, found=found)


async def after_delete(msg, entry, values, held: bool, private: bool, prof, memory_system, graph_memory, bus, kw, whole: bool = True) -> str:
    """`update_profile` was called with an empty value for ``entry``: the result, and the rest of the deletion with
    ``forget=true`` (``whole=False``: one of several values went). Otherwise the fact only changed, and the old value stays known as a past one."""
    from .memory import _confirm_allowed, _current_rid
    rid = _current_rid()
    if not (held or values) or _confirm_allowed({"rid": rid}):
        return msg
    if not yes(kw.get("forget")):
        if held:
            await asyncio.to_thread(O.note_dropped, prof, *entry, values, rid)
        return (f"{msg}. It stays known as a past value. If the owner wants it forgotten, call this again with forget=true."
                if held else msg)
    ctx = kw.get("owner_context")
    stores, said = stores_of(ctx) if ctx is not None else ({}, {})
    stores = {**stores, "profile_memory": prof, "memory_system": memory_system if memory_system is not None else getattr(bus, "vector", None),
              "graph_memory": graph_memory if graph_memory is not None else getattr(bus, "graph", None)}
    return f"{msg}\n" + await entry_deleted(getattr(ctx, "agent", None), entry, values, stores, said, rid, private, whole)


async def entry_deleted(agent, entry, values, stores: dict, said: dict, rid: str, private: bool = False,
                        whole: bool = True) -> str:
    """`update_profile` emptied ``entry`` because the owner asked to forget it. The words for the result."""
    from ..utils.logging import spawn_bg
    try:
        d = await asyncio.to_thread(_begin, entry, values, whole, rid, stores, said)
    except Exception as exc:  # noqa: BLE001
        logger.warning("forget: %s not noted (%s: %s)", ".".join(entry), type(exc).__name__, exc)
        d = None
    if d is None:
        return "⚠️ Only the profile entry is gone; older notes and conversations may still say it. Tell the owner."
    still = await asyncio.to_thread(_still_stored, [(d, values, private)], stores, said, rid)
    if agent is None:                        # no request to wait for
        return "\n".join(_lines((await _finish(d, stores, said))[1]) + still + [OWN_TEXT])
    known = any(m["sents"] for m in d["msgs"] if not m.get("asks"))
    waiting = _WAITING.setdefault(rid, [])
    waiting.append(d)
    if len(waiting) == 1:
        spawn_bg(_when_over(agent, rid, stores, said), name="forget-entry", service=True)
    return "\n".join(still + [
        "When this request ends, what was written for it goes too, unless the same value is saved here again: earlier values, "
        "note, graph entry, history" + (", and the sentence it was told in (past request, diary, recall)." if known else
                                        ". The sentence it was told in was not found.") + f" Undo copy: {O.KEEP_DAYS} days.", OWN_TEXT])


async def _when_over(agent, rid: str, stores: dict, said: dict) -> None:
    from ..core.turns import get_turn_registry
    turns = get_turn_registry(agent)
    mine = turns.get(rid)
    while mine is not None and turns.get(rid) is mine:
        await asyncio.sleep(0.1)
    for d in _WAITING.pop(rid, []):
        await _finish_logged(d, stores, said)


async def _finish_logged(d, stores, said) -> None:
    from ..utils.logging import Icons, pretty_log
    try:
        what, out = await _finish(d, stores, said)
        bad = [text for ok, text in out if not ok]
        pretty_log("Forget Entry", f"{d['category']}.{d['key']}: " + (
            ", ".join(text for _ok, text in out) or "nothing else was stored" if what == "gone" else f"{what}, nothing removed"),
            icon=Icons.MEM_SAVE, level="WARNING" if bad else "INFO")
    except Exception as exc:  # noqa: BLE001 — it stays open: the next start tries again
        logger.warning("forget: %s.%s not finished (%s: %s)", d["category"], d["key"], type(exc).__name__, exc)


def stores_of(context) -> tuple:
    """``(stores, said)`` of the running agent."""
    return ({k: getattr(context, k, None) for k in ("profile_memory", "graph_memory", "memory_system", "episodic_memory")},
            {k: getattr(context, k, None) for k in SAID_STORES})


async def finish_open(context) -> int:
    """At the start: the deletions a crash or a store that failed left open. How many were tried. Never raises."""
    stores, said = stores_of(context)
    try:
        rows = await asyncio.to_thread(O.deletions, stores["profile_memory"], True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("open deletions not read (%s: %s)", type(exc).__name__, exc)
        return 0
    for d in rows:
        await _finish_logged(d, stores, said)
    return len(rows)
