"""§4YV: a forget also removes the owner's WORDS, not only the facts made from them.

What failed: `forget` swept the facts, the profile, the graph and the episodes. The diary
(selfhood/autobiographical.jsonl) kept the message itself, and "how are you" and `introspect recall` read it. News that
never became a fact was "nothing stored matches" while the diary held it. A message still waiting in the memory queue
became a fact minutes after the forget, and the diary then wrote down the forget request.

Removed at once: the message a removed fact was made from (a fact carries the time of its turn), one that says nearly
all a removed fact says, and up to five messages that say what the owner named — the name, or every distinct word of
the target. Where only my REPLY says it, only the reply goes. Shown instead, with the call that removes them: more than
five, a name a kept profile value still holds, a target that is a file or document, and messages with only some of the
target's words (review of §4YV: "forget the Postgres handbook" also took what the owner had said about it).

§5BH: the workspace log with its summary, and the record of background work, are cleaned by the same rules. A learned
skill, a scheduled task or a watched file that names it is NAMED: it is something the owner uses, and only they know
whether it goes. In the workspace log and the record of background work a name written with a capital matches only words
with a capital ("Rose" is not "prices rose by 3 %"), and what was removed is quoted: it is gone for good."""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Callable, List, Optional, Tuple

logger = logging.getLogger("GhostAgent")

_SAME_TURN_S = 2.0          # a fact and the diary row of its turn carry the same time (13 of 13 within 0.1 s)
_LONG_TEXT = 300            # over this the words must stand in ONE sentence: a long text holds any two words
_SHOW_KEPT = 3
_DIARY_HEAD = 80            # the diary keeps this much of a message (`SelfModel.capture_turn`); shorter is all of it
_SHOW_GONE = 5              # removed lines quoted in the answer, each cut at _QUOTE characters
_QUOTE = 90
_AT_ONCE = 5                # more messages than this on a word are shown first: "python" is no secret
ALL_SAID = "said"           # knowledge_base(action='forget', target=…, items='said'): the shown messages too


def _at(stamp) -> Optional[float]:
    from ..selfhood.mood import parse_iso_utc
    t = parse_iso_utc(str(stamp or ""))
    return t.timestamp() if t is not None else None


class Matcher:
    """``target``: what the owner named ("" when they picked items by number: only what was removed counts then).
    ``removed``: ``(text, timestamp)`` of the removed facts."""

    def __init__(self, target: str = "", removed=(), profile_memory=None, document: bool = False):
        from . import memory as M
        self._word = M._word_matches
        self.times = [t for t in (_at(ts) for _x, ts in removed) if t is not None]
        self.facts = [w for w in (M._distinct_words(x) for x, _ts in removed) if len(w) >= 3]
        self.name, self.words, self.why_ask = "", set(), ""
        self.unsearched = False      # §5BH: the owner named something, and no word of it can be looked for
        t = str(target or "").strip()
        self._capital = {M._entity_of(w.lower()) for w in re.findall(r"\w[\w.\-]*", t) if w[0].isupper()} - {""}
        if not t or getattr(profile_memory, "_degraded", False) is True:
            return                                     # an unreadable profile protects nobody
        name = M._entity_of(t.lower())
        if M._is_owner_name(profile_memory, name or t):
            return
        self.words = {w for w in M._distinct_words(t) if len(w) >= 3}
        self.unsearched = not self.words
        if len(self.words) == 1:
            self.name = name if len(name) >= 3 else next(iter(self.words))
            if not M._names_an_entity(t):
                self.why_ask = "it is a common word"                 # "birthday", "wife": many things
            elif self._still_in_profile(M, profile_memory, self.name):
                self.why_ask = "the profile still holds that name"
        if document or re.search(r"\w\.\w{1,5}$", t):
            self.why_ask = "it is the name of a file or document, and these are the owner's own messages"

    @staticmethod
    def _still_in_profile(M, profile_memory, name) -> bool:
        """The name stands in a value the forget kept ("Athens" of one removed trip, and of the home)."""
        try:
            data = profile_memory.load() or {} if profile_memory is not None else {}
        except Exception:  # noqa: BLE001
            return True
        return any(M._value_mentions_target(str(x), name) for sub in data.values() if isinstance(sub, dict)
                   for v in sub.values() for x in (v if isinstance(v, list) else [v]) if x not in (None, ""))

    def _hits(self, text: str) -> int:
        from ..memory.request_text import content_words
        have = content_words(text)
        return sum(1 for w in self.words if any(self._word(w, h) for h in have))

    def _parts(self, text) -> List[str]:
        t = str(text or "")
        return [t] if len(t) <= _LONG_TEXT else [p for p in re.split(r"(?<=[.!?;])\s+|\n+", t) if p.strip()]

    def names(self, text) -> bool:
        """``text`` says what the owner named."""
        from . import memory as M
        return any((self.name and M._value_mentions_target(p, self.name))
                   or (len(self.words) >= 2 and self._hits(p) == len(self.words)) for p in self._parts(text))

    def names_as_written(self, text) -> bool:
        """`names`, where a word the owner wrote with a capital counts only with a capital."""
        from . import memory as M

        def other(word) -> str:
            w = word.group()
            low = w[0].islower() and any(self._word(c, h) for c in self._capital for h in M._distinct_words(w) | {w})
            return " " if low else w
        return self.names(re.sub(r"\w+", other, str(text or "")) if self._capital else text)

    def retells(self, text) -> bool:
        """``text`` says nearly all a removed fact says."""
        from . import memory as M
        for part in self._parts(text) if self.facts else ():
            have = M._distinct_words(part)
            for f in self.facts:
                n = sum(1 for w in f if any(self._word(w, h) for h in have))
                if n >= 0.75 * len(f):
                    return True
        return False

    def says(self, text) -> bool:
        return self.names(text) or self.retells(text)

    def same_turn(self, stamp) -> bool:
        t = _at(stamp) if self.times else None
        return t is not None and any(abs(t - x) <= _SAME_TURN_S for x in self.times)

    def partly(self, text) -> bool:
        return len(self.words) >= 2 and any(self._hits(p) for p in self._parts(text))

    def __bool__(self) -> bool:
        return bool(self.times or self.facts or self.name or len(self.words) >= 2)


def _owner_said(exp) -> List[str]:
    """The request as the row holds it: its first words, and the longer quote in the summary."""
    quote = re.match(r'I worked on "(.*)"\. I ', str(exp.summary or ""), re.DOTALL)
    return [str(exp.user_first_words or ""), quote.group(1) if quote else str(exp.summary or "")]


def _a_message(exp) -> bool:
    from ..selfhood.autobiographical import FORGOTTEN_SUMMARY, _template_marker_for
    return (exp.outcome != "boot" and not str(exp.summary).startswith(("[Consolidated]", FORGOTTEN_SUMMARY))
            and not _template_marker_for(exp.user_first_words))


def strip_queue_item(item: dict, says: Callable[[str], bool]) -> Tuple[Optional[dict], bool]:
    """One waiting memory item without the messages ``says`` is true for: ``(item or None, changed)``. A message goes
    with the replies to it; where only a reply says it, only the reply goes (as in the diary). None: the message it
    was queued for (its last one) is one of them."""
    data = item.get("data") if isinstance(item, dict) else None
    if not isinstance(data, dict):
        return item, False
    if says(str(data.get("user") or "")):
        return None, True
    blocks = re.split(r"(?m)^(?=\s*(?:USER|AI|ASSISTANT|SYSTEM|TOOL)\s*:)", str(data.get("text") or ""), flags=re.I)
    turns: List[List[str]] = [[]]
    for b in blocks:
        if re.match(r"\s*USER\s*:", b, re.IGNORECASE):
            turns.append([])
        turns[-1].append(b)
    if len(turns) > 1 and says(turns[-1][0]):
        return None, True
    text = "".join(b for k, t in enumerate(turns) if not (k and says(t[0])) for b in t if not says(b))
    if text == "".join(b for t in turns for b in t):
        return item, False
    return {**item, "data": {**data, "text": text}}, True


#: the note on a graded turn a forget took out of the experience index (`ExperienceMemory.set_excluded`): the
#: index is rebuilt from the turn records at every maintenance, and only a held-out turn is not put back
EXPERIENCE_FORGOTTEN_NOTE = "forgotten"


async def forget_said(m: Matcher, target: str, *, self_model=None, journal=None, session_store=None, scratchpad=None,
                      experience_memory=None, project_store=None, workspace_model=None, activity_log=None, skills=None,
                      tasks: Optional[Callable[[], dict]] = None, session_id: str = "", profile_memory=None,
                      sure: bool = False) -> List[str]:
    """Remove the matching words from the diary, the tone log, the waiting queue, the old diary entries (§5AS F6)
    the graded past turns (§5AS G8), the workspace log and the record of background work (§5BH); report lines for the owner. ``sure``: also what a first forget only showed."""
    out: List[str] = []
    gone_words: List[str] = []      # the first words of the removed diary messages: the tone log holds them too
    if m.unsearched:
        out.append(f"ℹ️ What was SAID about {target!r} was not searched: it is too short, or too common a word, to look "
                   "for. Tell the owner that messages and notes with it are kept.")
    if not m:
        return out
    autobio = getattr(self_model, "autobio", None)
    ask = "" if sure else m.why_ask

    async def _leg(name, fn: Callable):
        try:
            await asyncio.to_thread(fn)
        except Exception as exc:  # noqa: BLE001 — a leg that failed is said, never hidden
            logger.warning("forget: %s not cleaned (%s: %s)", name, type(exc).__name__, exc)
            out.append(f"⚠️ {name}: could not be cleaned ({type(exc).__name__}) — run the forget again.")

    def _shown(texts) -> str:
        from ..core.agent import _holds_hidden_value
        return "; ".join(f'"{k}"' for k in [k for k in dict.fromkeys(texts)
                                            if k and not _holds_hidden_value(profile_memory, k)][-_SHOW_KEPT:])

    def _count():
        nonlocal ask
        named = [e for e in autobio.iter_experiences() if _a_message(e) and any(map(m.names, _owner_said(e)))
                 and not m.same_turn(e.timestamp) and not any(map(m.retells, _owner_said(e)))]
        if not sure and not ask and len(named) > _AT_ONCE:
            ask = f"more than {_AT_ONCE} name it"
        mine = [e for e in autobio.iter_experiences() if ask and _a_message(e) and e not in named
                and m.names(e.answer_gist) and not m.same_turn(e.timestamp)]
        if ask and (named or mine):
            what = [f"{len(named)} message(s) of the owner"] * bool(named) + [f"{len(mine)} of my replies"] * bool(mine)
            shown = f" The messages: {_shown(e.user_first_words for e in named)}." if named else ""
            out.append(f"ℹ️ Diary: {' and '.join(what)} name {target!r} — kept: {ask}.{shown} Only if the owner meant "
                       f"what was SAID about it: knowledge_base(action='forget', target={target!r}, "
                       f"items='{ALL_SAID}').")

    def _gone(text) -> bool:
        return m.retells(text) or (not ask and m.names(text))

    named_here = m.names if sure else m.names_as_written

    def _quoted(texts) -> str:
        """The removed lines, shortened: they cannot be brought back, so the owner sees what went."""
        from ..core.agent import _holds_hidden_value
        lines = [" ".join(t.split()) for t in dict.fromkeys(texts) if t.strip() and not _holds_hidden_value(profile_memory, t)]
        cut = "; ".join(f'"{ln if len(ln) <= _QUOTE else ln[:_QUOTE - 1] + "…"}"' for ln in lines[:_SHOW_GONE])
        more = len(lines) - _SHOW_GONE
        return (f" Tell the owner what went: {cut}{f' and {more} more' if more > 0 else ''}." if lines else "")

    def _small(n: int, where: str) -> None:
        if n:
            out.append(f"ℹ️ {where}: {n} entr{'y has' if n == 1 else 'ies have'} {target!r} only in small letters — kept, it "
                       f"may be the ordinary word.{_how()}")

    def _own_ask(named: int) -> str:
        """§5AS r2 (F2-m4): the "too many" rule of the diary, for a store with its own count. The diary may hold
        two messages on a word and the graded turns forty ("forget python" took 40 of 41, for good)."""
        return ask or ("" if sure or named <= _AT_ONCE else f"more than {_AT_ONCE} name it")

    def _how() -> str:
        return (f" Only if the owner meant what was SAID about it: knowledge_base(action='forget', "
                f"target={target!r}, items='{ALL_SAID}').")

    def _queue():
        n = journal.edit_pending(lambda it: strip_queue_item(it, _gone))
        if n:
            out.append(f"✅ Waiting to be remembered: removed it from {n} message(s) not yet processed.")

    def _diary():
        def which(e):
            if m.same_turn(e.timestamp) or any(map(_gone, _owner_said(e))):
                return "all"
            return "reply" if _gone(e.answer_gist) else ""
        rows, replies, words = autobio.forget_rows(which)
        gone_words.extend(words)
        if rows:
            out.append(f"✅ Diary: removed the words of {rows} message(s), each as a whole.")
        if replies:
            out.append(f"✅ Diary: removed {replies} repl{'y' if replies == 1 else 'ies'} of mine that named it.")
        part = [e.user_first_words for e in autobio.iter_experiences() if _a_message(e)
                and m.partly(e.user_first_words) and not any(map(m.names, _owner_said(e)))]
        if part:
            out.append(f"ℹ️ Diary: {len(part)} message(s) name only a part of {target!r} — kept: {_shown(part)}. If the "
                       "owner meant these too, run forget again with the word they share.")

    def _tone():
        from ..selfhood.sentiment import forget_texts, prepare_text

        def norm(x):
            return " ".join(prepare_text(str(x)).split())
        whole = {norm(w) for w in gone_words if len(w) < _DIARY_HEAD} - {""}
        cut = tuple(norm(w)[:_DIARY_HEAD - 20] for w in gone_words if len(w) >= _DIARY_HEAD and norm(w))
        forget_texts(autobio.root, lambda t: _gone(t) or norm(t) in whole or bool(cut and norm(t).startswith(cut)))

    def _narrative():
        # §5AS (F6): the old first-person diary (selfhood/narrative.py) is written from the messages. It is no
        # longer rewritten (§4UP), its last entry stays on disk and `introspect` shows it; nothing reached it
        why = _own_ask(narrative.count(m.names))
        n_last, n_old = narrative.forget(lambda text: m.retells(text) or (not why and m.names(text)))
        if n_last or n_old:
            what = (["its last entry"] * bool(n_last)
                    + [f"{n_old} earlier entr{'y' if n_old == 1 else 'ies'}"] * bool(n_old))
            out.append(f"✅ Old diary entries: removed {' and '.join(what)} that named it, each as a whole.")
        kept = narrative.count(m.names) if why else 0
        if kept:
            out.append(f"ℹ️ Old diary entries: {kept} name {target!r} — kept: {why}.{_how()}")

    def _experience():
        # §5AS (G8): the index of graded past turns keeps 500 characters of the request and 220 of the answer,
        # and shows them in a prompt for a similar request. Rows go through the store's own hold-out list:
        # the index is rebuilt from the turn records, and a row only deleted would be back at the next rebuild
        def any_field(says, r) -> bool:
            return any(map(says, (r.get("request"), r.get("answer"), r.get("reason"))))
        why = _own_ask(sum(any_field(m.names, r) for r in experience_memory._rows()))
        rows = [r for r in experience_memory._rows()
                if any_field(lambda text: m.retells(text) or (not why and m.names(text)), r)]
        if rows:
            experience_memory.set_excluded([r["tid"] for r in rows], note=EXPERIENCE_FORGOTTEN_NOTE)
            out.append(f"✅ Graded past turns: removed {len(rows)} that named it from the experience index.")
        kept = [r for r in experience_memory._rows() if why and any_field(m.names, r)]
        if kept:
            out.append(f"ℹ️ Graded past turns: {len(kept)} name {target!r} — kept: {why}.{_how()}")

    def _workspace():
        # §5BH: its lines came back in a later project prompt, and its summary and changelog are made from them
        from ..workspace.schema import event_texts
        log = workspace_model.activity

        def named(ev) -> bool:
            return any(map(named_here, event_texts(ev)))
        why = _own_ask(sum(1 for ev in log.iter_events() if named(ev)))

        def says(text) -> bool:
            return m.retells(text) or (not why and named_here(text))
        gone: List[str] = []

        def goes(ev) -> bool:
            if not ((ev.kind == "task_outcome" and m.same_turn(ev.timestamp)) or any(map(says, event_texts(ev)))):
                return False
            gone.append(str(ev.summary or ev.kind))
            return True
        n = log.forget(goes)
        summary = workspace_model.narrative.forget(says)
        for path in workspace_model.root.glob("CHANGELOG*.md"):
            lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
            left = [ln for ln in lines if not says(ln)]
            if len(left) != len(lines):
                if not n:                       # else they are the same entries
                    gone.extend(ln for ln in lines if says(ln))
                tmp = path.with_suffix(".md.tmp")
                tmp.write_text("\n".join(left), encoding="utf-8")
                tmp.replace(path)
        if n or summary or gone:
            out.append("✅ Workspace log: removed " + " and ".join(
                [f"{n} entr{'y' if n == 1 else 'ies'}"] * bool(n)
                + [f"{len(gone)} line(s) of its changelog"] * bool(gone and not n) + ["its summary (a new one is written later)"] * summary)
                + f" that named it.{_quoted(gone)}")
        if not why:
            _small(sum(1 for ev in log.iter_events() if any(map(m.names, event_texts(ev)))), "Workspace log")
        kept = sum(1 for ev in log.iter_events() if named(ev)) if why else 0
        if kept:
            out.append(f"ℹ️ Workspace log: {kept} entr{'y names' if kept == 1 else 'ies name'} {target!r} — kept: {why}.{_how()}")
        files = [t.path for t in workspace_model.state.tracked_files() if m.names(f"{t.path} {t.label}")]
        if files:
            out.append(f"ℹ️ Watched files: {len(files)} name{'s' if len(files) == 1 else ''} it — still watched: "
                       f"{', '.join(map(workspace_model.display_path, files[:5]))} (workspace_track action='untrack' "
                       f"stops it).")

    def _background():
        why = _own_ask(activity_log.count(named_here))
        gone = activity_log.forget(lambda text: m.retells(text) or (not why and named_here(text)))
        n = len(gone)
        if n:
            out.append(f"✅ Record of background work: removed the words of {n} entr{'y' if n == 1 else 'ies'} that named it.{_quoted(gone)}")
        if not why:
            _small(activity_log.count(m.names), "Record of background work")
        kept = activity_log.count(named_here) if why else 0
        if kept:
            out.append(f"ℹ️ Record of background work: {kept} entr{'y names' if kept == 1 else 'ies name'} {target!r} — "
                       f"kept: {why}.{_how()}")

    def _skills():
        found = [name for name, info in skills.get_all_skills().items()
                 if m.names(f"{name.replace('_', ' ')}. {info.get('description') or ''}")
                 or any(m.names(ln) for ln in skills._code_of(name).split("\n"))]
        if found:
            out.append(f"ℹ️ NOT deleted, tell the owner: {len(found)} skill(s) name it: {', '.join(found[:10])}. "
                       "manage_skills action='delete' removes one.")

    def _tasks():
        found = [str(rec.get("task_name") or job) for job, rec in (tasks() or {}).items() if isinstance(rec, dict)
                 and any(m.names(str(rec.get(k) or "")) for k in ("task_name", "prompt", "check_command"))]
        if found:
            out.append(f"ℹ️ NOT deleted, tell the owner: {len(found)} scheduled task(s) name it and keep running: "
                       f"{', '.join(map(repr, found[:10]))}. manage_tasks action='stop' ends one.")

    def _notes():
        from ..memory.scratchpad import Scratchpad, is_internal_key, is_runtime_key
        pad = scratchpad if isinstance(scratchpad, Scratchpad) else None
        keys = [k for k, v in scratchpad.export_state().items()          # (a `get` would renew its lifetime)
                if not is_internal_key(k) and m.says(f"{k} {v.get('value')}") and not (pad and pad.is_foreign(k))]
        if keys:
            out.append(f"ℹ️ Scratchpad: {len(keys)} note(s) of mine name it — kept: {', '.join(map(repr, keys[:5]))}. "
                       "The scratchpad tool deletes them.")
        if pad is None:
            return
        # §5AT r3 (R3-N3): the notes that are not in view here — behind another scope's note of the same key, not
        # fitting in a full pad, or stored with a project the pad is not on — named with the place they live in:
        # the scratchpad tool deletes a note only there
        notes = pad.all_notes()
        away = [(n["key"], n["value"], n["namespace"]) for n in notes if n["hidden"] or pad.is_foreign(n["key"])]
        titles = {}
        try:
            for p in project_store.list_projects() if project_store is not None else ():
                titles[p["id"]] = p["title"]
                if not pad.is_loaded(p["id"]):
                    from .projects import _stored_notes
                    held = {n["key"] for n in notes if n["namespace"] == p["id"]}
                    away += [(k, v, p["id"]) for k, v in _stored_notes(project_store, p["id"]).items() if k not in held]
        finally:                                    # a store that cannot be read: what the pad holds is still named
            away = [f"{k!r} ({f'project {titles.get(ns, ns)!r}' if ns else 'free chat'})" for k, v, ns in away
                    if not is_runtime_key(k, ns) and m.says(f"{k} {v}")]
            if away:
                more = f" and {len(away) - 10} more" if len(away) > 10 else ""
                out.append(f"ℹ️ Scratchpad: {len(away)} note(s) that are not in view here name it — kept: "
                           f"{', '.join(away[:10])}{more}. To delete one, go where it lives (manage_projects "
                           "action='exit' for free chat, action='switch' for a project), then delete it by its key "
                           "with the scratchpad tool.")

    def _talks():
        if not any(len(w) > 3 for w in m.words):
            out.append("ℹ️ Past conversations: not searched (the name is too short for the search).")
            return
        hits = {h.get("session_id") for h in session_store.search_messages(target, 50, exclude_session_id=session_id)
                if m.says(h.get("text"))}
        if hits:
            out.append(f"ℹ️ NOT forgotten, tell the owner: {len(hits)} past conversation(s) still hold it, and `recall` "
                       "can find it there until the conversation is deleted.")

    if autobio is not None:
        await _leg("Diary count", _count)
    if journal is not None and hasattr(journal, "edit_pending"):
        await _leg("Waiting messages", _queue)
    if autobio is not None:
        await _leg("Diary", _diary)
        await _leg("Tone log", _tone)
    from ..core.agent import _holds_hidden_value
    from ..selfhood.state import forget_mood_notes
    await _leg("Mood journal", lambda: out.extend(forget_mood_notes(      # §5BH
        self_model, m, target, ask=ask, sure=sure, at_once=_AT_ONCE, how=_how(),
        secret=lambda note: _holds_hidden_value(profile_memory, note))))
    narrative = getattr(self_model, "narrative", None)
    if narrative is not None and hasattr(narrative, "forget"):
        await _leg("Old diary entries", _narrative)
    if experience_memory is not None and hasattr(experience_memory, "set_excluded"):
        await _leg("Graded past turns", _experience)
    if getattr(workspace_model, "activity", None) is not None:
        await _leg("Workspace log", _workspace)
    if hasattr(activity_log, "forget"):
        await _leg("Record of background work", _background)
    if target and hasattr(skills, "get_all_skills"):
        await _leg("Skills", _skills)
    if target and callable(tasks):
        await _leg("Scheduled tasks", _tasks)
    if target and hasattr(scratchpad, "export_state"):
        await _leg("Scratchpad", _notes)
    if target and hasattr(session_store, "search_messages"):
        await _leg("Past conversations", _talks)
        if any(ln.startswith("✅") for ln in out):
            out.append("ℹ️ This conversation keeps what was said in it until it is cleared or deleted.")
    return out
