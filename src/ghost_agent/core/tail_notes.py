"""§5BI — the state notes at the end of a prompt stay where they were sent.

The model server resumes only from a state it kept: at the end of each prompt (and at sparse points). The agent
replaced the last message of every prompt (``<system_state_update>``), so no prompt began with the one before it, and
each step read again from the request's first note on; each follow-up question read the whole conversation again.

``GHOST_KEEP_TAIL_NOTES`` (on; ``0`` = the layout of §4RC, byte for byte), under GHOST_STATE_ANCHOR:

* Within a request a note stays in its place, and the next step appends only what changed since; with nothing new it
  appends nothing. A later note says that it replaces the earlier copy.
* Between two questions of a conversation the note of the earlier question's FIRST step stays under that question. The
  steps after it still leave the prompt, so the next question's prompt begins with that first prompt, whose end is a
  state the server kept.

A note never enters the conversation: it is put back at its place, by position and by a print of everything before
it, when the messages of a call are built. What stores, condenses or reads the conversation does not see it. The
notes of a question are carried only in the owner's own conversation (the caller decides) and only in memory.

A note holds what was recalled for it, so nothing that was forgotten may stay in one. ``held`` reads what the stores
hold when a question begins; when anything the last question could see is gone or reads differently, every note of the
conversation is dropped, whoever changed it and however. ``forget_all`` (the forget tool) drops those of every one at once.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("GhostAgent")

KEEP_ENV = "GHOST_KEEP_TAIL_NOTES"
#: a changed clock alone is worth a note only after this long
TIME_ALONE_S = 300.0
#: the request is quoted again once this much text stands after its last quote
REMIND_CHARS = 100_000
#: a new question shows the whole state again (appended, nothing removed) this far after the last whole one
WHOLE_AGAIN_CHARS = 120_000
#: a changed section at least this long goes as its changed lines, when those are under half of it
DIFF_MIN_CHARS = 800
#: conversations whose notes are carried
CARRIED_SESSIONS = 64

# private entries of a note's record of what the model was shown
_ASK, _ASK_AT, _WHOLE_AT, _TIME_AT = "\0ask", "\0ask_at", "\0whole_at", "\0time_at"

WHOLE_AGAIN = "(The whole state again: it replaces every earlier state update in this conversation.)\n"


def keep_on() -> bool:
    return str(os.getenv(KEEP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


# ── what a prompt holds ───────────────────────────────────────────────────── #

def _prints(rows: List[dict]) -> List[str]:
    """``[i]`` = a print (role + content) of the first ``i`` rows, in one pass."""
    h, out = hashlib.sha1(), [""]
    for m in rows:
        try:
            raw = json.dumps([m.get("role"), m.get("content")], sort_keys=True, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001
            raw = repr(m)
        h.update(raw.encode("utf-8", "ignore") + b"\x00")
        out.append(h.copy().hexdigest()[:16])
    return out


def _chars(rows: List[dict]) -> int:
    return sum(len(c) if isinstance(c, str) else len(str(c or "")) for c in (m.get("content") for m in rows))


def _ends_in_alert(rows: List[dict]) -> bool:
    """The newest row is one of the agent's own alerts: a user-role message, which must not be the last thing read
    without the request's name (req 2422eb25: the model answered the alert)."""
    last = rows[-1] if rows else {}
    return last.get("role") == "user" and not str(last.get("content") or "").lstrip().startswith("<tool_response")


def _limits(anchor: dict) -> tuple:
    """(kept characters a new question may start with, … a running request may reach) for this window."""
    room = int(anchor.get("room") or 0)
    return (min(60_000, max(12_000, room // 20)), min(200_000, max(30_000, room * 3 // 20)))


# ── the text of a later note ──────────────────────────────────────────────── #

_COUNTS_RE = re.compile(r"^(?:Tool calls so far: |Ran: |Code edits this request: ).*\n?", re.M)
_FAILURES_RE = re.compile(r"^Last failure \(\d+ so far\)", re.M)


def _facts(task_state: str) -> str:
    """TASK STATE without its counters: the calls themselves stand above it."""
    text = _FAILURES_RE.sub("Last failure", _COUNTS_RE.sub("", task_state or "")).strip()
    return text if "\n" in text else ""          # its title alone says nothing


def _as_change(key: str, old: str, new: str) -> str:
    """A changed section as the model gets it; "" = no line of it changed."""
    from .agent import MOOD_LINE_UPDATED, _first_line, _listing_changes, _section_label, _section_line_changes
    if key == "mood_tone":
        return MOOD_LINE_UPDATED + new
    if len(old) >= DIFF_MIN_CHARS:
        d = _listing_changes(old, new, brief=True) if key.startswith("sandbox_state") else ""
        if not d:
            d = _section_line_changes(old, new, _section_label(key, old), brief=True)
            if not d:
                return ""
        if len(d) < len(new) // 2:
            return d
    a, b = _first_line(old)[:80], _first_line(new)[:80]
    return new if a == b else f'(This replaces "{a}":)\n{new}'


def _changes(shown: dict, sections: Dict[str, str], new_ask: bool) -> tuple:
    """(parts to send, what the model has been shown once they are sent)."""
    from .agent import _section_label
    parts, now = [], dict(shown)
    for k, t in sections.items():
        old = shown.get(k) or ""
        if not t or t == old or k == "time":
            continue
        if k == "task_state" and _facts(t) == _facts(old):
            continue
        d = _as_change(k, old, t) if old else t
        if d:
            parts.append((k, d))
            now[k] = t
    for k, old in shown.items():
        if not k.startswith("\0") and old and not sections.get(k):
            parts.append((k, f'(The earlier "{_section_label(k, old)}" section no longer applies.)'))
            now.pop(k, None)
    clock = sections.get("time") or ""
    if clock and clock != shown.get("time") and (
            new_ask or parts or time.monotonic() - float(shown.get(_TIME_AT) or 0.0) >= TIME_ALONE_S):
        parts.append(("time", clock))
        now["time"], now[_TIME_AT] = clock, time.monotonic()
    if new_ask and any(k.startswith("rc_") and sections.get(k) for k, _d in parts) \
            and not any(k == "request_context" for k, _d in parts):
        parts.insert(0, ("request_context", sections.get("request_context") or ""))   # recalled text needs its heading
    return parts, now


def _in_force(shown: dict, sections: Dict[str, str]) -> str:
    """The names of what a new question's note does not repeat."""
    from .agent import _first_line
    names = [re.split(r": | \(", _first_line(t, k))[0][:60].rstrip(" :") for k, t in sections.items()
             if t and t == shown.get(k) and k not in ("time", "request_context")]
    return f"(Not repeated here, still in force as shown last: {'; '.join(names)}.)\n" if names else ""


def _opening(head: str, added: str, new_ask: bool, remind: bool, same_request: bool = False) -> str:
    quote = f'"{head}"' if head else "the user's most recent message (not this block)"
    if new_ask and same_request:                 # the user wrote while the work ran
        return ("(Automated runtime state — NOT a message from the user; do not comment on it. "
                f"PENDING REQUEST: {quote}.{added} Continue from where the work stands; when the request and those "
                "messages are answered, reply to the user. A section below replaces the earlier one of its kind.)")
    if new_ask:
        return ("(Automated runtime state — NOT a message from the user; do not comment on it. "
                f"PENDING REQUEST: {quote} — the PENDING REQUEST lines of earlier updates are over.{added} "
                + ("Answer the request and those messages." if added else "Answer this one.") + " A section below replaces the earlier one of its kind.)")
    return ("(Automated runtime state — NOT a message from the user; do not comment on it. "
            + (f"The request is still {quote}.{added} " if remind else "")
            + "What stands here replaces the earlier copy; the rest is unchanged. Continue.)")


# ── placing the notes ─────────────────────────────────────────────────────── #

def place(rows: List[dict], sections: Dict[str, str], pending: Any, anchor: dict, whole: str) -> List[dict]:
    """``rows`` with the notes already sent put back in their places, and one more at the end when there is
    something new. ``anchor`` is the request's record (``blocks``: position, print, text, what was shown);
    ``whole``: the full block, for a request with no note that still fits."""
    from .agent import _pending_request_head, _render_volatile_block
    from .queued_messages import added_line
    prints, n = _prints(rows), len(rows)
    token = anchor.setdefault("token", object())
    before = list(anchor.get("blocks") or [])
    kept = []
    for note in before:
        if not (0 < note[0] <= n and prints[note[0]] == note[1]):
            break                                       # the text before it changed: the prompt parts there anyway
        kept.append(note)
    first = not anchor.get("placed")
    if sum(len(b[2]) for b in kept) > _limits(anchor)[0 if first else 1]:
        kept = []
    head, added = _pending_request_head(pending), added_line()
    ask = (token, head, added)
    if not kept:
        text, now = whole, {**sections, _ASK_AT: n, _WHOLE_AT: n, _TIME_AT: time.monotonic()}
        anchor["last"] = "whole (history moved)" if before else "whole"
    else:
        shown = kept[-1][3]
        new_ask = shown.get(_ASK) != ask
        same = (shown.get(_ASK) or (None,))[0] is token
        if new_ask and not same and _chars(rows[int(shown.get(_WHOLE_AT) or 0):]) > WHOLE_AGAIN_CHARS:
            text = _render_volatile_block(WHOLE_AGAIN + "".join(sections.values()), pending)
            now = {**sections, _ASK_AT: n, _WHOLE_AT: n, _TIME_AT: time.monotonic()}
            anchor["last"] = "whole again"
        else:
            parts, now = _changes(shown, sections, new_ask)
            since = rows[int(shown.get(_ASK_AT) or 0):]
            remind = not new_ask and (_chars(since) > REMIND_CHARS or _ends_in_alert(since))
            text = ""
            if parts or new_ask or remind:
                body = "\n".join(d.rstrip("\n") + "\n" for _k, d in parts)
                if new_ask and not same:
                    body += _in_force(shown, sections)
                text = _render_volatile_block(body, opening=_opening(head, added, new_ask, remind, same))
            if new_ask or remind:
                now[_ASK_AT] = n
            anchor["last"] = "changes" if text else "nothing new"
    now[_ASK] = ask
    out = list(rows)
    for i, (pos, _fp, t, _s) in enumerate(kept):
        out.insert(pos + i, {"role": "user", "content": t})
    if text:
        out.append({"role": "user", "content": text})
        kept.append((n, prints[n], text, now))
    anchor["blocks"], anchor["placed"] = kept, True
    anchor["sent_chars"] = len(text)
    anchor["over_chars"] = max(0, sum(len(b[2]) for b in kept) - len(whole))
    return out


# ── from one question to the next ─────────────────────────────────────────── #

_FORGOTTEN = [0]                # raised by a forget: what was carried before it is not shown again


def _digests(rows) -> frozenset:
    """Marks of the rows, not their text: a forgotten fact must not live on here either."""
    return frozenset(hashlib.sha1(repr(r).encode("utf-8", "ignore")).digest()[:10] for r in rows)


def _profile_held(ctx):
    return _digests((cat, key, v) for cat, fields in ctx.profile_memory.load().items()
                    for key, value in (fields.items() if isinstance(fields, dict) else [("", fields)])
                    for v in (value if isinstance(value, (list, tuple)) else [value]))


def _rules_held(ctx):
    from .owner_rules import rules
    return _digests((r.get("n"), r.get("text")) for r in rules(Path(ctx.memory_dir).parent))


def _facts_held(ctx):
    return _digests(ctx.graph_memory.live_edges())


def _memories_held(ctx):
    # documents are held by name; episodes, and skills, push out their own oldest rows
    return _digests(ctx.memory_system.collection.get(
        where={"type": {"$nin": ["document", "document_summary", "episode", "acquired_skill"]}}, include=[])["ids"])


def _documents_held(ctx):
    from ..tools.memory import documents_on_file
    names, readable = documents_on_file(ctx.memory_system)
    return _digests(names) if readable else None


def _scratchpad_held(ctx):
    from ..memory.scratchpad import is_runtime_key
    return _digests((n["namespace"], n["key"], n["value"]) for n in ctx.scratchpad.all_notes()
                    if not is_runtime_key(n["key"], n["namespace"]))


def _projects_held(ctx):
    return _digests(ctx.project_store.titles_and_tasks())


def _diary_held(ctx):
    path = Path(ctx.self_model.autobio.path)
    return path.stat().st_size if path.exists() else 0


#: what a note can hold, and how much of it there is: a set may only gain members, a number may only grow
_HELD = (("profile", "profile_memory", _profile_held), ("rules", "memory_dir", _rules_held),
         ("facts", "graph_memory", _facts_held), ("memories", "memory_system", _memories_held),
         ("documents", "memory_system", _documents_held), ("scratchpad", "scratchpad", _scratchpad_held),
         ("projects", "project_store", _projects_held), ("diary", "self_model", _diary_held),
         ("fact history", "fact_ledger", lambda ctx: ctx.fact_ledger.count()),
         ("earlier work", "experience_memory", lambda ctx: ctx.experience_memory.count()))


def held(context) -> dict:
    """What the stores hold now. A store that cannot be read is None: it may have lost anything. Blocking."""
    out = {}
    for name, attr, read in _HELD:
        if getattr(context, attr, None) is None:
            continue
        try:
            got = read(context)
            out[name] = got if isinstance(got, (frozenset, int)) else None
        except Exception as exc:  # noqa: BLE001
            logger.debug("carried notes: %s not read: %s: %s", name, type(exc).__name__, exc)
            out[name] = None
    return out


def _gone(before: Optional[dict], now: Optional[dict]) -> str:
    """The stores that hold less than before, or something else in its place; "" = everything is still there."""
    if before is None or now is None:
        return "not read"
    def less(a, b):
        return a is None or b is None or not a <= b
    return ", ".join(n for n in before if less(before[n], now.get(n)))


def _store(context) -> "OrderedDict[str, tuple]":
    got = getattr(context, "_carried_notes", None)
    if not isinstance(got, OrderedDict):
        got = context._carried_notes = OrderedDict()
    return got


def carry_in(context, session_id: Any, anchor: Optional[dict], now: Optional[dict]) -> None:
    """A request's record that has placed nothing yet starts with the notes of the conversation's earlier questions.
    ``now``: `held`, read before this request recalled anything."""
    sid = str(session_id or "").strip()
    if not sid or anchor is None or anchor.get("placed") or anchor.get("blocks"):
        return
    anchor["held"] = now
    gen, notes, before = _store(context).get(sid) or (-1, [], None)
    if gen != _FORGOTTEN[0]:
        return
    gone = _gone(before, now)
    if gone:
        logger.info("carried notes dropped: changed or removed since the last question: %s", gone)
        forget(context, sid)
    else:
        anchor["blocks"] = list(notes)


def carry_out(context, session_id: Any, anchor: Optional[dict]) -> None:
    """After a request's FIRST call: its notes up to that one are what the next question's prompt can begin with
    (the later steps leave the prompt with the request)."""
    sid = str(session_id or "").strip()
    if not sid or anchor is None or not anchor.get("placed") or anchor.get("carried"):
        return
    anchor["carried"] = True
    store = _store(context)
    store[sid] = (_FORGOTTEN[0], list(anchor.get("blocks") or []), anchor.get("held"))
    store.move_to_end(sid)
    while len(store) > CARRIED_SESSIONS:
        store.popitem(last=False)


def forget(context, session_id: Any) -> None:
    """The conversation was cleared or deleted."""
    _store(context).pop(str(session_id or "").strip(), None)


def forget_all() -> None:
    """The owner had something forgotten: a note may hold it, also one of a request that runs now."""
    _FORGOTTEN[0] += 1
