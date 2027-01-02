"""§5BA: deleting ONE conversation, and undoing (or making final) the erase of everything.

What failed: an owner asked for one conversation to be removed. The page could do that and the agent could not, so the
model used the only delete it had, `erase_all`. `knowledge_base` gives these as the actions ``delete_conversation``,
``undo_erase_all`` and ``delete_erased_copy``; only the owner's own turn may use them."""
from __future__ import annotations

import asyncio
import time

from .outcome import ToolOutcome

LISTED = 30
_THIS = ("this", "this one", "this conversation", "current")

STAYS = ("What was learned in it stays: facts, profile, and the diary's and the records' lines about its requests. To remove "
         "something of that too, they name the subject and you call forget.")


def _refused():
    from ..utils.logging import request_id_context
    from ..utils.provenance import owner_acts
    from .memory import _confirm_allowed
    if _confirm_allowed({"rid": str(request_id_context.get() or "")}) or not owner_acts():
        return ToolOutcome.rejected("NOT done: only the owner, in their own conversation, can do this.",
                                    reason_code="erase_not_allowed")
    return None


def _row(s: dict) -> str:
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(s["updated_at"]))
    return f"- {s['id']} · {when} · {s['message_count']} messages · {s['title'] or '(no title)'}"


def _find(sessions: list, name: str) -> list:
    """An id, else a whole title, else a part of a title (a title is the start of the first message)."""
    wanted = " ".join(name.removeprefix("session:").split()).casefold()
    for match in (lambda s: s["id"].casefold() == wanted, lambda s: s["title"].casefold() == wanted,
                  lambda s: wanted in s["title"].casefold()):
        hits = [s for s in sessions if match(s)]
        if hits:
            return hits
    return []


async def _forget_after(agent, context, sid: str, rid: str) -> None:
    """The end of the turn that asked writes its notes down (last work, open work, focus); they go once it is over.
    Its messages are not stored at all: the store refuses a request that began before the delete."""
    from ..api.routes import _forget_conversation
    from ..core.turns import get_turn_registry
    turns = get_turn_registry(agent)
    mine = turns.get(rid)
    while mine is not None and turns.get(rid) is mine:
        await asyncio.sleep(0.1)
    await asyncio.to_thread(_forget_conversation, context, sid)
    tail = getattr(agent, "_journal_tail", None)                # its message is queued beside the reply
    if isinstance(tail, asyncio.Future):
        await asyncio.wait({tail}, timeout=60)
    await asyncio.to_thread(_drop_unread, context, sid)         # this request queued its message too


def _drop_unread(context, sid) -> None:
    """§5CG: what of a deleted conversation still waits to be read for notes is not read. (Not on /clear: that starts
    afresh, and what the owner said before it still counts.)"""
    from ..core.agent import _conv_notes_on
    from ..core.request_scope import conversation_key_for_session
    journal = getattr(context, "journal", None)
    if journal is not None and _conv_notes_on():
        journal.drop_conversation([str(sid), conversation_key_for_session(sid)])


async def delete_conversation(agent, which) -> str:
    no = _refused()
    if no is not None:
        return no
    from ..api.routes import _forget_conversation
    from ..core.sessions import get_session_store
    from ..core.turns import get_turn_registry
    from ..utils.logging import conversation_key_context, request_id_context, spawn_bg
    context = getattr(agent, "context", None)
    store = get_session_store(context)
    key = str(conversation_key_context.get() or "")
    current = key.removeprefix("session:")
    name = " ".join(str(which or "").split())
    sessions = await asyncio.to_thread(store.list, 200) if store is not None else []

    def listing(rows):
        return "\n".join(_row(s) + (" · THIS conversation" if s["id"] == current else "") for s in rows[:LISTED]) + (
            f"\n(+{len(rows) - LISTED} older)" if len(rows) > LISTED else "")
    if not name or name.casefold() == "list":
        return ToolOutcome.ok("NOTHING was deleted. Stored conversations, newest first:\n" + (listing(sessions) or "(none)")
                              + "\nTo delete one: delete_conversation with conversation=its id, or 'this'.", world_changed=False)
    if name.casefold() in _THIS:
        if not current:
            return ToolOutcome.failed("NOT deleted: this app keeps the conversation itself and sent no id for it, so there is "
                                      "nothing of it stored here to delete. It is deleted in the app.",
                                      reason_code="conversation_unknown")
        sid, title = current, next((s["title"] for s in sessions if s["id"] == current), "")
    else:
        hits = _find(sessions, name)
        if len(hits) != 1:
            return ToolOutcome.failed(
                f"NOT deleted: {len(hits)} conversations match '{name}'." + "\n" + listing(hits or sessions)
                + "\nCall again with the id the owner means; if that is not clear, show them these.",
                reason_code="conversation_not_found" if not hits else "conversation_several")
        sid, title = hits[0]["id"], hits[0]["title"]
    turns = get_turn_registry(agent)
    if sid != current and turns.in_session(sid):
        return ToolOutcome.failed("NOT deleted: a request is still running in that conversation. It can be deleted once that "
                                  "has ended.", reason_code="conversation_busy")
    try:
        await asyncio.to_thread(_forget_conversation, context, sid)
        gone = await asyncio.to_thread(store.delete, sid) if store is not None else False
        await asyncio.to_thread(_drop_unread, context, sid)
    except Exception as exc:  # noqa: BLE001 — said, never "deleted" over a conversation that is still there
        return ToolOutcome.failed(f"NOT deleted: {type(exc).__name__}: {exc}", reason_code="conversation_delete_failed")
    if sid == current:
        spawn_bg(_forget_after(agent, context, sid, str(request_id_context.get() or "")), name="conversation-delete",
                 service=True)
        what = "DELETED: this conversation" + (f" ('{title}')" if title else "") + (
            ": its messages and the notes on its open work. Your reply is not stored either" if gone else
            ": none of its messages was stored yet, and this request will not be")
        what += (". The page or app the owner is writing in still shows its own copy until they clear it there (/clear) or "
                 "start a new conversation; what it sends back is not stored again. A Slack thread is deleted in Slack.")
    else:
        turns.forget_session(sid)
        what = (f"DELETED: the conversation '{title}' ({sid}), its messages and the notes on its open work. A page that still "
                "has it open shows its own copy until it is closed.")
    return ToolOutcome.ok(f"{what} {STAYS} Daily backups and the log hold older text for some days yet.\n"
                          "Tell the owner this in two or three lines. Nothing else was deleted.", world_changed=True)


def _home(agent):
    from ..core.erase_all import home_of
    return home_of(getattr(getattr(agent, "context", None), "memory_dir", None))


async def undo_erase_all(agent, which) -> str:
    no = _refused()
    if no is not None:
        return no
    from ..core import erase_all as EA
    from ..core import erased_copies as EC
    home = _home(agent)
    name = str(which or "").strip()
    begun = await asyncio.to_thread(EC.unfinished, home) if home is not None else {}
    pick, have = await asyncio.to_thread(EC.choose, home, name) if home is not None else (None, [])
    if not have and not begun:
        return ToolOutcome.failed("NOTHING to undo: no erased data is kept (a copy is kept 7 days, then deleted).",
                                  reason_code="erase_no_copy")
    listed = "\n".join("- " + EC.describe(m) for m in have)
    if begun:
        await asyncio.to_thread(EC.request_restore, home, str(begun.get("copy")))
        now = EA.schedule_restart(getattr(agent, "context", None))
        return ToolOutcome.ok(
            f"ACCEPTED, not done yet. The undo of copy {begun.get('copy')} has begun and is not finished: "
            + ("the agent restarts after this reply and" if now else "at its next start the agent") + " goes on with it. It does not "
            "start over, and no other copy is put back before it has ended. A message with the result follows. Tell the owner "
            "this. Call no other tool.", world_changed=True)
    if pick is None:
        return ToolOutcome.failed(
            (f"NOTHING done: no copy '{name}'." if name else "NOTHING done: there is no erase left to undo. One of the copies below "
             "is put back only when the owner names it (which=<id>).") + f" Kept copies:\n{listed}", reason_code="erase_no_copy")
    await asyncio.to_thread(EC.request_restore, home, pick["id"])
    now = EA.schedule_restart(getattr(agent, "context", None))
    return ToolOutcome.ok(
        "ACCEPTED, not done yet. " + ("As soon as this reply is finished the agent restarts, which takes a minute or two, and puts "
                                      if now else "At its next start the agent puts ")
        + f"this back: {EC.describe(pick)}. New conversations and records are joined with the old ones; what was learned or set "
          "since the erase is kept aside, not deleted. A message with the result follows.\n"
        + (f"All kept copies (which=<id> takes another):\n{listed}\n" if len(have) > 1 else "")
        + "Tell the owner this in a few lines, and do not say that it is already done. Call no other tool.", world_changed=True)


async def delete_erased_copy(agent, quote) -> str:
    no = _refused()
    if no is not None:
        return no
    from ..core import erase_all as EA
    from ..core import erased_copies as EC
    from ..utils.provenance import user_message
    if not EA.quotes_the_owner(quote, user_message()):
        return ToolOutcome.rejected("NOT deleted: 'quote' must be the WHOLE sentence of the owner's CURRENT message that asks for the "
                                    "erased data to be deleted for good.", reason_code="erase_quote_missing")
    home = _home(agent)
    if home is not None and await asyncio.to_thread(EC.unfinished, home):
        return ToolOutcome.failed("NOT deleted: an undo of an erase has begun and is not finished, and part of the data is only in that "
                                  "copy. The agent goes on with the undo at its next start; ask again after that.",
                                  reason_code="erase_undo_unfinished")
    have = await asyncio.to_thread(EC.copies, home) if home is not None else []
    left = await asyncio.to_thread(EC.purge, home, None, True) if home is not None else []
    if left:
        return ToolOutcome.partial(f"PARTIAL: {len(left)} item(s) of the kept copies could not be deleted: {', '.join(left[:5])}. "
                                   "It is tried again every hour.", world_changed=True, reason_code="erase_copy_left")
    return ToolOutcome.ok(f"DELETED for good: {len(have)} kept cop{'y' if len(have) == 1 else 'ies'} of erased data. That cannot be "
                          "undone." if have else "There was no kept copy of erased data: nothing to delete.",
                          world_changed=bool(have))
