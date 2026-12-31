"""Durable server-side conversations (2026-07-11).

Before this, conversation history was entirely CLIENT-carried: the web UI's
``localStorage``, a Slack thread, or a manual ``workspace/save`` zip. Switch
device or clear the cache and the conversation was gone — and each client
held a *different* fragment of history, so a conversation started in Slack
could not be continued in the web UI. Ironic, given cross-session MEMORY is
this agent's proven strength (Track B: 98% recall vs 0% control): the memory
substrate persisted while the conversations themselves did not.

A session is one JSON file under ``$GHOST_HOME/system/sessions/``:
``{id, title, created_at, updated_at, messages: [...]}``. Sessions live
entirely in the API layer — the route merges the stored history into the
request before ``handle_chat`` and appends the turn afterwards — so the
agent's turn logic is untouched by this feature.

Fail-safe by contract: every method degrades (returns None / [] / False)
rather than raising into a request.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("GhostAgent")

MAX_SESSIONS = 200          # oldest-updated evicted past this
BURIED_NAME = "deleted.jsonl"       # beside the session files: fingerprints, see `SessionStore._bury`
#: probes' sessions, counted apart from the owner's (see `_evict`)
MAX_PROBE_SESSIONS = 20
#: how long a created session with no message yet is kept like any other (see `_evict`)
EMPTY_SESSION_GRACE_S = 600.0
#: the store keeps more than any client sends back (the dashboard: its last 400) and more than a prompt
#: shows (`PROMPT_MAX_MESSAGES`), so what a prompt starts with is decided in one place, `prompt_window`
MAX_MESSAGES_PER_SESSION = 600
#: the most conversation messages one prompt shows
PROMPT_MAX_MESSAGES = 500
#: §5AU (B-2): past a limit, old messages go this many at a time. What failed: they went one exchange at a
#: time, so the first message of the prompt was another one on every turn, and the model server re-read the
#: whole conversation for each new message
HISTORY_BLOCK = 100
MAX_TITLE_CHARS = 80
# ⚠ `\Z`, not `$`: Python's `$` also matches immediately BEFORE a trailing
# newline, so `"web-x\n"` passed this guard while the interface's
# `re.fullmatch` rejected it — the store wrote `web-x\n.json`, which the UI
# could neither open nor delete (R2 lens C).
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}\Z")


def _clean_kind(kind) -> str:
    return "probe" if str(kind or "") == "probe" else ""


def valid_session_id(session_id) -> bool:
    """Is this an id the store keeps a session under?"""
    return isinstance(session_id, str) and bool(_ID_RE.match(session_id))


def _warn_unpersistable(session_id) -> None:
    """An id the charset guard rejects means the session is NOT durable —
    every turn in it is dropped on the floor. That was silent on BOTH early
    returns, so a client minting a slightly-wrong id (the interface's proxy
    guard used to allow dots and 128 chars, this one does not) looked like it
    was persisting and never was (review R1 M10). The operator watches the
    live stream: data loss belongs there."""
    logger.warning(
        "session NOT persisted: id %r fails the id charset (%s) — this "
        "conversation is not durable", session_id, _ID_RE.pattern)
_ROLES = ("system", "user", "assistant", "tool", "function")

# Search stopwords for the hydration tier (mirrors core.bus._STOPWORDS —
# high-frequency chat words that would make every conversation "match").
_SEARCH_STOPWORDS = {
    "this", "that", "what", "with", "from", "your", "have", "they", "will",
    "would", "could", "should", "just", "about", "like", "when", "then",
    "there", "their", "them", "some", "make", "please", "know", "want",
    "need", "tell", "give", "show",
}


def _now() -> float:
    return time.time()


@dataclass
class Session:
    id: str
    title: str = ""
    created_at: float = field(default_factory=_now)
    updated_at: float = field(default_factory=_now)
    messages: List[dict] = field(default_factory=list)
    #: "" = the owner's; "probe" = made by a probe request (§5AO): kept out of the
    #: owner's list and out of recall, and the only sessions a probe may use
    kind: str = ""

    def summary(self) -> dict:
        """List-view shape — no message bodies (a session list must stay
        cheap even with 200 sessions of 600 messages)."""
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "message_count": len(self.messages),
            **({"kind": self.kind} if self.kind else {}),
        }

    def to_dict(self, times: bool = False) -> dict:
        """What a client gets; ``times``: the file's own copy, with the time of each message (`AT_KEY`)."""
        d = self.summary()
        d["messages"] = self.messages if times else _without(self.messages, (AT_KEY, STOPPED_KEY))
        return d


def _clean_messages(messages) -> List[dict]:
    """Keep only well-shaped chat messages. A malformed entry is dropped
    rather than persisted — a corrupt session file would otherwise poison
    every future turn that loads it."""
    out: List[dict] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in _ROLES:
            continue
        content = m.get("content")
        if not isinstance(content, (str, list)) and content is not None:
            continue
        keep = {"role": role, "content": content}
        # Preserve tool-call plumbing so a resumed conversation's tool
        # pairing stays intact.
        for k in ("tool_calls", "tool_call_id", "name"):
            if k in m:
                keep[k] = m[k]
        # §4KP: where the stream prefix (prior text, a rule's outcome line) ends
        # in a streamed reply — a CLIENT key: re-renders cut leaked reasoning
        # only after it. Never sent to the model (`model_messages`).
        _pl = m.get(PREFIX_LEN_KEY)
        if role == "assistant" and type(_pl) is int and 0 < _pl <= utf16_len(content if isinstance(content, str) else ""):
            keep[PREFIX_LEN_KEY] = _pl
        _at = m.get(AT_KEY)
        if type(_at) in (int, float) and _at > 0:
            keep[AT_KEY] = _at
        if role == "user" and m.get(STOPPED_KEY) is True:
            keep[STOPPED_KEY] = True
        out.append(keep)
    return out


PREFIX_LEN_KEY = "prefixLen"
#: §5BL: when a message was said (epoch seconds), in the stored file only: never sent to the model or to a client,
#: never taken from one. Messages stored before 2026-12-30 have none.
AT_KEY = "at"
#: §5CA: on a request that was stopped before it had an answer. Like the time: in the stored file only.
STOPPED_KEY = "stopped"


def utf16_len(text: str) -> int:
    """Length in UTF-16 code units — the unit a JS string index counts (an
    emoji outside the BMP is 2 there, 1 in Python). `prefixLen` is consumed
    by the web client, so it is stored in these units."""
    return len(text.encode("utf-16-le")) // 2


def model_messages(messages) -> List[dict]:
    """§4KP: the stored conversation as the model sees it — the store's and the
    clients' own keys removed. Messages without one are returned as the same objects."""
    return _without(messages, (PREFIX_LEN_KEY, AT_KEY, STOPPED_KEY))


def without_times(messages) -> List[dict]:
    """What a client sent, without a time or a stop of its own."""
    return _without(messages, (AT_KEY, STOPPED_KEY))


def _without(messages, keys: tuple) -> List[dict]:
    return [({k: v for k, v in m.items() if k not in keys}
             if isinstance(m, dict) and any(k in m for k in keys) else m)
            for m in (messages or [])]


def derive_title(messages) -> str:
    """First user message, collapsed — the session's human label."""
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):  # multimodal: take the text parts
                c = " ".join(str(p.get("text", "")) for p in c
                             if isinstance(p, dict))
            text = " ".join(str(c or "").split())
            if text:
                return text[:MAX_TITLE_CHARS]
    return "New conversation"


#: §5BL: a pause this long is named to the model
PAUSE_S = 6 * 3600.0
#: §5CA: so many stopped requests are named, the newest
STOPPED_NAMED = 5


def pause_note(messages, now: Optional[float] = None) -> str:
    """§5BL: one line about the last long pause before a message of the user, "" without one. Nothing told the model
    that the "89 euros right now" above the question was three days old. Only from known times (`AT_KEY`); the newest
    message, not stored yet, is said now. ``messages``: the merged conversation, before `model_messages`."""
    rows = [m for m in (messages or []) if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    if not rows or rows[-1].get("role") != "user":
        return ""
    now = _now() if now is None else now
    pause_i, pause_at, last_i, last_at = -1, 0.0, -1, 0.0          # last: the newest row with a known time
    for i, m in enumerate(rows):
        at = now if i == len(rows) - 1 else m.get(AT_KEY)      # an unanswered question sent again is asked now
        if not at:
            continue
        if last_at and m["role"] == "user" and at - last_at >= PAUSE_S:
            pause_i, pause_at = last_i, last_at
        last_i, last_at = i, at
    if not pause_at:
        return ""
    said = time.strftime("%Y-%m-%d %H:%M", time.localtime(pause_at))
    nxt = next(i for i in range(pause_i + 1, len(rows)) if rows[i]["role"] == "user")
    if nxt == len(rows) - 1:
        what = f"The previous message in this conversation is from {said}."
    else:
        words = " ".join(re.findall(r"[^\W_]+", _content_words(rows[nxt].get("content")))[:6])
        what = (f"The messages of this conversation before the user's \"{words}…\" are from {said} or earlier."
                if words else f"The older messages of this conversation are from {said} or earlier.")
    return (f"{what} Prices, versions, schedules and news stated up to then may have changed: look them up again "
            "before you repeat them.\n\n")


def stopped_note(messages) -> str:
    """§5CA: which earlier requests were stopped before an answer, "" without one. They stand in the history as open
    questions, and "what will the weather be" got an answer to all three. Only a request another one follows, and
    not one that was sent again later. The line stays when the user came back to it ("go on"): a section that goes is
    announced as no longer in force. ``messages``: as for `pause_note`."""
    rows = [m for m in (messages or []) if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    said = [_plain_words(m.get("content")) if m["role"] == "user" else "" for m in rows]

    def _again(i: int) -> bool:         # also with another full stop, or a long one with its end corrected
        return any(w == said[i] or (len(said[i]) > 80 and w.startswith(said[i][:80])) for w in said[i + 1:])
    heads = [" ".join(_content_words(m.get("content")).split()) for i, m in enumerate(rows[:-1])
             if m.get(STOPPED_KEY) is True and rows[i + 1]["role"] == "user" and not _again(i)]
    heads = [h for h in heads if h][-STOPPED_NAMED:]
    if not heads:
        return ""
    named = ", ".join('"' + (h[:80] + "…" if len(h) > 80 else h).replace('"', "'") + '"' for h in heads)
    # (measured on the recorded request, §5CA: the stopped ones were worked on in 0 of 26; "that is over ... unless a later
    # message came back to it" gave 2 of 24, no line 6 of 30. Change the words only with a new measurement.)
    return (f"STOPPED EARLIER, before you answered: {named}. The user cancelled that: no answer, no tool call and no word "
            "about it, unless the user took it up again after the stop.\n\n")


def history_notes(messages, now: Optional[float] = None) -> str:
    """What the model is told about the conversation above the request."""
    return pause_note(messages, now) + stopped_note(messages)


def _plain_words(content) -> str:
    return " ".join(re.findall(r"\w+", _content_words(content).casefold()))


def _content_words(content) -> str:
    """The words of a message's content, also of one made of parts."""
    if isinstance(content, list):
        return " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return str(content or "")


def _coerce_messages(seq) -> List[dict]:
    """Keep only dict-shaped messages. The module contract is "never raises
    into a request", and `merge_history_detail` broke it: a str/None entry
    (or a str passed where a list belongs) died on `.get` with an
    AttributeError. The only live caller validates shape first, so this was
    a latent fail-open rather than an outage — the kind that surfaces the
    day a second caller appears (R2 lens C)."""
    if isinstance(seq, dict) or isinstance(seq, str):
        return []
    try:
        return [m for m in (seq or []) if isinstance(m, dict)]
    except TypeError:
        return []


def _msg_key(m) -> tuple:
    return (m.get("role"), str(m.get("content") or ""))


def _fingerprint(m) -> str:
    return hashlib.sha256(repr(_msg_key(m)).encode("utf-8", "replace")).hexdigest()[:32]


BURIED_BEFORE = 8       # how many requests before the last one a delete notes: a page may be that far behind


def _exchanges(messages) -> List[tuple]:
    """``[(index of a request, fingerprint of it WITH its reply)]``, "" without a reply. The reply is part of it because
    an owner who clears a conversation often asks the same again: that is a new exchange, with a reply of its own."""
    out, at, reply = [], None, None
    for i, m in enumerate([*messages, {"role": "user"}]):
        role = m.get("role") if isinstance(m, dict) else None
        if role == "user":
            if at is not None:
                out.append((at, _fingerprint({"role": "exchange", "content": _fingerprint(messages[at]) + _fingerprint(reply)})
                            if reply else ""))
            at, reply = i, None
        elif role == "assistant":
            reply = m
    return out


def _lcs_match(stored: List[dict], incoming: List[dict]) -> List[tuple]:
    """Longest common subsequence of (role, content) keys, as index pairs.

    THE alignment primitive, and the reason this module was rewritten
    (§4BU C1). The previous design asked "do stored and incoming differ by
    at most ONE message?" — a fixed tolerance. Every aborted turn leaves the
    client holding a partial reply where the server holds the full one, i.e.
    one substitution, PERMANENTLY. Two aborts in a session therefore
    exceeded the tolerance, fat detection failed, and the whole conversation
    was concatenated — reproduced end to end: stored 6 → merged 13 with 4
    duplicated messages, and the corruption never healed.

    An LCS makes the decision count-INDEPENDENT: what matters is how much of
    the conversation two views share, not how many edits separate them.
    O(n·m) on lists bounded by MAX_MESSAGES_PER_SESSION, and both sides are
    small (≤600), so this is microseconds.
    """
    n, m = len(stored), len(incoming)
    if not n or not m:
        return []
    # Row-wise DP; keep only two rows (the traceback is rebuilt from choices).
    # For the sizes involved a full table is fine and much simpler to read.
    # Hoist the keys: `_msg_key` stringifies `content`, and for LIST content
    # (multimodal parts) that re-serialises the whole payload on every cell —
    # measured 4.5s for a 160x160 merge, 59ms with the keys precomputed.
    skeys = [_msg_key(x) for x in stored]
    ikeys = [_msg_key(x) for x in incoming]
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        ki = skeys[i]
        row, nxt = table[i], table[i + 1]
        for j in range(m - 1, -1, -1):
            row[j] = (nxt[j + 1] + 1 if ki == ikeys[j]
                      else max(nxt[j], row[j + 1]))
    pairs: List[tuple] = []
    i = j = 0
    while i < n and j < m:
        if skeys[i] == ikeys[j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def rows_to_drop(count: int, cap: int, block: int) -> int:
    """How many of the oldest ``count`` rows go so that at most ``cap`` stay: whole blocks only, so the
    number (and with it the first row kept) stands still for ``block`` more rows."""
    over = int(count) - int(cap)
    return 0 if over <= 0 else -(-over // max(1, block)) * max(1, block)


def prompt_window(messages: List[dict], cap: int = PROMPT_MAX_MESSAGES,
                  block: int = HISTORY_BLOCK) -> Tuple[List[dict], int]:
    """``(the messages one prompt shows, how many older ones it leaves out)`` (§5AU B-2, B-7). System messages
    always stay. The first conversation message kept is a user's: an answer whose question is gone is no start.
    The newest user message is always kept."""
    rest = [m for m in messages if m.get("role") != "system"]
    drop = rows_to_drop(len(rest), cap, block)
    if not drop:
        return messages, 0
    users = [i for i, m in enumerate(rest) if m.get("role") == "user"]
    if users:
        drop = next((i for i in users if i >= drop), users[-1])
    return [m for m in messages if m.get("role") == "system"] + rest[drop:], drop


def merge_history(stored: List[dict], incoming: List[dict]) -> List[dict]:
    """Build the message list for a turn. See `merge_history_detail`."""
    return merge_history_detail(stored, incoming)[0]


def merge_history_detail(stored: List[dict],
                         incoming: List[dict]) -> Tuple[List[dict], List[dict]]:
    """``(merged, new_tail)`` — the prompt for this turn, and the messages
    this turn genuinely ADDS to the durable store.

    ONE RULE: **stored, plus whatever of incoming is not already accounted
    for.** No client style is inferred, nothing is replaced, and there is no
    tolerance threshold anywhere.

    That is the point. The previous design classified the client — thin /
    fat / diverged / stale — and acted differently for each, with the
    classifier tuned by counts and ratios. Every threshold was a place to be
    wrong, and it was: a tolerance of ONE diverged message meant the SECOND
    aborted stream in a session made fat detection fail, and the whole
    conversation was concatenated every turn from then on (reproduced:
    stored 6 -> merged 13, 4 messages duplicated, permanent). Working
    through the classifier's cases produced three more bugs (a stale tab
    missing MIDDLE messages had them deleted; a two-message conversation
    with one abort stopped aligning; a stale tab whose only reply diverged
    duplicated its whole prefix). The lesson is the shape, not the
    individual bugs: an ambiguous intent inferred from content does not
    become reliable by adding thresholds.

    Appending only the unmatched tail needs no classifier and gives the two
    invariants that matter, by construction:

      * **nothing is dropped** — stored is always a prefix of the result, so
        no divergence shape can delete durable history;
      * **nothing is duplicated** — only messages after the last aligned
        position are appended, so a replay of the whole conversation adds
        exactly its new tail. Growth is linear in turns.

    Assistant and duplicate-system messages are stripped from the tail:
    assistant turns originate server-side (an aborted stream's partial stub
    is the usual imposter, and the real reply is appended by `append_turn`),
    and a thin client re-sends its system prompt every turn, which used to
    grow an unbounded run of duplicates.

    Two accepted consequences, both the safe side of an ambiguity the
    protocol cannot resolve (there are no message ids or sequence numbers):

    1. A diverged client's copy never replaces the server's, so the store
       keeps the FULL reply of an aborted turn rather than the partial one
       the user saw. That is information kept, not lost.
    2. When the user retypes a message verbatim ("ok", "continue") it is
       appended even though identical text is already stored — because the
       alternative is dropping a genuinely new message, which loses the turn
       entirely. Under multi-tab interleaving this can leave one duplicated
       short message in history; harmless, and strictly better than the turn
       vanishing.
    """
    stored = _coerce_messages(stored)
    incoming = _coerce_messages(incoming)
    if not stored:
        return list(incoming), list(incoming)
    if not incoming:
        return stored, []

    pairs = _lcs_match(stored, incoming)

    # THE LAST MESSAGE OF A REPLAY IS NEVER "ALREADY STORED" when it is a
    # user message AND stored continues past the match. The operator retypes
    # short replies, and a greedy alignment matched the newly typed one
    # against an identical older message and consumed it: the model answered
    # the PREVIOUS turn and nothing was persisted. Requiring that stored
    # continue past the match keeps a plain fat replay (whose trailing
    # message really is the stored one) aligned.
    if (pairs and pairs[-1][1] == len(incoming) - 1
            and incoming[-1].get("role") == "user"
            and pairs[-1][0] < len(stored) - 1):
        # ⚠ Keep the ALIGNMENT for the lead/extras split even though this
        # pair is no longer treated as "already stored". Dropping it from
        # `pairs` outright made `first_j` fall back to len(incoming), which
        # collapsed the whole client prefix — including cap-EVICTED messages
        # — into `extras`, i.e. straight into the durable file, undoing the
        # eviction the lead mechanism exists to respect (R2 lens C).
        aligned = pairs
        pairs = pairs[:-1]
    else:
        aligned = pairs

    first_j = aligned[0][1] if aligned else len(incoming)
    if pairs:
        last_j = pairs[-1][1]
    elif aligned:
        # M5 consumed the ONLY pair. `extras` must start AT the message it
        # un-matched (so the retyped turn is genuinely new) and no earlier —
        # falling back to -1 swept the client's cap-evicted prefix into the
        # durable file (R2 lens C).
        last_j = aligned[-1][1] - 1
    else:
        last_j = -1
    stored_systems = {str(m.get("content") or "") for m in stored
                      if m.get("role") == "system"}

    # THE PROMPT MAY BE MORE GENEROUS THAN THE STORE. When the client still
    # holds messages the store's cap EVICTED, they sit before the first
    # aligned position — restoring them gives this turn the context the
    # client actually has, while `new_tail` deliberately excludes them so
    # the cap's decision is not undone in the durable file. This is the one
    # place the two return values differ in kind rather than in length.
    def _is_abort_stub(m) -> bool:
        """A client-side assistant message the client itself marked as an
        aborted stream. The web client writes `content + "\n\n*[Aborted]*"`
        (app.js), so the MARKER is the identity — not a heuristic.

        ⚠ This was a prefix test, and it had three false positives (R4 lens C):
        (1) `if not text: return True` classified every EMPTY-content assistant
        as a stub, which is the shape of a normal tool-calling turn — so a
        legitimate tool round in `lead`, and (via `_drop_orphan_tools`) the
        search results an earlier answer was based on, both vanished from the
        prompt; (2) a complete short reply that happens to PREFIX a longer
        stored one ("Done." vs "Done. I also updated the docs.") was deleted,
        producing the consecutive-user-messages shape `_admissible` exists to
        avoid; (3) any reply merely MENTIONING the marker was compared on its
        head only. Identity, not a property — the marker at the END, or an
        empty message that carries no tool calls (nothing to say and nothing
        to do)."""
        text = str(m.get("content") or "")
        if text.rstrip().endswith("*[Aborted]*"):
            return True
        return not text and not m.get("tool_calls")

    def _admissible(m, *, in_lead: bool) -> bool:
        """One predicate, two regions, and the difference is deliberate.

        ``extras`` becomes ``new_tail`` — it is PERSISTED — and assistant
        turns originate server-side, so every client assistant there is
        dropped (`append_turn` writes the real reply).

        ``lead`` is prompt-only: the client's copy of history the cap
        EVICTED. Dropping every assistant there was an over-correction from
        the R2 fix — it deleted complete replies to evicted turns, emitting
        consecutive user messages and removing most of the context `lead`
        exists to restore (R3 lens C). Drop only the abort stub, which is
        what the R2 case was actually about: a truncated reply sitting
        immediately before the full one."""
        role = m.get("role")
        if role == "assistant":
            return in_lead and not _is_abort_stub(m)
        return not (role == "system"
                    and str(m.get("content") or "") in stored_systems)

    def _drop_orphan_tools(msgs):
        """A ``tool`` message whose ``tool_call_id`` has no surviving
        assistant is a protocol error: most OpenAI-shaped servers reject a
        tool result with no preceding tool_call, and `_clean_messages`
        preserves `tool_call_id` into the DURABLE file — so one orphan
        poisons every future turn of that session (R3 lens C). Filtering
        assistants without filtering their tool results created them."""
        live, any_calls = set(), False
        for m in msgs:
            if m.get("role") != "assistant":
                continue
            calls = m.get("tool_calls")
            # ⚠ `for call in (m.get("tool_calls") or [])` iterated whatever the
            # client sent: `tool_calls: 7` raised TypeError out of the merge,
            # which `routes.py` calls OUTSIDE its try — so a plain-text 500
            # bypassed the OpenAI-shaped error envelope, breaking this
            # module's "never raises into a request" contract. And the route's
            # own validator PERMITS the shape (it allows `content: null` when
            # `tool_calls` is truthy and never checks its type) — R4 lens C.
            if not isinstance(calls, (list, tuple)):
                continue
            any_calls = True
            for call in calls:
                if isinstance(call, dict) and call.get("id"):
                    live.add(str(call["id"]))
        out = []
        for m in msgs:
            if m.get("role") == "tool":
                cid = m.get("tool_call_id")
                if cid is None:
                    # An unidentified result is admissible only if SOME
                    # surviving assistant made calls — otherwise it is the
                    # same orphan by another spelling.
                    if not any_calls:
                        continue
                elif str(cid) not in live:
                    # ⚠ Unless no surviving assistant declared ids at all, in
                    # which case dropping the result creates the MIRROR error:
                    # tool_calls in the prompt with no matching result
                    # (R4 lens C F4).
                    if live or not any_calls:
                        continue
            out.append(m)
        return out

    lead = []
    if aligned and first_j > 0:
        lead = _drop_orphan_tools(
            [m for m in incoming[:first_j] if _admissible(m, in_lead=True)])

    extras = _drop_orphan_tools(
        [m for m in incoming[last_j + 1:] if _admissible(m, in_lead=False)])

    # ⚠ A TAIL REPLAY-FILTER WAS TRIED HERE AND REVERTED (R4). The idea: only
    # the last element of `extras` is the turn being taken, so anything before
    # it that the store already holds is replay and need not be written twice.
    # It removed the multi-tab re-adds it targeted (117 -> 0 at 3 tabs with a
    # cap of 30) and it LOST USER TURNS in the live configuration:
    #
    #   stored   = [u "ok", a A1, u "q2", a A2]     (tab A did the "ok" turn)
    #   incoming = [u "q2", a A2, u "ok", u "q3"]   (tab B's "ok" turn ERRORED;
    #                                                it is replaying to recover)
    #   -> tail = [u "q3"]      tab B's "ok" is gone from the store forever
    #
    # The flaw is that "the store already holds this text" is not the same as
    # "this client is replaying it": `remaining` also counted messages the
    # client never saw — another tab's turns, and the pre-eviction era. A turn
    # that FAILED to persist is not the last element of the tail, so the safety
    # argument ("the new turn is the element this never examines") only covered
    # the current turn, not the one being recovered.
    #
    # Measured end to end with a client model that includes failed turns:
    # 2 clients 35 -> 115 user messages lost, 3 clients 60 -> 126. And at the
    # LIVE cap (400 then, i.e. effectively uncapped for real conversations) it
    # removed ZERO re-adds while adding 66 losses at 3 tabs. It was tuned on
    # the pathological regime and only cost in the real one.
    #
    # So the accepted position stands, and it is the one the design was chosen
    # for: a duplicate is recoverable, a lost turn is not. Resolving this
    # properly needs message ids in the protocol, which is a client change.
    return lead + stored + extras, list(extras)


#: §5AS (R8): three-letter words that name no topic (a short term is matched as a WHOLE word; these never are terms)
_SEARCH_SHORT_STOPWORDS = frozenset("""
the and you for was are did how who why can has had his her its our not but any all say get got let put use see
saw too yet out off now may one two him she yes
""".split())


def _search_terms(query) -> set:
    """The terms a conversation search looks for. Words of 4+ letters, as before (matched anywhere in a word:
    "deploy" finds "deployment"). §5AS (R8): and the short ones, which were all dropped, so "car", "BMW", "dog",
    "vet" and "tax" never matched a past conversation: a three-letter word, and a two-letter one written in capitals
    ("AI", "TV"). A short term matches only as a whole word."""
    out = set()
    for raw in str(query or "").split():
        w = raw.strip('.,?!;:"\'()[]{}')
        if w.lower().endswith("'s") or w.lower().endswith("’s"):
            w = w[:-2]
        lw = w.lower()
        if len(lw) > 3:
            if lw not in _SEARCH_STOPWORDS:
                out.add(lw)
        elif lw.isalnum() and ((len(lw) == 3 and lw not in _SEARCH_SHORT_STOPWORDS) or (len(lw) == 2 and w.isupper())):
            out.add(lw)
    return out


def _term_hits(lowered: str, term: str, original: Optional[str] = None) -> list:
    """Where ``term`` is in the text: anywhere for a term of 4+ letters, as a whole word for a shorter one.
    §5AS r2 (R2-m1): a two-letter term exists only because it was written in capitals ("IT", "US", "OK"), and it is
    looked for AS capitals in ``original`` (the text as written). What failed: matched on the lowered text, "IT"
    found every "it", "US" every "us"."""
    if len(term) > 3:
        return _find_all(lowered, term)
    hay, needle = (original, term.upper()) if (len(term) == 2 and original is not None) else (lowered, term)
    return [m.start() for m in re.finditer(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", hay)][:50]


def _windows(lowered: str, terms, width: int, original: Optional[str] = None):
    """Every candidate window (§4MJ: the text's start, and 40 characters before each term hit) with the set of
    terms inside it: ``[(start, {terms})]``."""
    hits = {t: _term_hits(lowered, t, original) for t in terms}
    starts = [0] + [max(0, p - 40) for p in sorted({m for ps in hits.values() for m in ps})]
    return [(a, {t for t, ps in hits.items() if any(a <= p and p + len(t) <= a + width for p in ps)})
            for a in starts]


def _densest_window(lowered: str, terms, width: int, original: Optional[str] = None):
    """(start, distinct terms inside) of the ``width``-char window holding
    the most distinct query terms (§4MJ). Windows start at term hits."""
    best = (0, 0)
    for i, (a, inside) in enumerate(_windows(lowered, terms, width, original)):
        if i == 0 or len(inside) > best[1]:
            best = (a, len(inside))
    return best


def _floor_terms(terms) -> tuple:
    """§5AS r2 (R2-M2): ``(the terms the floor is counted on, the floor)``. The floor is the long terms' alone, as
    it was before short terms existed: two of them when the query has two or more, else one. A short term adds to
    the score and sets the floor only when the query has no long term. What failed: every term counted, so "my old
    laptop" needed "old" AND "laptop" in one window and found nothing; so did "new kayak" and "ask about the
    garage"."""
    must = {t for t in terms if len(t) > 3} or set(terms)
    return must, (2 if len(must) >= 2 else 1)


def _best_window(lowered: str, terms, width: int, original: Optional[str] = None):
    """(start, score) of the window that meets the floor (`_floor_terms`) and holds the most distinct terms of
    any length, or None when no window meets it."""
    must, floor = _floor_terms(terms)
    best, most = None, -1
    for a, inside in _windows(lowered, terms, width, original):
        if len(inside & must) >= floor and len(inside) > most:
            best, most = (a, len(inside)), len(inside)
    return best


def _find_all(hay: str, needle: str, cap: int = 50):
    out, i = [], hay.find(needle)
    while i >= 0 and len(out) < cap:
        out.append(i)
        i = hay.find(needle, i + 1)
    return out


class SessionStore:
    """One JSON file per session. Thread-safe; never raises."""

    # Hydration-tier search bounds: only the most-recently-updated sessions
    # are indexed (conversation recall is recency-heavy), snippets are
    # clipped, and one summaries scan is memoized briefly so the 4 RAG-fusion
    # sub-queries of a single hydration share it instead of re-globbing.
    _SEARCH_MAX_SESSIONS = 50
    _SNIPPET_CHARS = 240
    _LIST_MEMO_TTL = 2.0

    def __init__(self, root):
        self.root = Path(root)
        # re-entrant: `append_turn` holds it across its read, change and write
        self._lock = threading.RLock()
        #: called with each id eviction removes, so the notes kept beside a session go too
        self.on_evict: Optional[Callable[[str], Any]] = None
        self.is_busy: Optional[Callable[[str], bool]] = None    # a request is running in that session
        # id → monotonic time of its last delete: a turn that started before it does
        # not store itself afterwards (bounded: one float per deleted id, pruned)
        self._deleted_at: Dict[str, float] = {}
        # session_id -> (mtime, messages) for search; bounded below.
        self._search_cache: Dict[str, tuple] = {}
        self._list_memo: tuple = (0.0, [])
        self._buried: Optional[Dict[str, set]] = None        # id → marks of its last requests (`_bury`)

    # -- a deleted conversation that a client still shows --------------------

    def _marks(self) -> Dict[str, set]:
        if self._buried is None:
            self._buried = {}
            try:
                lines = (self.root / BURIED_NAME).read_text(encoding="utf-8").splitlines()
            except OSError:
                lines = []
            for line in lines[-4 * MAX_SESSIONS:]:
                try:
                    row = json.loads(line)
                    self._buried.setdefault(str(row["id"]), set()).update(
                        [str(row["last"]), *(str(b) for b in row.get("before") or [])])
                except (ValueError, KeyError, TypeError):
                    continue
        return self._buried

    def _bury(self, session_id: str, messages) -> None:
        """§5BA: a page sends the whole conversation it shows with every request, so a deleted one was stored again at
        the next message. Fingerprints of its last request, and of the few exchanges before it, are kept (no text); see `without_deleted`. Under the lock."""
        messages = _clean_messages(messages)
        last = next((m for m in reversed(messages) if m["role"] == "user"), None)
        if last is None or self._path(session_id) is None:
            return
        mark, marks = _fingerprint(last), self._marks()
        before = [f for _i, f in _exchanges(messages)[:-1][-BURIED_BEFORE:] if f]
        if marks.setdefault(str(session_id), set()).issuperset([mark, *before]):
            return
        marks[str(session_id)].update([mark, *before])
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            path, row = self.root / BURIED_NAME, json.dumps({"id": str(session_id), "last": mark, "before": before, "at": _now()}) + "\n"
            old = path.read_text(encoding="utf-8").splitlines(keepends=True) if path.is_file() else []
            if len(old) >= 8 * MAX_SESSIONS:
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(old[-4 * MAX_SESSIONS:]) + row, encoding="utf-8")
                os.replace(tmp, path)
            else:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(row)
        except OSError as e:
            logger.warning("session %s: its delete could not be noted (%s)", session_id, e)

    def without_deleted(self, session_id: str, incoming: List[dict]) -> List[dict]:
        """``incoming`` without the rows of a conversation deleted under this id: all up to the newest of its
        requests that is known, and the reply to that. The newest request is never one of them. System rows stay."""
        with self._lock:
            marks = self._marks().get(str(session_id))
        if not marks:
            return incoming
        asked = _exchanges(incoming)
        users = [i for i, _f in asked]
        cut = max((i for i, f in asked[:-1] if f in marks or _fingerprint(incoming[i]) in marks), default=None)
        if cut is None:
            return incoming
        cut = next(i for i in users if i > cut)
        return [m for m in incoming[:cut] if isinstance(m, dict) and m.get("role") == "system"] + incoming[cut:]

    # -- paths --------------------------------------------------------------

    def _path(self, session_id: str) -> Optional[Path]:
        sid = str(session_id or "")
        if not _ID_RE.match(sid):
            return None          # path-traversal guard: ids are opaque tokens
        return self.root / f"{sid}.json"

    # -- CRUD ---------------------------------------------------------------

    def create(self, title: str = "", kind: str = "") -> Optional[Session]:
        sess = Session(id=uuid.uuid4().hex[:16],
                       title=" ".join(str(title or "").split())[:MAX_TITLE_CHARS],
                       kind=_clean_kind(kind))
        if not self._write(sess):
            return None
        self._evict(keep=sess.id)       # empty creates count toward the cap as they are made
        return sess

    def get(self, session_id: str) -> Optional[Session]:
        path = self._path(session_id)
        if path is None or not path.exists():
            return None
        try:
            d = json.loads(path.read_text())
            if str(d.get("id") or session_id) != str(session_id):
                # a file system that folds case answers `Trip` for `trip`: that file
                # is another session's
                return None
            return Session(
                kind=_clean_kind(d.get("kind")),
                id=str(d.get("id") or session_id),
                title=str(d.get("title") or ""),
                created_at=float(d.get("created_at") or 0.0),
                updated_at=float(d.get("updated_at") or 0.0),
                messages=_clean_messages(d.get("messages")),
            )
        except json.JSONDecodeError as e:
            # §4M (Lens A MINOR): corrupt-as-absent left the corrupt bytes
            # in place for the NEXT save to overwrite — the conversation
            # history unrecoverable. Preserve a timestamped sidecar first
            # (same policy as playbook/profile/auto_skills), then absent.
            try:
                import time as _time
                backup = path.with_suffix(
                    f".corrupt-{int(_time.time())}")
                os.replace(path, backup)
                logger.warning(
                    "session %s was corrupt (%s); preserved as %s",
                    session_id, e, backup.name)
            except OSError as rename_err:
                logger.error("session %s corrupt AND rename failed: %s",
                             session_id, rename_err)
            return None
        except Exception as e:  # noqa: BLE001 — unreadable → treated absent
            logger.debug("session %s unreadable: %s", session_id, e)
            return None

    def _write(self, sess: Session) -> bool:
        try:
            with self._lock:
                self.root.mkdir(parents=True, exist_ok=True)
                path = self._path(sess.id)
                if path is None:
                    _warn_unpersistable(sess.id)
                    return False
                tmp = path.with_suffix(".tmp")
                # §4M (Lens A MINOR): fsync before the rename so power
                # loss can't promote a torn/empty session file.
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(sess.to_dict(times=True), ensure_ascii=False))
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, path)
            return True
        except Exception as e:  # noqa: BLE001
            # Losing the durable copy of a conversation is not a debug-level
            # event: at debug the operator's live stream showed nothing while
            # every turn silently failed to persist (review R1 M10).
            logger.warning("session write FAILED for %s (%s): %s",
                           sess.id, type(e).__name__, e)
            return False

    def delete(self, session_id: str) -> bool:
        """False: there was none. A file that is there and cannot be removed RAISES (§4XX: it was answered like "there
        was none", and a client said "cleared" over a conversation the next message got back)."""
        path = self._path(session_id)
        with self._lock:
            if path is not None:
                self._deleted_at.pop(str(session_id), None)      # newest last: pruning takes the oldest
                self._deleted_at[str(session_id)] = time.monotonic()
                while len(self._deleted_at) > 4 * MAX_SESSIONS:
                    self._deleted_at.pop(next(iter(self._deleted_at)))
            if path is None or not path.exists() or self._foreign(path, session_id):
                return False
            try:
                old = json.loads(path.read_text()).get("messages")
            except (OSError, ValueError, AttributeError):
                old = None
            self._bury(session_id, old)
            self._search_cache.pop(str(session_id), None)
            try:
                path.unlink()
                return True
            except FileNotFoundError:
                return False

    def _foreign(self, path: Path, session_id) -> bool:
        """Is the file at this id's path another session's (ids that differ only in
        letter case share a file on a case-folding volume)? An unreadable file is not."""
        try:
            return str(json.loads(path.read_text()).get("id") or session_id) != str(session_id)
        except Exception:  # noqa: BLE001
            return False

    def list(self, limit: int = 50, kinds: str = "owner") -> List[dict]:
        """Session summaries, most recently updated first. ``kinds``: "owner" (the
        default: no probe sessions), "probe" or "all"."""
        out = []
        try:
            for p in self.root.glob("*.json"):
                try:
                    d = json.loads(p.read_text())
                    _kind = _clean_kind(d.get("kind"))
                    if kinds != "all" and (_kind == "probe") != (kinds == "probe"):
                        continue
                    out.append({
                        **({"kind": _kind} if _kind else {}),
                        "id": str(d.get("id") or p.stem),
                        "title": str(d.get("title") or ""),
                        "created_at": float(d.get("created_at") or 0.0),
                        "updated_at": float(d.get("updated_at") or 0.0),
                        "message_count": len(d.get("messages") or []),
                    })
                except Exception:  # noqa: BLE001 — skip a corrupt file
                    continue
        except Exception as e:  # noqa: BLE001 — absent dir → empty list
            logger.debug("session list failed: %s", e)
            return []
        out.sort(key=lambda s: s["updated_at"], reverse=True)
        try:
            limit = max(1, min(int(limit), MAX_SESSIONS))
        except (TypeError, ValueError):
            limit = 50
        return out[:limit]

    # -- search (hydration tier) ---------------------------------------------

    def _cached_messages(self, session_id: str) -> List[dict]:
        """A session's messages via an mtime-keyed cache, so repeated
        hydration scans only re-parse files that actually changed."""
        path = self._path(session_id)
        if path is None or not path.exists():
            return []
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return []
        cached = self._search_cache.get(session_id)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        sess = self.get(session_id)
        msgs = sess.messages if sess else []
        with self._lock:
            self._search_cache[session_id] = (mtime, msgs)
            while len(self._search_cache) > self._SEARCH_MAX_SESSIONS + 10:
                self._search_cache.pop(next(iter(self._search_cache)))
        return msgs

    def search_messages(self, query: str, limit: int = 5, exclude_session_id: str = "", view=None) -> List[dict]:
        """Keyword search over stored conversations — the raw-conversation
        memory tier (2026-07-14). Sessions were previously replay-only:
        durable, but unreachable by any retrieval path.

        Token-overlap scoring (sessions are not vector-indexed; embedding
        600 messages × 200 sessions is not worth it for this tier), scoped
        to the ``_SEARCH_MAX_SESSIONS`` most-recently-updated sessions.
        Multi-term queries must match ≥2 distinct terms — a single shared
        word is noise, not conversation recall. Returns
        ``[{session_id, title, role, text, score}]`` best-first.
        Fail-safe: returns [] rather than raising (a WARNING is logged);
        a caller that must tell "failed" from "nothing found" uses
        `search_messages_strict`."""
        try:
            return self.search_messages_strict(query, limit, exclude_session_id=exclude_session_id, view=view)
        except Exception as e:  # noqa: BLE001 — hydration must never break
            # §5AS (R8): was a DEBUG line
            logger.warning("session search failed: %s: %s", type(e).__name__, e)
            return []

    def search_messages_strict(self, query: str, limit: int = 5, exclude_session_id: str = "", view=None) -> List[dict]:
        """`search_messages`, RAISING when the search fails. §5AS (R8): recall's past-conversation tier read a
        failed search as "nothing was said" (the error was swallowed here, so its failure note never fired).
        ``view(session id, messages)`` (§5BI): the messages as they may be quoted (`memory.origins.session_view`)."""
        terms = _search_terms(query)
        if not terms:
            return []
        must, floor = _floor_terms(terms)             # r2 (R2-M2)
        # §4MJ: a long reply holds ANY two words — two 5.9 KB replies
        # matched 23 of 80 unrelated requests. The terms must sit
        # TOGETHER: the snippet is the window around the densest match,
        # and the floor is counted inside that window.

        now = time.time()
        expires, summaries = self._list_memo
        if now >= expires:
            summaries = self.list(limit=self._SEARCH_MAX_SESSIONS)
            self._list_memo = (now + self._LIST_MEMO_TTL, summaries)

        hits: List[dict] = []
        for meta in summaries:
            if exclude_session_id and meta["id"] == exclude_session_id:
                continue                     # §4MJ: the active session, before the limit
            stored = self._cached_messages(meta["id"])
            messages = view(meta["id"], stored) if view is not None else stored
            title = meta["title"]
            if messages is not stored:              # the title is the start of the first message
                title = derive_title([m for m in messages if m.get("role") == "user"][:1])
            for m in messages:
                if m.get("role") not in ("user", "assistant"):
                    continue
                content = m.get("content")
                if not isinstance(content, str) or len(content) < 8:
                    continue
                lowered = content.lower()
                if sum(1 for t in must if t in lowered) < floor:       # a cheap first cut (substring)
                    continue
                got = _best_window(lowered, terms, self._SNIPPET_CHARS, content)
                if got is not None:
                    start, score = got
                    hits.append({
                            "session_id": meta["id"],
                            "title": title or "untitled",
                            "role": m["role"],
                            "updated_at": meta.get("updated_at") or 0.0,   # §4NG: recall dates its hits
                            "said_at": m.get(AT_KEY) or 0.0,               # §5BL: the line's own date
                            "text": (("…" if start else "")
                                     + content[start:start + self._SNIPPET_CHARS]),
                            "score": score,
                        })
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:max(1, int(limit))]

    # -- turn append --------------------------------------------------------

    def append_turn(self, session_id: str, user_messages: List[dict],
                    assistant_content: str, prefix_len: int = 0, *,
                    kind: str = "", started_at: Optional[float] = None,
                    base_len: Optional[int] = None, stopped: int = 0,
                    resent: Optional[dict] = None) -> bool:
        """Append one turn; see `_append_turn`. Read, change and write happen under the
        store lock: two appends to one session used to keep only the later one."""
        with self._lock:
            ok = self._append_turn(session_id, user_messages, assistant_content, prefix_len,
                                   kind=kind, started_at=started_at, base_len=base_len, stopped=stopped, resent=resent)
        self._evict(keep=str(session_id))
        return ok

    def _append_turn(self, session_id: str, user_messages: List[dict],
                     assistant_content: str, prefix_len: int = 0, *,
                     kind: str = "", started_at: Optional[float] = None,
                     base_len: Optional[int] = None, stopped: int = 0,
                    resent: Optional[dict] = None) -> bool:
        """Append this turn's new user message(s) + the assistant reply.

        Called by the chat route AFTER the turn completes, so a failed turn
        never leaves a dangling user message with no reply. Creates the
        session if it doesn't exist yet (a client may pick its own id).

        ``started_at`` (monotonic): when the turn loaded the session. A session deleted
        after that is not written back by the turn's late append. ``base_len``: how many
        stored messages the turn saw; a row another turn stored since is not stored twice.
        ``kind``: only for a session this append creates. ``stopped``: the request ended without an
        answer; so many of the last user messages are it (what was added while it ran is part of it).
        ``resent``: the request, when it was stored before and sent again (nothing new to add): its mark is this end's.
        """
        _deleted = self._deleted_at.get(str(session_id))
        if started_at is not None and _deleted is not None and _deleted >= started_at:
            logger.info("session %s was cleared while its request ran: the request is not stored", session_id)
            self._bury(session_id, user_messages)
            return False
        sess = self.get(session_id)
        if sess is None:
            path = self._path(session_id)
            if path is None:
                # ⚠ This return, not _write's, is the one a client-picked id
                # actually hits — the whole conversation is dropped here and
                # it was silent.
                _warn_unpersistable(session_id)
                return False
            if path.exists() and self._foreign(path, session_id):
                logger.warning("session %s NOT stored: its file name is another session's "
                               "(ids that differ only in letter case)", session_id)
                return False
            sess = Session(id=str(session_id), kind=_clean_kind(kind))
        elif sess.kind and not _clean_kind(kind):
            sess.kind = ""          # the owner wrote into it: it is the owner's from here on
        new_msgs = _without(_clean_messages(user_messages), (AT_KEY, STOPPED_KEY))
        _marked = False
        if isinstance(resent, dict) and type(base_len) is int and 0 < base_len <= len(sess.messages):
            _row = sess.messages[base_len - 1]
            _mark = bool(stopped and not assistant_content)
            if (_row.get("role") == "user" and _msg_key(_row) == _msg_key(resent)
                    and bool(_row.get(STOPPED_KEY)) != _mark):
                _row = _without([_row], (STOPPED_KEY,))[0]
                sess.messages[base_len - 1] = {**_row, STOPPED_KEY: True} if _mark else _row
                _marked = True
        if type(base_len) is int and 0 <= base_len < len(sess.messages):
            # stored since this turn loaded the session (a second request in it)
            # Each stored row removes ONE replayed copy, and never this turn's own
            # message (the last user row): the same words sent twice are two messages.
            _since: Dict[tuple, int] = {}
            for m in sess.messages[base_len:]:
                if m.get("role") == "user":
                    _since[_msg_key(m)] = _since.get(_msg_key(m), 0) + 1
            _own = max((i for i, m in enumerate(new_msgs) if m.get("role") == "user"), default=-1)
            _kept = []
            for i, m in enumerate(new_msgs):
                k = _msg_key(m)
                if m.get("role") == "user" and i != _own and _since.get(k, 0) > 0:
                    _since[k] -= 1
                    continue
                _kept.append(m)
            new_msgs = _kept
        # A turn's new content must END in the user message that prompted
        # the reply we are about to append. A fat client (the web UI)
        # replays the whole conversation and optimistically renders its
        # OWN copy of the assistant reply before the server persists — so
        # the tail past the stored prefix can end in an assistant message.
        # Left in place, that assistant plus the freshly generated
        # `assistant_content` produced TWO consecutive assistant messages
        # for the same turn (§4N/#31, reproduced 2026-08-08). merge_history's
        # stale-tab branch already strips tail assistants; the fat-replay
        # branch does not, and the caller slices them through to here — so
        # this is the single site that owns the "assistant turns originate
        # server-side" invariant for the append path. Interior assistants
        # (followed by a later user message — a genuinely recovered missed
        # turn) are kept; only TRAILING ones are dropped.
        while new_msgs and new_msgs[-1].get("role") == "assistant":
            new_msgs.pop()
        # §5BL: only this turn's own message has a known time; what a client sends again of a lost turn has none
        if new_msgs and new_msgs[-1].get("role") == "user":
            _asked = _now() - (max(0.0, time.monotonic() - started_at) if started_at is not None else 0.0)
            new_msgs[-1] = {**new_msgs[-1], AT_KEY: _asked}
        if stopped and not assistant_content:
            for i in [i for i, m in enumerate(new_msgs) if m.get("role") == "user"][-int(stopped):]:
                new_msgs[i] = {**new_msgs[i], STOPPED_KEY: True}
        if assistant_content:
            _reply = {"role": "assistant", "content": str(assistant_content), AT_KEY: _now()}
            if type(prefix_len) is int and 0 < prefix_len <= utf16_len(_reply["content"]):
                _reply[PREFIX_LEN_KEY] = prefix_len       # §4KP
            new_msgs.append(_reply)
        if not new_msgs and not _marked:
            return False
        sess.messages.extend(new_msgs)
        # Bound the stored history: keep leading system messages + the most
        # recent tail. §5AU (B-2): old rows go in whole blocks (the same size
        # as `prompt_window`'s), so the start of the prompt does not move with
        # every turn.
        # ``keep`` must be clamped: with >= MAX systems, ``rest[-0:]`` is the
        # WHOLE tail and a negative keep re-grows it — the cap silently
        # stopped truncating (found 2026-07-15).
        if len(sess.messages) > MAX_MESSAGES_PER_SESSION:
            systems = [m for m in sess.messages if m.get("role") == "system"]
            rest = [m for m in sess.messages if m.get("role") != "system"]
            # ⚠ Reserve room for the CONVERSATION. Keeping every system
            # message first means a session accumulating distinct system
            # prompts drives `keep` to 0 and deletes the entire dialogue,
            # leaving a file of nothing but system messages (reproduced at
            # 420 turns — R3 lens C). Systems are context; the conversation
            # is the point. Cap the systems at a quarter of the budget.
            sys_budget = max(1, MAX_MESSAGES_PER_SESSION // 4)
            # The MOST RECENT ones: past the budget, keeping the oldest means
            # the prompt evicted is the CURRENT one, which is backwards
            # (R4 lens C F7).
            systems = systems[-sys_budget:]
            keep = max(0, MAX_MESSAGES_PER_SESSION - len(systems))
            _block = max(1, MAX_MESSAGES_PER_SESSION * HISTORY_BLOCK // 600)
            sess.messages = systems + rest[rows_to_drop(len(rest), keep, _block):]
        if not sess.title:
            sess.title = derive_title(sess.messages)
        sess.updated_at = _now()
        return self._write(sess)

    def _evict(self, keep: str = "") -> None:
        """Drop sessions past the caps. Two caps, counted apart: the owner's and members'
        conversations (``MAX_SESSIONS``) and the probes' (``MAX_PROBE_SESSIONS``), so a test
        run never costs the owner a conversation and a full owner store never costs a probe
        its history. In each: the EMPTY ones first (a create with no message; 200 of them
        used to push every real conversation out at the next append), then the least
        recently updated. Never ``keep`` (the one just written), never one a request runs in.

        Enumerates the files directly: ``list()`` clamps its limit at ``MAX_SESSIONS``.
        File mtime tracks ``updated_at``: every update rewrites the file."""
        try:
            with self._lock:
                groups = {False: [], True: []}        # is a probe's -> rows
                counts = {False: 0, True: 0}
                _now_s = time.time()
                _facts = getattr(self, "_evict_facts", None)
                if _facts is None:
                    _facts = self._evict_facts = {}
                _seen = set()
                for p in self.root.glob("*.json"):
                    try:
                        _st = p.stat()
                    except OSError:
                        continue            # gone, or a dangling link: one bad entry must not switch eviction off
                    _seen.add(p.name)
                    # what a file says is read once per version of it (every append used to
                    # parse every stored conversation, under the store lock)
                    _sig = (_st.st_mtime_ns, _st.st_size)
                    _hit = _facts.get(p.name)
                    if _hit and _hit[0] == _sig:
                        _n, _probe = _hit[1], _hit[2]
                    else:
                        try:
                            _d = json.loads(p.read_text())
                            _n = len(_d.get("messages") or [])
                            _probe = _clean_kind(_d.get("kind")) == "probe"
                        except Exception:  # noqa: BLE001 — unreadable: goes with the old ones
                            _n, _probe = 1, False
                        _facts[p.name] = (_sig, _n, _probe)
                    # a session just created is empty because it is new, not abandoned: it is
                    # not "empty first" until it has stood empty for a while
                    if _n == 0 and _now_s - _st.st_mtime < EMPTY_SESSION_GRACE_S:
                        _n = 1
                    counts[_probe] += 1
                    if p.stem == keep:
                        continue
                    try:
                        _busy = self.is_busy
                        if callable(_busy) and _busy(p.stem):  # pylint: disable=not-callable
                            continue        # a request is running in it: its end would store it again
                    except Exception:  # noqa: BLE001
                        pass
                    groups[_probe].append((_n > 0, not _probe, _st.st_mtime, p))
                for _name in [k for k in _facts if k not in _seen]:
                    _facts.pop(_name, None)
                victims = []
                for _probe, cap in ((False, MAX_SESSIONS), (True, MAX_PROBE_SESSIONS)):
                    over = counts[_probe] - cap
                    if over > 0:
                        groups[_probe].sort(key=lambda r: r[:3])     # empty first, then the oldest
                        victims += groups[_probe][:over]
                if not victims:
                    return
                gone = []
                for _has, _own, _mt, p in victims:
                    try:
                        p.unlink()
                        gone.append(p.stem)
                    except OSError:
                        continue
            for sid in gone:
                try:
                    _hook = self.on_evict
                    if callable(_hook):
                        _hook(sid)  # pylint: disable=not-callable
                except Exception as e:  # noqa: BLE001
                    logger.debug("session eviction hook failed for %s: %s", sid, e)
        except Exception as e:  # noqa: BLE001
            logger.debug("session eviction skipped: %s", e)


def get_session_store(context) -> Optional[SessionStore]:
    """The context-attached store (wired in main.py), or None."""
    return getattr(context, "session_store", None)


__all__ = [
    "MAX_SESSIONS", "MAX_MESSAGES_PER_SESSION", "PROMPT_MAX_MESSAGES", "HISTORY_BLOCK",
    "Session", "SessionStore",
    "derive_title", "prompt_window", "rows_to_drop", "merge_history", "merge_history_detail", "get_session_store",
]
