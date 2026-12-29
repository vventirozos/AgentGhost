"""§4WN — what the episode writer (`GhostAgent._record_episode_safe`) reads
off a finished turn, as plain functions.

A reviewer graded 40 live episodes against their turn trajectories:

* C1 — a turn a loop breaker closed, or that the budget / deadline / an abort
  cut, was stored as a SUCCESS (the streamed path has no verdict, and the
  structural fallback never read the turn's own hard ends).
  :func:`episode_hard_end` is the one sink that reads them.
* C4 — a go-ahead ("go ahead", "yes please") was the episode's only search
  text. :func:`trigger_needs_topic` / :func:`prior_owner_topic` find what the
  turn was about.
* C5 — "recovered after failures in X" was written even when nothing
  succeeded after the failure: :func:`recovered_after_last_failure`.
* C6 — tool arguments were never stored: :func:`episode_call_args`.

Never raises: an episode is secondary to the turn.
"""
from __future__ import annotations

import json
import re

#: what one argument value keeps before the store cuts the whole to ~200
#: r5: generous — the store masks hidden values and THEN cuts the encoded
#: arguments to ~200; a cut here first split an address the mask then missed
_ARG_VALUE_CHARS = 2000

#: words that carry no topic
_TOPIC_STOP = frozenset((
    "what about with that this these those then them they there their have from into your yours "
    "please thanks thank sure okay yeah yes good great fine sounds sound just also again more like "
    "want would could should will shall does done doing make made it's that's what's lets let's "
    "proceed continue ahead keep going next carry right alright perfect nice cool awesome exactly "
    "correct agreed agree same here there now today when where which while".split()))
_WORD_RE = re.compile(r"[^\W\d_][\w'’-]{3,}")
#: a message the LOOP put in the user role (a steer), not the owner
_STEER_PREFIXES = ("SYSTEM", "AUTO-DIAGNOSTIC", "AUTO-", "###", "[SYSTEM", "<", "TOOL ", "NOTE:")
#: under this many characters a trigger with fewer than two content words has no topic
SHORT_TRIGGER_CHARS = 20


def _text_of(content) -> str:
    if isinstance(content, list):
        return " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return str(content or "")


def content_words(text, limit: int = 8) -> list:
    """The content words of ``text`` in order, deduplicated (4+ letters, not a
    filler word)."""
    out, seen = [], set()
    for w in _WORD_RE.findall(_text_of(text)):
        k = w.lower().strip("'’-")
        if len(k) < 4 or k in _TOPIC_STOP or k in seen:
            continue
        seen.add(k)
        out.append(w.strip("'’-"))
        if len(out) >= limit:
            break
    return out


def trigger_needs_topic(text) -> bool:
    """A go-ahead / confirmation, or a short trigger with under two content
    words — nothing a later question could find it by."""
    t = _text_of(text).strip()
    if not t:
        return False
    try:
        from ..memory.episodes import _CONTENT_FREE_TRIGGER_RE
        if _CONTENT_FREE_TRIGGER_RE.match(t):
            return True
    except Exception:  # noqa: BLE001
        pass
    return len(t) < SHORT_TRIGGER_CHARS and len(content_words(t)) < 2


def prior_owner_topic(history, current, max_back: int = 10, scrub=None) -> str:
    """The content words of the owner message BEFORE ``current`` in
    ``history`` (chat messages), skipping loop steers and other go-aheads;
    "" when there is none. ``scrub`` (text → text) masks the owner's hidden
    values FIRST (r3: the words alone — "Kaledonias Kalopetres", the number and
    postcode dropped — no longer matched the address patterns and were stored)."""
    try:
        msgs = [m for m in (history or []) if isinstance(m, dict) and m.get("role") == "user"]
        cur = _text_of(current).strip()
        # the current request: its LAST occurrence; everything before it is prior
        at = None
        for i in range(len(msgs) - 1, -1, -1):
            txt = _text_of(msgs[i].get("content")).strip()
            if cur and (txt == cur or (len(cur) >= 2 and txt.endswith(cur))):
                at = i
                break
        if at is None:
            return ""
        seen = 0
        for m in reversed(msgs[:at]):
            txt = _text_of(m.get("content")).strip()
            if not txt or txt.startswith(_STEER_PREFIXES):
                continue
            seen += 1
            if seen > max_back:
                break
            if trigger_needs_topic(txt) or len(txt) < SHORT_TRIGGER_CHARS:
                # §4XO (step 3): a short COMMAND ("delete task 11") is not a subject either — the deploy's episode
                # was stored as "delete task — deploy it" (and "reach — deploy it" the night before)
                continue
            if callable(scrub):
                txt = scrub(txt)
            words = content_words(txt)
            if words:
                return " ".join(words)[:200]
        return ""
    except Exception:  # noqa: BLE001
        return ""


def recovered_after_last_failure(actions) -> bool:
    """True when a successful action FOLLOWS the last failed one."""
    last_fail = None
    rows = [a for a in (actions or []) if isinstance(a, dict)]
    for i, a in enumerate(rows):
        if not a.get("success", True):
            last_fail = i
    if last_fail is None:
        return False
    return any(a.get("success", True) and a.get("tool") != "(actions elided)"
               for a in rows[last_fail + 1:])


def _short(v, depth: int = 0):
    if isinstance(v, str):
        return v if len(v) <= _ARG_VALUE_CHARS else v[:_ARG_VALUE_CHARS] + "…"
    # r3: nested values stay STRUCTURES (were JSON-encoded at depth 2, and the
    # escaped "\n" before a street defeated the store's hidden-value mask)
    if depth >= 5:
        return "…"
    if isinstance(v, dict):
        return {str(k): _short(x, depth + 1) for k, x in list(v.items())[:12]}
    if isinstance(v, (list, tuple)):
        return [_short(x, depth + 1) for x in list(v)[:12]]
    return v


#: §4WN r11: the argument keys whose TEXT is kept — names of a place, a choice or
#: an id. Every other string (commands, code, typed text, bodies, headers) is
#: stored as its length. r10 guessed credentials by pattern (a password typed
#: into a field, "sshpass -p …") and r11 found the next shapes it missed
#: ('"password": "…"', "curl -u", "#pw") and ordinary values it redacted — a
#: fixed list cannot leak what it does not keep. The original stored {}.
_KEPT_KEYS = frozenset({
    "operation", "action", "mode", "kind", "type", "op", "method",
    "path", "file", "filename", "filepath", "file_path", "dir", "directory", "folder", "cwd",
    "url", "urls", "query", "queries", "selector", "engine", "language", "lang",
    "tool", "tool_name", "model", "name", "title", "topic", "project_id", "task_id", "id",
    "ids", "task_ids", "parent_id", "lab_id", "skill_name", "task_name", "task_identifier",
    "symbol", "status", "status_filter", "destination",
    "limit", "max_results", "count", "timeout", "format", "level", "scope",
})


def _kept_values(v, key: str = "", depth: int = 0):
    """``v`` with every string not under a `_KEPT_KEYS` key replaced by its length.
    Numbers, booleans and structure are kept; a list takes its parent's key."""
    if depth > 8:
        return "…"
    if isinstance(v, dict):
        return {k: _kept_values(x, str(k).lower(), depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_kept_values(x, key, depth + 1) for x in v]
    if isinstance(v, str):
        return v if key in _KEPT_KEYS else f"<{len(v)} chars>"
    # r12: a NUMBER under another key too (a PIN typed into a field); bools stay
    if isinstance(v, (int, float)) and not isinstance(v, bool) and key not in _KEPT_KEYS:
        return "<number>"
    return v


def episode_call_args(row) -> dict:
    """The arguments of one tool row — `ToolOutcome.call_args` on its content
    (the row itself is the API message and carries none), else an
    ``args``/``arguments`` key; each value cut short. {} when none."""
    try:
        if not isinstance(row, dict):
            return {}
        a = getattr(row.get("content"), "call_args", None)
        if a is None:
            a = row.get("args", row.get("arguments"))
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                return {"raw": f"<{len(a)} chars>"}
        if isinstance(a, dict):
            return _short(_kept_values(a))
        return {}
    except Exception:  # noqa: BLE001
        return {}


def note_turn_cut(context, req_id, what: str) -> None:
    """Record that ``what`` (the turn budget, the client deadline, the strike
    cap) took the request's last turn. Keyed by request (`turn_facts`): a
    streamed turn's episode is written after the next request started."""
    try:
        from . import turn_facts as _tf
        _tf.record(context, str(req_id or ""), turn_cut=str(what or ""))
    except Exception:  # noqa: BLE001
        pass


def episode_hard_end(context, req_id, reply, stop_reason: str = "") -> str:
    """Why the turn ENDED hard, or "" — read from facts the turn recorded
    about itself, never from a judge:

    * a loop breaker stamped the request (`stamp_loop_breaker`);
    * the dispatch failure cap / strike cap, or the turn budget or client
      deadline that took the last turn (`turn_facts`: ``failure_cap_hit``,
      ``turn_cut``);
    * the call site's named stop (a forced-final breaker's reason, a cut
      stream) — ``stop_reason``;
    * a runtime marker in the reply: an ``[ATTEMPT_ABORTED_*]`` marker, the
      canned no-answer fallback, a cancelled or truncated reply."""
    try:
        rid = str(req_id or "")
        from .agent import _is_no_answer_fallback, loop_breaker_for, reply_carries_abort_marker
        kind = loop_breaker_for(context, rid) if rid else ""
        if kind:
            return f"closed by a loop breaker ({kind})"
        facts = {}
        if rid:
            from . import turn_facts as _tf
            facts = _tf.facts_for(context, rid)
        if facts.get("turn_cut"):
            return f"cut: {facts['turn_cut']}"
        if facts.get("failure_cap_hit"):
            return "cut: the failure cap"
        if str(stop_reason or "").strip():
            return f"stopped: {' '.join(str(stop_reason).split())[:160]}"
        t = str(reply or "")
        if reply_carries_abort_marker(t):
            return "aborted (runtime marker)"
        if t.lstrip().startswith("_(Turn cancelled"):
            return "cancelled"
        if re.search(r"(?:\A|\n\n)\[⚠ RESPONSE TRUNCATED[^\n]*\Z", t.rstrip()):   # the runtime's own, never one quoted (§5BH)
            return "cut: the answer stream was cut"
        if _is_no_answer_fallback(t):
            return "no answer (fallback)"
        return ""
    except Exception:  # noqa: BLE001 — labelling never breaks a turn
        return ""


__all__ = ["episode_hard_end", "note_turn_cut", "episode_call_args", "recovered_after_last_failure",
           "trigger_needs_topic", "prior_owner_topic", "content_words"]
