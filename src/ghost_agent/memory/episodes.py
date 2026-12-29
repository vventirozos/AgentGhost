"""Episodic memory — structured episode storage.

Unlike vector memory (facts) and graph memory (relationships), episodic
memory stores *sequences of actions with their outcomes*. This lets the
agent recall "last time I tried X, I did Y and it failed because Z, so
I switched to W" — causal chains, not just isolated facts.

Episodes are indexed by trigger similarity (vector search on trigger +
context). (Dream-cycle consolidation of episodes was removed in §4NM,
2026-10-11; the `consolidated` column is legacy and nothing sets it.)
"""

from ..utils.json_store import open_append  # torn-tail-safe JSONL appends (§4MF)
import json
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..utils.helpers import get_utc_timestamp
from .store_watch import reports_removed as _reports_removed

logger = logging.getLogger("GhostAgent")


def _doc_key(text) -> str:
    """The comparison key for "is this episode's text already indexed?".

    ONE function, used on both sides of that question — the stored document
    and the episode's would-be document. It exists because the two sides
    were normalised differently and the mismatch made the boot reconcile
    re-ingest the same episode forever (see `reconcile_vector_index`).
    """
    return str(text or "").strip()


def _redact(text) -> str:
    """What the journal already does to these texts (§4LA: episodes stored
    tool results verbatim — keys, home paths, e-mails)."""
    try:
        from ..distill.redact import redact_text
        return redact_text(str(text or ""))
    except Exception:  # noqa: BLE001
        return str(text or "")


#: §4WN (C3): the stored outcome's budget — head + "…" + tail. What failed:
#: the first 1000 characters were kept, 56% of outcomes sat at the cap, and
#: the status at the END ("I stopped mid-way") was lost.
OUTCOME_CHARS = 1000
OUTCOME_HEAD_CHARS = 600


def clip_head_tail(text, budget: int = OUTCOME_CHARS, head: int = OUTCOME_HEAD_CHARS) -> str:
    """``text`` within ``budget`` characters: its first ``head`` and its last
    ``budget - head - 1``, joined by "…". Deterministic, no model call."""
    t = str(text or "")
    if len(t) <= budget:
        return t
    tail = max(0, budget - head - 1)
    return t[:head] + "…" + (t[-tail:] if tail else "")


#: §4WN (C6): the stored size of one action's arguments
ACTION_ARGS_CHARS = 200

def _stored_result(text, scrub=None) -> str:
    """An action result as `record_episode` stores it: hidden values masked
    (``scrub``), redacted, head + tail within 1000 characters."""
    t = str(text or "")
    return clip_head_tail(_redact(scrub(t) if callable(scrub) else t), 1000)


#: an escape a JSON or repr text carries ("\\n", "\\u039a") — the mask reads
#: the text with these decoded (§4WN r4)
_ESCAPE_RE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|[nrt])")


def _unescaped(s: str) -> str:
    out = _ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)) if m.group(1) else " ", s)
    # r7: "\\ud83d\\ude00" decodes to two lone surrogates — joined (or
    # replaced); sqlite refused the text and the episode was lost
    return out.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _hidden_scrubber(profile_memory):
    """§4WN (C7): ``text -> text`` with the values of the owner's hidden
    (on-request) profile fields replaced by a placeholder ("[home address]").
    What failed: the home address was copied verbatim into an episode
    outcome — `_redact` covers keys, paths and emails only. No profile: None
    (nothing is hidden).

    r4: (1) the text is read with its escapes decoded — a tool's JSON result
    wrote the newline before the street as "\\n", whose "n" defeated every
    pattern's word boundary; (2) a profile that cannot be read FAILS CLOSED —
    anything street-like (a word and a number) is masked, as recall and
    expand already do (`street_like`); it failed open and stored the address."""
    if profile_memory is None:
        return None
    fn = None
    try:
        if getattr(profile_memory, "_degraded", False) is not True:
            from .recall_rules import owner_index
            fn = getattr(owner_index(profile_memory), "scrub_hidden", None)
    except Exception as e:  # noqa: BLE001 — never fails the episode
        logger.debug("episode hidden-value scrub: profile unreadable (%s) — street-like text masked", e)
        fn = None
    if not callable(fn):
        from .recall_rules import _STREET_LIKE_RE

        def _street_mask(t):
            return _STREET_LIKE_RE.sub("[possible address]", t)

        fn = _street_mask
    return _with_escapes(fn)


def _decoded_view(t: str) -> str:
    """``t`` with JSON / repr escapes, HTML entities and URL encoding decoded
    (§4WN r4–r6) — the forms a tool result carries an address in."""
    d = t
    if "\\" in d:
        d = _unescaped(d)
    if "&" in d:
        import html
        d = html.unescape(d).replace("\u00a0", " ")
    if "%" in d:
        from urllib.parse import unquote_plus
        d = unquote_plus(d)
    return d


def _with_escapes(fn):
    """``fn`` (text -> masked text) that also reads the text DECODED
    (`_decoded_view`); the repair script uses it too. r6: when the decoded
    view holds a hidden value, the decoded text is masked as a WHOLE and
    stored — masking the plain view first broke the address into pieces the
    whole-value pattern no longer saw (the town survived), and the egress
    URL pass re-encoded the whole text. Text holding no hidden value is
    stored unchanged."""
    def _mask(text):
        t = str(text or "")
        d = _decoded_view(t)
        if d != t:
            got = fn(d)
            if got != d:
                return got
        return fn(t)
    return _mask


def _scrub_values(obj, scrub, _depth: int = 0):
    """``obj`` (tool arguments) with ``scrub`` applied to every string in it."""
    if _depth > 8:
        return obj
    if isinstance(obj, str):
        return scrub(obj)
    if isinstance(obj, dict):        # r3: the keys too ({"Kaledonias 83, …": "x"})
        return {(scrub(k) if isinstance(k, str) else k): _scrub_values(v, scrub, _depth + 1)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub_values(v, scrub, _depth + 1) for v in obj]
    return obj


def _iso(epoch) -> str:
    import datetime as _dt
    try:
        return _dt.datetime.fromtimestamp(float(epoch), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    except Exception:  # noqa: BLE001
        return get_utc_timestamp()


#: Greek → Latin, so "elena" finds "Έλενα" (§4LA)
_GR2LAT = str.maketrans({"α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "i", "θ": "th", "ι": "i",
                         "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "x", "ο": "o", "π": "p", "ρ": "r", "σ": "s",
                         "ς": "s", "τ": "t", "υ": "y", "φ": "f", "χ": "ch", "ψ": "ps", "ω": "o"})


def _latin(text: str) -> str:
    t = _fold(text).translate(_GR2LAT)
    # common digraph spellings collapse ("ei"/"oi"/"ou" ~ "i"/"u", "y" ~ "i")
    return t.replace("ei", "i").replace("oi", "i").replace("ou", "u").replace("y", "i").replace("h", "")


_GREEK_CHAR_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
_WORD_RE = re.compile(r"\w+")


def _latin_of_greek_words(text: str) -> str:
    """§5AS (G1): `_latin` of the words written in GREEK only; every other word becomes a gap. What a Latin-script
    name is compared with across scripts: the Greek spelling of it, never another Latin word that merely folds to
    the same letters ("tony" / "tonight", "chris" / "crisis")."""
    return _WORD_RE.sub(lambda m: _latin(m.group(0)) if _GREEK_CHAR_RE.search(m.group(0)) else "|", str(text or ""))


def _fold(text: str) -> str:
    """Case- and accent-folded text (Greek "Ελένη" ~ "ελενη")."""
    import unicodedata
    t = unicodedata.normalize("NFD", str(text or "").casefold())
    return "".join(ch for ch in t if not unicodedata.combining(ch))


_CALL_MARKUP_RE = re.compile(r"</?(?:tool_call|tool_response|function_call|think)>", re.I)


#: §4MM: a request whose answer is a MOVING TARGET — the latest version, the
#: current price. Its stored outcome ("PostgreSQL 18.4, released May 14")
#: is true only on the day it was answered; hydrated as precedent it
#: answered the same question wrong twice (and was confirmed by the verifier).
MOVING_TARGET_QUESTION_RE = re.compile(
    r"\b(?:latest|newest|current|most recent|up[- ]to[- ]date)\b[^.?!]{0,40}"
    r"\b(?:version|release|price|cost|rate|score|ranking|stable)\b"
    # §4MR: the reversed order — "what version of PostgreSQL is current?",
    # "which postgres release is newest?", "the price of gold today"
    r"|\b(?:version|release|price|cost|rate)\b[^.?!]{0,40}\b(?:current|newest|latest|today|now)\b"
    r"|τελευταία\s+έκδοση|τελευταια\s+εκδοση|πιο\s+πρόσφατη\s+έκδοση|πιο\s+προσφατη\s+εκδοση"
    r"|τρέχουσα\s+(?:έκδοση|τιμή)|τρεχουσα\s+(?:εκδοση|τιμη)|τιμή\s+\S+\s+τώρα|τιμη\s+\S+\s+τωρα",
    re.IGNORECASE)
#: r2: a QUESTION about it — "set the current learning rate to 0.01", "show
#: the current score in the chess game", "fix the current build so the
#: release works" are tasks, and their episodes are ordinary precedent
_QUESTION_SHAPE_RE = re.compile(
    r"[?;]\s*$|\?|\b(?:what|which|whats|what's|tell me|look up|search|find out|fact[- ]check|check)\b"
    r"|^\s*(?:is|are)\b|(?<!\w)(?:ποια|ποιο|πόσο|ποσο|ψάξε|ψαξε|βρες)(?!\w)", re.IGNORECASE)


def is_moving_target_question(text: str) -> bool:
    t = str(text or "")
    return bool(MOVING_TARGET_QUESTION_RE.search(t) and _QUESTION_SHAPE_RE.search(t))


def _strip_call_markup(text: str) -> str:
    """§4MJ: tool-call / think tags out of a stored outcome before it is
    rendered into a prompt."""
    return re.sub(r"\s+", " ", _CALL_MARKUP_RE.sub(" ", str(text or ""))).strip()


#: §4QA: a trigger that is only a go-ahead — no topic a later request could
#: match ("proceed", "proceed all tasks", "ok continue", "yes go on.").
_CONTENT_FREE_TRIGGER_RE = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|yes|yeah|sure|please|pls|now|then|and|so)[\s,!.]*)*"
    r"(?:proceed|continue|go\s+on|go\s+ahead|carry\s+on|keep\s+going|next|do\s+it|go|pri)"
    r"(?:\s+(?:with|on|to|the|all|of|remaining|rest|next|tasks?|steps?|project|it|them|"
    r"please|now|on\s+your\s+own|by\s+yourself|autonomously|will))*[\s!.]*$",
    re.IGNORECASE)


#: the notes that stand before the outcome of an episode proven wrong after it was recorded: the owner's own …
OWNER_MARKS = MARK_THUMB, MARK_CORRECTION = "the owner marked this answer wrong", "the owner corrected this answer"
#: … on an episode that was a failure already …
_FAILED_BEFORE = "; it had failed before"
_OWNER_NOTES = tuple(m + end for m in OWNER_MARKS for end in (_FAILED_BEFORE, ""))
#: … and the late check's
REFUTED_NOTE = "refuted after the reply"


class EpisodicMemory:
    """SQLite-backed episodic memory with vector-searchable triggers.

    Each episode is a structured record:
    - trigger: what initiated the episode (user request / event)
    - context: relevant state at the time
    - actions: sequence of tool calls with results
    - outcome: success/failure + why
    - lesson: extracted heuristic (if any)
    - cluster_id: for similarity grouping and consolidation
    """

    MAX_EPISODES = 500
    # §4HI (2026-09-16): 20 → 60. Measured: 31 of 404 stored episodes were
    # capped, the median one losing 44% of its actions, and the elided
    # MIDDLE is where a long research run does its reading (ep:402 lost 6
    # of its 10 substantive page reads, ep:403 4 of 7) — the part the agent
    # expands on the next run of the same task. Each action's result is
    # already capped at 1,000 chars and `expand` renders ~300 chars per
    # action, so a 60-action episode is ≤60 KB stored and ≤18 KB on an
    # explicit expand; nothing hydrates it unasked.
    MAX_ACTIONS_PER_EPISODE = 60

    # Action truncation keeps the HEAD *and* the TAIL. The whole point of this
    # module is "I tried X, it failed because Z, so I switched to W" — the
    # RESOLUTION lives in the last actions. Keeping `actions[:20]` amputated
    # exactly that (16 of 139 live episodes sat at exactly 20 actions), so the
    # stored record showed only the failed exploration while the episode row
    # still asserted outcome_success=1. We keep the first
    # TRUNCATION_HEAD_ACTIONS (the opening approach), one marker row saying how
    # much was dropped, and the rest of the budget from the tail.
    TRUNCATION_HEAD_ACTIONS = 5
    TRUNCATION_MARKER_TOOL = "(actions elided)"

    # How deep the substring fallback scans. Was a hardcoded 100 against a
    # MAX_EPISODES=500 store, so everything older than the newest 100 episodes
    # was unreachable by the fallback and — when its vector twin was missing —
    # unreachable by ANY path (12 such episodes live).
    FALLBACK_SCAN_LIMIT = MAX_EPISODES

    # Minimum distance-derived relevance an episode vector hit must clear to be
    # returned. Previously every vector hit was stamped relevance_score = 1.0
    # regardless of distance, so semantically unrelated episodes were injected
    # as if they were perfect matches. relevance = clamp(1.0 - distance, 0, 1);
    # hits below this floor are dropped. Tunable.
    #: §4LA: measured on the live store — nonsense queries ("asdf qwerty",
    #: "recipe for pancakes") score 0.53–0.68 against episodes, a half-trigger
    #: of a real past turn ≥ 0.73. At 0.2 every turn got 5 unrelated episodes.
    MIN_VECTOR_RELEVANCE = 0.70

    # Recency shaping, applied identically to BOTH recall paths so their
    # `relevance_score` values are on one comparable [0, 1] scale (consumers
    # rank across paths). The base score dominates; recency only breaks ties:
    #   score = base * (1 - RECENCY_WEIGHT + RECENCY_WEIGHT * decay)
    # with decay = 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS) and decay = 1.0
    # when the row carries no usable timestamp.
    RECENCY_HALF_LIFE_DAYS = 14.0
    RECENCY_WEIGHT = 0.15

    def __init__(self, memory_dir: Path):
        self.db_path = memory_dir / "episodic_memory.db"
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self):
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS episodes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        trigger TEXT NOT NULL,
                        context TEXT DEFAULT '',
                        outcome TEXT DEFAULT '',
                        outcome_success INTEGER DEFAULT 0,
                        lesson TEXT DEFAULT '',
                        cluster_id TEXT DEFAULT '',
                        timestamp REAL NOT NULL,
                        consolidated INTEGER DEFAULT 0,
                        access_count INTEGER NOT NULL DEFAULT 0,
                        last_accessed REAL NOT NULL DEFAULT 0
                    )
                ''')
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS episode_actions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        episode_id INTEGER NOT NULL,
                        action_order INTEGER NOT NULL,
                        tool_name TEXT NOT NULL,
                        tool_args TEXT DEFAULT '',
                        result TEXT DEFAULT '',
                        success INTEGER DEFAULT 1,
                        FOREIGN KEY (episode_id) REFERENCES episodes(id)
                    )
                ''')
                # F8 usage-credit migration (2026-08-08). The columns above are
                # in the CREATE TABLE for fresh stores; an EXISTING store
                # predates them, and SQLite has no `ADD COLUMN IF NOT EXISTS`
                # — so read the live column set and add only what's missing.
                # `ADD COLUMN` with a constant DEFAULT is metadata-only in
                # SQLite (no table rewrite), so this is safe on the live store.
                # Idempotent: the PRAGMA check makes a second _init_db a no-op.
                _cols = {r[1] for r in conn.execute("PRAGMA table_info(episodes)")}
                if "access_count" not in _cols:
                    conn.execute("ALTER TABLE episodes ADD COLUMN "
                                 "access_count INTEGER NOT NULL DEFAULT 0")
                if "req_id" not in _cols:
                    # §4LA: which request the episode records, so a LATE verdict
                    # or the owner's correction can relabel it
                    conn.execute("ALTER TABLE episodes ADD COLUMN req_id TEXT NOT NULL DEFAULT ''")
                if "topic" not in _cols:
                    # §4WN (C4): what a go-ahead turn was ABOUT ("go ahead" had
                    # no searchable text; 17 live triggers were pure go-aheads)
                    conn.execute("ALTER TABLE episodes ADD COLUMN topic TEXT NOT NULL DEFAULT ''")
                if "last_accessed" not in _cols:
                    conn.execute("ALTER TABLE episodes ADD COLUMN "
                                 "last_accessed REAL NOT NULL DEFAULT 0")
                    # BACKFILL, and why it matters: eviction orders by
                    # (access_count, last_accessed, timestamp). Leaving
                    # pre-migration rows at last_accessed=0 would rank EVERY
                    # existing episode below every new one on the second key —
                    # i.e. the migration itself would make the whole existing
                    # store evict-first. Seeding from `timestamp` means "never
                    # surfaced since we started counting" sorts as old, which
                    # is exactly what it means.
                    conn.execute("UPDATE episodes SET last_accessed = timestamp")
                conn.execute('CREATE INDEX IF NOT EXISTS idx_ep_trigger ON episodes(trigger)')
                conn.execute('CREATE INDEX IF NOT EXISTS idx_ep_cluster ON episodes(cluster_id)')
                conn.execute('CREATE INDEX IF NOT EXISTS idx_ep_ts ON episodes(timestamp)')
                # Backs the value-weighted eviction ORDER BY (F8). Created
                # AFTER the migration above so the columns exist on an
                # upgraded store.
                conn.execute('CREATE INDEX IF NOT EXISTS idx_ep_value '
                             'ON episodes(access_count, last_accessed)')
                # Supports the unconditional orphan-reap anti-join in
                # record_episode (episode_actions has no enforced FK cascade).
                conn.execute('CREATE INDEX IF NOT EXISTS idx_ea_episode ON episode_actions(episode_id)')
                conn.commit()

    def _truncate_actions(self, actions: List[Dict[str, Any]],
                          episode_id: int) -> List[Dict[str, Any]]:
        """Clamp an action sequence to MAX_ACTIONS_PER_EPISODE, keeping the
        HEAD *and* the TAIL.

        The old ``actions[:MAX]`` kept the opening exploration and dropped the
        recovery — the exact half the episode exists to remember. We keep
        ``TRUNCATION_HEAD_ACTIONS`` from the front (how the agent came at the
        problem), one marker row recording how many were dropped, and the rest
        of the budget from the END (what actually resolved it).

        The marker row is stored with ``success = 1`` on purpose so it never
        counts as a failed action.
        """
        total = len(actions)
        if total <= self.MAX_ACTIONS_PER_EPISODE:
            return list(actions)
        head_n = min(self.TRUNCATION_HEAD_ACTIONS, self.MAX_ACTIONS_PER_EPISODE - 2)
        if head_n < 0:
            head_n = 0
        tail_n = self.MAX_ACTIONS_PER_EPISODE - head_n - 1  # 1 slot for the marker
        dropped = total - head_n - tail_n
        logger.warning(
            "Episode %s: %d actions exceed the cap of %d — keeping the first %d "
            "and the last %d, eliding %d in the middle (the tail holds the "
            "resolution, so it is never dropped).",
            episode_id, total, self.MAX_ACTIONS_PER_EPISODE, head_n, tail_n, dropped,
        )
        marker = {
            "tool": self.TRUNCATION_MARKER_TOOL,
            "args": {"elided": dropped, "total": total},
            "result": f"... {dropped} intermediate actions elided ...",
            "success": True,
        }
        return list(actions[:head_n]) + [marker] + list(actions[-tail_n:])

    def record_episode(self, trigger: str, context: str = "",
                       actions: List[Dict[str, Any]] = None,
                       outcome: str = "", success: bool = False,
                       lesson: str = "", cluster_id: str = "",
                       vector_memory=None, req_id: str = "",
                       topic: str = "", profile_memory=None) -> int:
        """Store a new episode. Returns the episode ID.

        §4WN: ``topic`` — what a short / go-ahead trigger was about (C4; the
        vector twin's document becomes "<topic> — <trigger>"; the trigger is
        stored unchanged). ``profile_memory`` — the owner's profile, whose
        hidden values are replaced by a placeholder in every stored text (C7).
        The outcome keeps its head AND tail (C3).

        When *vector_memory* is provided, the episode's trigger (and lesson,
        if any) is also indexed into the vector store with
        ``{"type":"episode","episode_id":...}`` metadata so the semantic
        recall path in :meth:`search_similar` / :meth:`_vector_search` can
        map vector hits back to episode rows. Episodes evicted by the
        capacity cap have their vector entries removed too, so the index
        stays bounded.
        """
        evicted_ids: List[int] = []
        twin_heirs: Dict[int, tuple] = {}   # §4WN (A8): evicted id → (live duplicate id, document)
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                # `last_accessed` is seeded to the insert timestamp, NOT left at
                # its 0 default (F8): eviction's second sort key is
                # last_accessed, so a brand-new never-surfaced episode born at 0
                # would rank below every pre-existing row and be evicted first —
                # the exact inversion this feature exists to remove.
                _now = time.time()
                # §4LA: redacted like the journal (keys, home paths, emails
                # were stored verbatim from tool results)
                # §4WN (C7): hidden owner values out FIRST (before redaction
                # can reshape the text the value is matched in)
                _scrub = _hidden_scrubber(profile_memory) or (lambda s: s)
                trigger, context, outcome, topic = (
                    _redact(_scrub(str(trigger or ""))), _redact(_scrub(str(context or ""))),
                    _redact(_scrub(str(outcome or ""))), _redact(_scrub(" ".join(str(topic or "").split()))))
                trigger, topic = trigger[:500], topic[:200]
                cursor = conn.execute(
                    '''INSERT INTO episodes (trigger, context, outcome, outcome_success,
                       lesson, cluster_id, timestamp, last_accessed, req_id, topic)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                    # §4WN (C3): head + tail, not the first 1000 characters
                    (trigger, context[:2000], clip_head_tail(outcome),
                     1 if success else 0, _redact(_scrub(str(lesson or "")))[:500], cluster_id, _now, _now,
                     str(req_id or "")[:64],
                     topic)
                )
                episode_id = cursor.lastrowid

                if actions:
                    kept = self._truncate_actions(actions, episode_id)
                    for i, action in enumerate(kept):
                        conn.execute(
                            '''INSERT INTO episode_actions
                               (episode_id, action_order, tool_name, tool_args, result, success)
                               VALUES (?, ?, ?, ?, ?, ?)''',
                            (episode_id, i,
                             action.get("tool", "unknown")[:100],
                             # §4WN (C6/C7): the arguments, hidden values out, ~200 chars
                             # r2: each VALUE is scrubbed before the JSON encoding — an
                             # address on its own line became "\\nKaledonias", and the
                             # escape's "n" defeated the patterns' word boundary
                             _redact(json.dumps(_scrub_values(action.get("args", {}), _scrub), default=str,
                                                ensure_ascii=False))[:ACTION_ARGS_CHARS],
                             # r6: head + tail — a long run's error line is at its END
                             _stored_result(action.get("result", ""), _scrub),
                             1 if action.get("success", True) else 0)
                        )

                # Enforce max capacity. We SELECT the victims before deleting
                # (rather than DELETE … WHERE id IN (subquery)) so their ids can
                # be handed to the vector store for orphan removal below.
                count = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
                if count > self.MAX_EPISODES:
                    # F8: LEAST-VALUABLE-FIRST, not pure age.
                    # Usage credit used to land only on the vector twin's
                    # counter, which this SQL cannot read — so a spent episode
                    # surfaced (and useful) a dozen times was evicted at exactly
                    # the same priority as one never retrieved. Ordering by
                    # (access_count, last_accessed, timestamp) is a TOTAL order
                    # that keeps the cap hard-enforceable while letting a proven
                    # old episode outlive a never-used newer one. Deliberately
                    # lexicographic rather than a decay score: no half-life
                    # constant to tune (and mis-tune).
                    #
                    # §4WN (A7): ONE tier — the value/credit key alone. A first
                    # tier `lesson = '' AND consolidated = 1` keyed on a FROZEN
                    # flag: nothing has set `consolidated` since §4NM, so at the
                    # cap the 257 legacy rows that carried it went first
                    # whatever their value, and new rows could never join them.
                    # The episode being written is not its own victim (it has
                    # no credit YET — the old tier hid that it sorted first).
                    victims = [r[0] for r in conn.execute(
                        '''SELECT id FROM episodes WHERE id != ?
                           ORDER BY access_count / (1.0 + (? - last_accessed) / 2592000.0) ASC,
                                    timestamp ASC LIMIT ?''',
                        (episode_id, _now, count - self.MAX_EPISODES,)
                    ).fetchall()]
                    if victims:
                        _vq = ','.join('?' * len(victims))
                        _victim_rows = conn.execute(
                            f"SELECT id, trigger, lesson, topic FROM episodes WHERE id IN ({_vq})",
                            victims).fetchall()
                        conn.execute(f"DELETE FROM episodes WHERE id IN ({_vq})", victims)
                        evicted_ids.extend(victims)
                        # §4WN (A8): a victim whose vector twin is shared with
                        # a live duplicate hands the twin over (see below)
                        twin_heirs.update(self._live_twin_heirs(conn, _victim_rows))
                # Reap action rows orphaned by ANY delete (the cap-enforcement
                # deletes above, but also consolidation / external deletes that
                # never breach the cap). The FK is declared but not enforced (no
                # PRAGMA / cascade), so without an UNCONDITIONAL reap here
                # episode_actions grew unboundedly with orphans — the previous
                # version only reaped inside the `count > MAX` branch, so orphans
                # from non-cap deletes survived until an insert happened to breach
                # the cap. Cheap: indexed anti-join (idx_ea_episode) at ≤500 rows.
                conn.execute(
                    "DELETE FROM episode_actions WHERE episode_id NOT IN "
                    "(SELECT id FROM episodes)"
                )

                conn.commit()

        # Vector index maintenance happens OUTSIDE the sqlite lock so the
        # embedding call (potentially slow) doesn't serialise other writers.
        if vector_memory is not None:
            self._ingest_episode_vector(
                # r5: the MASKED lesson (the row's), not the caller's text
                episode_id, trigger, _redact(_scrub(str(lesson or "")))[:500], vector_memory, topic=topic,
            )
            # §4GJ: a FAILED twin-delete used to be swallowed whole. The
            # episode row is already committed and gone, so the vector
            # outlives it forever — episodes are excluded from
            # `_prune_if_needed`, so nothing else ever reaps them, and the
            # episodic recall tier maps those hits back to rows that are not
            # there. Say so; `VectorMemory.reconcile_indexes` is the reaper.
            _orphaned = []
            for vid in evicted_ids:
                forget = getattr(vector_memory, "forget_episode", None)
                if not callable(forget):
                    continue
                try:
                    # A store that predates the bool return (a stub, an old
                    # proxy) returns None — treated as "ran", as before.
                    # §4WN (A8): identical trigger text = ONE shared twin;
                    # deleting it for the evicted episode took it from every
                    # live duplicate until the next boot reconcile. Repointed.
                    _heir = twin_heirs.get(vid)
                    _res = (forget(vid, heir=_heir[0], document=_heir[1], heir_timestamp=_heir[2])
                            if _heir else forget(vid))
                    if _res is False:
                        _orphaned.append(vid)
                except Exception as _fe:  # noqa: BLE001 — never fail a commit
                    _orphaned.append(vid)
                    logger.debug("forget_episode(%s) raised: %s", vid, _fe)
            if _orphaned:
                logger.warning(
                    "%d evicted episode(s) kept their vector twin (%s) — "
                    "orphans until the next memory reconcile",
                    len(_orphaned), ", ".join(str(v) for v in _orphaned[:10]))
        # Episode commits were silent (audit A8). Episodes land every turn, so
        # the ordinary commit stays DEBUG; a LESSON-BEARING episode is a real
        # learning event and gets durable INFO — named, with the outcome.
        if lesson:
            logger.info(
                "episode #%d committed with lesson: %r (trigger: %s, %s)",
                episode_id, _redact(_scrub(str(lesson or "")))[:100], trigger[:60],
                "success" if success else "failure",
            )
        else:
            logger.debug(
                "episode #%d committed (trigger: %s, %s, %d action(s))",
                episode_id, trigger[:60],
                "success" if success else "failure", len(actions or []),
            )
        return episode_id

    def _ingest_episode_vector(self, episode_id: int, trigger: str,
                               lesson: str, vector_memory, when: float = None,
                               topic: str = "") -> None:
        """Index one episode's trigger (+lesson) into the vector store with
        ``{"type":"episode","episode_id":...}`` metadata. Best-effort — a
        failure here must never sink the episode write.

        The vector store dedups on the document text (md5), so two episodes
        with an identical trigger share a single vector entry pointing at the
        first; this trades a small recall edge case for not flooding the index
        with near-duplicate embeddings, matching the store's own dedup
        contract in :meth:`VectorMemory.add`.

        That collision is not confined to episodes: the same id is produced
        by ANY writer storing the same text. `VectorMemory.add` refuses to
        reclassify a row owned by another type rather than let this ingest
        relabel a user's memory as an episode (which the episode reaper then
        deleted — §4GJ round 4), so an episode whose text is already taken
        simply gets no twin, loudly. `reconcile_vector_index` asks
        `stored_type` first so it does not retry that forever.
        """
        add_fn = getattr(vector_memory, "add", None)
        if not callable(add_fn):
            return
        if (not lesson and not str(topic or "").strip()
                and _CONTENT_FREE_TRIGGER_RE.match((trigger or "").strip())):
            # §4QA: "proceed all tasks" / "proceed." says nothing a later
            # request could recall — live, four such twins sat in the index.
            # §4WN (C4): unless the writer found what it was about (topic)
            return
        # §4WN (C4): ONE builder for the document — the reconcile compares
        # against exactly this text
        text = EpisodicMemory._episode_document(trigger or "", lesson or "", topic or "")
        if len(text) < 5:
            return
        try:
            add_fn(text, {
                "type": "episode",
                "episode_id": int(episode_id),
                # ISO-8601 like every OTHER writer into this store. A float
                # epoch here rendered as `[1783488280.73]` in the prompt
                # (VectorMemory._render_item prints the raw value) next to
                # `[2026-07-22T...Z]` neighbours — unreadable as a date for
                # exactly the memory type where recency matters most.
                # the EPISODE's time (§4LA: a re-ingest stamped "now", and
                # 133 of 371 twins were shown up to 19 days late)
                "timestamp": (_iso(when) if when else get_utc_timestamp()),
            })
        except Exception as exc:
            # Was `debug`, i.e. invisible: a failed embed leaves an episode
            # that is permanently unreachable by semantic recall while
            # record_episode still returns a valid id. The operator watches
            # the live stream — this must be visible there (and it is what
            # `reconcile_vector_index` exists to repair).
            logger.warning(
                "Episode %s vector ingest FAILED — episode is invisible to "
                "semantic recall until reconciled: %s", episode_id, exc,
            )

    @staticmethod
    def _episode_document(trigger: str, lesson: str, topic: str = "") -> str:
        """The exact document text `_ingest_episode_vector` embeds — kept in
        sync so the reconcile can tell a dedup-covered episode from a
        genuinely-missing one. §4WN (C4): "<topic> — <trigger>" when the
        writer stored a topic (the episode row holds both, so the reconcile
        rebuilds the same text)."""
        text = (trigger or "").strip()
        _topic = " ".join(str(topic or "").split())
        if _topic:
            text = f"{_topic} — {text}" if text else _topic
        if lesson:
            text = f"{text} :: {lesson}".strip(" :")
        return text

    def _live_twin_heirs(self, conn, victim_rows) -> Dict[int, tuple]:
        """§4WN (A8): for each deleted episode ``(id, trigger, lesson, topic)``
        whose vector document is ALSO a live episode's (identical text = one
        shared twin, md5 id), ``{id: (newest live duplicate id, document, its ISO time)}``.
        Call after the delete, on the same connection. Live: 22 groups (68
        episodes) shared a twin."""
        dead = {int(r[0]) for r in victim_rows or ()}
        out: Dict[int, tuple] = {}
        for vid, trig, lesson, topic in victim_rows or ():
            doc = self._episode_document(trig or "", lesson or "", topic or "")
            if len(doc) < 5:
                continue
            for lid, lt, ll, lto, lts in conn.execute(
                    "SELECT id, trigger, lesson, topic, timestamp FROM episodes WHERE trigger = ? ORDER BY id DESC",
                    (trig,)):
                if int(lid) in dead:
                    continue
                if self._episode_document(lt or "", ll or "", lto or "") == doc:
                    # r2: + the heir's time — the twin kept the evicted (newest)
                    # duplicate's timestamp and recall dated the heir too late
                    out[int(vid)] = (int(lid), doc, (_iso(lts) if lts else ""))
                    break
        return out

    def _reap_cross_generation_twins(self, vector_memory, twins_by_ep,
                                     live_doc_by_id, complete: bool) -> int:
        """Delete twin rows that claim a LIVE episode id while holding text
        that belongs to no live episode. Never raises; returns how many went.

        ⚠ THE ONE ORPHAN THE VECTOR REAPER STRUCTURALLY CANNOT SEE (§4GK
        round 6). `VectorMemory._reconcile_episode_vectors` decides by id
        alone: an id above the live set's high-water mark is deferred, an id
        below it and absent is reaped. After a REBUILD of this store (db
        deleted, `INTEGER PRIMARY KEY AUTOINCREMENT` restarts at 1) the old
        generation's twins carry ids the new generation re-issues — so old
        episode #1's twin has `ep in live`: never deferred, never reaped,
        permanently masquerading as new episode #1's twin. A semantic hit on
        the OLD text then maps recall to the WRONG episode row, and it never
        self-heals.

        Two conditions make a row PROVABLY that, using only the pairing this
        method already has in hand:

        * its text is not the document of the episode it names, and
        * its text is not the document of ANY live episode — so it cannot be
          a live twin wearing stale metadata (that case is reported and left:
          re-ingesting its real owner flips the label back, which
          `reconcile_vector_index` does on this same pass).

        ``complete`` says the episode read was not truncated by its LIMIT.
        Without it "no live episode has this text" would only mean "none of
        the ones we read", and this deletes. An incomplete sweep reports and
        deletes nothing — the standing rule for this whole pass.
        """
        collection = getattr(vector_memory, "collection", None)
        delete_fn = getattr(collection, "delete", None) if collection is not None else None
        live_docs = {d for d in live_doc_by_id.values() if d}
        victims, mislabeled = [], []
        for ep, twins in (twins_by_ep or {}).items():
            if ep not in live_doc_by_id:
                # A twin naming a DEAD (or out-of-window) episode is the
                # plain-orphan population, and that one has an owner already.
                continue
            for rid, dk in twins:
                if not rid or not dk or dk == live_doc_by_id.get(ep):
                    continue
                if dk in live_docs:
                    mislabeled.append(ep)
                    continue
                victims.append((rid, ep))
        if mislabeled:
            logger.info(
                "Episode vector reconcile: %d twin row(s) carry another live "
                "episode's text under episode_id %s — re-ingesting the real "
                "owner relabels the shared row; nothing deleted.",
                len(mislabeled), sorted(set(mislabeled))[:5])
        if not victims:
            return 0
        if not complete:
            logger.warning(
                "Episode vector reconcile: %d twin row(s) claim a live "
                "episode id while holding text no episode in this window "
                "has (an id re-used after a store rebuild) — NOT deleted, "
                "because the episode read hit its LIMIT and 'no live episode "
                "has this text' is unproven. Recall may map those hits to "
                "the wrong episode.", len(victims))
            return 0
        if not callable(delete_fn):
            return 0
        try:
            delete_fn(ids=[rid for rid, _ep in victims])
        except Exception as exc:  # noqa: BLE001 — housekeeping never raises
            logger.warning("Episode vector reconcile: cross-generation twin "
                           "delete failed: %s", exc)
            return 0
        logger.warning(
            "Episode vector reconcile: deleted %d vector twin(s) left over "
            "from a PREVIOUS generation of this store — each claimed a live "
            "episode id (%s) while holding text no live episode has, so a "
            "semantic hit on it resolved to the wrong episode.",
            len(victims), ", ".join(f"#{ep}" for _rid, ep in victims[:5]))
        return len(victims)

    def reconcile_vector_index(self, vector_memory, limit: int = None) -> int:
        """Re-ingest episodes whose vector twin GENUINELY failed to embed —
        and, crucially, SKIP episodes that only lack an own-id twin because
        the vector store dedup'd their (identical) trigger onto another
        episode's entry. Returns the number of genuine re-ingests.

        The store dedups on document text (md5), so N episodes with the same
        trigger share ONE entry carrying ONE episode_id; the other N-1 have
        no own-id twin but are STILL reachable by semantic recall via the
        shared entry. The old reconcile counted those as "missing" and
        re-`add`d them every boot — the add() no-op'd, so the number never
        dropped (and ticked up as new same-trigger episodes accrued),
        alarming the operator and doing pointless work. Now we compare each
        episode's would-be document against the documents ALREADY indexed:
        present → dedup-covered (skip, report separately); absent → a real
        hole (re-ingest).

        Not called from inside this module: the caller is the BOOT hook in
        `main.py` (search `reconcile_vector_index`), which runs it once per
        start. Named here because a docstring that says only "intended for a
        caller" reads as an unwired loop to the next reader — one did, in the
        §4GJ review — and this project has a standing memory about those.
        """
        if vector_memory is None:
            return 0
        if limit is None:
            limit = self.MAX_EPISODES
        collection = getattr(vector_memory, "collection", None)
        get_fn = getattr(collection, "get", None) if collection is not None else None
        if not callable(get_fn):
            return 0
        try:
            existing = get_fn(where={"type": "episode"},
                              include=["metadatas", "documents"])
        except Exception as exc:
            logger.warning("Episode vector reconcile: index read failed: %s", exc)
            return 0
        if not isinstance(existing, dict):
            return 0
        # Every twin row, keyed by the episode it CLAIMS, carrying its own
        # row id and text — the pairing is the evidence the id-collision
        # check below needs, and it costs nothing extra: this read already
        # asked for metadatas and documents.
        _row_ids = existing.get("ids") or []
        _metas = existing.get("metadatas") or []
        _docs = existing.get("documents") or []
        twins_by_ep: Dict[int, List[Tuple[Any, str]]] = {}
        for _i, meta in enumerate(_metas):
            try:
                _ep = int((meta or {}).get("episode_id"))
            except (TypeError, ValueError):
                continue
            twins_by_ep.setdefault(_ep, []).append((
                _row_ids[_i] if _i < len(_row_ids) else None,
                _doc_key(_docs[_i] if _i < len(_docs) else ""),
            ))
        # ⚠ BOTH SIDES OF THIS COMPARISON THROUGH THE SAME NORMALISER (§4GJ
        # round 5). This set was built with `.strip()` while the episode's
        # own document below was tested UNSTRIPPED, and `_episode_document`
        # strips only `" :"` — so an episode whose lesson ends in "\n"
        # (ordinary model output) never matched the row it was already
        # dedup'd onto. Reproduced with two episodes sharing a trigger: each
        # boot read one as "genuinely missing a twin", logged that alarm,
        # re-ingested it, and `add` dedup'd it back onto the SAME md5 row
        # while flipping that row's `episode_id` to the other episode —
        # forever, alternating. Combined with the vector reaper's snapshot
        # arm, whichever episode did not currently own the row lost its twin
        # outright. A dedup-covered episode IS reachable through the shared
        # entry, which is the whole point of the check.
        indexed_docs = {_doc_key(d) for d in (existing.get("documents") or []) if d}
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                # §4WN (C4): the topic is part of the twin's document
                rows = conn.execute(
                    """SELECT id, trigger, lesson, topic FROM episodes
                       ORDER BY timestamp DESC LIMIT ?""",
                    (int(limit),),
                ).fetchall()
        # ⚠ AN OWN-ID TWIN MUST ALSO HOLD THAT EPISODE'S TEXT (§4GK round 6).
        # Episode ids are `INTEGER PRIMARY KEY AUTOINCREMENT`, so a REBUILT
        # store (db deleted, sequence restarts at 1) re-issues ids the old
        # twins still carry. The vector reaper cannot see those: old episode
        # #1's twin names a LIVE id, so it is never deferred by the watermark
        # and never reaped as an orphan — it simply masquerades as new
        # episode #1's twin forever, and a semantic hit on the OLD text maps
        # recall to the WRONG episode row. This method had the same blind
        # spot from the other side: it counted the id as indexed, so the new
        # episode was never re-ingested and never got a twin of its own.
        #
        # The pairing is the proof, and it needs no second store: a row that
        # claims episode N while holding text that is not episode N's
        # document is not episode N's twin, whatever its metadata says.
        live_doc_by_id = {}
        for _r in rows:
            try:
                live_doc_by_id[int(_r[0])] = _doc_key(
                    self._episode_document(_r[1] or "", _r[2] or "", _r[3] or ""))
            except (TypeError, ValueError):
                continue
        # A row whose TEXT we cannot read (no document came back) counts as
        # covering its id, exactly as before: unknown is not proof, and the
        # rule here is the same one the whole pass runs on.
        indexed_ids = {
            ep for ep, twins in twins_by_ep.items()
            if any((not dk) or dk == live_doc_by_id.get(ep)
                   for _rid, dk in twins)
        }
        # (Ids OUTSIDE this window need no rule here — `indexed_ids` is only
        # ever tested against `rows`, and every row is in `live_doc_by_id`.
        # The reaper below is where the window matters, and it takes the
        # completeness of this read as an argument.)
        self._reap_cross_generation_twins(
            vector_memory, twins_by_ep, live_doc_by_id,
            complete=len(rows) < int(limit))
        no_own_twin = [r for r in rows if int(r[0]) not in indexed_ids]
        genuine, dedup_covered, shadowed = [], 0, []
        # Ids are md5(TEXT), so an episode's document can already be owned by
        # a row of another type — a user memory whose text equals this
        # episode's `trigger :: lesson`. `VectorMemory.add` now REFUSES to
        # reclassify such a row (it used to overwrite the metadata whole,
        # turning a `type=fact` memory into a `type=episode` one that the
        # reaper then deleted). Refused is the right answer, but this method
        # runs at every boot, unattended: without asking first it would
        # re-drive that refusal forever and report a hole that can never be
        # repaired.
        type_probe = getattr(vector_memory, "stored_type", None)
        for ep_id, trigger, lesson, topic in no_own_twin:
            doc = self._episode_document(trigger or "", lesson or "", topic or "")
            # A too-short doc is never embedded (see _ingest_episode_vector's
            # len<5 guard), so it's not a repairable hole either.
            # nor is a content-free trigger with no lesson (§4QA: ingest skips it)
            # — and no topic (§4WN C4: one with a topic IS ingested)
            if (len(doc) < 5 or _doc_key(doc) in indexed_docs
                    or (not lesson and not (topic or "").strip()
                        and _CONTENT_FREE_TRIGGER_RE.match((trigger or "").strip()))):
                dedup_covered += 1
                continue
            owner = type_probe(doc) if callable(type_probe) else None
            if owner and owner != "episode":
                shadowed.append((ep_id, owner))
                continue
            genuine.append((ep_id, trigger, lesson, topic))
        if shadowed:
            logger.warning(
                "Episode vector reconcile: %d episode(s) share their exact "
                "text with a memory of another type (%s) — NOT re-ingested, "
                "because overwriting that row would hand someone else's "
                "memory to the episode reaper. Those episodes stay reachable "
                "by the substring fallback only.",
                len(shadowed),
                ", ".join(f"#{e}→{t}" for e, t in shadowed[:5]))
        if not genuine:
            if dedup_covered:
                logger.info(
                    "Episode vector reconcile: all %d without an own-id twin "
                    "are dedup-covered (reachable via a shared-trigger entry) "
                    "— nothing to re-ingest.", dedup_covered)
            return 0
        logger.warning(
            "Episode vector reconcile: %d of %d episodes are genuinely "
            "missing a vector twin (invisible to semantic recall) — "
            "re-ingesting (%d others are dedup-covered).",
            len(genuine), len(rows), dedup_covered,
        )
        for ep_id, trigger, lesson, topic in genuine:
            _ep = self.get_episode(ep_id) or {}
            self._ingest_episode_vector(
                ep_id, trigger or "", lesson or "", vector_memory, when=_ep.get("timestamp"),
                topic=topic or "")
        return len(genuine)

    def search_similar(self, trigger: str, limit: int = 5,
                       vector_memory=None, credit: bool = True) -> List[Dict]:
        """Find episodes with similar triggers.

        Uses vector-based semantic search when *vector_memory* is provided,
        falling back to substring matching otherwise. The vector search
        embeds the trigger and compares against stored episode embeddings,
        catching semantically similar episodes that share no keywords.

        Both paths stamp ``relevance_score`` on the SAME [0, 1] scale
        (semantic: ``1 - distance``; substring: fraction of query words
        matched), each shaped by the same mild recency multiplier, so callers
        that rank results coming from either path compare like with like. The
        substring path additionally keeps the raw overlap in ``match_count``.
        """
        if not trigger:
            return []

        # Try vector-based search first (much better recall)
        if vector_memory is not None:
            try:
                # (§4LA) an EMPTY semantic answer is an answer — nothing cleared
                # the relevance floor. Falling back to substring then matched
                # any shared word ("what") and every query got 5 episodes.
                # None = the store has no episode twins at all (cold): fall back.
                _res = self._vector_search(trigger, limit, vector_memory, credit=credit)
                if _res is not None:
                    return _res
            except Exception as exc:
                logger.debug("Episodic vector search failed, falling back: %s", exc)

        # Fallback: keyword-based substring matching
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                words = [w.strip().lower() for w in trigger.split() if len(w.strip()) > 3]
                if not words:
                    surfaced = self._get_recent(conn, limit)
                else:
                    results = []
                    # Scan depth = the capacity cap, not a hardcoded 100: with
                    # MAX_EPISODES=500 the old LIMIT 100 made every older episode
                    # unreachable by this path, and unreachable FULL STOP for the
                    # ones whose vector twin is missing.
                    cursor = conn.execute(
                        "SELECT * FROM episodes ORDER BY timestamp DESC LIMIT ?",
                        (self.FALLBACK_SCAN_LIMIT,),
                    )
                    for row in cursor:
                        row_dict = dict(row)
                        # §4WN (C4): a go-ahead's topic is searchable text too
                        trigger_lower = (f"{row_dict.get('topic') or ''} "
                                         f"{row_dict['trigger']}").lower()
                        overlap = sum(1 for w in words if w in trigger_lower)
                        if overlap > 0:
                            # Fraction of the query matched → [0, 1], directly
                            # comparable with the vector path's 1 - distance
                            # (the old value was a raw integer count, so callers
                            # ranking across both paths compared 3 against 0.9).
                            row_dict["match_count"] = overlap
                            row_dict["relevance_score"] = self._shape_by_recency(
                                overlap / len(words), row_dict.get("timestamp"),
                            )
                            results.append(row_dict)

                    results.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
                    surfaced = results[:limit]
        # Episode-row usage credit for the SUBSTRING path too (F8). Wiring the
        # credit sink into only the semantic path would leave every episode that
        # is reachable only by substring — precisely the ones whose vector twin
        # is missing — permanently at zero credit, i.e. evict-first forever.
        # Deliberately OUTSIDE both `with` blocks: this opens its own write
        # connection, and issuing that write while the read cursor above is
        # still open risks "database is locked", which the helper would swallow
        # — credit silently lost, the failure mode that is hardest to notice.
        if credit:
            self._credit_surfaced_episodes([e.get("id") for e in surfaced])
        return surfaced

    @classmethod
    def _recency_decay(cls, timestamp) -> float:
        """Exponential recency factor in (0, 1] — 1.0 for "just now" and for
        rows with no usable timestamp (so recency never penalises a caller
        that hands us a partial dict)."""
        try:
            ts = float(timestamp)
        except (TypeError, ValueError):
            return 1.0
        if ts <= 0:
            return 1.0
        age_days = max(0.0, (time.time() - ts) / 86400.0)
        try:
            return max(0.0, min(1.0, 0.5 ** (age_days / cls.RECENCY_HALF_LIFE_DAYS)))
        except (OverflowError, ZeroDivisionError):
            return 0.0

    @classmethod
    def _shape_by_recency(cls, base: float, timestamp) -> float:
        """Blend a mild recency signal into a [0, 1] relevance score.

        Relevance still dominates (recency moves the score by at most
        RECENCY_WEIGHT), but a fresh episode now outranks a stale one at equal
        match quality — previously neither path had ANY recency signal."""
        decay = cls._recency_decay(timestamp)
        shaped = base * (1.0 - cls.RECENCY_WEIGHT + cls.RECENCY_WEIGHT * decay)
        return max(0.0, min(1.0, shaped))

    def _scoped_episode_hits(self, trigger: str, k: int,
                             vector_memory) -> Optional[List[Dict]]:
        """Query the vector store for ``type == "episode"`` rows ONLY.

        Returns parsed hits (possibly empty), or ``None`` when this vector
        store exposes no scoped-query path — the caller then falls back to
        ``search_advanced``.

        Why this exists: ``search_advanced`` has no type filter and bumps
        ``retrieval_count`` / ``last_accessed`` on EVERY hit before we filter
        to episodes, so each hydration landed ~5-8 phantom retrievals on
        document / identity rows the model never saw — poisoning the exact
        fields that drive prune survival and time decay (936 document chunks
        live carry non-zero retrieval counts). Chroma supports
        ``where={"type": "episode"}``; ``VectorMemory.search_document`` and
        ``forget_episode`` already drive ``collection`` that way, so this
        stays inside an established pattern without touching vector.py.
        A ``where=`` argument on ``search_advanced`` itself would be the
        cleaner fix — that file belongs to another owner.
        """
        collection = getattr(vector_memory, "collection", None)
        query_fn = getattr(collection, "query", None) if collection is not None else None
        if not callable(query_fn):
            return None
        lock = None
        lock_fn = getattr(vector_memory, "_get_lock", None)
        if callable(lock_fn):
            try:
                lock = lock_fn()
            except Exception:
                lock = None
        try:
            if lock is not None and hasattr(lock, "__enter__"):
                with lock:
                    res = query_fn(query_texts=[trigger], n_results=max(1, int(k)),
                                   where={"type": "episode"})
            else:
                res = query_fn(query_texts=[trigger], n_results=max(1, int(k)),
                               where={"type": "episode"})
        except Exception as exc:
            logger.debug("Scoped episode vector query unavailable (%s); "
                         "falling back to search_advanced", exc)
            return None
        # Strict shape check — anything unexpected (including a test double
        # that returns a mock) means "no scoped path", not "no episodes".
        if not isinstance(res, dict):
            return None
        ids = res.get("ids")
        if not isinstance(ids, list):
            return None
        if not ids or not isinstance(ids[0], list):
            return []
        metas = res.get("metadatas") if isinstance(res.get("metadatas"), list) else [[]]
        dists = res.get("distances") if isinstance(res.get("distances"), list) else [[]]
        metas0 = metas[0] if metas and isinstance(metas[0], list) else []
        dists0 = dists[0] if dists and isinstance(dists[0], list) else []
        hits: List[Dict] = []
        for i, mem_id in enumerate(ids[0]):
            meta = metas0[i] if i < len(metas0) else {}
            try:
                dist = float(dists0[i])
            except (IndexError, TypeError, ValueError):
                dist = 1.0
            hits.append({"id": mem_id, "metadata": meta or {}, "score": dist})
        return hits

    def _credit_surfaced_episodes(self, episode_ids) -> None:
        """Record that these episodes were SURFACED (returned to a caller, i.e.
        injected into a prompt) — the eviction-facing half of usage credit.

        AUTHORITY SPLIT (F8, 2026-08-08). Two counters now exist and they are
        deliberately NOT the same one:

        * the vector twin's ``retrieval_count`` / ``last_accessed`` (bumped via
          ``bump_retrievals``) stays authoritative for retrieval stats, RRF and
          vector prune survival;
        * ``episodes.access_count`` / ``episodes.last_accessed`` — written ONLY
          here — is authoritative for EPISODIC EVICTION, which is plain SQL over
          this table and structurally cannot read the vector store.

        Both are driven from the same surfacing event, so they cannot drift in
        DIRECTION (the twin-divergence lesson); they are allowed to differ in
        magnitude, because they answer different questions.

        This is the single writer, called from EVERY path that surfaces an
        episode (semantic and substring) — a credit sink wired into only one of
        two paths would quietly make the other path's episodes evict-first,
        which is the same partial-coverage defect this feature exists to fix.

        Never raises: usage accounting must not break recall.
        """
        try:                                   # §4KW: probe/member/internal turns
            from .population import usage_credit_blocked
            if usage_credit_blocked():
                return
        except Exception:  # noqa: BLE001
            pass
        # Coerce PER ITEM, not as one comprehension: a single malformed id
        # (a row dict without "id", a None) would otherwise raise out of the
        # whole list and silently drop credit for every OTHER episode in the
        # batch — a partial-failure-becomes-total-failure shape.
        ids = []
        for raw in (episode_ids or []):
            try:
                ids.append(int(raw))
            except (TypeError, ValueError):
                continue
        if not ids:
            return
        try:
            now = time.time()
            with self._lock:
                with closing(sqlite3.connect(self.db_path)) as conn:
                    conn.execute(
                        "UPDATE episodes SET access_count = access_count + 1, "
                        f"last_accessed = ? WHERE id IN ({','.join('?' * len(ids))})",
                        [now, *ids],
                    )
                    conn.commit()
        except Exception as exc:  # noqa: BLE001
            logger.debug("episode usage-credit skipped: %s", exc)

    def credit_surfaced(self, episode_ids) -> None:
        """§4WM (memory review 2026-12-06, D6): the public name of the usage
        credit, for a caller OUTSIDE this store that showed episodes to the
        model. `search_similar` was the only caller of the credit, and its
        own caller — the episodic hydration tier — was retired in §4NM; from
        then on `recall` kept returning past requests (through the vector
        index) while no `access_count` / `last_accessed` moved (last access
        anywhere: 11-03), so eviction ranked every episode as never used.
        Same rules as the private writer: blocked for probe/member/internal
        turns, never raises."""
        self._credit_surfaced_episodes(episode_ids)

    def _vector_search(self, trigger: str, limit: int,
                       vector_memory, credit: bool = True) -> List[Dict]:
        """Semantic search using the vector memory's embedding model."""
        # Episodes are ingested into the vector store with
        # {"type":"episode","episode_id":...} metadata by record_episode (when
        # given a vector_memory), so this semantic path is live; it still falls
        # back to substring matching when no episode-typed hits come back (e.g.
        # a cold store, or an episode whose trigger was deduped under another
        # episode's vector entry).
        #
        # Preferred: a type-SCOPED query, which never touches non-episode rows
        # (and therefore never bumps their retrieval stats). Fallback for
        # stores without a queryable collection: search_advanced, which
        # retrieves everything and is filtered by type below.
        scoped = self._scoped_episode_hits(trigger, limit * 2, vector_memory)
        if scoped is None:
            search_fn = getattr(vector_memory, "search_advanced", None)
            if not callable(search_fn):
                return None
            try:
                # §4M (Lens B MINOR, latent): probe purity — this fallback
                # read must not bump retrieval stats (search_advanced
                # records by default). Signature-guarded so stubs without
                # the parameter keep working.
                import inspect as _insp
                kw = {"limit": limit * 2}
                try:
                    _params = _insp.signature(search_fn).parameters
                    if ("record_retrievals" in _params
                            or any(p.kind is _insp.Parameter.VAR_KEYWORD
                                   for p in _params.values())):
                        kw["record_retrievals"] = False
                except (TypeError, ValueError):
                    kw["record_retrievals"] = False  # mock/builtin — safe
                hits = search_fn(trigger, **kw)
            except Exception:
                return None
            scoped_query = False
        else:
            hits = scoped
            scoped_query = True
        if not hits:
            return None
        # Defensive even on the scoped path: keep episode hits only.
        hits = [h for h in hits if (h.get("metadata") or {}).get("type") == "episode"]
        if not hits:
            return None
        # Map vector hits back to episode records, keeping each hit's distance
        # (search_advanced exposes it as "score" — lower is closer). We retain
        # the BEST (smallest) distance per episode if it appears more than once.
        ep_dist: Dict[int, float] = {}
        ep_vec_id: Dict[int, Any] = {}
        ordered_ids: List[int] = []
        for hit in hits:
            meta = hit.get("metadata", {})
            ep_id = meta.get("episode_id")
            if ep_id is None:
                continue
            try:
                ep_id = int(ep_id)
            except (ValueError, TypeError):
                continue
            try:
                dist = float(hit.get("score"))
            except (TypeError, ValueError):
                dist = 1.0
            if ep_id not in ep_dist:
                ordered_ids.append(ep_id)
                ep_dist[ep_id] = dist
                ep_vec_id[ep_id] = hit.get("id")
            elif dist < ep_dist[ep_id]:
                ep_dist[ep_id] = dist
                ep_vec_id[ep_id] = hit.get("id")
        if not ordered_ids:
            return []
        results = []
        surfaced_vec_ids: List[Any] = []
        surfaced_ep_ids: List[int] = []
        for ep_id in ordered_ids:
            # Distance-derived relevance instead of a flat 1.0. Drop hits below
            # the floor so semantically irrelevant episodes aren't injected.
            relevance = 1.0 - ep_dist[ep_id]
            if relevance < 0.0:
                relevance = 0.0
            elif relevance > 1.0:
                relevance = 1.0
            if relevance < self.MIN_VECTOR_RELEVANCE:
                continue
            ep = self.get_episode(ep_id)
            if ep:
                # Same [0, 1] scale and same recency shaping as the substring
                # path (a row with no timestamp is left untouched).
                ep["relevance_score"] = self._shape_by_recency(
                    relevance, ep.get("timestamp"))
                results.append(ep)
        # ORDER by the shaped score (§4LA: shaping without re-sorting left a
        # 2-month-old episode above a 2-week-old better one), THEN cut
        results.sort(key=lambda e: e.get("relevance_score", 0.0), reverse=True)
        results = results[:limit]
        for ep in results:
            surfaced_ep_ids.append(ep["id"])
            if ep_vec_id.get(ep["id"]):
                surfaced_vec_ids.append(ep_vec_id[ep["id"]])
        if not credit:
            # the caller credits what actually reaches the prompt (§4LA: the
            # bus credited every candidate of every sub-query)
            return results
        # The scoped path bypasses search_advanced's blanket stats bump, so
        # credit reinforcement HERE — and only to the episode rows that were
        # actually surfaced, which is what the spaced-repetition fields are
        # supposed to mean.
        if scoped_query and surfaced_vec_ids:
            bump = getattr(vector_memory, "bump_retrievals", None)
            if callable(bump):
                try:
                    bump(surfaced_vec_ids)
                except Exception as exc:
                    logger.debug("episode retrieval bump failed: %s", exc)
        # Episode-row credit (F8) is NOT gated on `scoped_query`. That gate
        # exists solely to stop the VECTOR counter being double-bumped on the
        # path where search_advanced already counted; nothing else writes
        # episodes.access_count, so inheriting the gate would simply leave the
        # fallback path's episodes permanently at zero credit — evict-first
        # forever despite being surfaced. Same reason it is outside the
        # `surfaced_vec_ids` check: an episode with no vector twin id is still
        # a surfaced episode.
        self._credit_surfaced_episodes(surfaced_ep_ids)
        return results

    def search_by_outcome(self, success: bool, limit: int = 10) -> List[Dict]:
        """Find episodes by outcome (success/failure). Useful for System 3
        crisis pivots that need to find past recovery strategies."""
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    """SELECT * FROM episodes WHERE outcome_success = ?
                       ORDER BY timestamp DESC LIMIT ?""",
                    (1 if success else 0, limit),
                )
                return [dict(row) for row in cursor]

    def _get_recent(self, conn, limit: int) -> List[Dict]:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(
            "SELECT * FROM episodes ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        return [dict(row) for row in cursor]

    def _mention_hits(self, conn, target: str, actions: bool = True) -> list:
        t = str(target or "").strip().lower()
        if len(t) < 3:
            return []
        rx = re.compile(r"(?<![\w])" + re.escape(_fold(t)) + r"(?![\w])")
        # (§4LA) …and in the other script or an inflected form: "elena"
        # finds "Έλενα", "Έλενα" finds "της Έλενας".
        # §5AS (G1): the cross-script rule (h dropped, y→i, up to two more
        # letters for a Greek ending) ran over EVERY word, so a Latin name took
        # any Latin word that folded near it: "tony" deleted the episodes with
        # "tonight", "chris" "crisis", "alex" "Alexis", "mark" "market". A
        # Latin-script name now matches a Latin-script word only whole (`rx`;
        # "Tony's" still matches, the apostrophe ends the word). The ending is
        # allowed on a word written in Greek only, and the letter folding only
        # across scripts: a Latin target against the Greek words, a Greek
        # target also against the Latin words (whole, no ending).
        _lt = _latin(t)
        lrx = re.compile(r"(?<![\w])" + re.escape(_lt) + (r"\w{0,2}" if len(_lt) >= 4 else "") + r"(?![\w])")
        lrx_whole = (re.compile(r"(?<![\w])" + re.escape(_lt) + r"(?![\w])") if _GREEK_CHAR_RE.search(t) else None)

        # §5AS r2 (S2-m3): three shapes the narrowing lost, and no more —
        #  · digits after a Latin name ("kosmas2.txt");
        #  · a genitive "s" with no apostrophe on a CAPITALISED word ("Elenas Geburtstag"; "the elenas of this
        #    world" and "the roses need water" stay unmatched);
        #  · a name of several words written in two scripts ("Η Έλενα Papadopoulou"): word by word, each word by
        #    the one-word rules above.
        _latin_target = not _GREEK_CHAR_RE.search(t)
        _words = _fold(t).split()
        rx_digits = (re.compile(r"(?<![\w])" + re.escape(_fold(t)) + r"\d+(?![^\W\d])") if _latin_target else None)
        _genitive = _fold(t) + "s" if _latin_target and len(_words) == 1 else None

        def _word_is(tw: str, w: str) -> bool:
            if _fold(w) == tw:
                return True
            _ltw = _latin(tw)
            if _GREEK_CHAR_RE.search(w):
                lw = _latin(w)
                return lw == _ltw or (len(_ltw) >= 4 and lw.startswith(_ltw) and len(lw) - len(_ltw) <= 2)
            return False        # (a target with Greek letters against Latin words: `lrx_whole` above)

        def _word_by_word(x: str) -> bool:
            ms = list(_WORD_RE.finditer(x))
            for i in range(len(ms) - len(_words) + 1):
                run = ms[i:i + len(_words)]
                if (all(_word_is(tw, m.group(0)) for tw, m in zip(_words, run))
                        and all(not x[a.end():b.start()].strip() for a, b in zip(run, run[1:]))):
                    return True
            return False

        def _in(x: str) -> bool:
            if (rx.search(_fold(x)) or lrx.search(_latin_of_greek_words(x))
                    or (lrx_whole is not None and lrx_whole.search(_latin(x)))):
                return True
            if rx_digits is not None and rx_digits.search(_fold(x)):
                return True
            if _genitive and any(m.group(0)[:1].isupper() and _fold(m.group(0)) == _genitive
                                 for m in _WORD_RE.finditer(x)):
                return True
            return len(_words) > 1 and _word_by_word(x)

        def _names(x) -> bool:
            x = str(x or "")
            if _in(x):
                return True
            # §4WN r9: the stored arguments are JSON ("Dear guests,\\nElena") — the
            # escape's "n" defeated the word boundary; read the decoded view too
            d = _decoded_view(x)
            return d != x and _in(d)
        # every row: an ASCII target must still find "René" (r8 review);
        # 21 ms on the live 400-episode store. The ACTIONS too (§4LA: a recall
        # result naming Elena survived "forget Elena")
        # §4WN r2: + topic (C4 stores the previous owner message's words there and
        # in the vector twin — "forget Elena" reported 0 and left her name in both)
        rows = conn.execute("SELECT id, trigger, context, outcome, lesson, timestamp, topic FROM episodes").fetchall()
        acts: Dict[int, list] = {}
        if actions:
            for eid, a, r in conn.execute("SELECT episode_id, tool_args, result FROM episode_actions"):
                acts.setdefault(eid, []).extend((a, r))
        return [r for r in rows if any(_names(x) for x in (*r[1:5], r[6])) or any(_names(x) for x in acts.get(r[0], ()))]

    def mention_previews(self, target: str) -> list:
        """``[(id, trigger), …]`` of the episodes naming ``target``."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            return [(r[0], str(r[1] or "")) for r in self._mention_hits(conn, target)]

    #: how long a forgotten episode stays in ``episodes_forgotten.jsonl``
    #: (§4LA: append-only and verbatim — every column since §4MN — for
    #: this many days, then purged; it was documented as "forever")
    FORGOTTEN_RETENTION_DAYS = 30

    def _archive_path(self) -> Path:
        return Path(self.db_path).parent / "episodes_forgotten.jsonl"

    def _purge_forgotten_archive(self) -> None:
        """Drop archive lines older than the retention (best-effort)."""
        p = self._archive_path()
        if not p.exists():
            return
        cutoff = time.time() - self.FORGOTTEN_RETENTION_DAYS * 86400
        try:
            keep = []
            for ln in p.read_text(encoding="utf-8").splitlines():
                try:
                    if float(json.loads(ln).get("forgot_at") or 0) >= cutoff:
                        keep.append(ln)
                except Exception:  # noqa: BLE001 — an unreadable line is dropped
                    continue
            # §4MN: a unique temp name (two purges no longer share one) and
            # fsynced before the swap
            tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write("".join(k + "\n" for k in keep))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, p)
        except OSError:
            pass

    @_reports_removed("episodes", "count")   # §5AS r3 (T3-B1): the store watch follows the delete
    def delete_episodes(self, ids, vector_memory=None, reason: str = "") -> int:
        """Delete the given episodes (archived with their actions, what was
        forgotten and when, to ``episodes_forgotten.jsonl`` first — nothing is
        deleted when the archive cannot be written; the archive keeps
        ``FORGOTTEN_RETENTION_DAYS``) and their vector twins. A twin that
        could not be deleted is LOGGED and listed in ``last_twin_failures``
        (§4LA: it was swallowed while the user was told it worked)."""
        ids = [int(i) for i in ids or []]
        self.last_twin_failures = []
        self.last_archive_failed = False
        if not ids:
            return 0
        with self._lock, closing(sqlite3.connect(self.db_path)) as conn:
            q = ",".join("?" * len(ids))
            conn.row_factory = sqlite3.Row
            rows = conn.execute(f"SELECT * FROM episodes WHERE id IN ({q})", ids).fetchall()
            if not rows:
                return 0
            try:
                now = time.time()
                with open_append(self._archive_path()) as fh:
                    for r in rows:
                        # §4MN: EVERY column — the archive dropped the label
                        # (outcome_success), req_id, cluster and the actions'
                        # success, so a forget could not be undone faithfully
                        acts = [dict(a) for a in conn.execute(
                            "SELECT * FROM episode_actions WHERE episode_id = ? ORDER BY action_order",
                            (r["id"],)).fetchall()]
                        rec = dict(r)
                        rec.update({"actions": acts, "forgot": reason, "forgot_at": now})
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    # durable BEFORE the delete commits (the graph archive
                    # fsyncs too) — a crash between them must not lose both
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError as e:
                # NOTHING was deleted (the archive comes first) — and that is
                # not "already gone" (§4MD M8: a privacy request was told so)
                logger.warning("episode archive write failed (%s): nothing deleted", e)
                self.last_archive_failed = True
                return 0
            found = [r["id"] for r in rows]
            conn.executemany("DELETE FROM episode_actions WHERE episode_id = ?", [(i,) for i in found])
            conn.executemany("DELETE FROM episodes WHERE id = ?", [(i,) for i in found])
            conn.commit()
            # §4WN (A8): a forgotten episode's twin that a live duplicate
            # (identical text) shares is handed to it, not deleted
            heirs = self._live_twin_heirs(conn, [
                (r["id"], r["trigger"], r["lesson"], r["topic"] if "topic" in r.keys() else "")
                for r in rows])
            # §4MN: the purge rewrites the archive — under the same lock, or a
            # concurrent forget's lines are lost between its read and its swap
            self._purge_forgotten_archive()
        coll = getattr(vector_memory, "collection", None)
        _repoint = getattr(vector_memory, "forget_episode", None)
        if coll is not None:
            for i in found:
                try:
                    if i in heirs and callable(_repoint):
                        if _repoint(i, heir=heirs[i][0], document=heirs[i][1],  # pylint: disable=not-callable
                                    heir_timestamp=heirs[i][2]) is False:
                            raise RuntimeError("twin repoint failed")
                        continue
                    coll.delete(where={"$and": [{"type": "episode"}, {"episode_id": int(i)}]})
                except Exception as e:  # noqa: BLE001
                    self.last_twin_failures.append(i)
                    logger.warning("episode %s deleted but its vector twin was NOT (%s) — recall may still show "
                                   "it until the next reconcile", i, e)
        return len(found)

    def every_row(self) -> List[dict]:
        """§5BI: every past request, whole, without its actions. Raises what sqlite raises."""
        with self._lock, closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            return [{**dict(r), "actions": []} for r in conn.execute("SELECT * FROM episodes ORDER BY id")]

    def rewrite_episodes(self, edit, vector_memory=None, reason: str = "") -> int:
        """§5BI: ``edit(row)`` gives a changed copy of the row (with its ``actions``), None to delete it, or the row itself.
        A changed row is archived as a deleted one is, and its search copy is written again. How many changed or went."""
        with self._lock, closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            acts: Dict[int, list] = {}
            for a in conn.execute("SELECT rowid AS row_number, * FROM episode_actions ORDER BY action_order"):
                acts.setdefault(a["episode_id"], []).append(dict(a))
            gone, changed = [], []
            for r in conn.execute("SELECT * FROM episodes").fetchall():
                old = {**dict(r), "actions": acts.get(r["id"], [])}
                new = edit(old)
                if new is None:
                    gone.append(old["id"])
                elif new != old:
                    changed.append((old, new))
            if changed:
                with open_append(self._archive_path()) as fh:            # before the change, like a delete
                    for old, _new in changed:
                        fh.write(json.dumps({**old, "forgot": reason, "forgot_at": time.time(), "cut": True},
                                            ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            for old, new in changed:
                conn.execute("UPDATE episodes SET trigger = ?, context = ?, outcome = ?, lesson = ?, topic = ? WHERE id = ?",
                             (new["trigger"], new["context"], new["outcome"], new["lesson"], new["topic"], old["id"]))
                conn.executemany("UPDATE episode_actions SET tool_args = ?, result = ? WHERE rowid = ?",
                                 [(a["tool_args"], a["result"], a["row_number"]) for a in new["actions"]])
            conn.commit()
        for old, new in changed:
            if vector_memory is not None and (old["trigger"], old["lesson"], old["topic"]) != (
                    new["trigger"], new["lesson"], new["topic"]):
                vector_memory.forget_episode(old["id"])
                self._ingest_episode_vector(old["id"], new["trigger"], new["lesson"], vector_memory, when=old["timestamp"],
                                            topic=new["topic"])
        n = self.delete_episodes(gone, vector_memory, reason=reason) if gone else 0
        if gone and not n:
            raise OSError("the past requests could not be archived")
        return len(changed) + n

    def count_mentions(self, target: str) -> int:
        """How many episodes name ``target`` (trigger, outcome, context,
        lesson or an action's args/result; any script; inflected)."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            return len(self._mention_hits(conn, target))

    def forget_mentions(self, target: str, vector_memory=None) -> int:
        """Delete the episodes that NAME ``target`` — `forget`'s episode leg for
        a person of the owner's family (one deletion path: `delete_episodes`)."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            ids = [r[0] for r in self._mention_hits(conn, target)]
        return self.delete_episodes(ids, vector_memory, reason=str(target).strip().lower())

    @staticmethod
    def project_title_is_distinctive(title: str, live_titles=()) -> bool:
        """§4MJ: may a deleted project's TITLE identify its episodes?
        Only a title of ≥2 words or ≥8 characters ("Meta", "TinyAI" name
        other things), and one that no live project's title contains or is
        contained in (a deleted "Chess Coach" vs the live "Chess Coach v3",
        a deleted "WebOS" vs the live "WebOS")."""
        t = _fold(str(title or "").strip().lower())
        if not t or (len(t.split()) < 2 and len(t) < 8):
            return False
        for lt in live_titles or ():
            l = _fold(str(lt or "").strip().lower())
            if l and (t in l or l in t):
                return False
        return True

    def project_mention_ids(self, project_id: str, title: str = "", live_titles=()) -> list:
        """Ids of the episodes that name a deleted project — by its id, and
        by its title when the title is distinctive (see above)."""
        # The episode's OWN text only (trigger, context, outcome, lesson) —
        # not its tool results: a `manage_projects list` result names every
        # project, and matched "If I meet this person…" to "Mini AI v3"
        with closing(sqlite3.connect(self.db_path)) as conn:
            ids = {r[0] for r in self._mention_hits(conn, str(project_id or ""), actions=False)} if project_id else set()
            if title and self.project_title_is_distinctive(title, live_titles):
                ids |= {r[0] for r in self._mention_hits(conn, str(title), actions=False)}
        return sorted(ids)

    def forget_project(self, project_id: str, title: str = "", live_titles=(), vector_memory=None) -> int:
        """§4MJ: a hard-deleted project's episodes are forgotten with it (16%
        of episodes named a deleted project and were recalled for unrelated
        turns). Archived through `delete_episodes` like every deletion."""
        ids = self.project_mention_ids(project_id, title, live_titles)
        return self.delete_episodes(ids, vector_memory, reason=f"project deleted: {project_id}")

    @_reports_removed("episodes", "count")   # §5AS r3 (T3-B1): the store watch follows the delete
    def wipe_all(self) -> int:
        """`reset_all`'s episode leg (§4LA): every episode and action row.
        A wipe the owner confirmed — not archived."""
        with self._lock, closing(sqlite3.connect(self.db_path)) as conn:
            n = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            conn.execute("DELETE FROM episode_actions")
            conn.execute("DELETE FROM episodes")
            conn.commit()
        return int(n or 0)

    def _marked_ids(self, conn, rid: str, trg: str) -> list:
        """The episode of request ``rid``; without one the most recent that records exactly the request ``trg``."""
        if rid:
            return [r[0] for r in conn.execute("SELECT id FROM episodes WHERE req_id = ?", (rid,))]
        return [r[0] for r in conn.execute(
            "SELECT id FROM episodes WHERE trigger = ? ORDER BY timestamp DESC LIMIT 1", (trg,))] if trg else []

    def undo_owner_mark(self, req_id: str, trigger: str = "", profile_memory=None) -> int:
        """§5BH: the owner's 👍 takes back what a 👎 or a correction of theirs had set (``OWNER_MARKS``): the note goes,
        and the episode is a success again when it was one before the mark. A failure it had for another reason, or a
        later "refuted", stays. Returns the rows changed."""
        rid = str(req_id or "").strip()
        trg = _redact((_hidden_scrubber(profile_memory) or (lambda s: s))(str(trigger or "")))[:500]
        n = 0
        with self._lock, closing(sqlite3.connect(self.db_path)) as conn:
            for i in self._marked_ids(conn, rid, trg) or self._marked_ids(conn, "", trg):
                row = conn.execute("SELECT outcome, req_id FROM episodes WHERE id = ?", (i,)).fetchone()
                if rid and row[1] and row[1] != rid:
                    continue                          # the same words in another request: its mark is not this one's
                rest, others, was_good, mine = str(row[0] or ""), "", False, False
                while True:
                    note = next((x for x in (*_OWNER_NOTES, REFUTED_NOTE) if rest.startswith(f"[{x}] ")), None)
                    if note is None:
                        break
                    rest = rest[len(note) + 3:]
                    if note in _OWNER_NOTES:
                        mine, was_good = True, was_good or not note.endswith(_FAILED_BEFORE)
                    else:
                        others += f"[{note}] "
                if mine:
                    conn.execute("UPDATE episodes SET outcome = ?, outcome_success = CASE WHEN ? THEN 1 ELSE "
                                 "outcome_success END WHERE id = ?", (others + rest, was_good and not others, i))
                    n += 1
            conn.commit()
        return n

    def mark_outcome(self, req_id: str, success: bool, note: str = "", trigger: str = "",
                     profile_memory=None) -> int:
        """Relabel the episode recorded for request ``req_id`` (§4LA: a late
        REFUTED verdict or the owner's correction left 142 episodes saying
        SUCCESS, and they were handed out as how-to and recovery evidence).
        Returns the rows changed."""
        rid = str(req_id or "").strip()
        # §4WN r2: the stored trigger had the owner's hidden values masked (C7) —
        # matched the raw one, an owner correction never found that episode
        _scrub = _hidden_scrubber(profile_memory) or (lambda s: s)
        # r3/r4: exactly as the writer builds it — the WHOLE text masked, then cut
        # (r3 cut first to match a caller that cut; r4: a cut first can split an
        # address the mask then misses — the caller now passes the whole text)
        trg = _redact(_scrub(str(trigger or "")))[:500]
        if not rid and not trg:
            return 0
        with self._lock, closing(sqlite3.connect(self.db_path)) as conn:
            # no request id: the correction path knows the TURN's text
            ids = self._marked_ids(conn, rid, trg)
            for i in ids:
                own = note
                if note in OWNER_MARKS and not success and conn.execute(
                        "SELECT outcome_success FROM episodes WHERE id = ?", (i,)).fetchone()[0] == 0:
                    own = note + _FAILED_BEFORE           # §5BH: what `undo_owner_mark` may not turn into a success
                # §4WN (C3): the note is PREFIXED whole — a `substr(…, 1, 1000)`
                # here cut the outcome's TAIL (its status) that the writer kept
                conn.execute("UPDATE episodes SET outcome_success = ?, outcome = ? || outcome "
                             "WHERE id = ? AND outcome NOT LIKE ?",
                             (1 if success else 0, (f"[{own}] " if note else ""), i, f"[{note}%"))
            conn.commit()
            return len(ids)

    def get_episode(self, episode_id: int) -> Optional[Dict]:
        """Retrieve a full episode with its actions."""
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM episodes WHERE id = ?", (episode_id,)
                ).fetchone()
                if not row:
                    return None
                episode = dict(row)
                actions = conn.execute(
                    '''SELECT tool_name, tool_args, result, success
                       FROM episode_actions WHERE episode_id = ?
                       ORDER BY action_order''',
                    (episode_id,)
                ).fetchall()
                episode["actions"] = [dict(a) for a in actions]
                return episode

    def get_recent_episodes(self, limit: int = 10) -> List[Dict]:
        """Return the most recent episodes (without action details)."""
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                return self._get_recent(conn, limit)

    def get_episodes_by_cluster(self, cluster_id: str, limit: int = 10) -> List[Dict]:
        """Return episodes in a specific cluster."""
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    '''SELECT * FROM episodes WHERE cluster_id = ?
                       ORDER BY timestamp DESC LIMIT ?''',
                    (cluster_id, limit)
                )
                return [dict(row) for row in cursor]

    # §4WN (A7): `mark_consolidated` / `get_unconsolidated` are gone — no
    # caller since §4NM; the `consolidated` column stays (old rows carry it)
    # but nothing orders, selects or counts by it (§4WR: no report counts it).

    @staticmethod
    def _relative_age(timestamp) -> str:
        """Render an epoch timestamp as a compact relative age ("3d ago").

        Returns "" for a missing / unparseable timestamp so renderers degrade
        to their previous output instead of printing junk."""
        try:
            ts = float(timestamp)
        except (TypeError, ValueError):
            return ""
        if ts <= 0:
            return ""
        delta = max(0.0, time.time() - ts)
        minutes = delta / 60.0
        if minutes < 1:
            return "just now"
        if minutes < 60:
            return f"{int(minutes)}m ago"
        hours = minutes / 60.0
        if hours < 24:
            return f"{int(hours)}h ago"
        days = hours / 24.0
        if days < 30:
            return f"{int(days)}d ago"
        months = days / 30.44
        if months < 12:
            return f"{int(months)}mo ago"
        return f"{days / 365.25:.1f}y ago"

    @staticmethod
    def format_episode(ep: Dict) -> str:
        """Render ONE episode as a single compact line.

        Shared by `format_for_context` (blob rendering, legacy callers) and
        the MemoryBus per-item fetcher — one episode per RRF item so fusion
        can rank episodes individually instead of treating the whole tier
        as a single rank-1 blob.

        Includes a RELATIVE date (`[3d ago]`) — without it the model could not
        tell an episode from yesterday from one six months old, which is the
        difference between "this is how the system behaves" and "this is how
        the system used to behave"."""
        age = EpisodicMemory._relative_age(ep.get("timestamp"))
        # §4MJ: six stored outcomes carry raw `<tool_call>` markup — rendered
        # into the prompt it reads as a call to make
        ep = dict(ep)
        ep["outcome"] = _strip_call_markup(str(ep.get("outcome") or "unknown"))
        entry = (
            f"- [{ep.get('cluster_id') or 'general'}] "
            f"{('[' + age + '] ') if age else ''}"
            f"Trigger: {ep['trigger'][:100]} | "
            f"Outcome: {'SUCCESS' if ep.get('outcome_success') else 'FAILURE'} — "
            f"{ep.get('outcome', 'unknown')[:100]}"
        )
        if ep.get("lesson"):
            entry += f" | Lesson: {ep['lesson'][:100]}"
        if is_moving_target_question(ep.get("trigger")):
            # §4MM: the answer was true on its day only — say so wherever it
            # is shown (recall), so it is never read as the current value
            entry += (f" | ⚠ a moving-target answer from {age or 'an earlier day'} — "
                      f"the value may have changed; check a current source")
        return entry

    def format_for_context(self, episodes: List[Dict], max_chars: int = 2000) -> str:
        """Format episodes for injection into LLM context."""
        if not episodes:
            return ""
        lines = ["### RELEVANT PAST EPISODES (from prior sessions — for reference only, NOT events in the current conversation):"]
        used = 0
        for ep in episodes:
            entry = self.format_episode(ep)
            if used + len(entry) > max_chars:
                lines.append(f"[... +{len(episodes) - len(lines) + 1} more episodes]")
                break
            lines.append(entry)
            used += len(entry)
        return "\n".join(lines)

    def count(self) -> int:
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                return conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]

    def live_episode_ids(self):
        """Every live episode id, or None when the store cannot be read.

        The complete set, deliberately unbounded by any LIMIT: its consumer
        (`VectorMemory.reconcile_indexes`) deletes the vector rows whose
        `episode_id` is NOT in it, so a truncated set would read live
        episodes as orphans. None means "could not prove anything" and skips
        that arm entirely — an empty set is a real, different answer (an
        episode store that HELD episodes and no longer does, whose every
        episode vector IS an orphan).

        ⚠ Which is why the `except → None` guard was not enough (§4GJ round
        4). `__init__` CREATES the schema, so the likeliest way this store
        goes empty — `episodic_memory.db` deleted, relocated, or pointed at
        a new memory dir — produces an empty TABLE, not an error: the guard
        cannot fire, the answer is `set()`, and the reaper reads every
        episode vector as an orphan. Measured: a fresh store answered
        `set()` and 3 of 3 episode vectors were deleted. The vector twins
        are the only semantic-recall copy of an episode's trigger and
        lesson, so that is not a cache being dropped.

        The discriminator is the AUTOINCREMENT high-water mark. `id INTEGER
        PRIMARY KEY AUTOINCREMENT` gives the table a `sqlite_sequence` row
        the first time anything is inserted, and DELETE does not remove it —
        so "empty with a sequence" is a store that emptied (a real, provable
        `set()`), and "empty with no sequence" is a store that never held an
        episode at all, which proves nothing about the vectors. Say None.

        The complement of `reconcile_vector_index`, which repairs the other
        direction (a live episode whose vector twin never landed)."""
        try:
            with self._lock:
                with closing(sqlite3.connect(self.db_path)) as conn:
                    ids = {int(r[0]) for r in
                           conn.execute("SELECT id FROM episodes").fetchall()}
                    if ids:
                        return ids
                    try:
                        seq = conn.execute(
                            "SELECT seq FROM sqlite_sequence WHERE name = ?",
                            ("episodes",)).fetchone()
                    except sqlite3.Error:
                        # No `sqlite_sequence` at all — a schema this method
                        # does not recognise. Unproven, so: None.
                        seq = None
                    if not seq:
                        logger.warning(
                            "live_episode_ids: the episode table is empty and "
                            "has never held a row (%s) — this is a FRESH or "
                            "rebuilt store, not an emptied one, so the "
                            "episode-vector reconcile is skipped rather than "
                            "reaping every twin", self.db_path)
                        return None
                    return set()
        except Exception as e:  # noqa: BLE001 — unreadable ≠ empty
            logger.warning("live_episode_ids failed (%s); the episode-vector "
                           "reconcile will be skipped, not run blind", e)
            return None
