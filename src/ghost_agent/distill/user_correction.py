"""Detect when the user's *next* message is a correction of the agent's
prior turn.

Why this exists
---------------
``outcome_heuristics.py`` promotes UNKNOWN→FAILED only when a turn's
*own shape* signals a non-productive run (runtime abort markers,
selector thrashing, repeated identical tool errors). That covers the
mechanically-stuck failure mode but misses the dominant interactive-
chat failure mode: the agent confidently produced an answer that was
*wrong*, the user pushed back, and we want to learn from it.

The cheapest, most reliable supervisor for an interactive agent is the
human already in the loop. If their next message is a correction
("no", "that's wrong", "actually I meant…", or a rephrase of the same
ask), the prior assistant turn was FAILED — by the user's own
verdict, no validator required. This module is the predicate that
spots those messages.

Design
------
Pure-function classifier with **two independent signals**; promotion
requires BOTH to fire. Designed to err on the side of *missed*
corrections rather than *false-positive* corrections — false-positive
lessons poison retrieval, missed lessons just don't help (and the
biological backstop will catch them later if the trajectory sticks
around).

  Signal A — explicit correction phrase.
    Regex match against a curated phrase list anchored at the start
    of the user's message: "no", "wrong", "that's not right",
    "actually I meant", "try again", "you misunderstood", etc.
    Anchored — a phrase appearing mid-sentence after a user's own
    discussion does NOT fire. Cheap, deterministic.

  Signal B — semantic rephrase of the prior user request.
    Token-overlap (Jaccard on lowered, stop-stripped tokens) between
    the previous user message and the current one. A high overlap
    means the user is re-asking the same question, which is strong
    evidence that the assistant's response was inadequate. Threshold
    is conservative (≥ 0.4) — typical follow-up clarifications share
    much of the original wording.

  Promotion verdict.
    ``is_correction = True`` only when BOTH signals fire. The
    rationale is in the audit comment in ``handle_chat``: a single
    signal has too many false positives ("No, I think you're right"
    is not a correction; a rephrase that just adds context isn't
    necessarily a correction). Two independent signals dramatically
    cuts FP rate at the cost of missing some genuine corrections.

The classifier is purely lexical — no LLM call, no embeddings, no
external dependencies. A future enhancement could add a small LLM
judge for ambiguous cases (one signal fires but not both), but that
expands the failure surface and is intentionally deferred until the
heuristic-only version proves it's missing the most important
corrections.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


# ---------- Signal A: correction phrases ----------------------------

# Anchored at the start of the user's message (allowing leading
# punctuation / whitespace). The intent is to fire on direct
# rebuttals, not on phrases that happen to appear mid-thought.
_CORRECTION_PHRASES = (
    r"no\b",
    r"nope\b",
    r"wrong\b",
    r"that[' ]?s\s+(?:not|wrong|incorrect)",
    r"that[' ]?s\s+not\s+(?:right|correct|what)",
    r"that\s+(?:isn[' ]?t|is\s+not)\s+(?:right|correct|what)",
    r"actually\b",
    r"i\s+(?:meant|said|asked)",
    r"i\s+didn[' ]?t\s+(?:mean|say|ask)",
    r"you\s+(?:misunderstood|misread|missed|got\s+it\s+wrong)",
    r"try\s+again\b",
    r"that[' ]?s\s+(?:still\s+)?(?:wrong|incorrect|not\s+it)",
    r"not\s+(?:what|quite)\s+(?:i|what)",
    r"incorrect\b",
    r"that[' ]?s\s+the\s+wrong\s+",
    r"re[- ]?do\b",
    r"redo\s+(?:it|that|this)",
    r"start\s+over\b",
    r"this\s+is\s+wrong\b",
    r"that\s+failed\b",
    r"didn[' ]?t\s+work\b",
    r"doesn[' ]?t\s+work\b",
    # Polite forms — same intent.
    r"actually,?\s+",
    r"hmm,?\s+(?:no|not)",
    # §4UB (evaluation: "όχι, λάθος" was no candidate — the gate read English only). Greek, with or without
    # the accents: no / wrong / that's not it / I didn't mean / try again / it doesn't work
    r"[όο]χι\b",
    r"λ[άα]θος\b(?!\s+μου)",                   # review r2: "λάθος μου" is the owner owning up
    r"δεν\s+[εέ][ίι]ναι\s+(?:αυτ[όο]|σωστ[όο]|[έε]τσι)\b",
    # review r1: "δεν είπα στη μαμά" (I didn't tell mom) is no correction — the bare verb needs "αυτό"/"έτσι"
    r"δεν\s+(?:εννοο[ύυ]σα|(?:ζ[ήη]τησα|ρ[ώω]τησα|ε[ίι]πα)\s+(?:αυτ[όο]|[έε]τσι)\b)",
    r"(?:ξανα|ξαν[άα]\s+)προσπ[άα]θησε",
    r"ξαν[άα]\s+απ[όο]\s+την\s+αρχ[ήη]",
    # review r1: "δεν δουλεύει το wifi, βρες μου τεχνικό" is a new problem — only "it doesn't work" said about
    # what was just done (the end of the message, or ακόμα/πάλι/ακόμη after it); "μάλλον δεν" is gone
    r"δεν\s+(?:δουλε[ύυ]ει|λειτουργε[ίι]|δο[ύυ]λεψε|λειτο[ύυ]ργησε)\s*(?:(?:ακ[όο]μα|ακ[όο]μη|π[άα]λι)\s*)?(?:$|[.!;,])",
)

#: §4US (evaluation 11-16: "well you are wrong. its only 160kn away" was no candidate — over 743 owner turns
#: since 10-07 the gate passed 5, all "no, it's fine…", and missed every real correction: "you didn't generate an
#: image", "i don't like it… i told you…", "well you are wrong"). The direct forms, said to the agent or about
#: what it did; the judge (`adjudication_prompt`) still decides each one
_CORRECTION_PHRASES_4US = (
    r"you(?:[' ]?re|\s+are|\s+were)\s+(?:wrong|mistaken|incorrect|confused)\b",
    r"(?:that|this|it)(?:[' ]?s|\s+is|\s+was)\s+(?:wrong|incorrect|not\s+(?:right|correct|true))\b",
    r"not\s+(?:true|correct|right)\b",
    r"you\s+(?:didn[' ]?t|did\s+not|haven[' ]?t|have\s+not|forgot|ignored|made\s+a\s+mistake)\b",
    r"(?:it|this|that)\s+(?:still\s+)?(?:doesn[' ]?t|does\s+not|didn[' ]?t|did\s+not)\s+work\b",
    r"i\s+(?:told|asked)\s+you\b",
    r"i\s+don[' ]?t\s+like\s+(?:it|this|that)\b",
    # Greek: you are wrong / you made a mistake / you didn't do it
    r"(?:κ[άα]νεις|[έε]κανες|[έε]χεις)\s+λ[άα]θος\b",
    r"δεν\s+(?:το\s+)?[έε]κανες\b",
)
#: §4US: what may come before the correction itself — "well, you are wrong", "but that's not right", "hmm no"
_CORRECTION_LEAD = r"(?:(?:well|but|hmm+|uh+|um+|ok(?:ay)?|so|nah|sorry|ghost|ε+|ρε|μα|ωχ)[,.!…]*\s+)?"

_CORRECTION_RE = re.compile(
    r"^\s*" + _CORRECTION_LEAD + r"(?:" + "|".join(_CORRECTION_PHRASES + _CORRECTION_PHRASES_4US) + r")",
    re.IGNORECASE,
)
#: §4US review r1: the openers that may promote WITHOUT a judge (`contradicts is None`: phrase + rephrase) are the
#: ones from before §4US — the wider gate is for the JUDGE ("ok no worries, then search the weather tomorrow"
#: rephrases the last request and would mark it FAILED on a judge timeout). Like the rebuttal clause: judge-only
_CORRECTION_RE_LEXICAL = re.compile(
    r"^\s*(?:" + "|".join(_CORRECTION_PHRASES) + r")",
    re.IGNORECASE,
)


# ---------- Signal C: negated-clause rebuttal (§4IA, 2026-09-17) ------
#
# THE LIVE MISS. "eckit is not internal and you can request gribs from mars
# as a public user" corrected a reply that had said "eckit is ECMWF's
# internal C++ library". No anchored phrase (Signal A) and no rephrase of
# the prior request (Signal B: Jaccard 0.1) — the turn stayed `passed` until
# the human clicked 👎 forty minutes later. The shape is a NEGATED CLAUSE
# whose subject AND object both come from the assistant's reply: the user
# is denying something the reply asserted.
#
# Measured over 1490 consecutive live turn pairs (2026-07-07..09-17): 24
# candidates (1.6%), of which roughly a third are genuine corrections and
# the rest are birthdays ("kosmas was born march …"), questions ("at what
# date is mars …"), tests and philosophy. So this is a CANDIDATE gate for
# the judge (`adjudication_prompt`), never a promoter: a rebuttal clause
# promotes only when a judge rules `corrects=true`. Cost: ~1 judge call per
# 62 turns on top of Signal A's 1 per 100.
#: ⚠ Every alternative here NEGATES. A first draft listed the bare copulas
#: (`is|are|was|were`) with an optional `not` after them, so "the ball is
#: going straight up" and "kosmas was born march" were "negated clauses"
#: — the corpus count above was taken with that draft and was inflated;
#: the pin `test_plain_copula_is_not_a_negation` holds the line.
_NEGATION = (
    r"(?:(?:is|are|was|were)\s+not|isn['’]?t|aren['’]?t|wasn['’]?t|weren['’]?t|"
    r"does\s+not|doesn['’]?t|do\s+not|don['’]?t|did\s+not|didn['’]?t|"
    r"has\s+not|hasn['’]?t|have\s+not|haven['’]?t|cannot|can['’]?t|"
    r"should\s+not|shouldn['’]?t|never)"
)
_REBUTTAL_CLAUSE_RE = re.compile(
    r"(?P<subj>[A-Za-z][\w\-\.]*(?:\s+[A-Za-z][\w\-\.]*){0,3})\s+"
    + _NEGATION +
    r"\s+(?P<obj>[A-Za-z][\w\-\.]*(?:\s+[A-Za-z][\w\-\.]*){0,4})",
    re.IGNORECASE,
)
#: How far into the message a rebuttal clause is looked for. A correction
#: opens with its point; a clause buried in paragraph four is commentary.
REBUTTAL_SCAN_CHARS = 600


def rebuttal_clause(current_user_text, prev_assistant_response) -> Optional[str]:
    """The first clause of the form ``<subject> <negation> <object>`` whose
    subject and object content tokens BOTH appear in the assistant's prior
    reply — i.e. a denial of something the reply said. ``None`` otherwise
    (also for empty / non-string input). Pure."""
    cur = current_user_text if isinstance(current_user_text, str) else ""
    rep = prev_assistant_response if isinstance(prev_assistant_response, str) else ""
    if not cur or not rep:
        return None
    reply_tokens = _content_tokens(rep)
    if not reply_tokens:
        return None
    for m in _REBUTTAL_CLAUSE_RE.finditer(cur[:REBUTTAL_SCAN_CHARS]):
        subj = _content_tokens(m.group("subj"))
        obj = _content_tokens(m.group("obj"))
        if subj and obj and (subj & reply_tokens) and (obj & reply_tokens):
            return m.group(0)
    return None


def is_correction_candidate(current_user_text, prev_assistant_response, *, read_as_candidate: bool = False) -> bool:
    """THE cheap gate in front of the judge: an anchored correction phrase
    (Signal A) OR a rebuttal clause against the reply (Signal C). One
    authority — the caller must not keep a private copy of either test.

    ``read_as_candidate`` (§5CC): the model read the message and it is neither plain thanks nor a greeting
    (``selfhood.intent.may_correct``) — asked about every such message the judge found 9 corrections of 9 (5 false ones in 531), where the
    phrases found 5 ("the dashboard is still empty" opens like nothing). JUDGE-ONLY, and for the MOOD only:
    ``classify_user_correction`` still promotes the prior turn on a phrase or a rebuttal clause alone, so a message let
    in this way can make the agent feel corrected and can never relabel a turn."""
    if not (isinstance(current_user_text, str) and current_user_text.strip()):
        return False
    return (has_correction_phrase(current_user_text)
            or rebuttal_clause(current_user_text, prev_assistant_response) is not None
            or correction_phrase_inside(current_user_text)
            or bool(read_as_candidate))


#: the phrases that count INSIDE a message: the lexical list without the ones that are ordinary sentence openers
#: there (review: "Thanks! No need to …", "Book the vet. Actually, make it Thursday.", "1. no onions") — a
#: bare "no" counts only as an answer by itself ("No, …", "No - …", "No."), "actually" not at all
_INSIDE_DROPPED = (r"no\b", r"actually\b", r"actually,?\s+", r"[όο]χι\b")
_CORRECTION_INSIDE_RE = re.compile(
    r"(?:" + "|".join(tuple(p for p in _CORRECTION_PHRASES if p not in _INSIDE_DROPPED)
                      + (r"(?:no|nope|[όο]χι)\s*(?:[,.!]|[-—–]\s)",)) + r")", re.IGNORECASE)
#: where a later sentence starts: after . ! ? … (and a closing quote / bracket) AND white space, or on a new line
#: (so not inside "example.no/page", "v1.no", and not after a colon: "translate this: I said hello")
_SENTENCE_START_RE = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…]['\")\]]))[ \t]+|\n\s*")


def correction_phrase_inside(text) -> bool:
    """§4XN: a correction phrase that opens a LATER sentence of the message ("thanks. no, that's wrong — the
    port is 8080"): it never reached the judge. JUDGE-ONLY like ``read_as_candidate`` and the rebuttal clause: it lets the message in front of the judge;
    ``classify_user_correction`` still reads only the message's own opening, so this never relabels a turn by
    itself. The pre-§4US phrases only (``_CORRECTION_RE_LEXICAL``: the wide §4US openers — "well", "ok no" —
    are too common mid-message), within ``REBUTTAL_SCAN_CHARS``."""
    t = (text if isinstance(text, str) else "")[:REBUTTAL_SCAN_CHARS]
    if not t.strip():
        return False
    for m in _SENTENCE_START_RE.finditer(t):                         # (the opening itself is Signal A)
        if _CORRECTION_INSIDE_RE.match(t, m.end()):
            return True
    return False


def has_correction_phrase(text) -> bool:
    """Signal A on its own — does this message OPEN like a correction?

    Exposed because it is the CHEAP GATE for the adjudicated second signal:
    the caller must be able to ask "is this even a candidate?" without paying
    for a judge, and it must ask with the SAME regex this module promotes on.
    Measured on 1601 consecutive live turn pairs it fires 14 times (0.9%), so
    an LLM adjudication behind it costs about one call per 114 turns.

    A second private copy of this test in the caller is how the gate and the
    promotion come to disagree about what a candidate is — the one-authority
    rule this module already applies to `_content_tokens`.
    """
    head = (text if isinstance(text, str) else "").lstrip()[:240]
    return bool(head and _CORRECTION_RE.search(head))


# ---------- Affirmation veto (Signal A+B false-positive guard) -------

# An affirming follow-up can trip BOTH signals: "actually the sort you
# wrote works great, thanks" starts with a correction phrase
# ("actually") and clears the rephrase overlap by echoing the request's
# content words — yet it is PRAISE. Promoting it retracts a good lesson
# and stamps a good turn FAILED (the exact self-poisoning class the
# 2026-07-05 chess post-mortem cleaned out of vector memory). When the
# message carries a clear affirmation and NO negative marker, the
# correction verdict is vetoed.
_AFFIRMATION_RE = re.compile(
    r"\b(?:works?\s+(?:great|now|fine|perfectly|well|as\s+expected)|"
    r"it\s+works|working\s+(?:now|great|fine|perfectly)|"
    r"you\s*(?:['’]?re|are|were)\s+right|"
    r"that['’ ]?s\s+(?:right|correct|it|perfect)|"
    r"looks\s+(?:good|great|right|correct)|spot\s+on|"
    r"perfect|excellent|awesome|brilliant|well\s+done|nicely\s+done|"
    r"good\s+job|great\s+job|"
    r"exactly\s+(?:right|what\s+i\s+(?:wanted|meant|asked)))\b",
    re.IGNORECASE,
)

# Strong negative markers BLOCK the veto: "no, it works locally but
# your fix broke prod" praises nothing — the complaint must win.
# Deliberately phrase-based (no bare "error"/"exception" substrings —
# those false-positive on benign content like "no errors now"; see the
# outcome-heuristics deferred finding). A bare leading "no" also
# blocks: "No, you're right" is genuinely ambiguous, and a missed veto
# only costs a lesson — a wrongly vetoed real correction costs the
# label, so ambiguity resolves toward correction.
_NEGATIVE_MARKER_RE = re.compile(
    r"^\s*no\b|"
    r"\b(?:nope|wrong|incorrect|"
    r"not\s+(?:right|correct|working|what)|"
    r"didn['’]?t\s+work|doesn['’]?t\s+work|"
    r"isn['’]?t\s+working|stopped\s+working|"
    r"still\s+(?:broken|failing|fails|wrong|not\s+working)|"
    r"failed|failing|fails|broke|broken|"
    r"misunderstood|misread)\b",
    re.IGNORECASE,
)


# ---------- Signal B: rephrase similarity ---------------------------

# Common stopwords + question scaffolding tokens. Removing them makes
# Jaccard reflect content overlap, not boilerplate overlap (otherwise
# "what is X" vs "what is Y" overlaps on `what is`).
_STOPWORDS = frozenset(
    """
    a an the of to for in on at by from with about into over under
    is are was were be been being am
    do does did done doing
    have has had having
    can could should would may might must will shall
    i you he she it we they me him her us them my your his their our
    this that these those there here
    and or but so if then because as than though although while
    not no nor only just very really quite
    what which who whom whose where when why how
    please could would
    all every each some any many few much more less most least
    let lets gonna wanna gotta
    """.split()
)

# Word-character tokens of length ≥ 2. Drops punctuation, digits-only
# fragments, and single-character noise.
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{1,}")


def _content_tokens(text: str) -> set:
    """Return the lowercase, stopword-stripped content-token set of
    ``text``. Empty / non-string input returns the empty set."""
    if not isinstance(text, str) or not text:
        return set()
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.lower() not in _STOPWORDS
    }


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    if union == 0:
        return 0.0
    return inter / union


# ---------- Public API ----------------------------------------------


@dataclass
class CorrectionVerdict:
    """One classification's result.

    ``is_correction`` is True iff the user's current message is judged
    a correction of the prior assistant turn. ``confidence`` is in
    [0, 1]. ``signals`` lists which detectors fired, for audit and
    debugging. ``reason`` is a short string suitable for
    ``Trajectory.failure_reason``.
    """

    is_correction: bool
    confidence: float
    signals: List[str] = field(default_factory=list)
    reason: str = ""


# Tunable knobs — kept module-level so tests can monkey-patch and so
# operators can override at runtime if the FP rate proves too high or
# too low in production. The defaults are intentionally conservative.
JACCARD_REPHRASE_THRESHOLD = 0.40
"""Minimum content-token Jaccard overlap (prev_user vs current_user)
for the rephrase signal to fire. Calibrated so a user adding a
clarifying clause to their original question fires, but a wholly new
follow-up question does not."""

MIN_CURRENT_TOKENS_FOR_REPHRASE = 2
"""Rephrase signal requires the current message to contain at least
this many content tokens. A bare 'no' or 'wrong' has zero content
tokens and would trivially overlap with anything otherwise."""


#: Bounded budget for the adjudication call. It runs beside the turn, on most owner turns since
#: §5CC (on the ~0.9% that clear Signal A before) — so it gets a small ceiling and a hard failure mode (see `classify_user_correction`
#: on `contradicts=None`: every timeout falls back to today's behaviour).
ADJUDICATION_MAX_TOKENS = 200


def adjudication_prompt(*, prev_user_request: str,
                        prev_assistant_response: str,
                        current_user_text: str) -> str:
    """The Signal-B question, asked of the ASSISTANT'S ANSWER.

    ⚠ THE DISTINCTIONS THIS PROMPT EXISTS TO DRAW were all found in live
    traffic (§4EP, the 12 blocked candidates):

      * "no let's change topic, do you think covid vaccines…" — a topic
        change that opens with "no". NOT a correction.
      * "no go ahead, i give you the permission" — a permission grant.
      * "nope, nothing for now, mark the project as done" — an ANSWER to a
        question the assistant asked. Promoting it stamps a correct turn
        FAILED.
      * "Actually, you remember now — Chess Coach v3 was just a stepping
        stone…" — a message asserting a FALSE PREMISE about the assistant's
        own history (a live continuity-probe). Promoting it would teach the
        agent that its correct memory was the error. Called out explicitly
        because it is correction-SHAPED and the most damaging false positive
        available.

    Against genuine ones: "No, that's wrong. You made a mistake there. The
    correct answer is Canberra"; "no I was asking about the mysql problem";
    "that's not true. you have many mechanisms that work when i'm not
    around".
    """
    return (
        "You judge whether a user's message CORRECTS the assistant's "
        "previous answer.\n\n"
        "It is a CORRECTION only if the user asserts that something the "
        "assistant SAID is wrong, inaccurate, or answered the wrong "
        "question.\n\n"
        "It is NOT a correction if the user is:\n"
        "- changing the subject (even if the message starts with \"no\")\n"
        "- answering a question the assistant asked (\"no, nothing for "
        "now\")\n"
        "- granting permission or agreeing to proceed\n"
        "- adding new information without contradicting anything\n"
        "- asserting a premise about the assistant's own past that the "
        "assistant did not claim\n"
        # §5CC, live 2026-12-31: a mistyped name put right by its owner was ruled a correction twice
        "- fixing their OWN words: the previous request itself had a mistyped, misheard, garbled or missing word, and "
        "now they say what they meant (\"I meant Anna, not Hanna\", \"no, I meant Anna's room\"). If the previous "
        "request was clear and the assistant misread it, it IS a correction\n\n"
        "PREVIOUS USER REQUEST:\n" + (prev_user_request or "")[:800] +
        "\n\nASSISTANT'S ANSWER:\n" + (prev_assistant_response or "")[:2000] +
        "\n\nUSER'S NEXT MESSAGE:\n" + (current_user_text or "")[:800] +
        "\n\nAnswer with JSON only: {\"corrects\": true|false}"
    )


#: §4US: the judge's spellings of ``corrects`` that are read as its ruling
_RULING_KEYS = ("correct", "is_correction", "user_corrects_assistant", "user_correct_assistant")


def _ruling_of(obj) -> Optional[bool]:
    """The ruling in the judge's JSON object, read from its TOP-LEVEL keys, or None when it gives none."""
    if not isinstance(obj, dict):
        return None
    if "corrects" in obj:
        val = obj.get("corrects")
        return val if isinstance(val, bool) else None
    # §4US (evaluation 11-16): the judge on Nova (Gemma E4B) answers {"correct": true} — the key without its "s" —
    # on EVERY call (8 of 8 live cases: right verdict, wrong key), so every ruling read None and no correction
    # ever reached the mood (0 since 10-07). These spellings of the asked key are read; review r1: never
    # "is_correct" / "correctness" / "correct_answer" — a small model's way of saying the ASSISTANT was right
    hits = [obj[k] for k in _RULING_KEYS if k in obj]
    if len(hits) != 1 or not isinstance(hits[0], bool) or sum(isinstance(v, bool) for v in obj.values()) != 1:
        return None
    return hits[0]


def adjudication_ruling(result) -> Optional[bool]:
    """§4VT: the judge's ruling from what `Verifier._call_llm` returns, or None when no judge ruled.

    That call returns the judge's JSON ALREADY PARSED (``{"correct": true}``), not a chat completion. The
    caller read ``result["choices"][0]["message"]["content"]`` — a key the parsed object never has — so every
    ruling was the empty string, "no judge ruled", and no correction reached the mood or the prior turn's
    label: 13 judge calls from 2026-11-11 to 11-30, 0 rulings read, 0 correction events ever. The test that
    "proved" the §4US revival faked the call with a chat completion, the one shape the real call never returns.

    The parsed object is read by its top-level keys (review: turned back into text and searched for a flat
    ``{…}``, ``{"analysis": {"corrects": false}, "corrects": true}`` read False). A chat completion is still
    read, by its text (a caller or a fake that passes one). Anything else has not ruled."""
    if not isinstance(result, dict) or not result:
        return None
    if isinstance(result.get("choices"), list):
        try:
            return parse_adjudication(str(result["choices"][0].get("message", {}).get("content", "") or ""))
        except Exception:  # noqa: BLE001
            return None
    return _ruling_of(result)


def parse_adjudication(text) -> Optional[bool]:
    """Read the judge's answer, or ``None`` when it did not give one.

    ⚠ FAILS CLOSED, and `None` is not `False`. `False` means "a judge looked
    and said no", which SUPPRESSES a promotion the lexical test might have
    made; `None` means "no judge ruled" and restores that test. Collapsing
    the two would let an unparseable reply silently veto real corrections —
    the absent-is-not-withheld rule, one module over.
    """
    import json as _json
    import re as _re
    raw = text if isinstance(text, str) else ""
    m = _re.search(r"\{[^{}]*\}", raw, _re.DOTALL)
    if not m:
        return None
    try:
        obj = _json.loads(m.group(0))
    except Exception:  # noqa: BLE001 — a judge that malforms has not ruled
        return None
    return _ruling_of(obj)


def classify_user_correction(
    *,
    prev_user_request: str,
    prev_assistant_response: str,
    current_user_text: str,
    contradicts: Optional[bool] = None,
) -> CorrectionVerdict:
    """Decide whether ``current_user_text`` is a correction of the
    assistant turn that produced ``prev_assistant_response``.

    Two-signal predicate:

      A. Anchored correction-phrase regex on ``current_user_text``.
      B. Token-overlap rephrase: Jaccard(prev_user, current_user)
         over content tokens (stopwords stripped) ≥ threshold.

    Promotion requires Signal A **and** a corroborating second signal.

    ⚠ SIGNAL B WAS A LEXICAL PROXY FOR A SEMANTIC PROPERTY (§4EP,
    2026-09-04). "Did the user re-ask the same question in similar words?"
    is not the question; "does this message assert that my previous answer
    was wrong?" is. Measured over 1601 consecutive live turn pairs, the
    conjunction promoted **2**, while 12 more fired Signal A and were
    blocked — and hand-labelling those 12 found **6 genuine corrections**
    ("No, that's wrong. The correct answer is Canberra", "no I was asking
    about the mysql problem") against 6 non-corrections that merely open
    with "no" (a topic change, a permission grant, an answer to a yes/no
    question). So Signal A alone is ~50% precise: dropping the conjunction
    would have poisoned the corpus, and keeping it costs ~70% of the
    strongest negative label the system can get.

    Neither cheap replacement separates the two classes. Measured on those
    12: Jaccard(current, prior ASSISTANT REPLY) is 0.000-0.167 for real
    corrections and 0.000-0.108 for the others, fully overlapping; "did the
    reply end with a question?" is 4/6 in BOTH classes — exactly zero
    information. Stop patching a proxy and ask the question.

    ``contradicts`` is that answer, supplied by the caller (this function
    stays pure and does no I/O — see `adjudication_prompt`):

      * ``True``/``False`` — a judge ruled; **it decides**, because a
        semantic read of the actual reply outranks a token-overlap guess.
      * ``None`` — no judge ran (offline, no client, timeout, unparseable).
        Falls back to the lexical rephrase test, i.e. **exactly today's
        behaviour**. Every failure path lands here, so the judge can only
        ever ADD promotions, never silently remove the old ones.

    ``prev_assistant_response`` is still not read here — it is the judge's
    subject, and the judge lives at the call site.

    Pure: never raises, never mutates inputs, no I/O.
    """
    # Defensive normalization. Calling code may pass None when the
    # message history is malformed; treat as empty rather than crash.
    pu = prev_user_request if isinstance(prev_user_request, str) else ""
    cu = current_user_text if isinstance(current_user_text, str) else ""
    # `prev_assistant_response` reserved for future signals.
    _ = prev_assistant_response

    signals: List[str] = []
    confidence = 0.0

    # Signal A — explicit correction phrase.
    # Truncate to the first 240 chars so a long user message that
    # happens to contain "no" mid-paragraph doesn't bleed into Signal
    # A; the regex is also start-anchored as a second-line defence.
    head = (cu or "").lstrip()[:240]
    if head and (_CORRECTION_RE if contradicts is not None else _CORRECTION_RE_LEXICAL).search(head):
        signals.append("phrase")
        confidence += 0.55

    # Signal B — semantic rephrase of the prior user request.
    cu_tokens = _content_tokens(cu)
    pu_tokens = _content_tokens(pu)
    if (
        cu_tokens
        and pu_tokens
        and len(cu_tokens) >= MIN_CURRENT_TOKENS_FOR_REPHRASE
    ):
        overlap = _jaccard(pu_tokens, cu_tokens)
        if overlap >= JACCARD_REPHRASE_THRESHOLD:
            signals.append(f"rephrase(jaccard={overlap:.2f})")
            confidence += 0.45

    # Signal C — a negated clause denying something the REPLY said (§4IA).
    _clause = rebuttal_clause(cu, prev_assistant_response)
    if _clause:
        signals.append(f"rebuttal({_clause[:60]})")
        confidence += 0.35

    # Cap at 1.0 for downstream consumers that treat this as a
    # probability.
    if confidence > 1.0:
        confidence = 1.0

    # ⚠ ASK THE VERDICT ONCE. When a judge ruled, the lexical test is not
    # consulted at all — two authorities on one question is how a promotion
    # gets granted by whichever signal happened to fire.
    #
    # §4IA: a rebuttal clause (Signal C) is corroborated ONLY by a judge.
    # Without one it never promotes — measured a third precise on its own,
    # and a false lesson poisons retrieval where a missed one merely waits
    # for the biological backstop.
    _rephrased = any(s.startswith("rephrase") for s in signals)
    _opened = "phrase" in signals
    if contradicts is None:
        _corroborated = _opened and _rephrased
    else:
        _corroborated = bool(contradicts)
        signals.append(f"adjudicated({'yes' if contradicts else 'no'})")
    is_correction = (_opened or bool(_clause)) and _corroborated

    # Affirmation veto — only consulted when both signals fired, so the
    # common paths pay nothing. A clear affirmation with no negative
    # marker means the user is praising the result, not correcting it,
    # no matter how correction-shaped the opener ("actually …") is.
    if is_correction and _AFFIRMATION_RE.search(cu) \
            and not _NEGATIVE_MARKER_RE.search(cu):
        signals.append("affirmation-veto")
        is_correction = False
        confidence = 0.0

    if is_correction:
        reason = (
            "user-correction signal: "
            + " + ".join(signals)
        )
    else:
        reason = ""

    return CorrectionVerdict(
        is_correction=is_correction,
        confidence=confidence,
        signals=signals,
        reason=reason,
    )
