"""Heuristic extraction of explicit user constraints from a request.

The chess-game incident (2026-07-02) showed the failure shape this module
guards against: the user wrote "don't come up with some random AI for
this, it's gonna be a turn by turn game where YOU will play against me",
and the agent acknowledged the clause in its reasoning, then rationalised
it away and shipped a minimax engine anyway. Reinforced skill priors and
a stale task decomposition out-shouted a one-off negation in the current
message.

The counterweight is deterministic, not model-based: pull the clauses the
user explicitly marked as binding (negations, "YOU will ..." role
assertions, ALL-CAPS emphasis) out of the free text so they can be

* stored on the project/task record (``manage_projects``),
* re-rendered into the prompt every turn (project briefing + dynamic
  state), and
* replayed at verification time (verifier context, post-write steer).

No LLM call. False positives are cheap (an extra clause is re-shown to
the model); false negatives are what we are trying to eliminate.
"""

import re
from typing import List, Optional

# Clause-level markers of an explicit prohibition / exclusion.
_NEGATION_RE = re.compile(
    r"\b(don['’]?t|do\s+not|never|must\s+not|should\s+not|shouldn['’]?t|"
    r"no\s+need\s+(?:for|to)|without|avoid|not\s+(?:a|an|some|the|going|gonna)|"
    r"instead\s+of|rather\s+than|none\s+of|stop\s+(?:using|doing)|"
    r"skip\s+the"
    # §4KW (review): Greek prohibitions were invisible ("ΜΗΝ … χωρίς …" → []);
    # Greek is a common request language here. Matched on ACCENT-STRIPPED
    # text (`_fold_greek`: capitals carry no tonos — "ΜΗΝ ΤΟ ΤΡΕΞΕΙΣ"). Not
    # negations: "όχι μόνο" (not only), "μη-" as a prefix ("μη-γραμμικό",
    # non-linear). ποτέ (never) is NOT here: folded it is πότε (when) — see
    # `_NEVER_EL_RE` (fresh review: 4 of 5 corpus hits were "when" questions).
    r"|μην|μη(?![-\u2010])|χωρις|αντι\s+για|οχι(?!\s+μονο))\b",
    re.IGNORECASE,
)
#: Greek "never", told apart from πότε ("when") by its accent: matched on the
#: original text, lower-cased (ποτέ) or in capitals (ΠΟΤΕ — capitals carry no
#: accent, so ambiguous; taken as "never"). Not after "αν/εάν" (if ever).
_NEVER_EL_RE = re.compile(r"(?<![αά]ν\s)(?<![αά]ν\s\s)(?:\bποτέ\b|\bΠΟΤΕ\b)", re.IGNORECASE)


def _fold_greek(text: str) -> str:
    """Lower-case and strip combining accents (tonos, dialytika), so one
    unaccented pattern matches "Τρέξε", "ΤΡΕΞΕ" and "τρεξε". Latin text is
    only lower-cased in effect (the patterns are case-insensitive anyway);
    é → e is harmless to every English pattern here."""
    import unicodedata
    decomposed = unicodedata.normalize("NFD", str(text or ""))
    return unicodedata.normalize(
        "NFC", "".join(ch for ch in decomposed if not unicodedata.combining(ch))).lower()

# Role assertions binding the AGENT itself into the deliverable ("YOU will
# play against me"). These are constraints on architecture, not phrasing:
# the agent must be a runtime participant, not the author of a stand-in.
_PARTICIPANT_RE = re.compile(
    r"\b(you(?:'ll| will| should| are going to| play| act)\b|"
    r"against\s+me|with\s+me\b|between\s+us\b)",
    re.IGNORECASE,
)

# ALL-CAPS tokens are user emphasis — except ubiquitous technical
# acronyms, which are capitalised in normal prose.
_CAPS_ACRONYMS = {
    "AI", "API", "CLI", "CSS", "CSV", "FEN", "GET", "GPU", "HTML", "HTTP",
    "HTTPS", "IDE", "JS", "JSON", "LLM", "MCP", "OK", "OS", "PDF", "PNG",
    "POST", "RAM", "SQL", "SSH", "TODO", "UI", "URL", "USB", "UX", "XML",
    # §4XO (Minecraft spec 12-13): tech names read as SHOUTED emphasis stored "FPS/position readout)" and
    # "JS as ES modules under js/ (e.g" as owner rules
    "AABB", "CDN", "CI", "CORS", "CPU", "DB", "DOM", "ES", "ESM", "FPS", "GB", "GIF", "HUD", "ID", "JPEG",
    "JPG", "JSX", "KB", "MB", "NPC", "REST", "RGB", "RGBA", "SDK", "SVG", "TS", "TSX", "VM", "WASD", "YAML",
}
_CAPS_ACRONYMS |= set("WAL DDL DML BI ETL CTE MVCC TTL LRU ZFS RAID NAS VMS TCP UDP DNS SSL LAN WAN CEO CTO".split())   # §4YI
#: a line of pasted program text, told by its whole shape: a server-log line with its time AND level, a plan node or
#: condition, a traceback frame. One such line alone may be the user's own ("2026-12-20 09:00 WARNING: do not call
#: before 10"), so only two or more in a row are a paste
_PASTED_LINE_RE = re.compile(
    r"^\s*(?:\[?\d{4}-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d)?[^\sA-Za-z]{0,8}\s*(?:[A-Z]{3,4}\s+)?(?:\[[^\]\n]{1,40}\]\s*)?"
    r"(?:LOG|HINT|DETAIL|STATEMENT|CONTEXT|FATAL|PANIC|ERROR|WARNING|NOTICE|INFO|DEBUG):?\s"
    r"|(?:->\s+)?[A-Z][^\n(]{2,160}\((?:cost=\d+\.\d+\.\.|actual (?:time|rows)=\d)"
    r"|(?:Filter|Index Cond|Recheck Cond|Hash Cond|Join Filter): \(.*\)\s*$"
    r"|File \"[^\"\n]+\", line \d+, in |Traceback \(most recent call last\):\s*$)")


def _without_pasted_lines(text: str) -> str:
    """The message without the log, query-plan and traceback lines pasted into it."""
    lines = text.split("\n")
    hit = [bool(_PASTED_LINE_RE.match(ln[:400])) for ln in lines]
    return "\n".join(ln for i, ln in enumerate(lines)
                     if not (hit[i] and (hit[i - 1:i] == [True] or hit[i + 1:i + 2] == [True])))


_CAPS_TOKEN_RE = re.compile(r"\b[A-Z]{2,}\b")

_MAX_CLAUSE_CHARS = 160

# §4N MAJOR-2: the SELF-play lesson-verify replay (and any user who pastes
# ``###``-structured text) prepends the rendered SKILL PLAYBOOK into the user
# message. Its label lines — ``### SKILL PLAYBOOK:``, ``## RELEVANT LESSONS
# LEARNED``, ``TRIGGER (·):``, ``DOMAINS:``, ``ANTI-PATTERN:``,
# ``CORRECT-PATTERN:``, legacy ``SITUATION:``/``THE FIX:`` — qualify as
# constraints (ALL-CAPS emphasis / negation words) and filled all 6 MUST-HOLD
# slots, rendering ``- ANTI-PATTERN: use a relative path`` as an INVERTED
# instruction and crowding out the real request. These are system furniture,
# never a user constraint — recognised by their leading label and dropped
# before qualification. Tolerant of list markers / numbering / indentation.
# §4N R2 MAJOR-3: the original filter was case-INSENSITIVE, matched bare
# label words with no colon, and dropped ANY ``#``-led clause — so it
# destroyed REAL user constraints: ``Domain names must not contain
# underscores`` (DOMAIN), ``### IMPORTANT: don't touch prod`` (#-led),
# ``#1 rule: never force-push``. The playbook renders its labels ALL-CAPS
# WITH A COLON (``TRIGGER (·):``, ``DOMAINS:``, ``ANTI-PATTERN:`` …), so a
# CASE-SENSITIVE, colon-anchored match keeps the A-MAJOR-2 win without the
# false positives. Markdown-header furniture is restricted to the SPECIFIC
# injected section headers, not every ``#`` line.
_FURNITURE_LABEL_RE = re.compile(
    r"^[\s\-\*•>0-9.)]*"
    r"(?:TRIGGER\s*\(|DOMAINS?:|ANTI[\s\-]?PATTERN:|CORRECT[\s\-]?PATTERN:"
    r"|SITUATION:|PREVIOUS\s+MISTAKE:|THE\s+FIX:|CODE(?:\s+EXAMPLE)?\s*:"
    r"|FREQUENCY:|CONFIDENCE:)"
)  # case-SENSITIVE by design — real prose is mixed-case
# §4N R3 MINOR-2: case-SENSITIVE — the injected section headers are
# ALL-CAPS, but IGNORECASE dropped real user clauses that merely open with
# the same words in prose case ("## Past conversations should not be
# quoted", "### Memory Context: NEVER store my address"). Also covers the
# two ALL-CAPS headers R3 found uncovered (PAST EPISODES, RECENT LESSONS).
_FURNITURE_HEADER_RE = re.compile(
    r"^\s*#{1,6}\s*(?:SKILL\s+PLAYBOOK|RELEVANT\s+LESSONS|RECENT\s+LESSONS"
    r"|MEMORY\s+CONTEXT|PAST\s+CONVERSATIONS|PAST\s+EPISODES"
    r"|TOPOLOGICAL\s+KNOWLEDGE)"
)


def _is_furniture(clause: str) -> bool:
    """True for an injected system-context label line — an ALL-CAPS
    playbook label with a colon, or one of the specific injected section
    headers. Case-sensitive on labels so real mixed-case prose survives."""
    return bool(_FURNITURE_LABEL_RE.match(clause)
                or _FURNITURE_HEADER_RE.match(clause))


def _has_caps_emphasis(clause: str) -> bool:
    return any(tok not in _CAPS_ACRONYMS for tok in _CAPS_TOKEN_RE.findall(clause))


#: a list item's marker: "- ", "* ", "• ", "1. ", "2) "
_BULLET_RE = re.compile(r"[ \t]*(?:[-*•]|\d{1,2}[.)])[ \t]+\S")
_WRAP_RE = re.compile(r"(?![ \t]*#)[^\n]{39,}[^\n.!?:;\s][ \t]*$")


def _is_trigger(text: str) -> bool:
    return bool(_NEGATION_RE.search(_fold_greek(text)) or _NEVER_EL_RE.search(text)
                or _PARTICIPANT_RE.search(text) or _has_caps_emphasis(text))


def _join_wraps(text: str) -> str:
    """Join hard-wrapped lines into their sentence (§4XO): a line ≥40 chars that does not end a sentence or heading,
    followed by a line going on in lower case or "(" that carries no rule word of its own."""
    lines = text.split("\n")
    out = [lines[0]] if lines else []
    for nxt in lines[1:]:
        prev = out[-1]
        last = prev.rsplit("\n", 1)[-1]
        if (_WRAP_RE.match(last) and re.match(r"[ \t]*[a-z(]", nxt) and not _is_trigger(nxt)):
            out[-1] = prev.rstrip() + " " + nxt.lstrip()
        else:
            out.append(nxt)
    return "\n".join(out)


def _only_with_its_list(parts: List[str]) -> List[str]:
    """§4YI: "Return ONLY a JSON object with keys a, b and c" is one rule — cut at the comma it named one key. A part
    that names ONLY / EXACTLY takes the parts after it back, up to the next one with a rule word of its own."""
    out: List[str] = []
    open_ = False
    for part in parts:
        if open_ and not _is_trigger(part):
            out[-1] += ", " + part
            continue
        out.append(part)
        open_ = bool(re.search(r"\b(?:ONLY|EXACTLY)\b", part))
    return out


def _clauses(text: str) -> List[str]:
    """Split into sentence- then comma-level clauses.

    Real requests pack several independent requirements into one long
    sentence ("build X, don't do Y, it's gonna be Z"); sentence-level
    capture would return the whole message and dilute the signal.
    """
    out: List[str] = []
    # live check 12-10: a comma or `;` INSIDE a code span split it — "exactly one line `assert 1 == 2, 'x'`" became
    # the constraint "… one line `assert 1 == 2", and the constraint gate refused the right file. Code spans are
    # masked while splitting, then put back.
    spans: List[str] = []

    def _hide(m):
        spans.append(m.group(0))
        return f"\x00{len(spans) - 1}\x00"

    masked = re.sub(r"```.*?```|`[^`\n]+`", _hide, text or "", flags=re.S)
    # §4XO (Minecraft spec 12-13): a hard-wrapped line is ONE sentence — "never floating or\noverlapping each other"
    # was stored as the rule "never floating or". A break is a wrap when the line before is long, does not end a
    # sentence or a heading (.!?:;), and the next line goes on in lower case or with "(" — a list item, a heading
    # and a short line keep their break.
    # r13: the next line's indent stays out of the match (every line of an indented paragraph joins), a `#` heading
    # never joins, and trailing blanks after a full stop still end the sentence
    # r14: a next line that carries its OWN rule word is its own rule (owners write one rule per line) — never joined
    masked = _join_wraps(masked)
    # …and an abbreviation's dot is not a sentence end ("(e.g. main.js" was cut to "(e.g")
    masked = re.sub(r"\b(?i:e\.g|i\.e|vs|approx|cf)\.(?=\s)|\b(?i:etc)\.(?=\s+[a-z(])", _hide, masked)

    def _show(t: str) -> str:
        return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], t)

    # §4N MINOR-2: split sentences on .!? only at a real boundary (followed
    # by whitespace or end), plus \n and ; — a bare `.` inside a token
    # (``sniffer_probe.txt``, ``3.5``, ``/data/input.csv``) used to split a
    # filename across two constraint bullets on the operator's own requests.
    # §4XO (repeat run, req 64c5bfb4): a rule clause in a spec's bullet list lost its subject — "Trees" heading, then
    # "- Scattered on grass …; never floating or overlapping each other" stored "never floating or overlapping each
    # other". A clause in lower case from a bullet (or its indented continuation) under a short heading line is
    # stored as "<heading>: <clause>"; lines outside a bullet list are untouched.
    heading, in_item = "", False
    for line in masked.split("\n"):
        bullet = bool(_BULLET_RE.match(line))
        cont = in_item and bool(re.match(r"[ \t]+\S", line))
        if not line.strip():
            in_item = False
            continue
        if not bullet and not cont:
            in_item = False
            bare = line.strip()
            heading = (bare if len(bare) <= 40 and not re.search(r"[.!?;:,]$", bare)
                       and not _is_trigger(_show(bare)) else "")
        else:
            in_item = True
        for sentence in re.split(r"(?:[.!?]+(?=\s|$)|;+)", line):
            for clause in _only_with_its_list(re.split(r",\s+", sentence)):
                clause = _show(clause).strip()
                if not clause:
                    continue
                if heading and (bullet or cont) and re.match(r"[a-z(]", clause):
                    clause = f"{_show(heading)}: {clause}"
                out.append(clause)
    return out


#: §4KW (review): the self-play wrapper's own rule block ("Emit EXACTLY ONE
#: tool call per turn. Never two.", "Keep any Python script under 60 lines")
#: filled all six constraint slots of ~1,500 self-play turns, so a challenge's
#: own "must NOT use regex" was dropped. The block is OURS, so it is cut by its
#: structure: everything up to the blank line that ends the rules section.
_SELFPLAY_HEAD = "### SYNTHETIC TRAINING EXERCISE"
_SELFPLAY_RULES = "### RESPONSE SHAPE RULES (strict)"


def _strip_selfplay_wrapper(text: str) -> str:
    t = text or ""
    if not t.lstrip().startswith(_SELFPLAY_HEAD):
        return t
    i = t.find(_SELFPLAY_RULES)
    if i < 0:
        return t
    j = t.find("\n\n", i)
    return t[j + 2:] if j >= 0 else t


def _rule_windows(clause: str) -> List[str]:
    """The clause, or — over ``_MAX_CLAUSE_CHARS`` — one word-aligned window per rule word in it (§4XO r13/r14: a
    joined or long clause cut at 160 chars lost its "never", and a window on the FIRST trigger dropped a later one)."""
    if len(clause) <= _MAX_CLAUSE_CHARS:
        return [clause]
    folded = _fold_greek(clause)
    hits = sorted({m.start() for rx, txt in ((_NEGATION_RE, folded), (_NEVER_EL_RE, clause), (_PARTICIPANT_RE, clause))
                   for m in rx.finditer(txt) if len(folded) == len(clause) or txt is clause}
                  | {m.start() for m in _CAPS_TOKEN_RE.finditer(clause) if m.group(0) not in _CAPS_ACRONYMS})
    out: List[str] = []
    covered = -1
    for at in hits or [0]:
        if at + 30 <= covered:          # its words are inside the last window (a word at its very end is not)
            continue
        start = max(0, at - 40)
        if start:
            sp = clause.find(" ", start)
            start = sp + 1 if 0 <= sp < at else start
        end = min(len(clause), start + _MAX_CLAUSE_CHARS - 2)
        if end < len(clause):
            sp = clause.rfind(" ", at + 1, end)
            end = sp if sp > at else end
        out.append(("…" if start else "") + clause[start:end].strip() + ("…" if end < len(clause) else ""))
        covered = end
    return out


def extract_constraints(text: str, max_items: int = 6) -> List[str]:
    """Return the explicit-constraint clauses of a user message.

    A clause qualifies when it contains a negation marker, a
    participant-role assertion about the agent, or ALL-CAPS emphasis.
    Clauses are returned in message order, de-duplicated, trimmed to
    ``_MAX_CLAUSE_CHARS``, at most ``max_items`` of them.
    """
    found: List[str] = []
    seen = set()
    import unicodedata
    for clause in _clauses(unicodedata.normalize("NFC", _without_pasted_lines(
            _strip_selfplay_wrapper(text or "")))):   # r14: NFD input
        if len(clause) < 8:
            continue
        if _is_furniture(clause):
            continue  # §4N MAJOR-2: injected playbook/context label line
        if not (
            _NEGATION_RE.search(_fold_greek(clause))
            or _NEVER_EL_RE.search(clause)
            or _PARTICIPANT_RE.search(clause)
            or _has_caps_emphasis(clause)
        ):
            continue
        for cleaned in _rule_windows(re.sub(r"\s+", " ", clause)):
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            found.append(cleaned)
            if len(found) >= max_items:
                return found
    return found


def render_constraint_block(constraints: List[str],
                            header: str = "EXPLICIT USER CONSTRAINTS") -> str:
    """Render constraints as the prompt block shared by briefing/steers."""
    if not constraints:
        return ""
    lines = [f"### {header} (MUST HOLD — verify before finishing)"]
    for c in constraints:
        lines.append(f"- {c}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# START-WITH constraint enforcement on the ASSEMBLED reply
# ---------------------------------------------------------------------------
# Req 56221fad (2026-08-01): the model's FINAL turn opened with the mandated
# phrase, but the delivered reply is a multi-turn accumulation — an earlier
# turn's analysis block was prepended, burying the opener at char 2253. The
# verifier judged the assembled text and refuted "fails constraint to start
# with …" even though the model complied at the message level. Per-turn
# steers cannot fix an assembly-order problem, so the reply itself is
# repaired deterministically at finalize: if a start-with constraint is
# active and some later paragraph-boundary segment opens with the phrase,
# everything before that segment is pre-answer narration — drop it.

# DELIBERATELY NARROW (review catch 2026-08-01): a bare "start with X" is
# usually an ORDERING instruction ("Fix the bugs. START with the parser"),
# and this module's cheap-false-positive contract does not hold here — a
# misparse doesn't just re-render into a prompt, it DELETES delivered
# reply text via the hoist. A format mandate must therefore be explicit:
# a colon ("Start with: X"), a quoted phrase ("start with 'X'"), or a
# reply-shaped noun ("begin your reply with X").
_SW_PREFIX = r"^(?:(?:must|always|please)\s+)?(?:start|begin|open)s?\s+"
_SW_NOUNS = (r"(?:reply|replies|response|responses|answer|answers|message|"
             r"messages|deliverable|deliverables|file|files|document|"
             r"documents)")
_START_WITH_RES = (
    re.compile(_SW_PREFIX + r"(?:your|the|each|every|all)\s+" + _SW_NOUNS
               + r"\s+with\s*:?\s*(.{3,120})$", re.IGNORECASE),
    re.compile(_SW_PREFIX + r"with\s*:\s*(.{3,120})$", re.IGNORECASE),
    re.compile(_SW_PREFIX + r"with\s+['\"“”`](.{3,120}?)['\"“”`]\s*$",
               re.IGNORECASE),
)

# Cosmetic head noise that may legally precede the mandated phrase:
# horizontal rules, heading hashes, blockquote marks, bold/italic fences,
# stray quotes/backticks. Stripped iteratively before comparing.
_HEAD_NOISE_RE = re.compile(r"^(?:-{3,}\s*|#{1,6}\s+|>\s+|\*+|_+|['\"“”`]+)")

# A hoist that keeps less than this fraction of the reply is treated as
# suspicious (the phrase-led segment is a stub, not the answer) — fail open.
_START_WITH_MIN_KEEP = 0.4


def parse_start_with_phrase(constraints: List[str]) -> Optional[str]:
    """The mandated opening phrase, when any active constraint is an
    EXPLICIT reply-format mandate — "Start with: X", "start with 'X'",
    or "begin your reply with X". Bare ordering instructions
    ("start with the parser") deliberately return ``None``."""
    for c in constraints or []:
        text = str(c or "").strip()
        m = next((mm for rx in _START_WITH_RES
                  if (mm := rx.match(text))), None)
        if not m:
            continue
        raw = m.group(1).strip()
        # § finalize/stream R1 A-F5: honor a CLOSED quote even when a
        # trailing clause follows. 'Start your reply with "BLUF:" and then
        # summarise the incident' used to yield
        # `BLUF:" and then summarise the incident` (the end-strip only
        # touches the string's ends), so enforce_start_with never matched —
        # the hoist was inert on exactly the phrasing class it was built
        # for. When the capture opens with a quote and a matching close
        # exists, the quoted span IS the phrase.
        _qclose = {'"': '"', "'": "'", "“": "”", "`": "`"}.get(raw[:1])
        if _qclose:
            _end = raw.find(_qclose, 1)
            if _end > 1:
                raw = raw[1:_end]
        phrase = raw.strip().strip("'\"“”`").strip()
        if phrase.endswith((".", "!", "?")) and len(phrase) > 4:
            phrase = phrase[:-1].rstrip()
        if len(phrase) >= 3:
            return phrase
    return None


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _head_matches(segment: str, phrase: str) -> bool:
    """True when *segment* opens with *phrase* after cosmetic head noise."""
    s = (segment or "").lstrip()
    for _ in range(6):
        m = _HEAD_NOISE_RE.match(s)
        if not m:
            break
        s = s[m.end():].lstrip()
    return _norm(s).startswith(_norm(phrase))


def reply_satisfies_start_with(reply: str, phrase: str) -> bool:
    return _head_matches(reply or "", phrase)


def enforce_start_with(reply: str, constraints: List[str]):
    """Hoist the phrase-led segment of a multi-turn assembled reply to the
    head when a start-with constraint demands it.

    Returns ``(reply, dropped_chars)`` — unchanged input and 0 when no
    start-with constraint is active, the reply already complies, no
    paragraph segment opens with the phrase, the candidate cut would land
    inside a code fence, or the surviving tail is under
    ``_START_WITH_MIN_KEEP`` of the reply (fail open: deliver as-is and
    let the verifier report it)."""
    phrase = parse_start_with_phrase(constraints)
    if not phrase or not reply:
        return reply, 0
    if reply_satisfies_start_with(reply, phrase):
        return reply, 0
    segments = reply.split("\n\n")
    for i in range(1, len(segments)):
        if not _head_matches(segments[i], phrase):
            continue
        prefix = "\n\n".join(segments[:i])
        # Never cut inside an unclosed ``` fence — an odd fence count in
        # the dropped prefix means the "segment head" is mid-code.
        if prefix.count("```") % 2 == 1:
            return reply, 0
        tail = "\n\n".join(segments[i:])
        if len(tail) < _START_WITH_MIN_KEEP * len(reply):
            return reply, 0
        return tail, len(reply) - len(tail)
    return reply, 0


# Participant-mode DETECTION over already-captured constraints (broader than
# `_PARTICIPANT_RE`, which decides clause capture): the chess sessions showed
# the binding clauses arrive as "with YOU", "play chess with you", "Ghost
# plays directly", "not a generated chess AI" — none of which the capture
# regex's verb forms cover. False positives are cheap (an extra steer
# paragraph); a false negative ships another coded stand-in.
_PARTICIPANT_MODE_RE = re.compile(
    r"\b(?:against|with|vs\.?)\s+you\b"          # "play chess with you"
    r"|\byou\b.{0,32}?\bplay(?:s|ing)?\b"        # "you ... will play"
    r"|\bplay(?:s|ing)?\b.{0,32}?\byou\b"        # "playing against you"
    r"|\bagainst\s+me\b|\bbetween\s+us\b"
    r"|\bplays?\s+directly\b"
    r"|\bnot\s+a\s+generated\b",
    re.IGNORECASE | re.DOTALL,
)


def has_participant_constraint(constraints: List[str]) -> bool:
    """True when any captured constraint assigns a PLAYER role to the agent
    itself ("with YOU", "you will play against me", "Ghost plays directly",
    "not a generated chess AI") — i.e. the deliverable must make the agent a
    runtime participant, not embed a coded stand-in."""
    return any(
        _PARTICIPANT_MODE_RE.search(c or "") for c in (constraints or [])
    )


# The architecture directive injected (post-write steer + coding-executor
# spec prompt) whenever a participant constraint is active. Deterministic
# counterweight to the observed rationalisation "the evaluation function IS
# me" (2026-07-04 chess session): names the only two designs that satisfy
# the constraint and the endpoint that already implements "the agent picks
# the move at inference time".
PARTICIPANT_STEER = (
    "PARTICIPANT-MODE ARCHITECTURE (binding): the user assigned a PLAYER "
    "role to YOU. No code you write can BE you — an embedded move picker "
    "(random.choice, minimax, evaluation loops, piece-square tables) "
    "violates this no matter what it is named. Exactly two valid designs: "
    "(A) conversational — authoritative game state lives in a workspace "
    "file; each chat turn you validate+apply the user's move with a short "
    "script, then YOU choose your reply move by reasoning and apply it; or "
    "(B) live client — the program the user runs on THEIR machine POSTs "
    "each position to your API: POST http://127.0.0.1:8000/api/game/move "
    "with JSON {\"fen\": ..., \"user_move\": ..., \"history\": [...]}; the "
    "response's 'move' is chosen by YOU at inference time (no engine "
    "fallback exists on that endpoint). The user's machine reaches that "
    "endpoint fine — ONLY your code sandbox cannot, so never test the call "
    "from the sandbox and never mock it; verify the script offline and ask "
    "the user to run it live. If what you just wrote embeds move-selection "
    "logic for your side, rewrite it to design (B) NOW."
)


# ---------------------------------------------------------------------------
# Deterministic engine-pattern detection (participant-mode WRITE GUARD)
# ---------------------------------------------------------------------------
# The 2026-07-05 chess session shipped `random.choice(legal_moves)` straight
# through BOTH the PARTICIPANT MODE system-prompt rule and (in a later
# request) the post-write steer — steers ask the model to reconsider; only a
# guard refuses. These patterns feed `participant_write_violation`, the
# pre-dispatch check on file_system write/replace. Intentionally narrow:
# a false negative is still caught by the steer/verifier layers, while a
# false positive blocks a legitimate write outright.

# Unambiguous engine machinery — flagged wherever it appears.
_ENGINE_GLOBAL_PATTERNS = [
    (re.compile(r"\bminimax\b", re.IGNORECASE), "minimax search"),
    (re.compile(r"\bnegamax\b", re.IGNORECASE), "negamax search"),
    (re.compile(r"\balpha[\s_-]?beta\b", re.IGNORECASE),
     "alpha-beta pruning"),
    (re.compile(r"\bpiece[\s_-]?square\b", re.IGNORECASE),
     "piece-square tables"),
    (re.compile(r"\bstockfish\b", re.IGNORECASE),
     "external engine (stockfish)"),
]
# Randomness is only a move picker when the same content is recognisably
# move-generation code; a coin toss in an unrelated script must not trip
# the guard.
_ENGINE_RANDOM_RE = re.compile(
    r"\brandom\.(?:choice|choices|sample|shuffle|randint|randrange)\s*\("
    r"|\bMath\.random\s*\("
)
_GAME_MOVE_CONTEXT_RE = re.compile(
    r"legal_moves|legalMoves|import\s+chess|from\s+chess\s+import"
    r"|chess\.js|generate_moves|movegen",
    re.IGNORECASE,
)


def find_engine_patterns(content: str) -> List[str]:
    """Human-readable labels of embedded move-selection logic in *content*.

    Deterministic, no LLM. Empty list means clean."""
    text = content or ""
    hits = [label for rx, label in _ENGINE_GLOBAL_PATTERNS
            if rx.search(text)]
    if _ENGINE_RANDOM_RE.search(text) and _GAME_MOVE_CONTEXT_RE.search(text):
        hits.append("randomised move picker (random.* over game moves)")
    return hits


def participant_write_violation(constraints: List[str],
                                tool_args: dict) -> Optional[str]:
    """Pre-dispatch guard for ``file_system`` write/replace calls.

    Returns the SYSTEM BLOCK message when a participant constraint is
    active and the write body embeds move-selection logic; ``None``
    otherwise. Pure function (agent.py calls it before dispatching the
    tool) so the whole guard is unit-testable without an agent loop.
    Scans ``content`` AND ``replace_with`` (the replace→write
    auto-promotion means either argument can become the full file body)
    AND ``new_string`` (operation='edit', §4KC).
    """
    if not constraints or not has_participant_constraint(list(constraints)):
        return None
    args = tool_args or {}
    op = str(args.get("operation") or "")
    if op not in ("write", "edit", "replace"):
        return None
    body = "\n".join(str(args.get(k) or "")
                     for k in ("content", "replace_with", "new_string"))
    if not body.strip():
        return None
    hits = find_engine_patterns(body)
    if not hits:
        return None
    path = str(args.get("path") or args.get("filename") or "?")
    return (
        f"SYSTEM BLOCK (participant-mode engine guard): the {op} to "
        f"'{path}' was ABORTED before execution because its content embeds "
        f"move-selection logic — {'; '.join(hits)} — while the user's "
        f"explicit constraint assigns the PLAYER role to YOU. No code you "
        f"write can BE you. " + PARTICIPANT_STEER +
        " Rewrite the artifact with the embedded move picker removed, then "
        "write it again."
    )


# §4KW (review): "don't run it" — the user asked for an edit and NOT to run it.
# The unverified-write repair ("Actually RUN or preview it now") and its
# INCOMPLETE caveat fired anyway on 9 live requests (d5162795, 961d939d, …),
# each costing a repair turn and recording a correct edit as FAILED. Phrasing
# in the store (21 of 3,308 requests): "no need to run anything" (16), "do not
# run it" (3), "do not execute" / "do not use execute"; Greek added for the
# same instruction ("μην το τρέξεις", "χωρίς να το τρέξεις").
_NO_RUN_OBJ = (r"(?:it|this|that|them|anything|any\s+of\s+(?:it|this|them)"
               r"|the\s+(?:code|script|program|file|tests?|page|site|app))\b")   # §4OX: page/site/app
_NO_RUN_RE = re.compile(
    # review (§4KW): the negation must govern the verb DIRECTLY and the verb
    # must take the work as its object — with up to two words between, "don't
    # forget to run the tests" and "don't hesitate to run it" read as
    # prohibitions, and a refused repair shipped untested code.
    # §4OX: "do not open or test the page", "just write it, do not execute." —
    # a paired verb, and the bare verb at a clause end
    r"\b(?:do\s+not|don['’]?t|never)\s+(?:open\s+or\s+|run\s+or\s+)?(?:run|execute|test)"
    r"(?:\s+" + _NO_RUN_OBJ + r"|\s*[.,;!]|\s*$)" +
    r"|\bno\s+need\s+to\s+(?:run|execute|test)(?:\s+" + _NO_RUN_OBJ + r"|\s*[.,;!]|\s*$)"
    r"|\b(?P<without>without)\s+(?:running|executing|testing)\s+" + _NO_RUN_OBJ +
    # Greek, on accent-stripped text (`_fold_greek`); "χωρίς να" is the
    # "without" form and gets the same earlier-negation skip (fresh review:
    # "μην το ανεβάσεις χωρίς να το τρέξεις" = "don't deploy it without
    # running it" read as "don't run it")
    r"|\bμην\s+(?:το\s+|τα\s+)?(?:τρεξ|εκτελεσ|δοκιμασ)\w*"
    r"|\bδεν\s+(?:χρειαζεται|θελω)\s+να\s+(?:το\s+|τα\s+)?(?:τρεξ|εκτελεσ|δοκιμασ)\w*"
    r"|\b(?P<without_el>χωρις)\s+να\s+(?:το\s+|τα\s+)?(?:τρεξ|εκτελεσ|δοκιμασ)\w*",
    re.IGNORECASE)
#: "Do not deploy WITHOUT testing it" is the opposite of a no-run request: a
#: "without running/testing" governed by an earlier negation is skipped.
_NEGATED_BEFORE_RE = re.compile(r"\b(?:do\s+not|don['’]?t|never|μην|δεν)\b(?:\W+\w+){0,4}\W*$", re.IGNORECASE)
#: A QUALIFIED prohibition is not "don't run it": "never run this in
#: production", "don't run it as root / with sudo / yet", "don't test it
#: manually" (fresh review) — the request still wants it run some other way.
_QUALIFIED_AFTER_RE = re.compile(
    r"\s+(?:in|on|as|with|yet|until|before|manually|locally|directly|again|twice|outside|inside"
    # §4PH (R3-6): "never execute anything DOWNLOADED / that … / from …" is a
    # rule for the code, not a "don't run it"
    # (r3 reader M5: NOT `that|which|from|user` — "don't run the script that
    # I paste below" is the ordinary way to name the thing not to run)
    r"|downloaded|untrusted|external|remote|unsafe|arbitrary|unknown)\b"
    r"|\s+(?:σε|στο|στη|στην|ως|με|ακομα|ακομη)\b", re.IGNORECASE)


def request_forbids_running(text: str) -> bool:
    """True when the request tells the agent NOT to run / execute / test what
    it writes ("No need to run anything", "Do not run it", "μην το τρέξεις")."""
    folded = _fold_greek(text)
    for m in _NO_RUN_RE.finditer(folded):
        if ((m.group("without") or m.group("without_el"))
                and _NEGATED_BEFORE_RE.search(folded[max(0, m.start() - 60):m.start()])):
            continue
        if _QUALIFIED_AFTER_RE.match(folded, m.end()):
            continue
        return True
    return False
