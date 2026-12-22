"""§4WM — the read-side rules `recall` (tools/memory.py) and hydration
(core/bus.py) share.

Memory-pipeline review 2026-12-06 (reading memory). What failed before, and
the rule that answers it here:

* a hidden ("on request") profile field came back for one query form in nine
  — only a first-person question opened it, and the model asks in keywords
  ("user home address", "address on file"): `OwnerIndex.hidden_named`;
* a field removed from the profile was still served through its mirrors (the
  `identity` row ``User <name> is <value>``, the graph edge ``user
  HAS_<NAME> <value>``): `OwnerIndex.row_is_stale` / `edge_is_stale`;
* the hidden street address sat in loose rows of other types, which no gate
  looked at: `OwnerIndex.hidden_hits` / `street_address_cue`;
* a general question that shared one word with a health condition got the
  owner's health edge: `sensitive_edge`;
* project bookkeeping edges (`HAS_TASK`, `HAS_DESCRIPTION`) filled recalls
  that named no project: `bookkeeping_edge`.

Nothing here writes, calls a model or reaches the network. Every rule is a
word or value comparison (no distance, no judge): what a rule cannot decide
it leaves as it was.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional

from .egress import _scrub_plain, address_patterns, fold as _efold, looks_like_street_address, scrub_text


def _fold(text) -> str:
    """Case- and accent-folded (the graph's fold: Greek "Έλενα" ~ "ελενα")."""
    import unicodedata
    t = unicodedata.normalize("NFD", str(text or "").casefold())
    return "".join(ch for ch in t if not unicodedata.combining(ch))


def _norm_value(value) -> str:
    return " ".join(_fold(value).split())


def _words(text) -> list:
    """Folded words; an underscore separates ("home_address" is two words)."""
    return re.findall(r"[^\W_]+", _fold(text))


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


#: who the query is about, when it says so
OWNER_WORDS = frozenset({"user", "users", "owner", "owners", "my", "me", "i", "mine", "myself", "our", "we", "ours"})
_FIRST_PERSON = frozenset({"my", "me", "i", "mine", "myself", "our", "we", "ours"})
#: §4WM r1 — a hidden field BY NAME: one whole-query rule. What failed: the
#: first version judged the words AROUND "address" (the word before it, the
#: word after, a query that opens with user/owner, "where … deliver"), and
#: every one of those opened the street on something else — "user table has
#: an address column", "what is an address", "where do I deliver the final
#: report?" all printed it. Now the WHOLE query must be about the field:
#: take out the owner words and the filler below, and what is left has to be
#: the field's own nouns and nothing else.
_NAMED_OWNER = frozenset({"user", "users", "owner", "owners", "my", "mine", "me", "i"})
_NAMED_FILLER = frozenset("""
the a an of for to is are was what whats which where does do did tell show give get find recall on in at file
stored saved kept profile memory current full exact please their his her its live lives living located
""".split())
#: "the address ON FILE": says whose record it is without an owner word
_NAMED_ON_FILE = frozenset({"file", "stored", "saved", "kept", "profile"})
_NAMED_LIVE = frozenset({"live", "lives", "living"})
_ADDR_NAMED_NOUNS = frozenset({"address", "home", "street", "postcode", "postal", "code", "zip", "house", "number",
                               "residence", "city"})
_ADDR_NAMED_CORE = frozenset({"address", "home", "street", "postcode", "zip", "house", "residence"})
_DESC_NAMED = frozenset({"description", "describe", "looks", "look", "appearance", "like"})
_POSSESSIVE_RE = re.compile(r"['’ʼ`]s\b")
#: nouns that name a postal address (the FIRST-PERSON lookup's helper below)
_ADDR_STRONG = frozenset({"address", "addresses", "postcode", "postcodes", "zipcode", "residence", "domicile"})
#: …and the word in front of "address" that makes it ANOTHER kind (the review:
#: "what is my email address?" printed the home address three times)
_ADDR_OTHER_KIND = frozenset("""
email emails mail e ip ipv4 ipv6 mac web url website site wallet bitcoin btc crypto memory network dns server host
hostname onion bus pointer gateway router subnet broadcast loopback space book bar range pool register work office
company billing business employer ethernet contract return static public private virtual physical base
""".split())
#: §4WM r1: …and the word AFTER it. What failed: these sat in the set above,
#: which is compared with the word in front only, so they never fired — "is
#: my address book synced?" and "what is my address space layout" printed the
#: street through the first-person lookup.
_ADDR_KIND_NEXT = frozenset({"book", "books", "space", "bar", "range", "pool", "register", "bus"})
#: "address of <whose>": only these make it the owner's
_ADDR_OF_OWNER = frozenset({"user", "owner", "my", "me", "mine", "our", "home", "house", "residence", "record",
                            "file", "profile", "delivery"})
#: "address the issue" is a verb (§4WM r1: + my/his/our — "how do I address
#: my husband's concerns" printed the street and the hidden description)
_ADDR_VERB_NEXT = frozenset({"the", "a", "an", "this", "that", "these", "those", "it", "them", "him", "her",
                             "issue", "issues", "concerns", "my", "his", "our"})
_ADDR_NOUN_PREV = frozenset({"home", "user", "owner", "my", "s", "delivery", "shipping", "postal", "street",
                             "users", "owners", "our", "mailing", "full", "exact", "current"})
#: a describing word (review r2 of 10-30: a bare "look" fired on "look up the weather for me")
_DESC_RE = re.compile(r"\b(?:descriptions?|appearance|describe[ds]?|looks?\s+like|(?:user|owner|my)(?:'?s)?\s+looks)\b")
_DESC_WORDS = frozenset({"description", "descriptions", "appearance", "describe", "described", "describes", "look",
                         "looks", "like", "physical"})
#: a query that is ABOUT the owner in the third person, the way the model
#: writes one: it opens with user/owner, or names them in the possessive.
#: NOT any "user" (the 10-30 review, r5: "postgres user home directory").
_THIRD_PERSON_RE = re.compile(
    r"^\s*(?:(?:what|whats|where|who|when|which|does|is|are|was|did|do)(?:'s)?\s+(?:is\s+|are\s+|does\s+|did\s+|was\s+)?)?"
    r"(?:the\s+)?(?:user|owner)(?:'?s)?\b"
    r"|\b(?:user|owner)'s\b"
    r"|\b(?:of|about|for)\s+the\s+(?:user|owner)\s*[?.!]*\s*$")
#: fallback when the profile class carries no pattern (a test double)
_ADDRESS_KEY_FALLBACK = re.compile(r"address|street|postcode|post_code|zipcode|residence|domicile|^home$|^house$")
#: a loose row that SAYS it holds an address (with a street-shaped text)
_ADDRESS_CUE = re.compile(r"\b(?:address|lives?\s+at|living\s+at|resides?\s+at|home\s+is|street|odos|οδος|διευθυνση)\b")

#: graph predicates that state the owner's HEALTH (the extractor's, and the
#: mirror of a `health` profile category)
_SENSITIVE_PRED_RE = re.compile(
    r"^(?:HAS_CONDITIONS?|TAKES(?:_\w+)?|HAS_MEDICATIONS?|ALLERGIC_TO|HAS_ALLERG\w*|DIAGNOSED_WITH|HAS_DIAGNOS\w*"
    r"|SUFFERS_FROM|HAS_(?:HEALTH|MEDICAL)_\w+)$", re.IGNORECASE)
_EDGE_TAIL_RE = re.compile(r"(?:\s*\[Score \d+\]|\s*\(as of [^)]*\))+\s*$")
_EDGE_RE = re.compile(r"^\s*-?\s*\((.*?)\)\s*-\[(\w+)\]->\s*\((.*)\)\s*$", re.DOTALL)
_PRED_RE = re.compile(r"-\[(\w+)\]->")
_ROW_RE = re.compile(r"^\s*User (.+?) is (.*)$", re.IGNORECASE | re.DOTALL)
#: project bookkeeping predicates, and the query words that ask for them
_BOOKKEEPING_PREDS = frozenset({"HAS_TASK", "HAS_DESCRIPTION"})
_PROJECT_WORDS = frozenset({"task", "tasks", "project", "projects", "todo", "todos", "backlog", "milestone",
                            "milestones", "roadmap"})


#: nouns that say WHOSE or WHICH fact is asked for ("my MOTHER's name", "my
#: EMAIL address"). A field answers such a question only if its name carries
#: the noun: "what's my mother's name?" matched every `*_name` field on the
#: word "name" and returned the husband's, the son's and the dog's — with no
#: word that no mother field exists (the review, section 5).
QUALIFIER_NOUNS = frozenset("""
mother father parent parents wife husband spouse partner son sons daughter daughters child children kid kids
brother sister sibling siblings grandmother grandfather uncle aunt cousin dog cat pet pets email phone mobile
telephone passport iban car cars vehicle vehicles motorcycle motorbike
""".split())


def asked_qualifiers(query) -> set:
    return words_without_other_address(query) & QUALIFIER_NOUNS


def covers(tokens, word) -> bool:
    """Does a field/predicate name (its tokens) carry ``word`` — itself, a
    plain inflection, or a kind it stands for ("kids" → son, daughter)?"""
    from .graph import GraphMemory
    cand = {word} | set(GraphMemory._CATEGORY_WORDS.get(word, ()))
    return any(c == t or GraphMemory._word_names_predicate_token(c, t) for c in cand for t in tokens)


def predicate_tokens(lines) -> set:
    out = set()
    for ln in lines or ():
        for p in _PRED_RE.findall(str(ln)):
            out |= {t for t in _fold(p).split("_") if t}
    return out


def first_person_in(query) -> bool:
    return bool(set(_words(query)) & _FIRST_PERSON)


def is_sensitive_predicate(predicate) -> bool:
    return bool(_SENSITIVE_PRED_RE.match(str(predicate or "").strip()))



def sensitive_edge(line) -> bool:
    """An edge line (any hop of a chain) that states the owner's health."""
    return any(is_sensitive_predicate(p) for p in _PRED_RE.findall(str(line or "")))


def bookkeeping_edge(line, query) -> bool:
    """True when ``line`` is a project bookkeeping edge the query did not ask
    for: no task/project word, and no word of the project's own name."""
    s = _EDGE_TAIL_RE.sub("", str(line or ""))
    preds = _PRED_RE.findall(s)
    if not preds or not any(p.upper() in _BOOKKEEPING_PREDS for p in preds):
        return False
    qw = set(_words(query))
    if qw & _PROJECT_WORDS:
        return False
    m = _EDGE_RE.match(s) if len(preds) == 1 else None
    subject = m.group(1) if m else s.split("-[", 1)[0]
    named = {w for w in _words(subject) if len(w) >= 4 and not w.isdigit()}
    return not (named & qw)


#: the LAST hop of a chain line "(a) -[P]-> (User) -[HAS_X]-> (v)"
_LAST_HOP_RE = re.compile(r"^.*\(([^()]*)\)\s*-\[(\w+)\]->\s*\((.*)\)\s*$", re.DOTALL)


def parse_owner_edge(line):
    """``(name, value)`` of a ``(User) -[HAS_<NAME>]-> (value)`` line — name
    lower-case, value folded — or None for anything else.

    §4WM r1: for a chain line it is the LAST hop that is judged. What failed:
    a chain returned None here, so the stale and duplicate checks skipped
    every two-hop line from `get_neighborhood` — one edge ``(petros)
    -[IS_SON_OF]-> (user)`` carried a deleted company, a replaced location
    and a removed list item back as "(petros) -[IS_SON_OF]-> (User)
    -[HAS_COMPANY]-> (orbitdata)"."""
    s = _EDGE_TAIL_RE.sub("", str(line or ""))
    m = _EDGE_RE.match(s) if s.count("-[") == 1 else _LAST_HOP_RE.match(s)
    if not m or m.group(1).strip().lower() != "user" or not m.group(2).upper().startswith("HAS_"):
        return None
    return m.group(2)[4:].lower(), _norm_value(m.group(3))


def is_chain(line) -> bool:
    return str(line or "").count("-[") > 1


def parse_owner_row(text):
    """``(name, value)`` of a mirror row ``User <name> is <value>``, or None."""
    m = _ROW_RE.match(str(text or "").strip())
    if not m:
        return None
    return m.group(1).strip().lower(), _norm_value(m.group(2))


def owner_word_in(query) -> bool:
    return bool(set(_words(query)) & OWNER_WORDS)


def third_person_owner_query(query) -> bool:
    return bool(_THIRD_PERSON_RE.search(_fold(query)))


def free_address_noun(words) -> bool:
    """A postal-address noun that is not another kind of address ("email
    address", "IP address", "address book", "address of the museum") and not
    the verb. §4WM r1: the helper of the FIRST-PERSON lookup only
    (`words_without_other_address`); naming the address in any other form
    is `address_named`."""
    for i, w in enumerate(words):
        if w not in _ADDR_STRONG:
            continue
        if not w.startswith("address"):
            return True
        prev = words[i - 1] if i else ""
        nxt = words[i + 1] if i + 1 < len(words) else ""
        if prev in _ADDR_OTHER_KIND or nxt in _ADDR_KIND_NEXT:
            continue
        if nxt in _ADDR_VERB_NEXT and prev not in _ADDR_NOUN_PREV:
            continue
        if nxt in ("of", "for"):
            rest = [x for x in words[i + 2:] if x not in ("the", "a", "an")]
            if rest and rest[0] not in _ADDR_OF_OWNER:
                continue
        return True
    return False


def words_without_other_address(query) -> set:
    """The query's folded words, minus an "address" that names another kind
    — for the first-person lookup, which opened the HOME address on the bare
    word ("what is my email address?")."""
    words = _words(query)
    out = set(words)
    if out & {"address", "addresses"} and not free_address_noun(words):
        out -= {"address", "addresses"}
    return out


def _named_parts(query, owner_names=()):
    """(words, an owner word is present, the words left once the owner words
    and the filler are taken out) — folded, possessive 's stripped."""
    words = _words(_POSSESSIVE_RE.sub(" ", _fold(query)))
    owners = _NAMED_OWNER | {str(n) for n in (owner_names or ()) if n}
    rest = [w for w in words if w not in owners and w not in _NAMED_FILLER]
    return words, any(w in owners for w in words), rest


def address_named(query, owner_names=()) -> bool:
    """Does the query NAME the owner's home address? §4WM r1 — the whole
    query, not the words around "address" (see `_NAMED_OWNER` above for what
    failed). Without the owner words ("user", "my", the owner's stored first
    name) and the filler, what is left must be address nouns only, one of
    them a noun that names the place, and the query must say whose it is:
    an owner word, or "on file" / "stored". "Where does the user live?"
    leaves nothing: live/lives/living beside an owner word names it too.

    Opens: "user home address", "owner address", "address on file", "the
    user's postcode", "Elena's home address", "my zip code". Does not: "user
    table has an address column", "address book", "what is an address",
    "addresses", "where do I deliver the final report?"."""
    words, has_owner, rest = _named_parts(query, owner_names)
    wset = set(words)
    if not rest:
        return has_owner and bool(wset & _NAMED_LIVE)
    rs = set(rest)
    return (rs <= _ADDR_NAMED_NOUNS and bool(rs & _ADDR_NAMED_CORE)
            and (has_owner or bool(wset & _NAMED_ON_FILE)))


def _by_its_key(fld, query, owner_names=()) -> bool:
    """§4YW: the query has the form the profile's note asks for: ``user <field name>`` ("user location", "user
    root.location"), after it at most address nouns or "where the user lives". Only `address` nouns opened an address
    field, so that form found nothing for ``root.location``. An exact form, not a set of words: two reviews found
    "file location", "root user location", "show me the location" and "a user's location" printing the home address."""
    words = _words(_POSSESSIVE_RE.sub(" ", _fold(query)))
    cat, _, name = str(fld.ident).partition(".")
    cat, key = _words(cat), _words(name)
    if len(words) < 2 or not key or words[0] not in {"user", "owner", "my"} | {str(n) for n in (owner_names or ()) if n}:
        return False
    rest = words[1:]
    if cat and rest[:len(cat)] == cat:
        rest = rest[len(cat):]
    return rest[:len(key)] == key and set(rest[len(key):]) <= _ADDR_NAMED_NOUNS | {"where", "the", "user", "lives"}


def description_named(query, person_words=(), owner_names=()) -> bool:
    """The same shape for a hidden `*_description`: a describing word, the
    person it describes (their stored name or relation word; for the owner's
    own description an owner word), and nothing else."""
    _, has_owner, rest = _named_parts(query, owner_names)
    rs = set(rest)
    if not rs & _DESC_NAMED:
        return False
    person = set(person_words or ())
    if person:
        return bool(rs & person) and rs <= (_DESC_NAMED | person)
    return has_owner and rs <= _DESC_NAMED


def has_describing_word(query) -> bool:
    """§4WM r1 (F10): what the first-person lookup now needs before it opens
    a hidden description. What failed: "what is my husband's name?" and "when
    is my husband's birthday?" returned `markos_description` — the person
    alone named it."""
    return bool(_DESC_RE.search(_fold(query)))


def street_address_cue(text) -> bool:
    """A loose row that states a street address ("home address: Kaledonias
    83, Kalopetres 10101") — whoever's field it once was. The cue word is
    required: "restart node 2 on port 15432" is street-shaped too."""
    s = str(text or "")
    return bool(_ADDRESS_CUE.search(_fold(s))) and looks_like_street_address(s)


#: §4WM r1 (F6): a number beside a word of 4+ letters (one short word such as
#: "str." may sit between them)
_STREET_LIKE_RE = re.compile(r"[^\W\d_]{4,}\W+(?:[^\W\d_]{1,3}\W+)?\d+|\d+\W+(?:[^\W\d_]{1,3}\W+)?[^\W\d_]{4,}")


def street_like(text) -> bool:
    """The fail-closed rule for a profile that could NOT be read: with no
    stored value to compare, any row that could hold a street is kept back.
    What failed: only `street_address_cue` ran then, which needs a cue word —
    "send the parcel to Kaledonias 83, Kalopetres 10101 please" came back
    unmarked while the profile file was corrupt."""
    return bool(_STREET_LIKE_RE.search(_fold(text)))


class _Field:
    __slots__ = ("cat", "key", "values", "hidden_values", "kind", "name", "as_of")

    def __init__(self, cat, key, values, hidden_values, kind, name, as_of):
        self.cat, self.key, self.values, self.hidden_values = cat, key, values, hidden_values
        self.kind, self.name, self.as_of = kind, name, as_of

    @property
    def ident(self) -> str:
        return f"{self.cat}.{self.key}"

    @property
    def hidden(self) -> bool:
        return bool(self.hidden_values)

    @property
    def visible_values(self) -> list:
        return [v for v in self.values if v not in self.hidden_values]

    @property
    def key_tokens(self) -> set:
        return {t for t in re.split(r"[_\s-]+", _fold(self.key)) if t}

    @property
    def name_tokens(self) -> set:
        return {t for t in re.split(r"[_\s-]+", _fold(self.name)) if t}


def _scrub_stored(text: str, patterns, replacement: str):
    """§4WQ (§4WO r4, pre-existing): the STORE's mask. `egress.scrub_text`
    decodes a text that matched nothing plainly and re-encodes the WHOLE text
    — right for an outbound URL argument, wrong for a stored note: "C++" lost
    its pluses, newlines became %0A, the placeholder itself came out encoded
    (so the suburb pass never saw it). Here: the plain pass on the whole text;
    then each URL-like TOKEN (no whitespace, holding "%" or "+") decoded and
    masked on its own, only that token replaced (an encoded copy beside a
    plain one is masked too); last, an address split ACROSS tokens
    ("Kaledonias%20 83") is matched on the decoded whole, which is then kept
    DECODED, never re-encoded. r1: tokens are matched as ``\\S+`` and filtered
    in the callback (``[^\\s]*[%+][^\\s]*`` rescanned a long token from every
    start — 29 s on 60k characters). None when nothing matched."""
    from urllib.parse import unquote_plus
    out = _scrub_plain(text, patterns, replacement)
    cur = text if out is None else out
    changed = out is not None
    if "%" in cur or "+" in cur:
        def _tok(m):
            nonlocal changed
            tok = m.group(0)
            if "%" not in tok and "+" not in tok:
                return tok
            dec = unquote_plus(tok)
            if dec == tok:
                return tok
            got = _scrub_plain(dec, patterns, replacement)
            if got is None:
                return tok
            changed = True
            return got
        cur = re.sub(r"\S+", _tok, cur)
        # r2: whenever anything encoded is left (not only when no token matched —
        # a second, split copy beside a token match survived)
        if "%" in cur or "+" in cur:
            dec = unquote_plus(cur)
            if dec != cur:
                got = _scrub_plain(dec, patterns, replacement)
                if got is not None:
                    return got
    return cur if changed else None

class OwnerIndex:
    """What the owner's profile holds NOW, in the forms the read side needs:
    the fields (visible / hidden), the mirror names and values, the hidden
    values as text patterns, and the recently removed fields."""

    def __init__(self, fields, removed_pairs, removed_names, old_hidden=(), rule_failures=()):
        self.fields: List[_Field] = fields
        #: §4WM r1 (F6): fields whose hidden rule RAISED (they are treated as hidden) — the caller reports them
        self.rule_failures = list(rule_failures or ())
        #: §4WM r1 (F12): the owner's stored first name(s), folded — an owner word for `address_named`.
        #: What failed: "Elena's address" and "what is Elena's home address" returned nothing.
        self.owner_names = set()
        for f in fields:
            if str(f.cat).strip().lower() == "root" and str(f.key).strip().lower() in ("name", "first_name", "full_name"):
                for v in f.values:
                    first = (_words(v) or [""])[0]
                    if len(first) >= 2 and first not in _NAMED_OWNER and not first.isdigit():
                        self.owner_names.add(first)
        #: mirror name (and a ROOT field's bare key) → the values a mirror may hold
        self.mirror = {}
        #: any field's bare key → the values (for an `identity` row written before the names were qualified)
        self.bare = {}
        for f in fields:
            vis = {_norm_value(v) for v in f.visible_values}
            self.mirror.setdefault(f.name, set()).update(vis)
            self.bare.setdefault(str(f.key).strip().lower(), set()).update(vis)
        self.removed_pairs = removed_pairs
        self.removed_names = removed_names - set(self.mirror)
        self._hidden = [(f.ident, _efold(v)[0].strip()) for f in fields for v in f.hidden_values]
        _addr_vals = [v for f in fields if f.kind == "address" for v in f.hidden_values]
        # §4WM r1 (F13): the value a hidden field held BEFORE (`previous` in the
        # raw profile) and the hidden values removed in the last 30 days
        # (`profile_removed.jsonl`) are hidden values too. What failed: after
        # the address was replaced, "courier parcel" returned the episode and
        # the note that held the OLD street, unmarked — the patterns were built
        # from the current values only.
        for ident, value, is_address in old_hidden or ():
            self._hidden.append((ident, _efold(value)[0].strip()))
            if is_address:
                _addr_vals.append(value)
        self._addr_pats = address_patterns(_addr_vals)
        # §4WO: the SUBURB beside a masked street or postcode in STORED text —
        # "[home address], Kalopetres, Athens" kept the town next to the street.
        # The suburb is read from the address PART that holds the street or the
        # postcode, less those (r1: the first `locality` part took the CITY when
        # an address has no suburb — "Kaledonias 83, Athens"); absorbed only when
        # it touches the placeholder, on the same line or the next, with no full
        # stop between (r1: it crossed sentences), and as a word with at most a
        # 2-letter ending (r1: "Park" took "parking"). Outbound search keeps the
        # suburb on purpose (§4LB r3) — this is the store's mask only.
        _subs = set()
        for v in _addr_vals:
            _ps = address_patterns([v])
            _parts = str(v).split(",")
            for k, part in enumerate(_parts):
                # r2: a place is the SUBURB only with a city and a country after it
                # ("Athens 10101, Greece": Athens is the city, kept)
                if len([x for x in _parts[k + 1:] if x.strip()]) < 2:
                    continue
                got = scrub_text(part, _ps, "\x00") if _ps else None
                if got is None:
                    continue
                rest = " ".join(w for w in got.replace("\x00", " ").split())
                if rest and len(rest) >= 4 and not re.search(r"\d", rest):
                    _subs.add(re.escape(_efold(rest)[0]).replace(r"\ ", r"\s+"))
        _mark = re.escape("[home address]")
        _g = r"[ \t,\-/|*]*"                            # r2: not ( ) : ; — debris and clauses
        _gap = rf"{_g}(?:\n{_g})?"
        self._area_pats = [re.compile(p) for s_ in sorted(_subs, key=len, reverse=True)
                           for p in (rf"{_mark}{_gap}{s_}\w{{0,2}}(?!\w)", rf"(?<!\w){s_}\w{{0,2}}{_gap}{_mark}")]

    # ── removed fields ────────────────────────────────────────────────
    def row_is_stale(self, text) -> bool:
        """An `identity` row is a profile field's mirror and nothing else
        (only the mirror sync writes that type): one whose field is gone, is
        hidden now, or holds another value is not the owner's fact any more."""
        got = parse_owner_row(text)
        if got is None:
            return False
        name, value = got
        held = self.mirror.get(name)
        if held is None:
            held = self.bare.get(name)
        return held is None or value not in held

    def edge_is_stale(self, line) -> bool:
        """A ``user HAS_<NAME>`` edge that IS a mirror (its name is a current
        field's mirror name, or the removal archive lists the field / the
        value) and no longer matches the profile. An edge that never was a
        mirror — `HAS_CONDITION` with no profile field — is not judged."""
        got = parse_owner_edge(line)
        if got is None:
            return False
        name, value = got
        held = self.mirror.get(name)
        if held is not None:
            return value not in held
        if name in self.removed_names:
            return True
        return (name, value) in self.removed_pairs and value not in self.bare.get(name, ())

    # ── hidden values in any text ─────────────────────────────────────
    def hidden_hits(self, text) -> Optional[set]:
        """The hidden fields whose value ``text`` carries (their idents), with
        "@address" for a stored street/postcode in another spelling or a
        stated street address. None = carries none."""
        s = str(text or "")
        f = _efold(s)[0]
        # r2: a value under 6 characters ("bald") was never hidden. r3: matched
        # as a word alone it hid every note with "black" or "tall" in it (ink
        # cartridges, tall ships) with no marker — now it counts only beside a
        # word naming the person the field describes ("Kosmas is bald")
        hits = {ident for ident, v in self._hidden if len(v) >= 6 and v in f}
        for ident, v in self._hidden:
            if 3 <= len(v) < 6 and ident not in hits and re.search(rf"(?<!\w){re.escape(v)}(?!\w)", f):
                who = self._short_value_people(ident)
                if who and any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", f) for w in who):
                    hits.add(ident)
        if any(p.search(f) for p in self._addr_pats) or street_address_cue(s):
            hits.add("@address")
        return hits or None

    def scrub_hidden(self, text) -> str:
        """§4WN (C7): ``text`` with every hidden field's value replaced by a
        placeholder naming the field ("[home address]", "[wife description]").
        What failed: the hidden home address was stored verbatim in an
        episode outcome. Matched on FOLDED text (accents, Greek, case), the
        replacement put into the text as written; a street + number or
        postcode in another spelling is matched by the address patterns.
        Values under 6 characters are left (the `hidden_hits` rule)."""
        s = str(text or "")
        if not s:
            return s
        kinds = {f.ident: f for f in self.fields}

        def _label(ident) -> str:
            fld = kinds.get(ident)
            if fld is not None and fld.kind == "address":
                return "[home address]"
            key = str(ident).rsplit(".", 1)[-1]
            return "[" + (" ".join(re.split(r"[_\s-]+", key)).strip() or "private value") + "]"
        # longest values first, so a whole address goes before its parts
        for ident, v in sorted(self._hidden, key=lambda iv: -len(iv[1])):
            if len(v) < 6:
                continue
            pat = re.compile(r"(?<!\w)" + r"\s+".join(re.escape(w) for w in v.split()) + r"(?!\w)")
            got = _scrub_stored(s, [pat], _label(ident))
            if got is not None:
                s = got
        if self._addr_pats:
            got = _scrub_stored(s, self._addr_pats, "[home address]")
            if got is not None:
                s = got
        if self._area_pats and "[home address]" in s:
            for _ in range(3):                           # "Kalopetres [home address], Kalopetres" folds twice
                # r3: the PLAIN pass only — `scrub_text`'s decode branch re-encoded the
                # whole stored text ("C++" lost) when the suburb touched via "+"/"%20"
                got = _scrub_plain(s, self._area_pats, "[home address]")
                if got is None or got == s:
                    break
                s = got
        return s

    # ── naming ────────────────────────────────────────────────────────
    def implied(self, query, words=None) -> set:
        """The query's words (3+ letters) plus the kinds they cover ("work" →
        company, role) and, for a role, the person's name ("my wife" →
        the value of `wife_name`) — the lookup the first-person path uses."""
        from .graph import GraphMemory
        base = {w for w in (words if words is not None else _words(query)) if len(w) >= 3}
        out = set(base)
        for w in base:
            out |= GraphMemory._CATEGORY_WORDS.get(w, set())
        for f in self.fields:
            kt = f.key_tokens
            if "name" in kt and (kt - {"name"}) & out:
                for v in f.values:
                    if len(v) <= 60:
                        out |= {w for w in _words(v) if len(w) >= 3}
        return out

    def _short_value_people(self, ident) -> set:
        """§4WM r3: the folded words naming whom hidden field ``ident``
        describes (its person words; the owner's names for the owner's own)."""
        fld = next((g for g in self.fields if g.ident == ident), None)
        if fld is None:
            return set()
        who = self.person_words(fld) or set(getattr(self, "owner_names", ()) or ())
        return {_efold(w)[0].strip() for w in who if len(str(w)) >= 3}

    def person_words(self, fld) -> set:
        """The words that name the person a `<person>_description` field
        describes: the key's own ("markos", "husband") and, through a
        `<relation>_name` field, the other one ("husband" ↔ "markos")."""
        person = fld.key_tokens - _DESC_WORDS
        out = set(person)
        for g in self.fields:
            kt = g.key_tokens
            if "name" not in kt:
                continue
            rel = kt - {"name"}
            vw = {w for v in g.values if len(v) <= 60 for w in _words(v) if len(w) >= 3}
            if rel & person:
                out |= vw
            if vw & person:
                out |= rel
        return out if person else set()

    def hidden_named(self, query) -> list:
        """The hidden fields the query NAMES — §4WM r1: by the whole query
        (`address_named`, `description_named`), not by the words around the
        field's noun."""
        words, has_owner, rest = _named_parts(query, self.owner_names)
        rstems = {_stem(w) for w in rest}
        whose = has_owner or bool(set(words) & _NAMED_ON_FILE)
        addr = address_named(query, self.owner_names)
        out = []
        for fld in self.fields:
            if not fld.hidden:
                continue
            if fld.kind == "address":
                if addr or _by_its_key(fld, query, self.owner_names):
                    out.append(fld)
            elif fld.kind == "description":
                if description_named(query, self.person_words(fld), self.owner_names):
                    out.append(fld)
            else:
                # any other field the policy hides: its key's words and nothing else
                need = {_stem(t) for t in fld.key_tokens}
                core = need - {_stem(w) for w in _NAMED_FILLER | _NAMED_OWNER}
                if (core and whose and core <= rstems <= need) or _by_its_key(fld, query, self.owner_names):
                    out.append(fld)
        return out

    def visible_named(self, query, stop=()) -> list:
        """Visible fields whose name the query names (a word of the mirror
        name, or a kind word that covers it). Most-matched first."""
        words = {w for w in words_without_other_address(query) if len(w) >= 3} - set(stop) - OWNER_WORDS
        implied = self.implied(query, words)
        asked = asked_qualifiers(query)
        picked = []
        for i, fld in enumerate(self.fields):
            if not fld.visible_values:
                continue
            toks = fld.name_tokens
            hit = len(toks & implied)
            if hit and all(covers(toks, w) for w in asked):
                picked.append((-hit, i, fld))
        picked.sort(key=lambda t: (t[0], t[1]))
        return [f for _, _, f in picked]

    def uncovered(self, query, edge_lines=()) -> list:
        """The qualifier nouns of the query that NO field name and no owner
        edge carries — "mother" in "what's my mother's name?"."""
        names = [f.name_tokens for f in self.fields]
        etoks = predicate_tokens(edge_lines)
        return sorted(w for w in asked_qualifiers(query)
                      if not any(covers(t, w) for t in names) and not (etoks and covers(etoks, w)))

    def catalogue(self, limit: int = 60) -> str:
        """The field NAMES that exist — never a value; hidden ones marked."""
        names = [f.ident + (" (on request)" if f.hidden and not f.visible_values else "") for f in self.fields]
        more = len(names) - limit
        return ", ".join(names[:limit]) + (f", … (+{more} more)" if more > 0 else "")

    def holds_value(self, value) -> bool:
        """Is ``value`` (normalised) already one of the profile's own values?"""
        want = _norm_value(value).rstrip(".")
        return bool(want) and any(_norm_value(v).rstrip(".") == want for f in self.fields for v in f.values)


def _value_strings(v) -> list:
    out = []
    for x in (v if isinstance(v, list) else [v]):
        if isinstance(x, dict):
            x = x.get("value", x.get("v", x))
        if x in (None, "") or isinstance(x, (dict, list)):
            continue
        s = str(x).strip()
        if s:
            out.append(s)
    return out


def _removed(profile_memory, raw=None):
    """(name, value) pairs and qualified mirror names from the profile's
    removal archive (kept 30 days) — the only record that an edge with an
    unknown name once WAS a mirror. ``raw``: a list that receives every
    ``(category, key, value)`` read (§4WM r1, F13)."""
    from .profile import MIRROR_ROOT_CATEGORY, mirror_name
    pairs, names = set(), set()
    fp = getattr(profile_memory, "file_path", None)
    if not isinstance(fp, (str, Path)):
        return pairs, names
    path = Path(fp).with_name("profile_removed.jsonl")
    try:
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    except OSError:
        return pairs, names
    for ln in lines:
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        cat, key = str(row.get("category") or "").strip().lower(), str(row.get("key") or "").strip().lower()
        if not key:
            continue
        name = mirror_name(cat, key)
        val = row.get("value")
        if isinstance(val, dict) and "previous" in val and "v" not in val and "value" not in val:
            val = val.get("previous")
        elif isinstance(val, dict) and "previous" in val and isinstance(raw, list):
            raw.extend((cat, key, v) for v in _value_strings(val.get("previous")))   # the value before the removed one
        for v in _value_strings(val):
            pairs.add((name, _norm_value(v)))
            pairs.add((key, _norm_value(v)))
            if isinstance(raw, list):
                raw.append((cat, key, v))
        # a qualified name is a predicate only the mirror writes; a field that
        # still exists is taken out again by the index (one item of a list went)
        if cat and cat != MIRROR_ROOT_CATEGORY:
            names.add(name)
    return pairs, names


def owner_index(profile_memory) -> Optional[OwnerIndex]:
    """The index for ``profile_memory``; None when there is no profile to
    read (no store, or a test double that returns no dict). RAISES when the
    profile exists and could not be read — the caller says so (the review:
    an unreadable profile read as "nothing stored", with no log line)."""
    if profile_memory is None or not hasattr(profile_memory, "load"):
        return None
    data = profile_memory.load()
    if not isinstance(data, dict):
        return None
    if getattr(profile_memory, "_degraded", False) is True:
        raise RuntimeError("the profile file could not be read")
    from .profile import mirror_name
    addr_key = getattr(type(profile_memory), "_ADDRESS_KEY", None)
    if not hasattr(addr_key, "search"):
        addr_key = _ADDRESS_KEY_FALLBACK

    # §4WM r1 (F6): the hidden rule FAILING is not "nothing is hidden". What
    # failed: an `is_on_demand` that raised returned False here — the
    # catalogue listed `root.address` without "(on request)", "courier
    # parcel" showed the street, and nothing was logged or said. A field
    # whose rule raises is HIDDEN, and the failure goes to the caller
    # (`rule_failures`). Only a double with no rule at all hides nothing.
    _rule = getattr(profile_memory, "is_on_demand", None)
    failures: list = []

    def _on_demand(cat, k, value=None) -> bool:
        if not callable(_rule):
            return False
        try:
            if value is None:
                return _rule(cat, k) is True
            return _rule(cat, k, value=value) is True
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {str(e)[:120]}"
            if msg not in failures:
                failures.append(msg)
            return True
    # the raw profile keeps the value a replaced field held before (`previous`)
    raw_data = {}
    _load_raw = getattr(profile_memory, "load_raw", None)
    if callable(_load_raw):
        try:
            got_raw = _load_raw()
            raw_data = got_raw if isinstance(got_raw, dict) else {}
        except Exception:  # noqa: BLE001 — `load()` above succeeded; the previous values are a second read
            raw_data = {}
    old_hidden = []
    fields = []
    for cat, sub in data.items():
        if not isinstance(sub, dict):
            continue
        for k, v in sub.items():
            vals = _value_strings(v)
            if not vals:
                continue
            kl = str(k).strip().lower()
            key_hidden = _on_demand(cat, k)
            hidden_vals = list(vals) if key_hidden else [x for x in vals if _on_demand(cat, k, x)]
            toks = {t for t in re.split(r"[_\s-]+", _fold(kl)) if t}
            if kl.endswith("description"):
                kind = "description"
            elif toks & _ADDR_OTHER_KIND:
                kind = "other"                       # `email_address`, `work_address`: named by their own words
            elif addr_key.search(kl) or (hidden_vals and not key_hidden):
                kind = "address"
            else:
                kind = "other"
            as_of = None
            try:
                got = profile_memory.as_of(cat, k)
                as_of = got[:10] if isinstance(got, str) and got.strip() else None
            except Exception:  # noqa: BLE001
                pass
            fields.append(_Field(str(cat), str(k), vals, hidden_vals, kind, mirror_name(cat, k), as_of))
            _item = (raw_data.get(cat) or {}).get(k) if isinstance(raw_data.get(cat), dict) else None
            if isinstance(_item, dict) and "previous" in _item:
                for pv in _value_strings(_item.get("previous")):
                    if key_hidden or _on_demand(cat, k, pv):
                        old_hidden.append((f"{cat}.{k}", pv, kind == "address" or not key_hidden))
    removed_raw: list = []
    try:
        pairs, names = _removed(profile_memory, removed_raw)
    except Exception:  # noqa: BLE001 — the archive is a courtesy record
        pairs, names = set(), set()
    for cat, key, v in removed_raw:
        by_key = _on_demand(cat, key)
        if by_key or _on_demand(cat, key, v):
            toks = {t for t in re.split(r"[_\s-]+", _fold(key)) if t}
            is_addr = (not key.endswith("description") and not toks & _ADDR_OTHER_KIND
                       and (bool(addr_key.search(key)) or not by_key))
            # a removed field has no ident a query can open: "@address" follows the address rule, the rest stay hidden
            old_hidden.append(("@address" if is_addr else "@removed", v, is_addr))
    return OwnerIndex(fields, pairs, names, old_hidden, failures)


def history_current_only(lines, idx) -> list:
    """§4WM r1 (F3): fact-history lines with every line that reads as CURRENT
    ("- <field> = <value> — since …") for a value the profile no longer holds
    in that field rewritten as an earlier value (or dropped when its own
    "removed …" line already says it). What failed: after a preference was
    deleted, recall and hydration both showed "removed" AND "= three bullet
    points — since …". Shared by `tool_recall` and `MemoryBus._fetch_history`.

    r2: values are compared the way the ledger stores them (whitespace
    collapsed, first 300 characters) — a two-line quote, a motto with double
    spaces and a long bio were labelled "earlier … removed" while held. And a
    "removed"/"expired" line for a value the field holds AGAIN says so (a
    hobby removed then added back read as removed beside its current line)."""
    import re as _re
    got = [str(x) for x in (lines or [])]
    if idx is None:
        return got
    fields = {f.ident.lower(): f for f in idx.fields}

    def _norm(v) -> str:
        return _re.sub(r"\s+", " ", str(v if v is not None else "")).strip()[:300].lower()

    def _holds(ident, val) -> bool:
        fld = fields.get(ident.strip().lower())
        if fld is None:
            return False
        want = _norm(val)
        return any(_norm(v) == want for v in fld.values) or _norm("; ".join(str(v) for v in fld.values)) == want
    # r3: the value is read up to the ledger's own marker, never the first
    # " — " or quote inside it ("three bullet points — no intro" read as
    # "three bullet points", removed; 'say "hi" first' lost its label)
    _cur = _re.compile(r'^- (?P<id>[^=\n]+?) = (?P<v>.*?) — (?:since |on record|confirmed again |replaced|'
                       r'stated |restated |removed |expired |backfilled )')
    _gone = _re.compile(r'^- (?P<id>[^:\n]+?): "(?P<v>.*)" (?:removed|expired) ')
    out = []
    for s in got:
        m = _gone.match(s)
        if m:
            if _holds(m.group("id"), m.group("v")):
                out.append(f"{s} — added back since: the profile holds it now")
            else:
                out.append(s)
            continue
        m = _cur.match(s)
        if not m or ", later replaced" in s:
            out.append(s)
            continue
        ident, val = m.group("id"), m.group("v")
        if _holds(ident, val):
            out.append(s)
            continue
        if any(x.startswith(f"- {ident}: \"{val}\" ") for x in got):
            continue                     # its "removed …" line already says it
        out.append(f"- {ident}: earlier \"{val}\" (removed or replaced — the profile no longer holds it)")
    return out
