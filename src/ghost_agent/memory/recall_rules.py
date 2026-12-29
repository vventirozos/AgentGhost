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


def mirror_key(name) -> str:
    """§5AS (R11): THE name a profile field's mirrors are compared by: lower case, spaces as "_". The graph writes
    the edge of `shoe size` as ``HAS_SHOE_SIZE`` and the vector store its row as ``User shoe size is …``; the index
    kept "shoe size", so the stale-edge rule never judged a field whose key holds a space.
    r2 (R2-m4): EACH space becomes one "_", as the graph writes it (``HAS_BLOOD__TYPE`` for "blood  type"): joining
    the words with a single "_" named a predicate the graph never wrote, so that field's edges were not judged."""
    return re.sub(r"\s", "_", str(name or "").strip().lower())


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
#: §5AS (R3): the EXACT forms that ask for the home address: what is left of the query, once the owner words and the
#: filler are out, must be one of these and nothing else. What failed: any subset of the nouns above with one "core"
#: noun opened it, so "my home", "my house", "my home number", "my home city" and "my house code" printed the street.
#: r2 (R2-M1): + the ordinary names of the same address the narrowing lost (mailing / delivery / shipping /
#: residence address, "the address of my house", "home street").
_ADDR_FORMS = frozenset(frozenset(f.split()) for f in (
    "address", "home address", "street address", "postal address", "postcode", "postal code", "zip code", "zip",
    "house number", "street", "residence", "mailing address", "delivery address", "shipping address",
    "residence address", "house address", "home street"))
#: r2 (R2-M1): the PLACE alone. It asks for the address only as "where is my home / my house?" or as the model's
#: keyword form about the owner in the third person ("user's home"); "my home" and "my house" stay closed (R3).
#: r3 (T3-m6): the third-person form is the WHOLE query — the owner word, "home", at most a "the": "user home",
#: "the user's home". What failed: it was judged after the filler was taken out, so "is the user at home now" and
#: "does the user have a home?" printed the street.
_ADDR_PLACE_WHERE = frozenset({frozenset({"home"}), frozenset({"house"})})
_ADDR_PLACE_THIRD = frozenset({"home", "the"})
#: r2 (R2-M1): a query is judged whole AND part by part: "what is my address, I need it for a form", "what is
#: my home address and my postcode?" and "user's home address (street, number, postcode)" ask for it in one part.
#: Only the noun forms count per part: "where … live" is a question as a whole query, a relative clause inside one
#: ("the weather, where I live").
#: r3 (T3-B4 / T3-m7): what failed in the first version of this pass — it split on "and" like on a comma and took
#: every form, so "my zip and my tar", "my street and the noise at night", "my residence and tax status" and "my
#: address and my signature were forged" printed the street, while "what is my name, address and email" did not
#: (its part "address" has no owner word). Now, for a PART of a query:
#:   * only a form that says address / postcode / postal code counts (`_names_the_address`); zip, street,
#:     residence and house number are words of other things too and are judged on the whole query only;
#:   * a part that is the bare form ("address", "the postcode") takes the owner word of an EARLIER part that
#:     names one thing of the owner's ("what is my name," / "user's name,"): the items of one list. Not from a
#:     part about something else ("what is my wifi password, and the postcode", "my dentist's name, address"),
#:     and never with a word of its own ("my husband, his address");
#:   * "and" joins the items of ONE clause: an item that is an address form counts only when every item after
#:     it in that clause is an address form too or a single word ("… and my postcode", "… and email"). "my
#:     address and my signature were forged" is one clause about something else.
_CLAUSE_SPLIT_RE = re.compile(r"[,;:()\[\]?!]|\.(?=\s|$)")
_AND_SPLIT_RE = re.compile(r"\band\b")
_ADDR_INHERITED_OWNER = frozenset({"user", "users", "owner", "owners", "my", "mine"})
#: the two Greek questions that opened the address before §5AS, word for word (kept working, not extended)
_ADDR_GREEK_QUERIES = frozenset({frozenset({"που", "μενω"}), frozenset({"ποια", "ειναι", "η", "διευθυνση", "μου"})})
#: …and the words of a REQUEST around such a form ("do you remember my address?", "remind me of my address again"):
#: taken out for the address question only (a description keeps its own rule)
#: (r2, R2-M1: + exactly, have, forgot, am: "where do I live exactly?", "do you have my address?", "I forgot my
#: address", "where am I living?")
_ADDR_ASK_FILLER = frozenset({"you", "can", "could", "know", "remember", "remind", "again", "now", "exactly", "have",
                              "forgot", "am"})
#: §5AS (R2): the exact forms that ask for a description. "look like" / "looks like" count only as the two words
#: together: "like" and "look" alone opened a hidden description on "what does my husband like?" and "look for Markos".
_DESC_NAMED = frozenset({"description", "describe", "appearance"})
_DESC_NAMED_PAIRS = (("look", "like"), ("looks", "like"))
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
#: (r2, R2-m4: the predicate of a key with a hyphen, ``HAS_PREFERENCES_FAVOURITE-TEA``, is one too)
_EDGE_RE = re.compile(r"^\s*-?\s*\((.*?)\)\s*-\[([\w-]+)\]->\s*\((.*)\)\s*$", re.DOTALL)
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
_LAST_HOP_RE = re.compile(r"^.*\(([^()]*)\)\s*-\[([\w-]+)\]->\s*\((.*)\)\s*$", re.DOTALL)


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
    return mirror_key(m.group(2)[4:]), _norm_value(m.group(3))


def is_chain(line) -> bool:
    return str(line or "").count("-[") > 1


def parse_owner_row(text):
    """``(name, value)`` of a mirror row ``User <name> is <value>``, or None."""
    m = _ROW_RE.match(str(text or "").strip())
    if not m:
        return None
    return mirror_key(m.group(1)), _norm_value(m.group(2))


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


def address_named(query, owner_names=(), key=None) -> bool:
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
    "addresses", "where do I deliver the final report?".

    §5AS (R3): THE one predicate for "this query asks for the home address",
    used by every site that may open it (`OwnerIndex.hidden_named`, recall's
    `_on_demand_lines` and `_addr_open`). What is left must be one of
    `_ADDR_FORMS` exactly; "where … live" needs the "where". What failed: a
    shared word opened the street on a question about something else ("what
    is my home wifi password?", "the weather where I live", "my house
    code", "my home city", "is the user live").

    ``key``: the address field being judged. Its own name in words is an
    exact form too ("what is my mailing address?" for `mailing_address`) —
    a name of two or more words; a one-word key opens by `_by_its_key`."""
    if _address_named_in(query, owner_names, key, whole=True):
        return True
    # r2 (R2-M1), r3 (T3-B4 / T3-m7): …or one part of it names the address and nothing else (`_CLAUSE_SPLIT_RE`)
    folded = _fold(query)
    clauses = [[i for i in _AND_SPLIT_RE.split(c) if i.strip()] for c in _CLAUSE_SPLIT_RE.split(folded)]
    owner_said = False                     # an earlier part named one thing of the owner's
    for items in clauses:
        for n, item in enumerate(items):
            if _address_named_in(item, owner_names, key, whole=False, owner_said=owner_said) and all(
                    _address_item_or_one_word(later, owner_names) for later in items[n + 1:]):
                return True
            owner_said = owner_said or _one_thing_of_the_owner(item, owner_names)
    return False


def _names_the_address(form) -> bool:
    """A form that says address / postcode / postal code — and not one of the words that name other things as
    well (zip, street, residence, house number)."""
    return "address" in form or "postcode" in form or {"postal", "code"} <= form


def _address_item_or_one_word(text, owner_names) -> bool:
    """What may stand after an address form in the same clause ("… and my postcode", "… and email")."""
    rs = frozenset(w for w in _named_parts(text, owner_names)[2] if w not in _ADDR_ASK_FILLER)
    return len(rs) <= 1 or rs in _ADDR_FORMS


def _one_thing_of_the_owner(text, owner_names) -> bool:
    """A part that opens a list of the owner's fields: a possessive owner word ("my", "user", the owner's name)
    and, with the filler out, ONE word ("what is my name", "user's email")."""
    words, _owner, rest = _named_parts(text, owner_names)
    names = {str(n) for n in (owner_names or ()) if n}
    return bool(set(words) & (_ADDR_INHERITED_OWNER | names)) and len(
        [w for w in rest if w not in _ADDR_ASK_FILLER]) == 1


def _address_named_in(text, owner_names, key, whole: bool, owner_said: bool = False) -> bool:
    """`address_named` for one stretch of text: the whole query, or one part of it (noun forms that say
    address / postcode only; ``owner_said``: an earlier part of the list said whose — for the bare form)."""
    words, has_owner, rest = _named_parts(text, owner_names)
    wset = set(words)
    rs = frozenset(w for w in rest if w not in _ADDR_ASK_FILLER)
    if whole:
        if frozenset(words) in _ADDR_GREEK_QUERIES:
            return True
        if not rs:
            return has_owner and bool(wset & _NAMED_LIVE) and "where" in wset
        if has_owner and rs in _ADDR_PLACE_WHERE and "where" in wset:
            return True
        if has_owner and "home" in wset and not wset & _FIRST_PERSON and all(      # r3 (T3-m6): the whole query
                w in _ADDR_PLACE_THIRD or w in _NAMED_OWNER or w in {str(n) for n in (owner_names or ()) if n}
                for w in words):
            return True
    if not rs or not (has_owner or wset & _NAMED_ON_FILE or (owner_said and not whole and wset - {"the"} == rs)):
        return False
    ktoks = frozenset(t for t in re.split(r"[_\s-]+", _fold(key or "")) if t)
    if not (rs in _ADDR_FORMS or (len(ktoks) >= 2 and rs == ktoks and address_kind_key(key))):
        return False
    if _names_the_address(rs):
        return True
    # r3 (T3-B4): zip, street, residence, house number — the whole query only, and with no words of a request
    # taken out ("did you get my zip?" is about a file; before §5AS it opened nothing either)
    return whole and rs == frozenset(rest)


def _by_its_key(fld, query, owner_names=()) -> bool:
    """§4YW: the query has the form the profile's note asks for: ``user <field name>`` ("user location", "user
    root.location"), after it at most address nouns or "where the user lives". Only `address` nouns opened an address
    field, so that form found nothing for ``root.location``. An exact form, not a set of words: two reviews found
    "file location", "root user location", "show me the location" and "a user's location" printing the home address."""
    words = _words(_POSSESSIVE_RE.sub(" ", _fold(query)))
    cat, _, name = str(fld.ident).partition(".")
    cat, key = _words(cat), _words(name)
    # §5AS (R3): the field's own ident, written with its dot ("root.address"), is the same exact form
    if cat and re.fullmatch(r"\s*" + r"[\s_]+".join(map(re.escape, cat)) + r"\." + r"[\s_]+".join(map(re.escape, key))
                            + r"\s*\??\s*", _fold(query)):
        return True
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
    words, has_owner, rest = _named_parts(query, owner_names)
    rs = set(rest)
    # §5AS (R2): a describing FORM, not a word of one: "look like" as the two words together
    form = set(rs & _DESC_NAMED)
    for a, b in zip(words, words[1:]):
        if (a, b) in _DESC_NAMED_PAIRS:
            form |= {a, b}
    if not form:
        return False
    person = set(person_words or ())
    if person:
        return bool(rs & person) and rs <= (form | person)
    return has_owner and rs <= form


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


def unverifiable_without_profile(text) -> bool:
    """§5AS (R1): what a read surface withholds while the profile CANNOT be read: a profile field's mirror (an
    `identity` row ``User <name> is …``, an edge ``(User) -[HAS_<NAME>]-> …``: the field may be gone, replaced or
    hidden now, and nothing says which) and any text that could hold a street. What failed: with the profile file
    corrupt, hydration injected a deleted `HAS_EMPLOYER` edge and a `LIVES_AT` street edge, and recall listed a
    stale row under the owner's profile facts."""
    return parse_owner_edge(text) is not None or parse_owner_row(text) is not None or street_like(text)


def first_name_of(value) -> str:
    """The folded first word of a stored owner name, or "" when it is no name ("User", a number)."""
    first = (_words(value) or [""])[0]
    return first if len(first) >= 2 and first not in _NAMED_OWNER and not first.isdigit() else ""


def owner_noun_phrase(query, owner_names=()) -> bool:
    """§5AS (R7): a noun phrase ABOUT the owner: it opens with "my"/"our" or with the owner's stored first name
    ("my dog's name", "Elena dog name"). By where the owner stands in the phrase (its head), not by a list of
    question words: recall treated only a question form as being about the owner, so "what is my dog's name?"
    found the field and "my dog's name" did not. Reaches VISIBLE fields only; a hidden field keeps its own rule."""
    words = _words(_POSSESSIVE_RE.sub(" ", _fold(query)))
    return len(words) >= 2 and words[0] in ({"my", "our"} | {str(n) for n in (owner_names or ()) if n})


def cut_values(values, limit: int = 400) -> str:
    """§5AS (R6): a field's values joined with "; " up to ``limit`` characters, and what was left out SAID. What
    failed: the text was cut at 400 characters with no mark, so a long list read as complete."""
    vals = [str(v) for v in values or ()]
    shown, used = [], 0
    for v in vals:
        if shown and used + 2 + len(v) > limit:
            break
        if not shown and len(v) > limit:
            return v[:limit] + f"… (cut: {len(v) - limit} more characters" + (
                f", and {len(vals) - 1} more value(s) not shown)" if len(vals) > 1 else ")")
        shown.append(v)
        used += len(v) + (2 if len(shown) > 1 else 0)
    more = len(vals) - len(shown)
    return "; ".join(shown) + (f" … (+{more} more value(s) not shown)" if more > 0 else "")


def address_kind_key(key, addr_key=None) -> bool:
    """Is a field KEY one that holds the home address (and not another kind: `email_address`, `work_address`)?
    One rule for `owner_index` and recall's first-person lookup."""
    kl = str(key or "").strip().lower()
    toks = {t for t in re.split(r"[_\s-]+", _fold(kl)) if t}
    if kl.endswith("description") or toks & _ADDR_OTHER_KIND:
        return False
    return bool((addr_key if hasattr(addr_key, "search") else _ADDRESS_KEY_FALLBACK).search(kl))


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

    def __init__(self, fields, removed_pairs, removed_names, old_hidden=(), rule_failures=(), past=()):
        self.fields: List[_Field] = fields
        #: §5AS (R4/R8): (field ident, value) the profile held BEFORE (replaced: `previous`; removed: the 30-day
        #: archive) and holds in no field now. Values under 4 characters are left out (they match any text).
        #: r2 (R2-M3): the caller passes the past values of VISIBLE fields only (the note names the value), and the
        #: profile's placeholder name is no past value (every line with "user" in it was marked).
        _now = {_norm_value(v).rstrip(".") for f in fields for v in f.values}
        self._past = []
        self.forgotten = set()               # §5BI: (field ident, value print) the owner had forgotten
        for ident, value in past or ():
            nv = _norm_value(value).rstrip(".")
            if (len(nv) >= 4 and nv not in _now and nv not in _NAMED_OWNER
                    and (str(ident), nv) not in [(i, n) for i, n, _ in self._past]):
                self._past.append((str(ident), nv, str(value).strip()))
        #: §4WM r1 (F6): fields whose hidden rule RAISED (they are treated as hidden) — the caller reports them
        self.rule_failures = list(rule_failures or ())
        #: §4WM r1 (F12): the owner's stored first name(s), folded — an owner word for `address_named`.
        #: What failed: "Elena's address" and "what is Elena's home address" returned nothing.
        self.owner_names = set()
        for f in fields:
            if str(f.cat).strip().lower() == "root" and str(f.key).strip().lower() in ("name", "first_name", "full_name"):
                self.owner_names |= {n for n in map(first_name_of, f.values) if n}
        #: mirror name (and a ROOT field's bare key) → the values a mirror may hold
        self.mirror = {}
        #: any field's bare key → the values (for an `identity` row written before the names were qualified)
        self.bare = {}
        for f in fields:
            vis = {_norm_value(v) for v in f.visible_values}
            self.mirror.setdefault(mirror_key(f.name), set()).update(vis)
            self.bare.setdefault(mirror_key(f.key), set()).update(vis)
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
                if addr or address_named(query, self.owner_names, fld.key) or _by_its_key(fld, query, self.owner_names):
                    out.append(fld)
            elif fld.kind == "description":
                # r2 (R2-m3): …or by its own name, the form the profile block prints ("relationships.markos_description")
                if (description_named(query, self.person_words(fld), self.owner_names)
                        or _by_its_key(fld, query, self.owner_names)):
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

    def past_values_in(self, text) -> list:
        """§5AS (R4/R8): ``[(field ident, value)]`` for every value the profile held before and no longer holds
        that ``text`` states (whole words, case and accents folded). What failed: after the employer was deleted,
        a past conversation's "I work at Orbitdata now" and the diary's answer were shown with no word that the
        profile no longer says so."""
        f = _norm_value(text)
        out = []
        for ident, nv, value in self._past:
            if nv in f and re.search(r"(?<!\w)" + re.escape(nv) + r"(?!\w)", f) and (ident, value) not in out:
                out.append((ident, value))
        return out

    def past_note(self, text) -> str:
        """The words to put beside a quoted past line, or "" (one sentence; at most three values named)."""
        got = self.past_values_in(text)
        # §5BI: a value the owner had FORGOTTEN is not named: this note told a new conversation the deleted boat's name
        gone = [(i, v) for i, v in got if (i, _value_print(v)) in self.forgotten]
        got = [x for x in got if x not in gone]
        if not got:
            live = " ".join(f" {_norm_value(v)} " for f in self.fields for v in f.values)
            return (" — NOTE: the owner has since had this deleted: PAST, not the current value"
                    if any(_norm_value(v) not in live for _i, v in gone) else "")
        named = "; ".join(f'{ident} "{value[:60]}"' for ident, value in got[:3])
        return (f" — NOTE: since removed or replaced in the profile ({named}"
                + (f"; +{len(got) - 3} more" if len(got) > 3 else "") + "): PAST, not the current value")

    def address_asked(self, query) -> bool:
        """§5AS (R3): does the query ask for the home address (`address_named`, by a general form or by the
        name of one of the address fields)? What recall opens address-bearing notes and edges on."""
        return address_named(query, self.owner_names) or any(
            address_named(query, self.owner_names, f.key) for f in self.fields if f.kind == "address" and f.hidden)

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
        name = mirror_key(mirror_name(cat, key))
        val = row.get("value")
        if isinstance(val, dict) and "previous" in val and "v" not in val and "value" not in val:
            val = val.get("previous")
        elif isinstance(val, dict) and "previous" in val and isinstance(raw, list):
            raw.extend((cat, key, v) for v in _value_strings(val.get("previous")))   # the value before the removed one
        for v in _value_strings(val):
            pairs.add((name, _norm_value(v)))
            pairs.add((mirror_key(key), _norm_value(v)))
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
    past = []                            # §5AS (R4/R8): every value a field held before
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
            elif address_kind_key(kl, addr_key) or (hidden_vals and not key_hidden):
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
                    else:
                        # r2 (R2-M3): a hidden field's earlier value is hidden, never named in a "PAST" note. What
                        # failed: "the garden fence is frail" was marked with the mother's removed description.
                        past.append((f"{cat}.{k}", pv))
    removed_raw: list = []
    try:
        pairs, names = _removed(profile_memory, removed_raw)
    except Exception:  # noqa: BLE001 — the archive is a courtesy record
        pairs, names = set(), set()
    for cat, key, v in removed_raw:
        by_key = _on_demand(cat, key)
        if not (by_key or _on_demand(cat, key, v)):
            past.append((f"{cat}.{key}" if cat else str(key), v))          # r2 (R2-M3): visible values only
        if by_key or _on_demand(cat, key, v):
            toks = {t for t in re.split(r"[_\s-]+", _fold(key)) if t}
            is_addr = (not key.endswith("description") and not toks & _ADDR_OTHER_KIND
                       and (bool(addr_key.search(key)) or not by_key))
            # a removed field has no ident a query can open: "@address" follows the address rule, the rest stay hidden
            old_hidden.append(("@address" if is_addr else "@removed", v, is_addr))
    idx = OwnerIndex(fields, pairs, names, old_hidden, failures, past)
    from .origins import forgotten
    idx.forgotten = set(forgotten(profile_memory))
    return idx


def _value_print(value) -> str:
    from .origins import value_fp
    return value_fp(value)[0]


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
