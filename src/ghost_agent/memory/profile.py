import json
import re
import logging
import threading
import os
from pathlib import Path
from typing import Any, Dict, Optional
from ..utils.logging import pretty_log, Icons
from .temporal import anchor as _anchor, derive as _derive
from .temporal import has_anchor as _has_anchor, signature as _signature

logger = logging.getLogger("GhostAgent")

# Keys whose value is inherently SINGLE-valued, so a second write is a
# CORRECTION and must REPLACE rather than merge.
#
# The merge branch below exists for facts that genuinely coexist
# ("python" AND "rust" are both interests). Applying it to a singular
# noun turned every correction into an accumulation:
# ``update("relationships","wife","Anna")`` then ``(…,"wife","Maria")``
# produced ``- wife: Anna, Maria`` — injected into the system prompt every
# turn, for ever, with nothing anywhere able to reconcile it. Note that
# `wife`/`husband`/`son`/`daughter`/`car` are keys the canonicalisation
# table in update() explicitly CREATES, so they were guaranteed to hit
# the merge branch.
#
# Rule of thumb for extending this: SINGULAR key ⇒ singleton. Genuinely
# multi-valued facts belong under a PLURAL key (`pets`, `children`,
# `languages`, `topics`), which keeps merge semantics untouched.
_SINGLETON_KEYS = {
    # identity
    "name", "role", "email", "timezone", "age",
    "birthday", "pronouns", "title", "location",
    # relationships (singular — the canonicalisation table creates these)
    "wife", "husband", "spouse", "partner",
    "mother", "father", "mom", "dad",
    "son", "daughter", "child",
    # possessions / residence (singular)
    "car", "vehicle", "home", "house", "address", "phone",
    # work
    "employer", "company", "job", "occupation", "nationality",
}

# §5AS (P4 = F2): more keys a second write CORRECTS, because a person has ONE of them by nature. What failed:
# `birthdate` 1980 then 1981 were both kept and both shown as current (only `birthday` was a singleton), and so
# were two cities, two blood types. Round 1 also made every `<who>_name`, every birth key, `phone_number` and
# `doctor` single: a second son, a work phone and a cardiologist then REPLACED the first (review r2) — removed.
# Unlike `_SINGLETON_KEYS`, these replace only a stored SINGLE value: a list someone put there is kept.
_ONE_BY_NATURE_KEYS = frozenset({"city", "hometown", "marital_status", "blood_type", "job_title", "weight",
                                 "height", "salary"})
_ONE_OF_A_KIND_PEOPLE = ("wife", "husband", "spouse", "partner", "mother", "father")
_ONE_BY_NATURE_KEYS |= frozenset(f"{who}_{what}" for who in _ONE_OF_A_KIND_PEOPLE for what in ("name", "birthdate"))
#: the owner's own birth date: one, when it stands under `root` (`relationships.birthdate` names nobody)
_OWN_BIRTH_KEYS = frozenset({"birthdate", "birth_date", "birthday", "date_of_birth", "dob"})


def is_single_valued(key, category="") -> bool:
    """§5AS (P4): does ``category.key`` hold one value, so that a second write replaces the first? The keys of
    `_SINGLETON_KEYS`, the keys of `_ONE_BY_NATURE_KEYS` (`city`, `blood_type`, `wife_name`, `mother_birthdate`)
    and the owner's own birth date under `root`. Any other key (`son_name`, `phone_number`, `doctor`,
    `son_birthdate`, `hobbies`) keeps every value it is given."""
    k = re.sub(r"[\s-]+", "_", str(key or "").strip().lower())
    return (k in _SINGLETON_KEYS or k in _ONE_BY_NATURE_KEYS
            or (k in _OWN_BIRTH_KEYS and str(category or "").strip().lower() == "root"))

# Upper bound on how many values a MERGING (multi-valued) key may hold.
# Nothing capped these before: every merged key grew without limit and is
# rendered inline by get_context_string() into every system prompt, so an
# unbounded key is a slow context-pressure leak. Oldest values are dropped
# first (the newest statement is the most likely to be current).
_MAX_VALUES_PER_KEY = 8
#: §4WM r3 (D5): the most items one `add_only` call takes (the rest refused)
_ADD_ONLY_MAX_ITEMS = 50

# `notes.info` is the DEFAULT sink for a malformed profile_update: the
# callers (core.agent's smart-memory path and core.bus) do
# ``profile_up.get("category", "notes"), profile_up.get("key", "info")``,
# so ANY dict the model emits without those keys lands here — with the
# whole extracted fact as the value. It is not a singleton, so it appended
# for ever with no cap, no TTL and no dedup beyond exact-string match.
# Keep it as a tiny ring of short values: it is a junk drawer, not memory
# (real facts also go to the vector store on that same path).
_SINK_KEYS = {("notes", "info")}
_SINK_MAX_VALUES = 3
_SINK_MAX_VALUE_CHARS = 200

# ── Layer 3: per-value provenance (`as_of`) ─────────────────────────────
#
# Anchoring (see memory/temporal.py) fixes decaying facts that have a
# DERIVABLE invariant — an age has a birth date behind it. Plenty of facts
# decay with no invariant to derive: an employer, a location, "currently
# learning X". For those the only truthful thing the store can say is WHEN
# it learned them, and until now it could not say even that: a value was a
# bare string, so the profile had no idea when anything was written.
#
# That gap was not hypothetical. The corpus-repair script could not ask
# this store when `relationships.sons` was recorded and had to infer the
# date from the contradiction log — a different store — which is why it
# carries a --said-at flag and a refuse-to-guess rule.
#
# ON-DISK SHAPE. A value is either a bare string/list (LEGACY: as_of
# unknown) or a stamped object:
#
#     "company":   {"v": "Orbitdata",   "as_of": "2026-01-15T09:00:00Z"}
#     "languages": [{"v": "python", "as_of": …}, {"v": "rust", "as_of": …}]
#
# Stamps are PER VALUE, not per key, because a merging key accumulates its
# items at different times — one stamp for the key would be a lie about
# every item but the last.
#
# A legacy bare value stays unstamped. It is NOT back-filled with "now":
# that would fabricate provenance, which is worse than admitting none.
# A one-time backfill (`scripts/repair_temporal_anchors.py --targets
# profile-stamps`, since deleted — its job was done) recovered real dates
# from the vector store's derived facts, with the evidence printed for review.
#
# READER CONTRACT. `load()` returns the LEGACY shape — values unwrapped to
# plain strings/lists — so every existing reader is untouched (all twelve
# production call sites, enumerated from the AST, go through `load()`).
# Code that wants provenance uses `load_raw()` or `as_of()`.
_VALUE_KEY = "v"
_AS_OF_KEY = "as_of"

# Keys whose value does not meaningfully decay. Stamping them is pure
# prompt noise: a name or a birth date is not more doubtful for being
# recorded a year ago. Note `sons`/`children` are durable here because
# their AGES are handled by anchoring, which self-updates.
_DURABLE_KEYS = {
    "name", "birthday", "birthdate", "born", "pronouns", "nationality",
    "wife", "husband", "spouse", "partner", "wife_name", "husband_name",
    "mother", "father", "mom", "dad",
    "son", "sons", "daughter", "daughters", "child", "children",
}

# A perishable value older than this is rendered with its date, so the
# model can weigh it instead of asserting it. Below the threshold the line
# stays clean — a fact learned last week needs no caveat.
_STALE_AFTER_DAYS = 90
# Past this, say so outright.
_VERY_STALE_AFTER_DAYS = 365


def _is_stamped(item: Any) -> bool:
    return isinstance(item, dict) and _VALUE_KEY in item


def unwrap(item: Any) -> Any:
    """A stored item → its plain value. Identity on legacy values."""
    if _is_stamped(item):
        return item[_VALUE_KEY]
    if isinstance(item, list):
        return [unwrap(i) for i in item]
    return item


def stamp_of(item: Any) -> Any:
    """A stored item → its ISO `as_of`, or None when unknown."""
    if _is_stamped(item):
        got = item.get(_AS_OF_KEY)
        return got if isinstance(got, str) and got.strip() else None
    return None


#: "none" / "N/A" are real answers ("allergies: none") — only the words a
#: program writes for a missing value are empty (third review)
_EMPTY_WORDS = {"", "null", "nil", "undefined", "[]", "{}", "''", '""'}


def _is_empty_value(value) -> bool:
    """None, a blank or zero-width string, an empty list/dict, or the
    literal words a model writes for "nothing"."""
    if value is None:
        return True
    if isinstance(value, (list, dict, tuple, set)):
        return not value
    if isinstance(value, (int, float, bool)):
        return False
    t = re.sub(r"[\s\u200b-\u200f\u2060\ufeff]+", "", str(value))
    return t.lower() in _EMPTY_WORDS


def _wrap(value: Any, as_of: str) -> Any:
    """A plain value + a date → the stamped item to persist.

    ``as_of`` is required. An earlier revision returned the bare value for
    a falsy date, but a mutation run showed that branch was unreachable —
    update() always resolves a date and stamp() now rejects a falsy one —
    so it was dead code no pin could distinguish from a live guard. The
    "never fabricate provenance" rule is enforced where it is actually
    reachable: legacy values are simply left alone, and the backfill
    reports a value it cannot date rather than stamping it with today.
    """
    return {_VALUE_KEY: value, _AS_OF_KEY: as_of}


#: What a write/delete returns while the store is read-degraded (save() refuses).
_DEGRADED_MSG = ("Error: the profile store could not be read, so it is write-protected — nothing was "
                 "changed. Tell the user the profile is temporarily unavailable.")


class AddOnlyResult(str):
    """§4WM r2 (E1): what `ProfileMemory.add_only` did — the status text, the
    values it ``written`` and the ``refused`` ``(value, why)`` pairs."""

    def __new__(cls, status: str, written=(), refused=()):
        obj = super().__new__(cls, status)
        obj.written = list(written)
        obj.refused = list(refused)
        return obj



def _plain(value) -> str:
    """A stored value as text; several of them with a comma between."""
    return ", ".join(str(unwrap(x)) for x in value) if isinstance(value, list) else str(unwrap(value))


def _fold(text) -> str:
    """Case- and accent-folded text (Greek "Έλενα" ~ "ελενα")."""
    import unicodedata
    t = unicodedata.normalize("NFD", str(text or "").casefold())
    return "".join(ch for ch in t if not unicodedata.combining(ch))


def mentions(value, target) -> bool:
    """Does ``value`` name ``target`` — a whole word (any script, accents and
    case folded), or for a multi-word target the folded phrase? `forget`'s
    profile leg and `prune_value` share it (re-review: the old ASCII-only
    split never found a Greek name)."""
    t = " ".join(_fold(target).split())
    if not t:
        return False
    v = " ".join(_fold(value).split())
    if " " in t:
        return re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", v) is not None
    return t in re.split(r"[^\w.\-]+|(?<!\w)[.\-]|[.\-](?!\w)", v) or t in re.split(r"\W+", v)

def purge_removed_archive(path, days: float) -> int:
    """§4MN: drop `profile_removed.jsonl` lines older than ``days`` — line by
    line (one unreadable line no longer stops the whole purge: r2), to a
    unique, fsynced temp file. Also called from the dream so the retention
    holds without a next forget. Returns lines dropped."""
    import time as _time
    p = Path(path)
    if not p.exists():
        return 0
    cutoff = _time.time() - float(days) * 86400
    try:
        rows = p.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
    keep = []
    for r in rows:
        if not r.strip():
            continue
        try:
            ts = float((json.loads(r) or {}).get("removed_at") or 0)
        except Exception:  # noqa: BLE001 — unreadable: keep (never lose data to a parse error)
            keep.append(r)
            continue
        if ts >= cutoff:
            keep.append(r)
    dropped = len([r for r in rows if r.strip()]) - len(keep)
    if dropped:
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write("".join(k + "\n" for k in keep))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    return dropped


#: the profile category whose fields mirror under their bare key (`User name
#: is …`, `user HAS_NAME …`); every other category's fields are qualified
MIRROR_ROOT_CATEGORY = "root"


def mirror_name(category: str, key: str) -> str:
    """The name a profile field's mirrors carry — the key for a ROOT field,
    ``<category>_<key>`` otherwise (KB review 10-30: keyed by the key alone,
    `pet.name = Bruno` replaced the owner's own `User name is Vasilis` and
    `user HAS_NAME vasilis`, and `health.condition` deleted the graph-only
    `HAS_CONDITION asthma`)."""
    cat = str(category or "").strip().lower()
    k = str(key or "").strip().lower()
    if not cat or cat == MIRROR_ROOT_CATEGORY:
        return k
    return f"{cat}_{k}"


#: the keys that hold a person's own birth date in a category (not `wife_birthdate`)
BIRTH_KEYS = ("birthdate", "birthday", "birth_date", "dob", "date_of_birth")


def is_birth_key(key) -> bool:
    """A field that holds someone's birth date: `birth_date`, `wife_birthdate`. §4YW: the lists had `birthdate` only
    and the live profile says `birth_date`, so no age was ever derived ("a nine-year-old", three weeks after ten)."""
    k = re.sub(r"[\s-]+", "_", str(key).strip().lower())
    return k in BIRTH_KEYS or k.endswith(tuple("_" + b for b in BIRTH_KEYS))


_AGE_IN_TEXT_RE = re.compile(r"(?<![\w.])(\d{1,3})(?![\w.]|\s*(?:months?|weeks?|days?)\b)")
#: "I am 47 years old" as its own clause: at the start of the message or after a full stop, comma or "and".
#: The unit is required ("I am 1.85 m tall", "I'm 30, maybe 40 minutes away" are not ages) and so is the
#: clause start: "do you think I am 47 years old", "my wife says I'm 47 years old", "translate 'I am 30 years
#: old'", "next year I am 48 years old" all have words in front of it.
_OWN_AGE_SAID_RE = re.compile(
    r"(?:^|[.!?\n,;]\s*|[.!?\n,;]\s*(?:and|but|so|well|btw|fyi|hi|hello|hey)[\s,]+|^\s*(?:and|but|so|well|btw|fyi|hi|hello|hey)[\s,]+)"
    r"(?:i\s+am|i['’]?m)\s+(?:now\s+)?(\d{1,3})\s*(?:-\s*)?(?:years?(?:\s*|-)old|yrs?\s*old|y/o|y\.o\.|yo)"
    r"(?![\w-])(?!\s+(?:at\s+heart|in\b))", re.IGNORECASE | re.MULTILINE)
#: a message about a text to write or a part to play is not the owner speaking of themselves
_NOT_ABOUT_THE_WRITER_RE = re.compile(
    r"\b(?:role-?play\w*|pretend\w*|imagine|suppos\w+|assum\w+|story|stories|poem|bio|biography|character|novel|"
    r"script|translat\w+|write|draft|essay|quote\w*)\b", re.IGNORECASE)
#: keys that hold an age, and the categories that are the owner themselves
AGE_KEYS = frozenset({"age", "user_age", "my_age", "current_age", "years_old", "owner_age"})
_OWNER_CATEGORIES = frozenset({"root", "identity", "personal", "user", "owner", "me", "profile", "about"})


#: §5AS (P9): a value that is nothing but an age: "47", "~47", "9 years", "4 months old"
_AGE_VALUE_RE = re.compile(r"~?\s*(\d{1,3})(?:\s*(years?|yrs?|months?|mos?|weeks?|wks?|days?))?(?:\s+old)?\.?", re.IGNORECASE)


def age_key_prefix(key) -> Optional[str]:
    """§5AS (P9): whose age a key holds: "" for the field's own subject (`age`, `user_age`), "son" for
    `son_age`, None when the key is no age key."""
    k = re.sub(r"[\s-]+", "_", str(key or "").strip().lower())
    if k in AGE_KEYS:
        return ""
    return k[:-4] if k.endswith("_age") and len(k) > 4 else None


def stated_age(value) -> Optional[int]:
    """§4VS-5: the age in years a profile VALUE states ("47", "47 years old",
    "born ~1979-05"), or None when it states none or more than one number."""
    text = str(value or "").strip()
    if not text:
        return None
    m = re.search(r"→\s*~?(\d{1,3}) years? old", _derive(_anchor(text)))
    if m:
        return int(m.group(1))
    nums = _AGE_IN_TEXT_RE.findall(text)
    if len(nums) == 1 and 0 < int(nums[0]) <= 130:
        return int(nums[0])
    return None


def own_age_said(text) -> Optional[int]:
    """§4VS-5: the age the writer of ``text`` states for THEMSELVES, now ("i am 47
    years old", "I'm 47 yo"), or None. First person, with the unit, and a plain
    statement: "my son is 9", "I am 47 minutes late", "I am 1.85 m tall", "when
    I'm 64 years old" and "she said: I'm 39 years old" are not it."""
    text = str(text or "")
    if _NOT_ABOUT_THE_WRITER_RE.search(text):
        return None
    for m in _OWN_AGE_SAID_RE.finditer(text):
        if "?" in re.split(r"[.!\n]", text[m.end():])[0]:
            continue                                    # a question
        n = int(m.group(1))
        if 0 < n <= 130:
            return n
    return None


_DIGITS_RE = re.compile(r"\d+(?:[.,]\d+)*")
#: an AMOUNT: a percentage or a sum of money ("90%", "200 euros", "€200", "$1,500")
_AMOUNT_RE = re.compile(r"(?:[€$£]\s*\d+(?:[.,]\d+)*|\d+(?:[.,]\d+)*\s*(?:%|€|\$|£|(?:euros?|eur|usd|dollars?|gbp|pounds?)\b))",
                        re.IGNORECASE)


def _number_revision(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` are one sentence that differs only in its
    AMOUNTS — percentages and sums of money — with at least two words (3+
    letters) around them. Review r1: read as "any number followed by a word",
    it replaced "room 12 at the school" by "room 14…", one phone number by
    another, "visited Rome in 2019…" by "…2022…" — numbers that NAME a thing
    are two facts. An amount of the same thing is one fact revised."""
    a, b = str(a or ""), str(b or "")
    if a == b or not (_DIGITS_RE.search(a) and _DIGITS_RE.search(b)):
        return False
    if any(len(_AMOUNT_RE.findall(x)) != len(_DIGITS_RE.findall(x)) for x in (a, b)):
        return False
    ma = " ".join(_DIGITS_RE.sub("#", a).lower().split())
    mb = " ".join(_DIGITS_RE.sub("#", b).lower().split())
    return ma == mb and len(re.findall(r"[^\W\d_]{3,}", ma)) >= 2


#: §5BA: the most characters of the profile that ride in every prompt; up to here it is rendered whole
PROMPT_PROFILE_CHARS = 12_000
#: the categories that are never shown in part
_PROMPT_WHOLE = _OWNER_CATEGORIES | {"preferences", "relationships", "family"}

#: §5AS (R1): the ``{{PROFILE}}`` block when the profile file could not be read
PROFILE_UNREADABLE = ("(THE OWNER'S PROFILE COULD NOT BE READ this time: the file is unreadable or missing. This is a "
                      "read failure, not an empty profile: nothing about the owner is shown here, stored facts that "
                      "cannot be checked against it are withheld from memory lookups, and a fact must not be "
                      "reported as \"not stored\". If the owner asks about themselves, say the profile could not "
                      "be read.)")


class ProfileMemory:
    def __init__(self, path: Path):
        self.file_path = path / "user_profile.json"
        self._lock = threading.RLock()
        # Fail-closed flag (same discipline as contradiction_log /
        # adaptive_threshold / competence): a transient READ failure must
        # block writes until a read succeeds, or the next save() overwrites
        # the intact on-disk identity with the default skeleton.
        self._degraded = False
        # §4QM: the owner's fact ledger (memory/fact_ledger.py) — attached at
        # boot; None here means "no ledger" (tests, the backfill's dry read)
        self.ledger = None
        # §4WM: …unless this directory is known to have held a profile — then
        # a missing file is a lost one and is not papered over with a skeleton
        if not self.file_path.exists() and self._held_fields() == 0:
            self.save({"root": {"name": "User"}, "relationships": {}, "interests": {}, "assets": {}})

    def _held_fields(self) -> int:
        """§4WM: how many fields this directory's profile held at the last
        store-size note (0 = never noted, a fresh install)."""
        try:
            from .store_watch import known
            return known(self.file_path.parent, "profile")
        except Exception:  # noqa: BLE001
            return 0

    def _ledger_record(self, event: str, cat: str, key: str, value, prev=None, source=None,
                       how: str = "", at=None) -> None:
        """§4QM: one ledger row per change of an owner fact. Best-effort: the
        profile write it describes has already happened and stands."""
        from .fact_ledger import current_source
        if event in ("stated", "restated", "replaced"):          # §5BI: which message said it
            from .origins import note
            note(self, cat, key, value, source or current_source(via="profile", value=value, field=(cat, key)))
        led = getattr(self, "ledger", None)
        if led is None:
            return
        try:
            led.record(store="profile", category=cat, key=key, value=value, event=event, prev_value=prev,
                       source=source or current_source(via="profile", value=value, field=(cat, key)),
                       how=how, at=at)
        except Exception as exc:  # noqa: BLE001
            logger.debug("profile ledger row skipped: %s", exc)

    def load_raw(self) -> Dict[str, Any]:
        _default = {"root": {"name": "User"}, "relationships": {}, "interests": {}, "assets": {}}
        with self._lock:
            try:
                data = json.loads(self.file_path.read_text(encoding="utf-8"))
                # A valid-JSON-but-wrong-TYPE file (e.g. a list or a scalar)
                # would break every caller (data[cat] = {}). Treat it as corrupt.
                if not isinstance(data, dict):
                    raise ValueError(f"profile is a {type(data).__name__}, expected object")
                self._degraded = False
                return data
            except FileNotFoundError:
                # §4WM (store review 2026-12-06): a MISSING file read as a fresh
                # install — default identity, not degraded — and the next write
                # saved "name: User" plus one field. When this directory is
                # known to have held a profile (`store_watch`), a missing file
                # is a lost one: writes are refused until it is restored (or
                # the operator creates an empty `{}` file to start over).
                if self._held_fields() > 0:
                    self._degraded = True
                    if not getattr(self, "_missing_noted", False):
                        self._missing_noted = True
                        pretty_log("Profile Missing",
                                   f"{self.file_path.name} is gone but this store held {self._held_fields()} "
                                   "field(s); serving the default identity, writes DISABLED until it is restored "
                                   "from system/backups",
                                   icon=Icons.FAIL, level="ERROR")
                else:
                    self._degraded = False       # r1: nothing is known to be lost — a fresh store, writable
                return dict(_default)
            except OSError as e:
                # Transient disk sickness (EIO/EACCES/…), NOT corruption:
                # the on-disk profile is probably intact, so do not shunt
                # it to a sidecar — serve the default in-memory and refuse
                # writes until a read succeeds. The old path treated this
                # like corruption: intact profile sidecar'd away, identity
                # reverted, and if the replace also failed the next save()
                # destroyed the real file.
                self._degraded = True
                pretty_log("Profile Read Failed",
                           f"{type(e).__name__}: {e}; serving default identity, "
                           "writes DISABLED until a read succeeds",
                           icon=Icons.USER_ID, level="WARNING")
                return dict(_default)
            except Exception as e:
                # §4WM (store review 2026-12-06): a corrupt profile is
                # WRITE-PROTECTED, like an unreadable one. The old path moved
                # the bad file aside and served the default — the next load
                # then found NO file, took that for a fresh install, and a
                # write saved "name: User" + one field over the owner's
                # identity with a SUCCESS. Now the file stays where it is, a
                # copy is kept beside it (once per process), the default is
                # served in memory only, and every write is refused until a
                # read succeeds (the operator restores the file from
                # system/backups, or writes `{}` into it to start empty).
                self._degraded = True
                if not getattr(self, "_corrupt_noted", False):
                    self._corrupt_noted = True
                    kept = ""
                    try:
                        import shutil
                        import time as _time
                        _bytes = self.file_path.read_bytes()
                        # r1: one copy per CONTENT, not one per process start
                        _same = next((o for o in self.file_path.parent.glob("user_profile.corrupt-*.json")
                                      if o.read_bytes() == _bytes), None)
                        sidecar = _same or self.file_path.with_suffix(f".corrupt-{int(_time.time())}.json")
                        if _same is None:
                            shutil.copy2(self.file_path, sidecar)
                        kept = f"; a copy is kept at {sidecar.name}"
                    except Exception:  # noqa: BLE001 — the copy is a courtesy; the file itself is untouched
                        pass
                    pretty_log("Profile Corrupt",
                               f"{type(e).__name__}: {e}{kept}; serving the default identity, writes DISABLED "
                               "until the file reads again (restore it from system/backups)",
                               icon=Icons.USER_ID, level="WARNING")
                return dict(_default)

    def load(self) -> Dict[str, Any]:
        """The profile with every value UNWRAPPED to its plain form.

        This is the contract every existing reader already has (all twelve
        production call sites go through here), so adding provenance to the
        on-disk shape changes nothing for them. Code that wants the stamps
        calls :meth:`load_raw` or :meth:`as_of`.
        """
        data = self.load_raw()
        return {cat: ({k: unwrap(v) for k, v in fields.items()}
                      if isinstance(fields, dict) else fields)
                for cat, fields in data.items()}

    def as_of(self, category: str, key: str):
        """When this store learned ``category.key`` — ISO string, or None
        when unknown (a legacy value, written before provenance existed).

        For a multi-valued key this is the NEWEST stamp present: the answer
        to "when did I last learn something here". Returning None rather
        than a guess is deliberate — a fabricated provenance is worse than
        an admitted gap, and the corpus-repair script depends on being able
        to tell the difference.
        """
        with self._lock:
            data = self.load_raw()
            cat, k = self.canonicalize(category, key)
            fields = data.get(cat)
            if not isinstance(fields, dict) or k not in fields:
                return None
            item = fields[k]
            stamps = [stamp_of(i) for i in item] if isinstance(item, list) \
                else [stamp_of(item)]
            stamps = [t for t in stamps if t]
            return max(stamps) if stamps else None

    def _preserve_stamps(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Re-attach the on-disk stamp to any value handed to save() in
        plain form that is UNCHANGED.

        ``load()`` unwraps, so a caller doing ``save(load())`` would
        otherwise wipe every stamp in the file — a footgun that no
        convention can close, since the two shapes are indistinguishable
        once unwrapped. A CHANGED value keeps whatever the caller gave
        (update() is the path that stamps); only identical values get
        their provenance back. Best-effort: a read failure here must never
        block the write.
        """
        try:
            current = self.load_raw()
        except Exception:
            return data
        for cat, fields in data.items():
            old_fields = current.get(cat)
            if not isinstance(fields, dict) or not isinstance(old_fields, dict):
                continue
            for k, v in list(fields.items()):
                prev = old_fields.get(k)
                if prev is None or _is_stamped(v):
                    continue
                if isinstance(prev, list) and isinstance(v, list):
                    fields[k] = [p if _is_stamped(p) and unwrap(p) == n else n
                                 for p, n in zip(prev, v)] + v[len(prev):] \
                        if len(v) >= len(prev) else v
                elif _is_stamped(prev) and unwrap(prev) == v:
                    fields[k] = prev
        return data

    def _other_writer(self) -> bool:
        """§4WM: True when another PROCESS holds this memory directory's writer
        lock (the running agent, while a script edits the profile): the write
        is refused like one on an unreadable store, and logged."""
        try:
            from .store_lock import other_writer
            who = other_writer(self.file_path.parent)
        except Exception:  # noqa: BLE001 — a failed probe never blocks a write
            return False
        if who:
            pretty_log("Profile Write Blocked",
                       f"the memory directory is being written by another process ({who}); nothing was changed",
                       icon=Icons.USER_ID, level="WARNING")
        return bool(who)

    def save(self, data: Dict[str, Any]):
        with self._lock:
            data = self._preserve_stamps(data)
            if self._degraded:
                pretty_log("Profile Write Blocked",
                           "profile store is read-degraded; refusing to "
                           "overwrite the on-disk identity",
                           icon=Icons.USER_ID, level="WARNING")
                return
            # fsync before rename (a rename alone can publish a torn/empty
            # file on power loss) and a UNIQUE temp name (§4MD MINOR 5)
            from ..utils.json_store import write_json_atomic
            write_json_atomic(self.file_path, data)

    @staticmethod
    def _bounded(values: list, cap: int, cat: str, key: str) -> list:
        """Trim a merged value list to ``cap``, dropping the OLDEST first.

        Returns a scalar-free list; a one-element result is still a list so
        the caller's list/scalar handling elsewhere (prune_value collapses
        singletons) stays the single place that decides that."""
        if cap <= 0 or len(values) <= cap:
            return values
        dropped = len(values) - cap
        trimmed = values[-cap:]
        if (cat, key) in _SINK_KEYS:
            # The junk-drawer ring rotating at its designed cap is routine
            # by-design behaviour, not a leak signal — forensics-level only,
            # never the operator stream (flagged as noise 2026-07-25).
            logging.getLogger(__name__).debug(
                "profile sink %s.%s rotated: dropped %d oldest value(s)",
                cat, key, dropped)
        else:
            # A real multi-valued key overflowing ITS cap is the
            # context-pressure-leak signal the warning exists for.
            pretty_log(
                "Profile Capped",
                f"{cat}.{key} hit the {cap}-value cap; dropped {dropped} oldest "
                f"value(s) to keep the system prompt bounded",
                icon=Icons.USER_ID, level="WARNING",
            )
        return trimmed

    # Canonicalisation table: the model often passes synonyms. Normalised
    # once at write time so retrieval is deterministic. Module-visible via
    # `canonicalize()` because SIBLING stores mint from the same field —
    # §4M (Lens C MAJOR-4): the graph edge was built from the RAW key
    # (`HAS_VEHICLE`) while the profile stored the canonical one
    # (`assets.car`), so the two stores permanently disagreed on 11/15
    # live pairs. Every caller composing a triplet/vector text for a
    # profile field must canonicalise FIRST.
    _CANONICAL_FIELD_MAP = {
        "wife": ("relationships", "wife"),
        "husband": ("relationships", "husband"),
        "son": ("relationships", "son"),
        "daughter": ("relationships", "daughter"),
        "car": ("assets", "car"),
        "vehicle": ("assets", "car"),
        "science": ("interests", "science"),
        "interest": ("interests", "general"),
    }

    @staticmethod
    def _same_fact(a: str, b: str) -> bool:
        """True when two values state the SAME fact.

        Exact equality, as before — EXCEPT when either side carries a
        temporal anchor, where the comparison goes anchor-blind. Without
        that exemption, anchoring would convert a harmless restatement
        into an accumulation: "Kosmas is 4 months old" and, six weeks
        later, "…is 5 months old" anchor to different dates, so the
        exact-string dedup below would keep BOTH and inject two
        contradictory birth dates into every system prompt. Matching on
        the signature lets the newer statement REFINE the anchor in place.

        Deliberately NOT a general case/whitespace-insensitive compare:
        values without an anchor keep byte-exact semantics so this change
        cannot alter dedup for the rest of the store.
        """
        if a == b:
            return True
        if _has_anchor(a) or _has_anchor(b):
            return _signature(a) == _signature(b)
        # §4WM (store review 2026-12-06): the same sentence with a different
        # NUMBER is the fact revised, not a second fact — "90% world fund"
        # then "80% world fund" (and "has 2 cats" / "has 3 cats") were kept
        # side by side and both served as current. Only when at least two
        # words stand beside the number: "BMW 320" and "BMW 520" stay two cars.
        return _number_revision(a, b)

    #: §5AS (P3): a category that names ONE PERSON other than the owner: a SINGULAR relation word, "my" / "our"
    #: before it or not, a name (one or two words) after it or not (`wife`, `my_mother`, `brother_markos`,
    #: `friend_nikos`, `partner`). What failed: the synonym map ignored the category, so
    #: update_profile(category="brother_markos", key="wife", value="Danae") replaced the owner's own wife. Only
    #: such a category keeps its key as given; every other one maps as before the review: `people`, `contacts`,
    #: `personal_info`, `vehicles`, `health`, `pet`, a made-up one (round 1 mapped under a fixed list of categories
    #: only, and `vehicles.car` became a second home for the car: review r2), and every plural or collective —
    #: `kids`, `children`, `siblings`, `parents`, `family`, `family_members`, `team`, `clients` name no one person
    #: (round 2 took the plurals of the relation words too, and `kids.son` became a second home for the son:
    #: review r3).
    _ONE_PERSON = (r"(?:friend|buddy|mate|husband|wife|spouse|partner|girlfriend|boyfriend|fiancee?|boss|manager|"
                   r"colleague|co-?worker|neighbou?r|son|daughter|kid|child|baby|mother|father|mom|mum|dad|parent|"
                   r"brother|sister|sibling|cousin|uncle|aunt|grand(?:mother|father|ma|pa|parent)|nephew|niece|"
                   r"roommate|flatmate|landlord|doctor|teacher|client|(?:mother|father|brother|sister)-in-law)")
    #: ("ex" alone, or in front of the relation word: `ex`, `ex_wife`, `ex_wife_irini`; `ex_employer` is no person.
    #: The word after the relation is not checked to be a name: `partner_info` is read as the partner's too.)
    _PERSON_CATEGORY = re.compile(r"(?:(?:my|our)[\s_-]+)?(?:ex|(?:ex[\s_-]+)?" + _ONE_PERSON
                                  + r"(?:[\s_-]+[^\W\d_]+){0,2})", re.IGNORECASE)

    @classmethod
    def _names_a_person(cls, cat: str) -> bool:
        return bool(cls._PERSON_CATEGORY.fullmatch(cat))

    @classmethod
    def canonicalize(cls, category: str, key: str):
        """(category, key) → the canonical (category, key) this store will
        actually file the value under. Idempotent; safe on unmapped keys.
        The synonym map is skipped under a category that names another person (§5AS)."""
        cat = str(category or "").strip().lower()
        k = str(key or "").strip().lower()
        if k in cls._CANONICAL_FIELD_MAP and not cls._names_a_person(cat):
            return cls._CANONICAL_FIELD_MAP[k]
        return cat, k

    @staticmethod
    def birth_age(fields, prefix: str = ""):
        """§4VS-5: ``(key, age in whole years, the stored text)`` for the birth
        date among one category's ``fields``, or None when it holds none or the
        date gives no age. ``prefix`` (§5AS): whose — "son" reads `son_birthdate`."""
        if not isinstance(fields, dict):
            return None
        _pre = f"{prefix}_" if prefix else ""
        for key in (k for b in BIRTH_KEYS for k in fields
                    if re.sub(r"[\s-]+", "_", str(k).strip().lower()) == _pre + b):
            item = fields.get(key)
            if item is None:
                continue
            if isinstance(item, list):
                item = item[-1] if item else None
            text = str(unwrap(item) if item is not None else "").strip()
            if not text:
                continue
            derived = _derive(text if "born" in text.lower() else f"born {text}")
            m = re.search(r"→\s*~?(\d{1,3}) years? old", derived)
            if m:
                return key, int(m.group(1)), text
        return None

    @staticmethod
    def _ages_agree(said: int, held) -> bool:
        """An exact birth date gives one age; an approximate one ("born ~1979-05",
        "1980") gives it within a year."""
        exact = bool(re.fullmatch(r"(?:born\s+)?\d{4}-\d{2}-\d{2}", str(held[2]).strip(), re.IGNORECASE))
        return abs(int(said) - int(held[1])) <= (0 if exact else 1)   # (a date in words, "29 January 1980", is read as approximate)

    def own_age_conflict_note(self, user_text) -> str:
        """§4VS-5: one line for the turn when the owner's message gives an age
        for themselves that the stored birth date contradicts, else "". Live
        2026-11-30: "i am 47 years old…" was answered with 47, and "how old am
        i ?" three minutes later with 46 from the birth date — neither reply
        said the two disagree."""
        said = own_age_said(user_text)
        if said is None:
            return ""
        try:
            held = self.birth_age((self.load_raw() or {}).get("root"))
        except Exception:  # noqa: BLE001 — a note never breaks a turn
            return ""
        if not held or self._ages_agree(said, held):
            return ""
        return (f"NOTE — the owner's message says they are {said} years old, but the profile's birth date "
                f"({held[2]}) makes them {held[1]}. Answer their request, and in the same reply tell them in "
                "one sentence that the two disagree and ask which is right. Do not change the profile until "
                "they answer.")

    def drop_previous(self, category: str, key: str) -> str:
        """Remove the `previous` value kept beside a replaced field."""
        with self._lock:
            data = self.load_raw()
            if self._degraded or self._other_writer():
                return _DEGRADED_MSG
            _c, _k = self.canonicalize(str(category).lower(), str(key).lower())   # §4KZ: same map as delete()
            item = (data.get(_c) or {}).get(_k)
            if item is None:
                item = (data.get(str(category).lower()) or {}).get(str(key).lower())
            if isinstance(item, dict) and "previous" in item:
                if not self._archive_removed(_c, _k, item["previous"], "drop_previous"):
                    return self._ARCHIVE_FAILED
                _gone = item["previous"]
                del item["previous"]
                self.save(data)
                self._ledger_record("removed", _c, _k, unwrap(_gone), how="drop_previous")
                return f"Removed the previous value of {category}.{key}"
        return f"No previous value of {category}.{key}"

    #: §4MN: profile values removed by a forget/delete, kept this many days so
    #: a mistaken forget can be undone (episodes and graph edges were archived;
    #: the owner's own facts were the one store deleted with no copy)
    REMOVED_RETENTION_DAYS = 30
    # starts with "Error": every caller's error test reads it as a refusal
    # (r2: the forget report printed "✅ Removed" over this line)
    _ARCHIVE_FAILED = "Error: the profile value could not be archived first — NOTHING was removed."

    def _archive_removed(self, cat: str, key: str, value, how: str) -> bool:
        """Append the value about to be removed to `profile_removed.jsonl`
        (fsynced) and drop lines past the retention. False = could not be
        archived: the caller removes nothing (fail closed, as episodes do)."""
        import time as _time
        path = self.file_path.with_name("profile_removed.jsonl")
        try:
            from ..utils.json_store import open_append
        except Exception:  # noqa: BLE001
            open_append = None
        try:
            line = json.dumps({"removed_at": _time.time(), "category": cat, "key": key,
                               "value": value, "how": how}, ensure_ascii=False, default=str) + "\n"
            if open_append is not None:
                with open_append(path) as fh:
                    fh.write(line)
                    fh.flush()
                    os.fsync(fh.fileno())
            else:  # pragma: no cover
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(line)
                    fh.flush()
                    os.fsync(fh.fileno())
        except OSError as e:
            logger.warning("profile removal archive failed (%s) — nothing removed", e)
            return False
        purge_removed_archive(path, self.REMOVED_RETENTION_DAYS)
        return True

    def remove_item(self, category: str, key: str, item_text: str) -> str:
        """Remove ONE exact item from a list field (the forget executor's
        item-level delete; `prune_value` removes every item MENTIONING a word)."""
        with self._lock:
            data = self.load_raw()
            if self._degraded or self._other_writer():
                return _DEGRADED_MSG
            cat, k = str(category).lower(), str(key).lower()
            sub = data.get(cat)
            cur = sub.get(k) if isinstance(sub, dict) else None
            if cur is None:
                # §5AS (P12): a field that does not exist holds no item. What failed: remove_item("root",
                # "nokey", "None") compared the text "None" with the missing value's str() and raised KeyError.
                return f"No item {item_text!r} in {cat}.{k}"
            items = cur if isinstance(cur, list) else [cur]
            keep = [i for i in items if str(unwrap(i)) != str(item_text)]
            if len(keep) == len(items):
                return f"No item {item_text!r} in {cat}.{k}"
            if not self._archive_removed(cat, k, [i for i in items if str(unwrap(i)) == str(item_text)],
                                         "remove_item"):
                return self._ARCHIVE_FAILED
            if keep:
                data[cat][k] = keep if len(keep) > 1 else keep[0]
            else:
                del data[cat][k]
                if not data[cat]:
                    del data[cat]
            self.save(data)
            self._ledger_record("removed", cat, k, item_text, how="remove_item")
            return f"Removed {item_text!r} from {cat}.{k}"

    def drop_previous_mentioning(self, target: str) -> list:
        """Remove the `previous` value of any field whose replaced value
        names ``target`` (whole word) — `forget` must reach it too (third
        review: `forget Kosmas` left `previous: Kosmas` on disk)."""
        t = str(target or "").strip().lower()
        if len(t) < 3:
            return []
        out = []
        _gone_rows = []
        with self._lock:
            data = self.load_raw()
            if self._degraded or self._other_writer():
                return []
            for cat, sub in data.items():
                if not isinstance(sub, dict):
                    continue
                for k, item in sub.items():
                    if isinstance(item, dict) and "previous" in item and mentions(unwrap(item["previous"]), t):
                        if not self._archive_removed(cat, k, item["previous"], f"previous mentioning {t}"):
                            # said, never skipped silently (r2)
                            out.append(f"Error: the previous value of {cat}.{k} could not be archived — NOT removed")
                            continue
                        _gone = item["previous"]
                        del item["previous"]
                        _gone_rows.append((cat, k, unwrap(_gone)))
                        out.append(f"Removed the previous value of {cat}.{k}")
            if out:
                self.save(data)
                # the row describes a write that HAPPENED: after the save (review r1)
                for _c, _k, _v in _gone_rows:
                    self._ledger_record("removed", _c, _k, _v, how=f"forget {t}")
        return out

    def update(self, category: str, key: str, value: Any, as_of=None, source=None, replace: bool = False):
        """Write ``value`` under ``category.key``, stamped with when it was
        learned. ``source`` (§4QM): ``{"req_id", "said", "via"}`` — the
        request and the owner's sentence behind this write, for the ledger;
        an in-turn writer may omit it (the live request is read instead).

        §5AS (P4): a second, different value REPLACES the first (the old one is
        kept as `previous` and named in the result, "(was: …)") only when the
        field is single-valued (`is_single_valued`). Every other field keeps
        both values as a list, unless ``replace`` (§5BI): the new value takes
        the place of all that is stored there.

        ``as_of`` defaults to now — the caller is telling us this fact NOW.
        It is explicit so the backfill script can attribute a recovered
        date, and so tests can write a value as of a past day. Operates on
        the RAW shape: going through load() would unwrap every other value
        in the file and the save() below would strip their provenance.
        """
        from ..utils.helpers import get_utc_timestamp
        with self._lock:
            # §5AS (P9): an age is anchored to WHEN IT WAS SAID. What failed: update(…, as_of=<a past day>)
            # anchored "9 years old" from today. No date given: today on the owner's clock.
            _said_at = as_of
            as_of = as_of or get_utc_timestamp()
            data = self.load_raw()
            if self._degraded or self._other_writer():
                # fresh review (§4KW): save() refuses silently, and the tool
                # then said "SUCCESS: Profile updated" over nothing. Read
                # AFTER the load: the load is what discovers the failure.
                return _DEGRADED_MSG
            cat = str(category).strip().lower()
            k = str(key).strip().lower()
            # TEMPORAL ANCHORING at the store boundary. A stated age is a
            # measurement, not a fact — "Kosmas is 4 months old" is only
            # true on the day it is said, and this store renders bare,
            # UNSTAMPED `- key: value` lines into every system prompt, so a
            # snapshot reads as present tense for ever (observed live: a
            # fact stated 2026-07-07 still recalled verbatim 2 months
            # later). Rewrite it to the invariant behind it — a birth date
            # — and let get_context_string() derive the current value at
            # render time. Done HERE rather than per-caller because every
            # writer funnels through update(): the update_profile tool
            # (both its bus and legacy paths), the memory bus's _profile
            # leg, and smart-memory consolidation. anchor() is idempotent,
            # so a caller that already anchored (to attach the right
            # said_at, or to keep sibling stores in step) is unaffected.
            # an EMPTY value is never stored: an extractor's null became
            # "None", "" an empty item (profile-writes review). Deleting is
            # delete()'s job, asked for explicitly.
            if _is_empty_value(value):
                return f"Error: refusing to store an empty value for {cat}.{k} — nothing was changed."
            v = _anchor(str(value).strip(), said_at=_said_at)

            original_cat, original_key = cat, k
            cat, target_key = self.canonicalize(cat, k)

            # §4WL: the home address is not stored a second time under another
            # name (live 2026-12-06: `root.home_address` beside an identical
            # `root.address`). ONLY an identical value: review r1 showed that
            # moving a different one there replaces the address with "House
            # 12 with a garden".
            _twin = self.same_home_address(cat, target_key, v, data)
            if _twin is not None:
                return (f"Unchanged: {_twin[0]}.{_twin[1]} already holds this address — "
                        f"{cat}.{target_key} was not added as a second field.")

            # §4VS-5: an age beside a birth date. The birth date is the invariant (the age is
            # derived from it on every render), so an age that AGREES is not stored a second
            # time, and one that DISAGREES is not stored beside it: the profile would then say
            # "46 years old" and "~47 years old" in every prompt. The owner decides which is right.
            _age_of = age_key_prefix(target_key)
            if _age_of is not None:
                # the owner's own categories share the birth date kept under root
                _fields = data.get(cat)
                if not _age_of and self.birth_age(_fields) is None and cat in _OWNER_CATEGORIES:
                    _fields = data.get("root")
                # §5AS (P9): `son_age` is read against `son_birthdate` of the same category
                _held = self.birth_age(_fields, _age_of)
                _said = stated_age(str(value))
                if _held and _said is not None:
                    if self._ages_agree(_said, _held):
                        return (f"Unchanged: the stored {_held[0]} = {_held[2]} already gives the age "
                                f"{_held[1]} — the age is derived from it, nothing was written.")
                    return (f"Error: CONFLICT — nothing was written. The stored {_held[0]} = {_held[2]} "
                            f"makes the age {_held[1]}, and this value says {_said}. Tell the owner the two "
                            f"disagree and ask which is right; if the birth date is wrong, update "
                            f"{_held[0]} with the date they give.")
                # §5AS (P9): no birth date is held, so the age itself becomes the anchor. What failed:
                # `age: 47` and `son_age: 9` were stored as constants and read back as current for ever.
                _am = _AGE_VALUE_RE.fullmatch(v)
                if _am and not _has_anchor(v):
                    v = _anchor(f"{_am.group(1)} {_am.group(2) or 'years'} old", said_at=_said_at)

            # Ensure category exists as a dictionary
            if cat in data and not isinstance(data[cat], dict) and not _is_empty_value(data[cat]):
                # §5AS (P12): a category that holds a value of its own (a hand-edited file: "pets": ["Bruno"])
                # was replaced by an empty object, and the value was lost without a word.
                return (f"Error: {cat} holds a value of its own, not fields — nothing was changed. "
                        f"Write the field under another category.")
            if cat not in data or not isinstance(data[cat], dict):
                data[cat] = {}

            # Singleton keys: identity-style facts where the user has
            # exactly one value. Merging here produced absurd results
            # like `name: ["User", "Vasilis"]` (the seeded default kept
            # alongside the user-supplied name). For these keys we
            # always REPLACE; for everything else the merge behavior
            # below applies. (Module-level table — see _SINGLETON_KEYS.)
            _evicted = []
            # §5AS: …and for the keys that are one by nature (`is_single_valued`), unless the field already
            # holds a LIST: that list is kept and the value is merged into it below.
            if target_key in _SINGLETON_KEYS or (
                    is_single_valued(target_key, cat) and not isinstance(data[cat].get(target_key), list)) or (
                    replace and data[cat].get(target_key) is not None):
                _prev = data[cat].get(target_key)
                if isinstance(_prev, list):          # §5BI: every value beside the new one becomes a past one
                    _prev = [x for x in _prev if str(unwrap(x)).strip().lower() != v.lower()]
                    _prev = _prev[0] if len(_prev) == 1 else (_prev or None)
                data[cat][target_key] = _wrap(v, as_of)
                # a REPLACED value is kept beside the new one, not lost: a
                # background writer (smart-memory consolidation) could swap
                # root.name with no trace (profile-writes review)
                if _prev is not None and _plain(_prev).strip() not in ("", v):
                    # ONE level: the value before this one, not a growing chain
                    data[cat][target_key]["previous"] = (
                        {kk: vv for kk, vv in _prev.items() if kk != "previous"} if isinstance(_prev, dict) else _prev)
                self.save(data)
                _prev_plain = _plain(_prev).strip() if _prev is not None else ""
                if _prev_plain.lower() == "user":        # the seeded placeholder name is not a fact
                    _prev_plain = ""
                self._ledger_record("replaced" if _prev_plain and _prev_plain != v
                                    else ("restated" if _prev_plain == v else "stated"),
                                    cat, target_key, v, prev=(_prev_plain if _prev_plain and _prev_plain != v else None),
                                    source=source, at=as_of)
                _was = (f" (was: {_plain(_prev)[:200]!r})"
                        if _prev is not None and _plain(_prev).strip() not in ("", v) else "")
                if (cat, target_key) != (original_cat, original_key):
                    return (f"Synchronized: {cat}.{target_key} = {v}{_was}  "
                            f"[normalised from {original_cat}.{original_key}]")
                if _was:
                    return f"Synchronized: {cat}.{target_key} = {v}{_was}"
                if (cat, target_key) != (original_cat, original_key):
                    return (f"Synchronized: {cat}.{target_key} = {v}  "
                            f"[normalised from {original_cat}.{original_key}]")
                return f"Synchronized: {cat}.{target_key} = {v}"

            # MERGE semantics (was overwrite). Profile facts often coexist
            # ("python" AND "rust" are both interests; the user owns BOTH a
            # car and a bike). Overwriting silently dropped prior facts. We
            # now keep both values as a deduped, order-preserved list. If
            # the new value matches what's already stored, no-op.
            #
            # BOUNDED since 2026-07-22: the accumulation is capped (oldest
            # first out) so a merging key can no longer grow without limit
            # into every system prompt. `notes.info` — the sink a malformed
            # profile_update defaults into — gets a much tighter ring.
            is_sink = (cat, target_key) in _SINK_KEYS
            cap = _SINK_MAX_VALUES if is_sink else _MAX_VALUES_PER_KEY
            if is_sink and len(v) > _SINK_MAX_VALUE_CHARS:
                v = v[:_SINK_MAX_VALUE_CHARS].rstrip() + "…"

            existing = data[cat].get(target_key)
            _ev = "stated"
            _revised_from = None
            if existing is None or unwrap(existing) == "":
                data[cat][target_key] = _wrap(v, as_of)
            elif isinstance(existing, list):
                # Compare on the UNWRAPPED text; a stamp is provenance, not
                # part of the fact, so it must not affect dedup.
                items = [str(unwrap(x)).strip() for x in existing]
                # _same_fact, not ==: a restatement that only moves the
                # anchor date REFINES the stored value in place instead of
                # appending a second, contradictory birth date.
                # §4WM r2: an exact restatement wins over a near one, and a
                # revised AMOUNT is a revision only of a single value — in a
                # list two amounts are two items (review r2: "paid 40 euros for
                # the plumber" replaced "paid 60 euros for the plumber", and a
                # list holding 90% and 80% became ["80%", "80%"])
                hit = next((i for i, it in enumerate(items) if it.lower() == v.strip().lower()), None)
                if hit is None:
                    hit = next((i for i, it in enumerate(items)
                                if self._same_fact(it, v) and not _number_revision(it, v)), None)
                if hit is None:
                    _full = list(existing) + [_wrap(v, as_of)]
                    data[cat][target_key] = self._bounded(_full, cap, cat, target_key)
                    _evicted = [unwrap(x) for x in _full if x not in data[cat][target_key]]
                else:
                    # Refined in place, or restated verbatim. EITHER WAY the
                    # item carries the new date: the user saying a fact
                    # again is evidence it is still true, and "last
                    # confirmed" is exactly what the staleness marker is
                    # reporting. The scalar branch below does the same; an
                    # exact-duplicate no-op here would have left one path
                    # refreshing and the other not.
                    merged = list(existing)
                    merged[hit] = _wrap(v, as_of)
                    data[cat][target_key] = merged
                    _ev = "restated"
            else:
                # Scalar existing value
                existing_str = str(unwrap(existing)).strip()
                if self._same_fact(existing_str, v):
                    if _number_revision(existing_str, v):    # §4WM r1
                        _revised_from = existing_str
                    # Same fact: keep the NEWER phrasing, which for an
                    # anchored value is the refined anchor. Byte-identical
                    # values fall through here too, as before — and either
                    # way the restatement refreshes the stamp, because the
                    # user has just told us it is still true.
                    data[cat][target_key] = _wrap(v, as_of)
                    _ev = "restated"
                else:
                    # Promote to list, dedup, preserve order. The EXISTING
                    # item is carried over as-is so its own provenance
                    # survives the promotion — only the new value is
                    # stamped with now.
                    merged = [existing, _wrap(v, as_of)]
                    seen = set()
                    deduped = []
                    for item in merged:
                        plain = str(unwrap(item)).strip()
                        if plain not in seen:
                            seen.add(plain)
                            deduped.append(item)
                    data[cat][target_key] = self._bounded(deduped, cap,
                                                          cat, target_key)
                    _evicted = [unwrap(x) for x in deduped if x not in data[cat][target_key]]
            self.save(data)
            if _revised_from is not None:
                self._ledger_record("replaced", cat, target_key, v, prev=_revised_from, source=source, at=as_of)
            else:
                self._ledger_record(_ev, cat, target_key, v, source=source, at=as_of)
            # a value the cap pushed out is gone from the store: say so (review r1)
            for _x in _evicted:
                self._ledger_record("removed", cat, target_key, _x, how=f"capped at {cap}")

            _was = f" (was: {str(_revised_from)[:200]!r})" if _revised_from is not None else ""
            if (cat, target_key) != (original_cat, original_key):
                return (f"Synchronized: {cat}.{target_key} = {v}{_was}  "
                        f"[normalised from {original_cat}.{original_key}]")
            return f"Synchronized: {cat}.{target_key} = {v}{_was}"

    def add_only(self, category: str, key: str, value: Any, source=None, as_of=None) -> "AddOnlyResult":
        """§4WM r2 (E1): the AUTOMATIC extractor's only profile write. It adds
        and never replaces, removes, re-dates or respells a stored value.

        Decided under the profile lock against the STORED state as it was
        before this call (a list ``value`` is judged item by item against it):

        * field absent or empty → written exactly as `update` writes a new
          field (stamp, ledger "stated"); several items only under a plural key,
          which holds a LIST even of one item (§4WM r3, D3);
        * field holds a scalar under a PLURAL key → judged as a one-item list
          (a new item promotes it to [held item as stored, new]) (§4WM r3, D3);
        * field holds a scalar → the same fact (same words, or the stored
          value already says it with more) is a no-op that writes NOTHING (the
          `previous` record, the stamp and the spelling stay); anything else
          is refused;
        * field holds a list under a plural key (`attribution.plural_key`) →
          an item that is not the same fact as a stored item, and does not
          revise one (an anchored date, an amount, the same leading name —
          `_same_fact`, more words after a stored item, the same first word),
          is appended at the end — unless the list is at its cap, then it is
          refused (nothing is ever evicted);
        * field holds a list under a one-value key → refused.

        What failed in r1 (§4WM r2 findings 1–4): the extractor called
        `update`, whose list refinement, singleton re-wrap and `_bounded` cap
        rewrote a son's birth date from the owner's own age, replaced a stored
        rent amount, turned a scalar diet into a list, evicted the oldest
        hobby, and erased a location's `previous` record on a restatement.

        Returns an `AddOnlyResult` — a short status ("added", "appended N",
        "unchanged", "refused: …"; an "Error…" text when the store is
        write-protected) carrying ``written`` (the values written) and
        ``refused`` (``(value, why)`` pairs)."""
        from .attribution import plural_key, same_fact_relation, normalise_value
        # §4WM r3 (D7): a field is named by two non-empty TEXTS, and a value is
        # text or a number. What failed: category 5 / {'a': 1} and key 5 made
        # fields "5.location", "{'a': 1}.location", "root.5"; bytes were stored
        # as "b'abc'" and True / False as "True" / "False".
        if not (isinstance(category, str) and category.strip() and isinstance(key, str) and key.strip()):
            return AddOnlyResult("refused: the field is not named by a category and a key",
                                 refused=[(str(value)[:200], "the field is not named by a category and a key")])
        raw_items = list(value) if isinstance(value, (list, tuple)) else [value]
        def _ok(x) -> bool:      # r4: nan / inf were stored as the text "nan" / "inf"
            return (not isinstance(x, (bool, bytes, bytearray)) and isinstance(x, (str, int, float))
                    and not (isinstance(x, float) and x != x or x in (float("inf"), float("-inf"))))
        bad = [(repr(x)[:200], "not a text or number value") for x in raw_items if not _ok(x)]
        items = [str(x).strip() for x in raw_items if _ok(x) and not _is_empty_value(x)]
        # §4WM r3 (D5): at most `_ADD_ONLY_MAX_ITEMS` items per call; the rest
        # are refused with one reason. What failed: a 1000-item value took
        # 3.6 s under the profile lock and logged ~2000 lines. Exact repeats
        # are folded first, so a repeated item is never counted twice.
        items = list(dict.fromkeys(items))
        over = [(i[:200], f"more than {_ADD_ONLY_MAX_ITEMS} items in one update")
                for i in items[_ADD_ONLY_MAX_ITEMS:]]
        items = items[:_ADD_ONLY_MAX_ITEMS]
        if not items:
            why = "not a text or number value" if bad else "an empty value"
            res = AddOnlyResult(f"refused: {why}", refused=(bad or [(str(value)[:200], why)]))
            self._log_refusals(category, key, res.refused)
            return res
        with self._lock:
            data = self.load_raw()
            if self._degraded or self._other_writer():
                return AddOnlyResult(_DEGRADED_MSG)
            cat, k = self.canonicalize(category, key)
            if not cat or not k:
                res = AddOnlyResult("refused: no field named", refused=[(i, "no field named") for i in items])
                self._log_refusals(category, key, res.refused)
                return res
            new = list(dict.fromkeys(_anchor(i, said_at=as_of) for i in items))     # the form update() would store (§5AS: as of when it was said)
            cap = _SINK_MAX_VALUES if (cat, k) in _SINK_KEYS else _MAX_VALUES_PER_KEY
            sub = data.get(cat)
            held = sub.get(k) if isinstance(sub, dict) else None
            # §4WM r4: `pronouns` reads plural but update() keeps ONE value (it
            # replaced the held item through the 'append')
            plural = plural_key(k) and k not in _SINGLETON_KEYS

            def _same(stored_v, n):
                return (" ".join(stored_v.lower().split()) == " ".join(n.lower().split())
                        or same_fact_relation(stored_v, n) in ("same", "stored_richer"))

            def _revises(stored_v, n):
                if self._same_fact(stored_v, n) or same_fact_relation(stored_v, n) == "new_richer":
                    return True
                a, b = normalise_value(stored_v), normalise_value(n)
                return bool(a and b and a[0] == b[0] and len(a[0]) >= 3)

            written, refused, unchanged = [], list(bad), 0
            if held is None or _is_empty_value(unwrap(held)):
                # one value per fact: a later item that is the same fact as, or
                # revises, an earlier one of this call is not written twice
                kept = []
                for n in new:
                    if any(_same(x, n) or _revises(x, n) for x in kept):
                        refused.append((n, "repeats another value of this update"))
                    else:
                        kept.append(n)
                if len(kept) > 1 and not plural:
                    return AddOnlyResult("refused: several values for a one-value field",
                                         refused=[(n, "several values for a one-value field") for n in new])
                for n in kept:
                    if len(written) >= cap:
                        refused.append((n, f"the list holds {cap} values"))
                        continue
                    msg = self.update(cat, k, n, as_of=as_of, source=source)
                    if isinstance(msg, str) and msg.startswith("Synchronized"):
                        written.append(n)
                    elif isinstance(msg, str) and msg.startswith("Unchanged"):
                        unchanged += 1
                    else:
                        refused.append((n, str(msg)[:200]))
                if plural and written:
                    # §4WM r3 (D3): a plural key holds a LIST, even of one item.
                    # What failed: "I play chess" stored hobbies = "chess" (a
                    # scalar), and "I took up piano" was then refused as
                    # differing from it; son → sons "Kosmas" refused "Danae".
                    _d = self.load_raw()
                    _sub = _d.get(cat)
                    _h = _sub.get(k) if isinstance(_sub, dict) else None
                    if _h is not None and not isinstance(_h, list):
                        _sub[k] = [_h]
                        self.save(_d)
                status = "added" if written else ""
            elif not isinstance(held, list) and not plural:
                stored_v = str(unwrap(held)).strip()
                for n in new:
                    if _same(stored_v, n):
                        unchanged += 1
                    else:
                        refused.append((n, "differs from the stored value"))
                status = ""
            else:
                # §4WM r3 (D3): a SCALAR under a plural key is judged as a
                # one-item list; the first new item `update` promotes it to
                # [held item as stored (stamp, previous), new]
                stored = [str(unwrap(x)).strip() for x in (held if isinstance(held, list) else [held])]
                count = len(stored)
                for n in new:
                    if any(_same(s, n) for s in stored):
                        unchanged += 1
                    elif not plural:
                        refused.append((n, "the field holds a list under a one-value key"))
                    elif any(_revises(s, n) for s in stored + written):
                        refused.append((n, "it revises a stored item"))
                    elif count >= cap:
                        refused.append((n, f"the list holds {cap} values (nothing is evicted)"))
                    else:
                        msg = self.update(cat, k, n, as_of=as_of, source=source)
                        if isinstance(msg, str) and msg.startswith("Synchronized"):
                            written.append(n)
                            count += 1
                        else:
                            refused.append((n, str(msg)[:200]))
                status = f"appended {len(written)}" if written else ""
            refused.extend(over)
            if not status:
                status = "unchanged" if unchanged and not refused else ""
            if refused:
                _why = "; ".join(dict.fromkeys(w for _n, w in refused))
                status = f"{status}; refused {len(refused)}: {_why}" if status else f"refused: {_why}"
            self._log_refusals(cat, k, refused)
            return AddOnlyResult(status or "unchanged", written=written, refused=refused)

    @staticmethod
    def _log_refusals(category, key, refused) -> None:
        """§4WM r3 (D5): ONE log line per `add_only` call for what it refused —
        the field, the count and the distinct reasons; never a value (F21)."""
        if not refused:
            return
        _whys = list(dict.fromkeys(
            "the value disagrees with the stored birth date" if str(w).startswith("Error: CONFLICT")
            else str(w).split("\n")[0][:160] for _n, w in refused))
        pretty_log("Profile Skip", f"{str(category)[:40]}.{str(key)[:60]} not written — "
                   + "; ".join(_whys[:6]) + (f" (+{len(_whys) - 6} more reasons)" if len(_whys) > 6 else "")
                   + f" [{len(refused)} item(s)]", icon=Icons.SKIP)

    def stamp(self, category: str, key: str, as_of: str) -> int:
        """Attach ``as_of`` to the UNSTAMPED items under ``category.key``.

        Surgical on purpose: the backfill recovers provenance for legacy
        values, and routing that through update() would re-anchor,
        canonicalise and cap them — a migration that can silently rewrite
        the values it was only supposed to date. This cannot change a
        value, and it never overwrites a stamp that already exists.

        Returns how many items it stamped.
        """
        if not as_of or not str(as_of).strip():
            # The caller could not date this value. Recording "unknown" as
            # a stamp would be worse than leaving it unstamped, which is
            # already how the store says "I don't know when".
            return 0
        with self._lock:
            data = self.load_raw()
            cat, k = self.canonicalize(category, key)
            fields = data.get(cat)
            if not isinstance(fields, dict) or k not in fields:
                return 0
            item = fields[k]
            n = 0
            if isinstance(item, list):
                out = []
                for i in item:
                    if _is_stamped(i):
                        out.append(i)
                    else:
                        out.append(_wrap(i, as_of))
                        n += 1
                fields[k] = out
            elif not _is_stamped(item):
                fields[k] = _wrap(item, as_of)
                n = 1
            if n:
                self.save(data)
            return n

    def delete(self, category: str, key: str, exact: bool = False) -> str:
        """Remove ``category.key``. ``exact`` deletes the key AS STORED,
        without the canonical map — the forget executor deletes the field the
        user was shown (r8 review: a legacy `root.car` shown, `assets.car`
        deleted)."""
        with self._lock:
            # RAW: load() unwraps, and the save() below would then strip
            # provenance from every OTHER key in the file.
            data = self.load_raw()
            if self._degraded or self._other_writer():                      # §4KW: after the load
                return _DEGRADED_MSG
            cat = str(category).strip().lower()
            k = str(key).strip().lower()

            # Apply the same canonicalization mapping used by update()
            # §4M R2 MINOR-5: one canonical map (see _CANONICAL_FIELD_MAP)
            # — this was an inline verbatim copy; the next map entry would
            # have diverged write/delete/prune silently.
            if not exact:
                cat, k = self.canonicalize(cat, k)

            if cat in data and k in data[cat]:
                if not self._archive_removed(cat, k, data[cat][k], "delete"):
                    return self._ARCHIVE_FAILED
                _gone = data[cat][k]
                del data[cat][k]
                # Clean up empty categories
                if not data[cat]:
                    del data[cat]
                self.save(data)
                self._ledger_record("removed", cat, k, unwrap(_gone), how="delete")
                if (isinstance(_gone, dict) and "previous" in _gone        # the kept previous value goes too (review r2)
                        and str(unwrap(_gone["previous"])).strip().lower() != "user"):   # the seeded placeholder is no fact (r3)
                    self._ledger_record("removed", cat, k, unwrap(_gone["previous"]), how="delete (previous)")
                return f"Removed from Profile: {cat}.{k}"

            return f"Profile key not found: {cat}.{k}"

    def prune_value(self, category: str, key: str, target: str) -> str:
        """Remove every list item (or a matching scalar) under
        ``category.key`` that *mentions* ``target``, persisting the result.

        This is the value-level counterpart to :meth:`delete` (which can
        only remove a whole key). It exists because pets / interests / assets
        are stored as VALUES inside a list — e.g.
        ``assets.pets = ["Bruno the dog", "Mortimer the iguana (removed)"]`` —
        so ``forget('mortimer')`` previously had no way to reach them and the
        stale entry kept being injected into the system prompt every turn.

        Matching is token/word-boundary aware: ``forget('age')`` will NOT
        strip a value of ``"language"``, but ``forget('mortimer')`` DOES match
        ``"Mortimer the iguana (removed)"`` (even the soft-delete tombstone).
        Multi-word targets fall back to substring (tokens can't span spaces).

        Deletes the key when nothing survives, and the category when it
        becomes empty. Returns a human-readable report line.
        """
        with self._lock:
            # RAW, for the same reason as delete(); _mentions() unwraps.
            data = self.load_raw()
            if self._degraded or self._other_writer():                      # §4KW: refuse visibly, after the load
                return _DEGRADED_MSG
            cat = str(category).strip().lower()
            k = str(key).strip().lower()

            # Same canonicalisation table as update()/delete() so the value
            # sweep lands on the row the writer actually created.
            # §4M R2 MINOR-5: shared canonical map, same as delete().
            cat, k = self.canonicalize(cat, k)

            if cat not in data or k not in data[cat]:
                return f"Profile key not found: {cat}.{k}"

            target_lc = str(target).strip().lower()
            if not target_lc:
                return "Profile: empty target, nothing pruned."

            def _mentions(val) -> bool:
                return mentions(unwrap(val), target_lc)

            existing = data[cat][k]
            _how = f"prune:{target_lc}"

            if isinstance(existing, list):
                removed = [it for it in existing if _mentions(it)]
                if not removed:
                    return f"No matching value under {cat}.{k}"
                kept = [it for it in existing if not _mentions(it)]
                if not self._archive_removed(cat, k, removed, _how):
                    return self._ARCHIVE_FAILED
                if kept:
                    # Collapse a singleton list back to a scalar for tidiness
                    # (mirrors how update() promotes scalar→list only when >1).
                    data[cat][k] = kept if len(kept) > 1 else kept[0]
                    self.save(data)
                    for _r in removed:
                        self._ledger_record("removed", cat, k, unwrap(_r), how=_how)
                    return (f"Pruned {len(removed)} value(s) from {cat}.{k}: "
                            f"{[unwrap(r) for r in removed]}")
                # Nothing survived → drop the key (and category if now empty).
                del data[cat][k]
                if not data[cat]:
                    del data[cat]
                self.save(data)
                for _r in removed:
                    self._ledger_record("removed", cat, k, unwrap(_r), how=_how)
                return f"Removed {cat}.{k} (all values matched '{target_lc}')"

            # Scalar value.
            if _mentions(existing):
                if not self._archive_removed(cat, k, existing, _how):
                    return self._ARCHIVE_FAILED
                del data[cat][k]
                if not data[cat]:
                    del data[cat]
                self.save(data)
                self._ledger_record("removed", cat, k, unwrap(existing), how=_how)
                return f"Removed {cat}.{k}"
            return f"No matching value under {cat}.{k}"

    #: §4LB: fields that are NOT rendered into every prompt — reachable on
    #: request (recall / the profile tools) — by default the street address
    #: (the model wrote "Kaledonias 83" into Tor web searches) and any
    #: ``*_description`` (a physical description from a photo). The owner can
    #: extend the list in ``profile_prompt_policy.json`` next to the profile
    #: (``{"on_demand": ["assets.vehicles", …]}``).
    DEFAULT_ON_DEMAND = ("root.address",)
    ON_DEMAND_SUFFIXES = ("_description",)

    def on_demand_fields(self) -> set:
        out = set(self.DEFAULT_ON_DEMAND)
        try:
            pol = json.loads((Path(self.file_path).parent / "profile_prompt_policy.json").read_text())
            out |= {str(x).strip().lower() for x in pol.get("on_demand", [])}
        except Exception:  # noqa: BLE001 — no policy file: the defaults
            pass
        return out

    #: an address-like KEY is on demand whatever it is called (§4LB r2: the
    #: model chooses keys, and `root.home_address` was rendered and sent)
    # §4LH review: the model chooses the keys — "home", "residence",
    # "lives_at", "homeAddress", "addr", "domicile" held a street too and went
    # into every prompt and out in web_search unscrubbed
    _ADDRESS_KEY = re.compile(r"address|street|postcode|post_code|zipcode|^zip$|(?:^|_)zip(?:$|_)|residence|"
                              r"domicile|lives_?at|^home$|^house$|home_?addr|^addr$|(?:^|_)addr(?:$|_)")

    @staticmethod
    def _looks_like_street_address(value) -> bool:
        """A VALUE that is a street address whatever its key: a street word
        or a 5-digit postcode, together with a word + house number."""
        from .egress import looks_like_street_address
        return looks_like_street_address(value)

    @staticmethod
    def _has_house_number(value) -> bool:
        """A location value with a word + house number is a street, not a town."""
        from .egress import fold
        return bool(re.search(r"[^\W\d_]{3,}\.?\s+\d{1,4}[a-z]?\b", fold(str(value or ""))[0]))

    #: §4WL: a key that holds the owner's HOME address as a whole — the model
    #: chooses keys, and `root.home_address` was written beside an identical
    #: `root.address` (live 2026-12-06). Not a part of one (postcode, street)
    #: and not another address (work, billing, mailing, email). Every key it
    #: matches is hidden by `_ADDRESS_KEY` too (a test holds the two together).
    _HOME_ADDRESS_KEY = re.compile(
        r"^(?:(?:home|street|residential)_?)?address$|^home_?addr$|^addr$"
        r"|^(?:home|house|residence|domicile|lives_?at)$")

    @classmethod
    def _home_address_fields(cls, data):
        """``(category, key, [values])`` of every field that may hold the
        owner's home address: an owner category and a home-address key.
        Stored names as written; values unwrapped, strings only."""
        out = []
        for cat, sub in (data or {}).items():
            if str(cat).strip().lower() not in _OWNER_CATEGORIES or not isinstance(sub, dict):
                continue
            for k, item in sub.items():
                if not cls._HOME_ADDRESS_KEY.search(str(k).strip().lower()):
                    continue
                v = unwrap(item)
                vals = [x.strip() for x in (v if isinstance(v, list) else [v]) if isinstance(x, str) and x.strip()]
                if vals:
                    out.append((cat, k, vals))
        return out

    @classmethod
    def home_address_in(cls, data):
        """§4WL: ``(category, key, value)`` of the owner's home address in a
        profile dict (raw or unwrapped), or None: a home-address field whose
        value has a street + house number or a postcode. `address` wins over
        the other key names, then `root` over the other owner categories; of
        a list, the value stored last."""
        from .egress import address_patterns
        found = []
        for cat, k, vals in cls._home_address_fields(data):
            v = next((x for x in reversed(vals) if address_patterns([x])), None)
            if v is not None:
                found.append(((str(k).strip().lower() != "address", str(cat).strip().lower() != "root"),
                              (cat, k, v)))
        if not found:
            return None
        found.sort(key=lambda f: f[0])          # stable: the stored order decides a tie
        return found[0][1]

    def same_home_address(self, category: str, key: str, value, data=None):
        """§4WL: ``(category, key)`` of ANOTHER home-address field whose
        current value is exactly ``value``, or None. Asked before a write to
        a home-address field that holds NOTHING yet: the same address is not
        stored a second time. A field that already holds a value is written
        as ever (review r2: with `home_address` = the new address, the owner's
        "put it in the address field" was answered "already stored" and the
        tools stayed on the old suburb)."""
        try:
            cat, k = str(category or "").strip().lower(), str(key or "").strip().lower()
            want = value.strip() if isinstance(value, str) else ""
            if not want or cat not in _OWNER_CATEGORIES or not self._HOME_ADDRESS_KEY.search(k):
                return None
            from .egress import address_patterns
            if not address_patterns([want]):          # "detached, with a garden" twice is not "this address" (r3)
                return None
            fields = self._home_address_fields(data if data is not None else self.load_raw())
            if any((str(c).strip().lower(), str(kk).strip().lower()) == (cat, k) for c, kk, _ in fields):
                return None
            for c, kk, vals in fields:
                if vals[-1] == want:                 # of a list, the value stored last
                    return c, kk
        except Exception:  # noqa: BLE001 — an unreadable profile: no twin known
            pass
        return None

    def is_on_demand(self, category: str, key: str, fields: set = None, value=None) -> bool:
        f = fields if fields is not None else self.on_demand_fields()
        k = str(key).strip().lower()         # a hand-written "home " is the key `home` (§4WL r2)
        # §5AS (R5): the CURRENT value. A stamped item ({"v", "as_of", "previous"}) was read as its whole text, so
        # `root.location: Athens` left the prompt because the value BEFORE it was a street.
        value = unwrap(value)
        return (f"{str(category).lower()}.{k}" in f or k.endswith(self.ON_DEMAND_SUFFIXES)
                or bool(self._ADDRESS_KEY.search(k))
                or (value is not None and (self._looks_like_street_address(value)
                                           or ("location" in k and self._has_house_number(value)))))

    def address_values(self) -> list:
        """The owner's address-like values (address-like keys, plus any
        on-demand field the policy names that is not a description)."""
        f = self.on_demand_fields()
        out = []
        for cat, sub in (self.load() or {}).items():
            if not isinstance(sub, dict):
                continue
            for k, v in sub.items():
                kl = str(k).lower()
                vs = [str(x) for x in (v if isinstance(v, list) else [v]) if x]
                if self._ADDRESS_KEY.search(kl) or (f"{str(cat).lower()}.{kl}" in f
                                                    and not kl.endswith(self.ON_DEMAND_SUFFIXES)):
                    out.extend(vs)
                else:
                    out.extend(x for x in vs if self._looks_like_street_address(x)
                               or ("location" in kl and self._has_house_number(x)))
        return out

    def egress_scrubber(self):
        """(patterns, replacement) for `memory.egress.scrub_text` — the street
        + number and postcode of every address value, replaced by the
        address's SUBURB (operator 2026-10-03: "Athens" sent a local search
        to the wrong suburb), else the owner's city, else "nearby".
        Descriptions are prompt-only: their sentences are not identifiers,
        and as terms they rewrote unrelated queries ("brown hair dye")."""
        from .egress import address_patterns, locality
        vals = self.address_values()
        # §5AS (R1): a profile that could NOT be read has no address values: that is not "nothing to mask". The
        # patterns of the last good read are kept; with none (unreadable since the start) it is said once.
        if self._degraded:
            last = getattr(self, "_last_scrubber", None)
            if last is not None:
                return last
            if not getattr(self, "_no_scrubber_noted", False):
                self._no_scrubber_noted = True
                pretty_log("Profile Read Failed", "no home-address patterns: outbound calls are NOT masked until the "
                           "profile reads again (while the file is there and unreadable, searches and page loads "
                           "are refused: `egress_unmaskable`)", icon=Icons.USER_ID, level="WARNING")
            return [], "nearby"
        area = ""
        for v in vals:
            loc = locality(v)
            if loc and loc.strip() != str(v).strip():
                area = loc.split(",")[0].strip()
                break
        if not area:
            root = (self.load() or {}).get("root") or {}
            area = str(root.get("location") or "").split(",")[0].strip() or "nearby"
        self._last_scrubber = (address_patterns(vals), area)
        return self._last_scrubber

    def egress_unmaskable(self) -> bool:
        """§5AS r2: True when the profile FILE IS THERE, could not be read, and no earlier read in this process left
        address patterns (`egress_scrubber` has nothing to mask with). What failed: after a restart over a corrupt
        profile the scrubber returned no patterns and a search carried the street address out, unmasked. Not for a
        missing file (nothing to restore the patterns from; the store is write-protected and says so) and not for a
        profile that reads: those send as before."""
        self.load()                              # the state NOW: a file repaired since reads again
        if not self._degraded or getattr(self, "_last_scrubber", None) is not None:
            return False
        try:
            return self.file_path.exists()
        except OSError:
            return True

    def get_context_string(self, full: bool = False, only=None) -> str:
        """``full``: every field (the profile tools). Otherwise the on-demand
        fields are left out and NAMED, so the model knows to ask for them.
        ``only``: a set of category names to render (the coding persona gets
        just the preferences — §4LB: it carried the whole profile twice)."""
        return self._context_string(full=full, only=only)

    def _context_string(self, full: bool = False, only=None) -> str:
        """Render the profile for the ``{{PROFILE}}`` system-prompt slot.

        Temporal anchors are DERIVED here, not stored: a value held as
        ``Kosmas (born ~2026-02-20)`` is rendered as
        ``Kosmas (born ~2026-02-20 → ~6 months old)``. The store keeps
        constants; the prompt gets the value that is true today. This is
        the whole point of the split — the model is never asked to
        subtract a timestamp it will not notice, because the line it reads
        already carries the answer.

        The gloss is a ROUNDED age, never a date or a day count, so this
        block still changes only when the derived age changes (about
        monthly for an infant, yearly for a child). ``{{PROFILE}}`` sits
        inside the byte-stable system prefix that core/agent.py keeps
        identical across turns for upstream prefix-cache hits; rendering
        "today" here would have invalidated that prefix daily.
        """
        # RAW: the stamps are what the staleness marker is rendered from.
        data = self.load_raw()
        # §5AS (R1): an unreadable profile rendered the default ("## Root: - name: User") with no word of failure
        if self._degraded:
            return PROFILE_UNREADABLE
        sections = []              # (category, heading lines, [(line start, [rendered values])])
        hidden = []
        _od = set() if full else self.on_demand_fields()
        for key, val in data.items():
            if not val: continue
            if only is not None and key not in only:
                continue
            label = key.replace("_", " ").capitalize()
            if isinstance(val, dict):
                _shown = {k: v for k, v in val.items() if full or not self.is_on_demand(key, k, _od, value=v)}
                hidden += [f"{key}.{k}" for k in val if k not in _shown]
                if not _shown:
                    continue
                head = [f"## {label}:"]
                if key == "investments":
                    # §4WM (memory review 2026-12-06, D7): the plan the owner stated on
                    # 11-08 was served as current for a month while the portfolio tool
                    # answered with the plan agreed since — three different splits in
                    # one day. What the owner said is kept; the live plan is the tool's.
                    head.append("(what the owner said, as dated — for the CURRENT plan and holdings "
                                "use the `portfolio` tool, which wins where they differ)")
                # Sub-values may now be lists (multi-value merge); flatten
                # them inline so the LLM sees "language: python, rust"
                # rather than a Python repr like "['python', 'rust']".
                sections.append((key, head, [
                    (f"- {sub_k}: ", [self._render_item(sub_k, i)
                                      for i in (sub_v if isinstance(sub_v, list) else [sub_v])])
                    for sub_k, sub_v in _shown.items()]))
            elif isinstance(val, list):
                sections.append((key, [], [(f"## {label}: ", [self._render_item(key, i) for i in val])]))
            else:
                sections.append((key, [], [(f"{label}: ", [self._render_item(key, val)])]))
        note = ""
        if hidden:
            # §4WL: "on file" said outright — the model read the missing value as
            # "not stored" and told the owner so twice (live 2026-12-06)
            note = ("(on request only — ON FILE but not shown here: " + ", ".join(hidden)
                    # §4WM: the query form is spelled out — the model's own "user home
                    # address" style queries found nothing (1 of 9 forms worked)
                    + ". `recall` them by field name (query `user <field name>`, e.g. `user address`) "
                    "when the task or the owner's question needs them — never answer "
                    "that one is not stored without a recall — and never put them in a web search)")

        def _text(parts) -> str:
            return "\n".join([ln for p in parts for ln in p] + ([note] if note else []))
        whole = [head + [start + ", ".join(vals) for start, vals in fields] for _key, head, fields in sections]
        text = _text(whole)
        if full or only is not None or len(text) <= PROMPT_PROFILE_CHARS:
            return text
        return _text(self._within_budget(sections, whole, PROMPT_PROFILE_CHARS - len(note)))

    @classmethod
    def _within_budget(cls, sections, whole, budget: int) -> list:
        """§5BA: the profile's sections as line lists, the oversized ones in part. The profile rides in every prompt;
        one section had grown to 90 KB and nearly tripled the system prompt. The owner's identity, preferences and
        relationships (`_PROMPT_WHOLE`) are never cut. The others share what is left: a section smaller than its
        share stays whole. A cut section keeps its FIRST entries, and its share depends only on the sections that are
        whole: a new entry behind the cut changes nothing in the prompt but the number, and that one is given in
        hundreds — the prompt cache holds as long as the bytes do."""
        sizes = [sum(len(ln) + 1 for ln in part) for part in whole]
        free = [i for i, (key, _h, _f) in enumerate(sections) if str(key).strip().lower() not in _PROMPT_WHOLE]
        left = max(budget - sum(n for i, n in enumerate(sizes) if i not in free), budget // 4)
        out, cut = list(whole), sorted(free, key=lambda i: sizes[i])
        while cut and sizes[cut[0]] <= left // len(cut):
            left -= sizes[cut.pop(0)]
        for i in cut:
            out[i] = cls._first_entries(sections[i][0], sections[i][1], sections[i][2], left // len(cut))
        return out

    @staticmethod
    def _first_entries(key: str, head: list, fields: list, room: int) -> list:
        """The first entries of one section that fit in ``room`` characters, and the line that says what is missing."""
        lines, total = list(head), sum(len(vals) for _s, vals in fields)
        used, shown = sum(len(ln) + 1 for ln in head) + 420, 0          # 420: the closing line
        for start, vals in fields:
            take: list = []
            used += len(start) + 1
            for v in vals:
                if used + len(v) + 2 > room:
                    break
                take.append(v)
                used += len(v) + 2
            if not take and vals and not shown and room - used > 80:
                lines.append(start + vals[0][:room - used] + "… (cut)")      # one entry larger than the whole share
            elif take or not vals:
                lines.append(start + ", ".join(take) + (" … (list goes on)" if len(take) < len(vals) else ""))
            shown += len(take)
            if len(take) < len(vals):
                break
        more = total - shown
        lines.append(f"({'more than ' + str((more - 1) // 100 * 100) if more > 100 else 'up to 100'} further entries of "
                     f"`{key}` are ON FILE and not shown here, the section is too long for every prompt. `recall` finds "
                     "them by field name (query `user <field name>`) or by a word of the entry; never answer that "
                     "something is not stored without a recall)")
        return lines

    @classmethod
    def _render_item(cls, key: str, item) -> str:
        """One stored item → its prompt text: temporal anchors derived, and
        a staleness marker when the value is old enough for its age to
        matter.

        Two different mechanisms, deliberately. A fact with a DERIVABLE
        invariant (an age behind a birth date) is recomputed and needs no
        caveat — it is simply correct today. A fact with no invariant (an
        employer, a location) cannot be recomputed, so the only honest move
        is to say when it was learned and let the model weigh it.

        Quiet by default: a DURABLE key is never marked (a name is not more
        doubtful for being a year old), and a perishable value younger than
        the threshold renders exactly as before. An unstamped legacy value
        is never marked either — absent provenance is not evidence of age.
        """
        text = _derive(str(unwrap(item)))
        # Retrieval review 2026-10-31: the age was derived only for a value
        # that SAYS "born …" — `root.birthdate: 1980-01-26` and
        # `wife_birthdate` were shown raw and "how old am I?" left the model
        # to subtract (the design: it never does). A birth-date KEY's value
        # gets the same gloss, the value itself unchanged.
        if is_birth_key(key) and "born" not in text.lower():
            _g = _derive(f"born {text}")
            if " → " in _g:
                text = f"{text} → {_g.split(' → ', 1)[1]}"
        # §5AS (P9): an anchored age (`age: born ~1979-06`) is derived anew on every render: it has no "as of"
        marker = "" if age_key_prefix(key) is not None and _has_anchor(str(unwrap(item))) \
            else cls._staleness_marker(key, stamp_of(item))
        return f"{text}{marker}"

    @staticmethod
    def _staleness_marker(key: str, as_of) -> str:
        """`` (as of 2026-01-15)`` / `` (as of …, may be stale)`` / ``""``."""
        _k = str(key).strip().lower()
        # a person's birthdate or name never goes stale, whoever's it is
        # ("son_markos_birthdate" — data audit §4KW)
        # (not every "_name": an employer_name can go stale — third review)
        if not as_of or _k in _DURABLE_KEYS or is_birth_key(_k) \
                or (_k.endswith("_name") and _k[:-5] in _DURABLE_KEYS):
            return ""
        try:
            import datetime
            from ..utils.helpers import parse_utc_timestamp
            then = parse_utc_timestamp(as_of)
            if then.tzinfo is not None:
                then = then.astimezone(datetime.timezone.utc).replace(tzinfo=None)
            now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
            days = (now - then).days
        except Exception:
            # A malformed stamp must not break the system prompt.
            return ""
        if days < _STALE_AFTER_DAYS:
            return ""
        day = as_of[:10]
        if days >= _VERY_STALE_AFTER_DAYS:
            return f" (as of {day}, may be stale)"
        return f" (as of {day})"