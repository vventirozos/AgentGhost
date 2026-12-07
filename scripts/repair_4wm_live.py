#!/usr/bin/env python3
"""§4WM: repair what the memory review found in a live store (2026-12-06).

The fixed extractor no longer writes these; this cleans up what it wrote
before. DRY RUN by default; prints field NAMES and relations only, never a
value. ``--apply`` needs the agent STOPPED (it takes the store's writer lock,
so it refuses beside a running agent) and takes a snapshot first.

What it does:
  1. Fields under a category the extractor invented for the OWNER
     (`location`, `address`, `contact`, `investment strategy`, … — a fixed
     list) are folded into the field the extractor's rule names. Review r2:
     with any invented category folded, a wife's birthday became
     root.birthday and a doctor's phone root.phone. Now only a fixed list of
     owner categories folds, a key about someone else (or with a word that is
     not a home/contact word) is LEFT AS IS, and the only root targets are
     location, address, phone, email and country. A value that is the same
     fact as the target, or poorer than it, is dropped (kept 30 days in
     profile_removed.jsonl); one that would go into an EMPTY target is moved
     with its date and its `previous`; anything else is left where it is —
     nothing already stored is ever replaced. Each fold is decided again
     against the profile as it is at that moment (review r2: a plan made once
     pushed one address out with the next).
  2. Every owner mirror (graph edge, identity row) is made equal to the
     profile, incl. the mirrors of fields removed in the last 30 days.
  3. `auto` memories that hold the street address (or a hidden field's
     value) are removed: the profile field is the address's only home now.

  PYTHONPATH=src GHOST_HOME=/Users/vasilis/Data/AI/Data/ \\
    /Users/vasilis/Data/AI/.agent.venv/bin/python scripts/repair_4wm_live.py [--apply]
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


#: §4WM r2: the only categories folded — the ones the old extractor
#: invented for facts about the OWNER. Anything else is left as is.
OWNER_ROOT_CATEGORIES = frozenset({
    "location", "locations", "address", "addresses", "residence", "home", "contact", "contacts",
    "contact info", "contact information", "contact details", "personal", "personal info",
    "personal information", "personal details", "user", "owner", "me", "about me", "identity"})
OWNER_INVEST_CATEGORIES = frozenset({
    "investment strategy", "investment", "investing", "investment plan", "investment strategies"})
#: the root fields a fold may fill (never name, age, birthday, employer …)
ROOT_TARGETS = frozenset({"location", "address", "phone", "email", "country"})
#: every word of a folded root key must be one of these
OWNER_KEY_WORDS = frozenset({
    "home", "address", "city", "town", "location", "current", "street", "postcode", "zip", "phone",
    "mobile", "cell", "number", "email", "mail", "e", "country", "my", "user", "owner", "primary",
    "personal", "main", "residence", "place", "area", "based", "lives", "living", "full"})


def _target(view, cat: str, key: str, value):
    """(target_category, target_key) for an owner field, or None when it is
    left as is (another person's field, a word outside the home/contact
    words, a target outside the fixed list)."""
    import re
    from ghost_agent.core.agent import _resolve_extractor_field
    from ghost_agent.memory.attribution import field_subject, normalise_field_key
    c = str(cat or "").strip().lower()
    if field_subject(cat, key):
        return None
    # r3: `Contact.Phone` was copied and never removed (the delete lowercases
    # the name); a list or a dict went into a one-value root field
    if cat != c or key != str(key or "").strip().lower():
        return None
    if isinstance(value, dict) or (isinstance(value, list) and c not in OWNER_INVEST_CATEGORIES):
        return None
    if c in OWNER_INVEST_CATEGORIES:
        return "investments", normalise_field_key(key)
    if c not in OWNER_ROOT_CATEGORIES:
        return None
    words = set(re.split(r"[^a-z]+", str(key or "").lower())) - {""}
    if not words or not words <= OWNER_KEY_WORDS:
        return None
    tc, tk = _resolve_extractor_field(view, cat, key, value)
    tk = normalise_field_key(tk)
    if tc != "root" or tk not in ROOT_TARGETS:
        return None
    return tc, tk


def _decide(data: dict, cat: str, k: str, tc: str, tk: str, v) -> str:
    """'move' (target empty), 'drop_same', 'drop_poorer' or 'leave'."""
    from ghost_agent.memory.attribution import same_fact_relation
    from ghost_agent.memory.profile import unwrap
    sub = data.get(tc) if isinstance(data.get(tc), dict) else {}
    held = sub.get(tk)
    if held is None or unwrap(held) in ("", [], None):
        return "move"
    hv, vv = unwrap(held), unwrap(v)
    if isinstance(hv, list) or isinstance(vv, list):
        hs = {str(x).strip().lower() for x in (hv if isinstance(hv, list) else [hv])}
        vs = {str(x).strip().lower() for x in (vv if isinstance(vv, list) else [vv])}
        return "drop_same" if vs <= hs else "leave"
    rel = same_fact_relation(str(hv), str(vv))
    return {"same": "drop_same", "stored_richer": "drop_poorer"}.get(rel, "leave")


class _Without:
    """The profile as the resolver should see it: without the invented
    categories (the resolver otherwise finds the field being folded and
    files it under itself)."""
    def __init__(self, real, data):
        self._real, self._data = real, data

    def load(self):
        from ghost_agent.core.agent import _EXTRACTOR_CATEGORIES
        return {c: s for c, s in self._data.items() if c in _EXTRACTOR_CATEGORIES}

    def __getattr__(self, name):
        return getattr(self._real, name)


def plan_folds(pm) -> list:
    """[(category, key, target_category, target_key, action)] — action is
    'drop_same', 'drop_poorer', 'move' or 'leave' (target None for a field
    that is not folded at all). Values are never part of the plan."""
    from ghost_agent.core.agent import _EXTRACTOR_CATEGORIES
    from ghost_agent.memory.profile import unwrap
    data = pm.load_raw() or {}
    view = _Without(pm, data)
    out = []
    for cat, sub in data.items():
        if not isinstance(sub, dict) or cat in _EXTRACTOR_CATEGORIES:
            continue
        for k, v in sub.items():
            t = _target(view, cat, k, unwrap(v))
            if t is None:
                out.append((cat, k, None, None, "leave"))
                continue
            out.append((cat, k, t[0], t[1], _decide(data, cat, k, t[0], t[1], v)))
    return out


def apply_folds(pm, plan) -> list:
    """Each fold decided again on the profile as it is now. A move copies the
    stored item WHOLE (its date and `previous`) — review r2: values moved
    with today's date and lost their earlier value."""
    import copy
    done = []
    for cat, k, tc, tk, _planned in plan:
        if tc is None:
            continue
        raw = pm.load_raw() or {}
        v = (raw.get(cat) or {}).get(k) if isinstance(raw.get(cat), dict) else None
        if v is None:
            continue
        action = _decide(raw, cat, k, tc, tk, v)
        if action == "leave":
            done.append(f"{cat}.{k}: left as is ({tc}.{tk} holds a different value)")
            continue
        if action == "move":
            raw.setdefault(tc, {})[tk] = copy.deepcopy(v)
            pm.save(raw)
            if tk not in ((pm.load_raw() or {}).get(tc) or {}):
                done.append(f"{cat}.{k}: NOT moved (the profile did not save)")
                continue
        res = pm.delete(cat, k, exact=True)
        done.append(f"{cat}.{k} → {tc}.{tk}: {action} ({'ok' if not str(res).startswith('Error') else str(res)[:80]})")
    raw = pm.load_raw() or {}
    folded = {cat for cat, _k, tc, _tk, _a in plan if tc is not None}     # never the skeleton's own
    empty = [c for c, sub in raw.items() if c in folded and isinstance(sub, dict) and not sub]
    if empty:
        for c in empty:
            raw.pop(c, None)
        pm.save(raw)
        done.extend(f"empty category {c!r} removed" for c in empty)
    return done


def _address_copy_patterns(pm) -> list:
    """The stored home address's street name WITH its house number (either
    order), as accent-folded patterns. Review r3: rows were selected by the
    street name alone or two words of a description — "the Kaledonias bakery
    sells the best koulouri" would have been deleted."""
    import re
    from ghost_agent.memory.egress import fold
    from ghost_agent.memory.profile import ProfileMemory, unwrap
    try:
        got = ProfileMemory.home_address_in(pm.load() or {})
    except Exception:  # noqa: BLE001
        got = None
    addr = str(unwrap(got[2]) if got else "")
    first = fold(addr)[0].split(",")[0]
    m = re.match(r"^\s*([^\W\d_]+(?:\s+[^\W\d_]+){0,3})\s+(\d{1,4}[a-z]?)\b", first) or \
        re.match(r"^\s*(\d{1,4}[a-z]?)\s+([^\W\d_]+(?:\s+[^\W\d_]+){0,3})\b", first)
    if not m:
        return []
    street, num = (m.group(1), m.group(2)) if not m.group(1)[0].isdigit() else (m.group(2), m.group(1))
    st = r"\s+".join(re.escape(w) for w in street.split())
    return [re.compile(rf"(?<!\w){st}\W{{0,3}}{re.escape(num)}(?!\w)"),
            re.compile(rf"(?<!\w){re.escape(num)}\W{{0,3}}{st}(?!\w)")]


def address_auto_rows(pm, vm) -> list:
    """(id, text) of `auto` rows that copy the home street address (its street
    name with its house number). Nothing else is selected."""
    from ghost_agent.memory.egress import fold
    pats = _address_copy_patterns(pm)
    if not pats:
        return []
    got = vm.collection.get(where={"type": "auto"}, include=["documents"])
    return [(i, d) for i, d in zip(got.get("ids") or [], got.get("documents") or [])
            if any(p.search(fold(str(d))[0]) for p in pats)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    home = Path(os.environ.get("GHOST_HOME", "/Users/vasilis/Data/AI/Data/"))
    mem = home / "system" / "memory"
    from ghost_agent.memory.profile import ProfileMemory
    if a.apply:
        from ghost_agent.memory.store_lock import assert_no_other_writer
        assert_no_other_writer(mem, "repair_4wm_live")        # refuses beside a running agent
        from ghost_agent.memory.snapshot import take_snapshot
        snap = take_snapshot(home, None, "pre-4wm-repair")
        if not snap.get("ok"):
            print(json.dumps({"snapshot": snap}, indent=1, default=str))
            return 1
        print(f"snapshot: {snap.get('path')}")
    pm = ProfileMemory(mem)
    plan = plan_folds(pm)
    print("profile folds:")
    for cat, k, tc, tk, action in plan:
        print(f"  {cat}.{k}: left as is (not an owner field this repair folds)" if tc is None
              else f"  {cat}.{k} → {tc}.{tk}: {action}")
    if not a.apply:
        from ghost_agent.memory.vector import VectorMemory  # noqa: F401 — the dry run does not open the store
        print("(dry run: mirrors and auto rows are checked with --apply only — the vector store needs the lock)")
        return 0
    for line in apply_folds(pm, plan):
        print("  " + line)
    from ghost_agent.memory.graph import GraphMemory
    from ghost_agent.memory.vector import VectorMemory
    from ghost_agent.tools.memory import resync_all_owner_mirrors
    gm, vm = GraphMemory(mem), VectorMemory(mem, "http://unused")
    rows = address_auto_rows(pm, vm)
    if rows:
        # kept beside the snapshot as well: the rows themselves, to put back by hand
        keep = Path(str(snap.get("path"))) / "repair_4wm_removed_auto_rows.jsonl"
        with open(keep, "w", encoding="utf-8") as fh:
            for i, d in rows:
                fh.write(json.dumps({"id": i, "document": d}, ensure_ascii=False) + "\n")
        vm.collection.delete(ids=[i for i, _d in rows])
    print(f"auto rows copying the street address removed: {len(rows)} (kept in the snapshot folder)")
    print("mirror resync (synced, lagging):", asyncio.run(resync_all_owner_mirrors(pm, gm, vm)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
