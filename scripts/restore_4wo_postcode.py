#!/usr/bin/env python3
"""§4WO — put the postcode back into ``root.address`` (operator, 2026-12-07).

The address was rewritten on 12-06 without its postcode; the older value
with it is kept as ``previous``. This writes the CURRENT value with the
postcode inserted after the place it followed in the previous value
("Street N, Suburb, City" + previous "Street N Suburb 12345, City" →
"Street N, Suburb 12345, City"). It refuses any other shape: the postcode
must be one 3+2 / 5-digit group in the previous value and absent from the
current one, and every part of the current value must appear in the previous
one. Prints SHAPES only (letters → a, digits → 9) — never a value.

    PYTHONPATH=src GHOST_HOME=… python scripts/restore_4wo_postcode.py [--apply]

Run --apply with the agent STOPPED (the profile store's writer lock).
"""
import argparse
import os
import re
import sys
from pathlib import Path

_PC = re.compile(r"(?<!\d)(\d{3}\s?\d{2})(?!\d)")


def shape(v) -> str:
    return re.sub(r"[^\W\d_]", "a", re.sub(r"\d", "9", str(v)))


def restored(current: str, previous: str):
    """The current value with the previous value's postcode, or (None, reason)."""
    cur, prev = str(current or "").strip(), str(previous or "").strip()
    pcs = _PC.findall(prev)
    if len(pcs) != 1:
        return None, f"previous holds {len(pcs)} postcodes"
    pc = pcs[0]
    if _PC.search(cur):
        return None, "the current value already holds a postcode"
    parts = [p.strip() for p in cur.split(",") if p.strip()]
    low = prev.lower()
    # r1: as WHOLE words — "Kaledonias 8" is not inside "Kaledonias 83"
    if not parts or not all(re.search(r"(?<!\w)" + r"\s+".join(map(re.escape, p.lower().split())) + r"(?!\w)", low)
                            for p in parts):
        return None, "the current value is not the previous one re-punctuated"
    # r2: the postcode must END its part ("Suburb 12345,") — "10101 Athens" before a
    # place would glue it to the part before
    after_pc = prev[prev.index(pc) + len(pc):].lstrip(" ")
    if after_pc and not after_pc.startswith(","):
        return None, "the postcode does not end its part"
    before = prev[:prev.index(pc)].rstrip(" ,").lower()
    # the current part the postcode followed: the LAST part ending the text before it
    # r3: as a whole word — "Petres" is not the end of "Kalopetres"
    hit = [i for i, p in enumerate(parts)
           if re.search(r"(?<!\w)" + r"\s+".join(map(re.escape, p.lower().split())) + r"$", before)]
    if len(hit) != 1:
        return None, "cannot tell which part the postcode follows"
    i = hit[0]
    parts[i] = f"{parts[i]} {pc}"
    return ", ".join(parts), ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    if not os.environ.get("GHOST_HOME"):
        raise SystemExit("set GHOST_HOME to the agent's data home — nothing done")
    mem = Path(os.environ["GHOST_HOME"]) / "system" / "memory"
    if not (mem / "user_profile.json").is_file():
        raise SystemExit(f"no profile at {mem} — wrong GHOST_HOME? nothing done")
    from ghost_agent.memory.profile import ProfileMemory
    pm = ProfileMemory(mem)
    if getattr(pm, "_degraded", False) is True:
        raise SystemExit("the profile could not be read — nothing done")
    import json
    raw = json.loads((mem / "user_profile.json").read_text(encoding="utf-8"))   # the stored shape (`v`, `previous`)
    item = (raw.get("root") or {}).get("address")
    if not isinstance(item, dict) or not isinstance(item.get("previous"), dict):
        raise SystemExit("root.address has no previous value — nothing done")
    cur, prev = item.get("v"), item["previous"].get("v")
    print(f"current  : {shape(cur)}")
    print(f"previous : {shape(prev)}")
    new, why = restored(cur, prev)
    if new is None:
        print(f"refused: {why}")
        return 1
    print(f"restored : {shape(new)}")
    if not a.apply:
        print("(dry run)")
        return 0
    from ghost_agent.memory.store_lock import assert_no_other_writer
    assert_no_other_writer(mem, "restore_4wo_postcode")
    od_before = pm.is_on_demand("root", "address")
    pm.update("root", "address", new, source={"via": "operator", "said": "restore the postcode (§4WO)"})
    after = (json.loads((mem / "user_profile.json").read_text(encoding="utf-8")).get("root") or {}).get("address") or {}
    ok = isinstance(after, dict) and after.get("v") == new and pm.is_on_demand("root", "address") == od_before
    print(f"written: {ok} (on request: {pm.is_on_demand('root', 'address')})")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
