#!/usr/bin/env python3
"""§4WN: repair what the consolidation / ranking / episode review found in a
live store (2026-12-07).

DRY RUN by default; prints ids and counts only, never a value. ``--apply``
needs the agent STOPPED (it takes the store's writer lock, so it refuses
beside a running agent) and takes a snapshot first.

What it does:
  1. Episodes whose text holds the value of a hidden (on-request) profile
     field get it masked ("[home address]"), as the writer now does at record
     time (C7). Trigger, context, outcome, topic and every action row.
  2. Diagnostic probe episodes from before the probe wall (an operator's
     sandbox/tool checks, recorded as owner turns in July–November, holding
     some of the highest usage credit and so evicted last) are deleted with
     their vector twins — archived to episodes_forgotten.jsonl first. Picked
     by a FIXED list of trigger openings, nothing else.

  PYTHONPATH=src GHOST_HOME=/Users/vasilis/Data/AI/Data/ \\
    /Users/vasilis/Data/AI/.agent.venv/bin/python scripts/repair_4wn_live.py [--apply]
"""
import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

#: the openings of the diagnostic probes recorded as episodes (§4WN review C,
#: four episodes); a trigger is a probe only if it STARTS with one of these
PROBE_OPENINGS = (
    "in the sandbox, execute this command and report exactly what happens",
    "in the sandbox, run: cat /tmp/nope_zzz_verify.txt",
    "use a tool to check how many files are in your workspace right now",
    "use the manage_services tool: start a service named probesvc",
)

_EP_FIELDS = ("trigger", "context", "outcome", "topic", "lesson")


def hidden_value_rows(db_path, scrub) -> tuple:
    """``(episode_changes, action_changes)``: ``[(id, {field: new_text})]`` and
    ``[(rowid, tool_args, result)]`` — the rows whose text ``scrub`` changes."""
    eps, acts = [], []
    with closing(sqlite3.connect(db_path)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(episodes)")}
        fields = [f for f in _EP_FIELDS if f in cols]
        for row in conn.execute(f"SELECT id, {', '.join(fields)} FROM episodes"):
            ch = {f: scrub(v) for f, v in zip(fields, row[1:]) if v and scrub(v) != v}
            if ch:
                eps.append((int(row[0]), ch))
        for rid, a, r in conn.execute("SELECT rowid, tool_args, result FROM episode_actions"):
            na, nr = _scrub_args(a or "", scrub), scrub(r or "")
            if na != (a or "") or nr != (r or ""):
                acts.append((int(rid), na, nr))
    return eps, acts


def _scrub_args(stored: str, scrub) -> str:
    """Stored JSON arguments with each VALUE (and key) masked — on the encoded
    text an escaped "\\n" before a street defeats the patterns (§4WN r3)."""
    try:
        obj = json.loads(stored)
    except ValueError:
        return scrub(stored)
    from ghost_agent.memory.episodes import _scrub_values
    new = _scrub_values(obj, scrub)
    return stored if new == obj else json.dumps(new, default=str, ensure_ascii=False)


def probe_episodes(db_path) -> list:
    """Ids of the episodes whose trigger opens with a ``PROBE_OPENINGS`` line."""
    out = []
    with closing(sqlite3.connect(db_path)) as conn:
        for i, t in conn.execute("SELECT id, trigger FROM episodes"):
            s = " ".join(str(t or "").split()).lower()
            if any(s.startswith(p) for p in PROBE_OPENINGS):
                out.append(int(i))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    home = Path(os.environ.get("GHOST_HOME", "/Users/vasilis/Data/AI/Data/"))
    mem = home / "system" / "memory"
    from ghost_agent.memory.profile import ProfileMemory
    from ghost_agent.memory.recall_rules import owner_index
    if not (mem / "user_profile.json").is_file():
        # r9: ProfileMemory() writes a default profile — a wrong GHOST_HOME
        # would get one even on a dry run
        raise SystemExit(f"no profile at {mem} — wrong GHOST_HOME? nothing done")
    pm = ProfileMemory(mem)
    from ghost_agent.memory.episodes import _with_escapes
    try:
        scrub = _with_escapes(owner_index(pm).scrub_hidden)  # r4: JSON-escaped text too
    except Exception as e:  # noqa: BLE001 — r9: a degraded profile raises here
        raise SystemExit(f"the profile could not be read ({e}) — nothing to mask against; repair refused")
    # r3: the dry run reads the database file directly — opening the store
    # migrates it (ADD COLUMN), a write without the writer lock
    db = mem / "episodic_memory.db"
    eps, acts = hidden_value_rows(db, scrub)
    probes = probe_episodes(db)
    print(f"episodes holding a hidden value: {[(i, sorted(ch)) for i, ch in eps]}")
    print(f"action rows holding a hidden value: {len(acts)}")
    print(f"diagnostic probe episodes: {probes}")
    if not a.apply:
        print("(dry run)")
        return 0
    if not (eps or acts or probes):
        print("nothing to repair")
        return 0
    from ghost_agent.memory.store_lock import assert_no_other_writer
    assert_no_other_writer(mem, "repair_4wn_live")        # refuses beside a running agent
    from ghost_agent.memory.snapshot import take_snapshot
    snap = take_snapshot(home, None, "pre-4wn-repair")
    if not snap.get("ok"):
        print("snapshot failed:", snap.get("problems"))
        return 1
    print(f"snapshot: {snap.get('path')}")
    from ghost_agent.memory.episodes import EpisodicMemory
    em = EpisodicMemory(mem)
    eps, acts = hidden_value_rows(em.db_path, scrub)        # again, under the lock
    probes = probe_episodes(em.db_path)
    with em._lock, closing(sqlite3.connect(em.db_path)) as conn:
        for i, ch in eps:
            conn.execute(f"UPDATE episodes SET {', '.join(f + ' = ?' for f in ch)} WHERE id = ?",
                         (*ch.values(), i))
        conn.executemany("UPDATE episode_actions SET tool_args = ?, result = ? WHERE rowid = ?",
                         [(na, nr, rid) for rid, na, nr in acts])
        conn.commit()
    print(f"masked: {len(eps)} episode(s), {len(acts)} action row(s)")
    if any("trigger" in ch or "topic" in ch for _i, ch in eps):
        print("NOTE: a trigger/topic changed — its vector twin is re-made by the boot reconcile")
    if probes:
        from ghost_agent.memory.vector import VectorMemory
        vm = VectorMemory(mem, "http://unused")
        n = em.delete_episodes(probes, vector_memory=vm, reason="§4WN repair: diagnostic probe episode")
        print(f"probe episodes deleted: {n} (twin failures: {len(em.last_twin_failures)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
