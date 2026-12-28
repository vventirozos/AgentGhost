#!/usr/bin/env python3
"""§5BA: bring back what "delete everything" took, or delete the kept copy.

  scripts/undo_erase.py                 list the kept copies
  scripts/undo_erase.py --restore [ID]  put one back (default: the latest erase; newer data
                                        that an undo set aside only by its ID)
  scripts/undo_erase.py --delete        delete every kept copy now, for good

With the agent stopped the copy is put back at once. While it runs, the request is left for it: it puts the copy back at
its next start, before it opens its data. The data folder is GHOST_HOME, or --home."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", default=os.environ.get("GHOST_HOME", ""), help="the agent's data folder")
    ap.add_argument("--restore", nargs="?", const="", metavar="ID")
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args(argv)
    from ghost_agent.core import erased_copies as EC
    from ghost_agent.memory.store_lock import StoreLockedError, acquire_writer_lock, release_writer_lock
    if not a.home or not (Path(a.home) / "system").is_dir():
        print("No data folder: set GHOST_HOME or give --home.", file=sys.stderr)
        return 2
    home = Path(a.home)
    pick, have = EC.choose(home, a.restore or "")
    begun = EC.unfinished(home)
    if a.delete:
        if begun:
            print(f"NOT deleted: the undo of copy {begun.get('copy')} is not finished. Run --restore first.", file=sys.stderr)
            return 1
        left = EC.purge(home, everything=True)
        print(f"{len(have)} kept copies deleted." if not left else "NOT deleted: " + ", ".join(left))
        return 1 if left else 0
    if a.restore is None:
        print("\n".join(EC.describe(m) for m in have) or "No erased data is kept.")
        return 0
    if begun:
        print(f"The undo of copy {begun.get('copy')} has begun and is not finished: it goes on.")
    elif pick is None:
        print("No such copy. " + ("Kept: " + "; ".join(EC.describe(m) for m in have) if have else "No erased data is kept."),
              file=sys.stderr)
        return 1
    EC.request_restore(home, str(begun.get("copy")) if begun else pick["id"])
    try:
        acquire_writer_lock(home / "system" / "memory", "undo_erase")
    except StoreLockedError:
        print("The agent is running: it puts the copy back at its next start. Restart it now to have it done.")
        return 0
    try:
        report = EC.run_restore(home)
    finally:
        release_writer_lock(home / "system" / "memory")
    print(EC.summary(report))
    return 0 if report["ok"] and not report["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
