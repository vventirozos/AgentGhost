"""Run the whole test suite in ONE pytest invocation and report where the time goes.

Why: the suite used to run as three sequential invocations at -n 8 on a
14-core box, so cores sat idle between and inside them. One invocation keeps
every worker busy until the end.

Usage (from the repo root):
    python scripts/run_suite.py                 # every tests/test_*.py, -n 8
    python scripts/run_suite.py -n 12           # more workers (swaps the Mac)
    python scripts/run_suite.py --report-only   # re-read the last timing file
    python scripts/run_suite.py tests/test_x.py tests/test_y.py   # a subset

Writes the JUnit XML (per-test durations) to ``$SUITE_OUT`` (default
``/tmp/ghost_suite``) and prints the slowest files and tests. ``--dist
loadgroup`` with the per-file groups tests/conftest.py assigns is ``--dist
loadfile``: each file on one worker (module fixtures and the order
assumptions some files make), so the wall time is bounded below by the
slowest FILE — that list is the one to read. The exception is conftest's
``_SPLIT_FILES``: files proven to share no module state, dealt into a few
groups because alone each would bound the run (2026-12-14).

Files run slowest-first, by the per-file times of the last full run
(``TIMES``, written after every run): tests/conftest.py sorts the collected
items by them when ``GHOST_SUITE_ORDER`` names the file (a subset is passed
in that order instead). xdist hands scopes out in collection order; alphabetical order put
a 190 s file late in the queue and left one worker running it alone at the
end. Longest-first keeps the tail near the slowest single file. Files with
no recorded time go first.

``--no-loadscope-reorder`` is what makes that order hold: xdist >= 3.6
re-sorts loadfile scopes by their NUMBER OF TESTS by default, which silently
replaced the longest-first order (2026-12-14: a 9-test 161 s file was queued
915th, a 23-test 129 s file 473rd; replaying the run's per-file times, the
count order ends ~80 s after the time order with every file passing).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TIMES = ROOT / ".suite_file_times.json"
MAP = ROOT / ".suite_map.json.gz"        # which functions each test file ran, for scripts/quick_tests.py


def _per_file(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    per_file = collections.Counter()
    per_test = []
    for tc in root.iter("testcase"):
        t = float(tc.get("time") or 0)
        cls = tc.get("classname") or ""
        # "tests.test_x" or "tests.test_x.TestClass" → tests/test_x.py
        parts = cls.split(".")
        mod = ".".join(parts[:2]) if len(parts) >= 2 else cls
        f = mod.replace(".", "/") + ".py"
        per_file[f] += t
        per_test.append((t, f"{f}::{tc.get('name')}"))
    return per_file, per_test


def _times_file() -> Path:
    return _kept_file(TIMES)


def _kept_file(own: Path) -> Path:
    """A record of earlier runs; a git worktree has none of its own (they are not in git) and reads the main checkout's."""
    if own.exists():
        return own
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return own
    return Path(common).parent / own.name if common else own


def _longest_first(files):
    try:
        times = json.loads(_times_file().read_text())
    except (OSError, ValueError):
        return files
    return sorted(files, key=lambda f: -times.get(f, float("inf")))


def _save_times(per_file) -> None:
    try:
        TIMES.write_text(json.dumps({f: round(t, 2) for f, t in per_file.items()}, indent=0))
    except OSError:
        pass


def _save_map(folder: Path, whole: bool) -> None:
    """One record from the workers' notes; a subset renews only the files it ran."""
    ran = collections.defaultdict(set)
    for part in folder.glob("*.json"):
        try:
            for f, functions in json.loads(part.read_text()).items():
                ran[f].update(functions)
        except (OSError, ValueError):
            continue
    if not ran:
        return
    if not whole:
        try:
            kept = json.loads(gzip.decompress(_kept_file(MAP).read_bytes()))
            for f, ids in kept["tests"].items():
                ran.setdefault(f, {kept["functions"][i] for i in ids})
        except (OSError, ValueError, KeyError):
            return                      # no whole record to renew: a part would read as "nothing else runs this"
    names = sorted(set().union(*ran.values()))
    at = {n: i for i, n in enumerate(names)}
    tmp = MAP.with_suffix(f".{os.getpid()}")
    try:
        tmp.write_bytes(gzip.compress(json.dumps({"functions": names, "tests": {f: sorted(at[n] for n in r) for f, r in sorted(ran.items())}}).encode()))
        os.replace(tmp, MAP)
    except OSError:
        tmp.unlink(missing_ok=True)


def _report(xml_path: Path, top: int) -> None:
    per_file, per_test = _per_file(xml_path)
    total = sum(per_file.values())
    print(f"\n── timing ({len(per_test)} tests, {total:.0f} s of test time summed over workers) ──")
    print(f"slowest {top} files (a file runs on ONE worker — these bound the wall time):")
    for f, t in per_file.most_common(top):
        print(f"  {t:8.1f} s  {100 * t / max(total, 1e-9):5.1f}%  {f}")
    print(f"slowest {top} tests:")
    for t, name in sorted(per_test, reverse=True)[:top]:
        print(f"  {t:8.1f} s  {name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=8, help="xdist workers (default 8: 12 swapped the Mac, operator 2026-10-26)")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-lint", action="store_true",
                    help="skip the pylint gate that runs after the tests (~70 s alone)")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    out = Path(os.environ.get("SUITE_OUT", "/tmp/ghost_suite"))
    out.mkdir(parents=True, exist_ok=True)
    xml = out / "junit.xml"
    if a.report_only:
        _report(xml, a.top)
        return 0
    # The whole suite is collected as `tests/`: naming its ~1,400 files made
    # pytest rebuild the directory node per name (O(n^2), ~55 s per worker
    # before the first test, 2026-12-14). Longest-first order is then applied
    # by tests/conftest.py from GHOST_SUITE_ORDER. A subset keeps file names.
    files = _longest_first(a.files) if a.files else ["tests/"]
    # a shell may export GHOST_API_KEY blank (seen live): the interface
    # refuses to import with an empty key, so a blank one is replaced
    env = dict(os.environ, HF_HUB_OFFLINE="1",
               GHOST_API_KEY=(os.environ.get("GHOST_API_KEY") or "").strip() or "suite-test-key",
               PYTHONPATH="src:.")
    env.pop("FORCE_COLOR", None)
    if (times := _times_file()).exists():
        env["GHOST_SUITE_ORDER"] = str(times)
    notes = out / "map"
    shutil.rmtree(notes, ignore_errors=True)
    env["GHOST_SUITE_MAP"] = str(notes)
    # loadgroup + conftest's per-file groups = loadfile, except the few files
    # conftest `_SPLIT_FILES` deals into several groups (see there)
    cmd = [PY, "-m", "pytest", *files, "-n", str(a.n), "--dist", "loadgroup",
           "--no-loadscope-reorder", "-q",
           "-p", "tests.suite_map_plugin", "-p", "no:cacheprovider", f"--junitxml={xml}", "-o", "junit_family=xunit1"]
    t0 = time.time()
    rc = pytest_rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    pytest_s = time.time() - t0
    print(f"\nwall time: {pytest_s:.0f} s, exit {rc}")
    # a run that was broken off (2: interrupted, 3: internal error) has seen a part only
    if pytest_rc in (0, 1):
        _save_map(notes, whole=not a.files)
    # The pylint gate runs AFTER pytest, alone: inside the suite its 8 jobs
    # shared the cores with 12 workers and took 436 s (71 s alone, 2026-10-26),
    # so test_lint_gate's three gate tests skip unless GHOST_LINT_GATE=1.
    # Same runner and verdict as ci.sh. Skipped for a subset or --no-lint.
    if not a.files and not a.no_lint:
        t1 = time.time()
        lrc = subprocess.run([PY, "scripts/lint.py"], cwd=ROOT, env=env).returncode
        lint = f"lint gate: {'OK' if lrc == 0 else 'FAILED'} in {time.time() - t1:.0f} s, exit {lrc}"
        rc = rc or lrc
    else:
        lint = "lint gate NOT run: python scripts/lint.py"
    if xml.exists():
        if not a.files:     # a subset's times would drop every other file
            _save_times(_per_file(xml)[0])
        _report(xml, a.top)
    print(f"\ntests: exit {pytest_rc}, wall {pytest_s:.0f} s · {lint}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
