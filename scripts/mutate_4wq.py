#!/usr/bin/env python3
r"""§4WQ battery — the owed items: a model-server outage is not the agent's own trouble; a
correction is heard at warmth −1; the store's mask decodes a URL-like token in place; reply
smoothing logs what it removed. A no-op control must SURVIVE, a known-bad control must DIE.
      python3 scripts/mutate_4wq.py [-jN] [all|rerun K1 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AG = "src/ghost_agent/core/agent.py"
RR = "src/ghost_agent/memory/recall_rules.py"
MO = "src/ghost_agent/selfhood/mood.py"

MUT = [
    ("CONTROL no-op", MO, "EV_CORRECTION = (-0.27, 0.0)", "EV_CORRECTION = (-0.27, 0.0)  # no-op"),
    ("CONTROL known-bad", AG, "_upstream = _mood_upstream_abort(traj, final_response)", "_upstream = True"),
    # ── the outage ───────────────────────────────────────────────────────────
    ("U1 never-an-outage", AG, "_upstream = _mood_upstream_abort(traj, final_response)", "_upstream = False"),
    ("U2 stored-copy-only", AG, "_upstream = _mood_upstream_abort(traj, final_response)", "_upstream = _mood_upstream_abort(traj)"),
    ("U3 any-outcome", AG, '''        if getattr(traj, "outcome", None) != Outcome.FAILED.value:
            return False
        reply = str(''', '''        reply = str('''),
    ("U4 no-critical-start", AG, '''        return line.lstrip().startswith("CRITICAL:") and any(''', '''        return any('''),
    ("U5 any-marker-is-an-outage", AG, '''        return line.lstrip().startswith("CRITICAL:") and any(t in line for t in _MODEL_SERVER_OUTAGE_TEXTS)''',
     '''        return True'''),
    ("U6 whole-reply-not-line", AG, '''        line = reply[reply.rfind("\\n", 0, k) + 1:k]''', '''        line = reply[:k]'''),
    ("U7 generic-exception-too", AG, '''                              "the model server returned empty replies")''',
     '''                              "the model server returned empty replies",
                              "unexpected error occurred while communicating")'''),
    ("U8 no-http-error", AG, '''                              "the model server could not answer this time",
''', ""),
    ("U9 outage-still-completed", AG, "completed=not aborted and not _upstream,", "completed=not aborted,"),
    ("U10 outage-still-failed", AG, "failed=(traj.outcome == Outcome.FAILED.value) and not _upstream),",
     "failed=(traj.outcome == Outcome.FAILED.value)),"),
    # ── the correction ───────────────────────────────────────────────────────
    ("C1 old-weight", MO, "EV_CORRECTION = (-0.27, 0.0)", "EV_CORRECTION = (-0.20, 0.0)"),
    ("C2 as-strong-as-a-thumb", MO, "EV_CORRECTION = (-0.27, 0.0)", "EV_CORRECTION = (-0.30, 0.0)"),
    # ── the store's mask ─────────────────────────────────────────────────────
    ("S1 old-reencode", RR, '''            got = _scrub_stored(s, [pat], _label(ident))''', '''            got = scrub_text(s, [pat], _label(ident))'''),
    ("S2 address-old-reencode", RR, '''            got = _scrub_stored(s, self._addr_pats, "[home address]")''', '''            got = scrub_text(s, self._addr_pats, "[home address]")'''),
    ("S3 no-token-pass", RR, '''        cur = re.sub(r"\\S+", _tok, cur)''', "        pass"),
    ("S4 quadratic-token-regex", RR, '''        cur = re.sub(r"\\S+", _tok, cur)''', '''        cur = re.sub(r"[^\\s]*[%+][^\\s]*", _tok, cur)'''),
    ("S5 no-whole-pass", RR, '''        if "%" in cur or "+" in cur:
            dec = unquote_plus(cur)''', '''        if False:
            dec = unquote_plus(cur)'''),
    ("S6 whole-pass-only-when-nothing", RR, '''        if "%" in cur or "+" in cur:
            dec = unquote_plus(cur)''', '''        if not changed:
            dec = unquote_plus(cur)'''),
    ("S7 plus-not-decoded", RR, "            dec = unquote_plus(tok)", "            dec = __import__('urllib.parse').parse.unquote(tok)"),
    # ── the smoothing log ────────────────────────────────────────────────────
    ("L1 logs-everything", AG, '''            if u not in kept and u not in seen:''', '''            if u not in seen:'''),
    ("L2 repeats", AG, '''            if u not in kept and u not in seen:''', '''            if u not in kept:'''),
    ("L3 no-cap", AG, '''        return out if len(out) <= limit else out[:limit] + "…"
    except Exception:  # noqa: BLE001
        return ""''', '''        return out
    except Exception:  # noqa: BLE001
        return ""'''),
    ("L4 quadratic-diff", AG, '''        kept = set(_units(after))''', '''        import difflib
        _b = _units(after)
        difflib.SequenceMatcher(None, _units(before), _b, autojunk=False).get_opcodes()
        kept = set(_b)'''),
]

FORCE: dict = {}
#: the repair script is loaded from its path, which coverage does not map: its own test file only
ONLY: dict = {}
PINS = ["tests/test_4wq_owed_items.py", "tests/test_4tc_mood_engine.py", "tests/test_4tx_mood_review.py",
        "tests/test_4tc_mood_hooks.py", "tests/test_4vt_correction_judge.py", "tests/test_4uw_mood_fixes.py",
        "tests/test_4wo_address.py", "tests/test_4wn_episodes.py", "tests/test_4wm_recall.py",
        "tests/test_4wm_stores.py", "tests/test_4wl_home_area.py"]


def main():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    args = sys.argv[1:] or ["all"]
    workers = 6
    if args[0].startswith("-j"):
        workers = int(args[0][2:]); args = args[1:] or ["all"]
    if args[0] == "rerun":
        want = set(args[1:]); batch = [m for m in MUT if m[0].split(" ")[0] in want or m[0].startswith("CONTROL")]
    else:
        batch = MUT
    srcs = sorted({m[1] for m in MUT})
    originals = {f: open(os.path.join(ROOT, f)).read() for f in srcs}
    bad = [lab for lab, f, old, new in MUT if originals[f].count(old) != 1 or old == new]
    if bad:
        raise SystemExit(f"anchors not unique/absent: {bad}")
    if len({m[0] for m in MUT}) != len(MUT) or any(lab not in {m[0] for m in MUT} for lab in list(FORCE) + list(ONLY)):
        raise SystemExit("duplicate mutant label, or a FORCE entry names no mutant")
    missing = [p for p in PINS if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        raise SystemExit(f"test files not found: {missing}")
    if args[0] == "check":
        print(f"anchors ok: {len(MUT)} mutants in {len(srcs)} files; {len(PINS)} test files"); return
    import battery_cov as BC
    cov = BC.build_map(srcs, PINS, log=lambda m: print(m, flush=True))
    sel = {lab: BC.tests_for(cov, f, old, originals[f]) for lab, f, old, new in batch}
    union = sorted({i for v in sel.values() if v for i in v})

    def select(label, f, old):
        if label.startswith("CONTROL no-op"):
            return union, f"cov {len(union)} tests (all covering)"
        if label in ONLY:
            return list(ONLY[label]), f"only {len(ONLY[label])} file(s)"
        ids = sel.get(label)
        if label in FORCE:
            ids = sorted(set(ids or []) | set(FORCE[label]))
        if ids:
            return ids, f"cov {len(ids)} tests"
        return list(PINS), f"fallback {len(PINS)} files"
    print(f"{len(PINS)} test files; {len(batch)} mutants; {len(union)} covering tests; {workers} trees", flush=True)
    res = BC.run_parallel(batch, originals, select, workers=workers, log=lambda m: print(m, flush=True))
    by = {}
    for _, st, _, _ in res:
        by[st] = by.get(st, 0) + 1
    print("SUMMARY " + " ".join(f"{k.lower()}={v}" for k, v in sorted(by.items())), flush=True)
    for lab, st, tier, tail in res:
        if st != "KILLED":
            print(f"  {st:8} {lab} — [{tier}] {tail}", flush=True)


if __name__ == "__main__":
    main()
