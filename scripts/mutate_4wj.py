#!/usr/bin/env python3
r"""§4WJ battery — (1) a test request's knowledge-base document is temporary for a day; (2) a probe keeps its own
memory of refusing sites. A no-op control must SURVIVE, a known-bad control must DIE.
      python3 scripts/mutate_4wj.py [-jN] [all|rerun K1 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEM = "src/ghost_agent/tools/memory.py"
HM = "src/ghost_agent/tools/host_memo.py"
KIND = """        if kind not in ("probe", "test"):"""
OWNERK = """        if kind in ("owner", "job"):                     # the owner's turn, or the wake of a job the owner started"""
CTRL = """    if any(ord(ch) < 33 for ch in host):"""
RO = """        if had_before is None or isinstance(memory_system, ReadOnlyVectorMemory):"""
TAKE = """                if (TD.get(memory_system, name) or {}).get("reason") == TEST_DOC_REASON:"""
DROP = """                    TD.forget_entry(memory_system, name)"""
OKHEAD = """        if text.lstrip().startswith("Skipped") or getattr(_declare_ingest(text), "status", None) not in (
                OutcomeStatus.OK, OutcomeStatus.PARTIAL):
            return \"\"
        notes = []"""
SKIPIT = """            if name in had_before or TD.get(memory_system, name):"""
NAMED = """        named = [n for n in sorted(now_docs) if f"'{n}'" in text]"""
MARK = """            exp = TD.mark(memory_system, name, reason=TEST_DOC_REASON, days=TEST_DOC_DAYS)"""
EXP = """            if exp is not None:
                notes.append(f"\\nTemporary: '{name}' was added by a test request, so it is kept only until \""""
CALL = """                _ingested += await asyncio.to_thread(_test_ingest_retention, memory_system, _had_docs, _ingested)"""
HAD = """            _had_docs = await asyncio.to_thread(_library_names, memory_system)"""
KEYRET = """            return f"{request_id_context.get() or 'probe'}{_PROBE_SEP}{host}\""""
ISPROBE = """        if request_kind() == "probe":
            return f\""""
LOOP = """    for key in dict.fromkeys((_memo_key(host), host)):"""
OKPOP = """            _PROBE_HOST_FAILS.pop(k, None)                   # the site loads: every probe's record of it goes too"""
OKSEL = """        for k in [k for k in _PROBE_HOST_FAILS if k.endswith(_PROBE_SEP + host)]:"""
RECGET = """    rec = memo.get(key)"""
KEYSET = """    key = _memo_key(host)"""
MEMOFOR = """    return _PROBE_HOST_FAILS if _PROBE_SEP in key else _HOST_FAILS"""
PTTL = """        ttl = min(ttl, _PROBE_FAIL_TTL)"""
CAP = """    _cap(memo, lambda h: memo[h][1], limit=_PROBE_FAILS_CAP if memo is _PROBE_HOST_FAILS else 512)"""
REC4 = """        for rec in (*_HOST_FAILS.values(), *_PROBE_HOST_FAILS.values()):   # Tor works: later failures are the host's"""
MUT = [
    ("CONTROL no-op", MEM, NAMED, NAMED + "  # no-op"),
    ("CONTROL known-bad", MEM, NAMED, "        named = []"),
    ("K1 bench-and-replay-not-covered", MEM, KIND, KIND.replace('("probe", "test")', '("probe",)')),
    ("K2 probe-not-covered", MEM, KIND, KIND.replace('("probe", "test")', '("test",)')),
    ("K3 every-other-request-is-a-test", MEM, KIND, "        if False:"),
    ("K18 background-takes-over", MEM, OWNERK, '        if kind not in ("probe", "test"):'),
    ("K19 job-wake-does-not-take-over", MEM, OWNERK, '        if kind in ("owner",):'),
    ("H13 control-character-host-kept", HM, CTRL, "    if False:"),
    ("K4 read-only-store-written", MEM, RO, "        if had_before is None:"),
    ("K5 documents-already-there-marked", MEM, SKIPIT, "            if TD.get(memory_system, name):"),
    ("K6 unnamed-gain-marked", MEM, NAMED, "        named = sorted(now_docs)"),
    ("K7 default-seven-days", MEM, MARK, MARK.replace(", days=TEST_DOC_DAYS", "")),
    ("K8 note-without-a-mark", MEM, EXP, EXP.replace("if exp is not None:", "if True:")),
    ("K9 call-site-drops-the-note-and-mark", MEM, CALL, "                pass"),
    ("K10 skip-and-failure-mark", MEM, OKHEAD, "        notes = []"),
    ("K11 failure-marks", MEM, OKHEAD, OKHEAD.replace(' or getattr(_declare_ingest(text), "status", None) not in (\n                OutcomeStatus.OK, OutcomeStatus.PARTIAL)', "")),
    ("K12 skip-marks", MEM, OKHEAD, OKHEAD.replace('text.lstrip().startswith("Skipped") or ', "")),
    ("K13 partial-success-not-marked", MEM, OKHEAD, OKHEAD.replace("OutcomeStatus.OK, OutcomeStatus.PARTIAL", "OutcomeStatus.OK,")),
    ("K14 already-temporary-re-marked", MEM, SKIPIT, "            if name in had_before:"),
    ("K15 owner-does-not-take-over", MEM, DROP, "                    pass"),
    ("K16 owner-drops-any-temporary-record", MEM, TAKE, "                if TD.get(memory_system, name):"),
    ("K17 different-reason-written", MEM, MARK, MARK.replace("reason=TEST_DOC_REASON", 'reason="test"')),
    ("H1 probe-writes-the-owners-memo", HM, KEYSET, "    key = host"),
    ("H2 probe-not-told", HM, LOOP, "    for key in (host,):"),
    ("H3 probe-blind-to-the-owners-memo", HM, LOOP, "    for key in (_memo_key(host),):"),
    ("H4 clean-load-leaves-the-probes-record", HM, OKPOP, "            pass"),
    ("H5 header-probe-not-scoped", HM, ISPROBE, ISPROBE.replace('request_kind() == "probe"', 'str(request_id_context.get() or "").startswith("probe-")')),
    ("H6 one-key-for-all-probes", HM, KEYRET, KEYRET.replace("{request_id_context.get() or 'probe'}", "probe")),
    ("H7 strikes-never-add-up", HM, RECGET, "    rec = None"),
    ("H8 probe-records-in-the-owners-map", HM, MEMOFOR, "    return _HOST_FAILS"),
    ("H9 probe-record-lives-six-hours", HM, PTTL, "        pass"),
    ("H10 probe-map-uncapped", HM, CAP, CAP.replace("_PROBE_FAILS_CAP if memo is _PROBE_HOST_FAILS else 512", "10**9 if memo is _PROBE_HOST_FAILS else 512")),
    ("H11 clean-load-clears-every-probe-record", HM, OKSEL, "        for k in list(_PROBE_HOST_FAILS):"),
    ("H12 tor-works-not-noted-on-probe-records", HM, REC4, "        for rec in _HOST_FAILS.values():"),
]
FORCE: dict = {}
ONLY: dict = {}
PINS = ["tests/test_4wj_functional_run_fixes.py", "tests/test_4pp_temp_documents.py", "tests/test_4pc_browser_review.py",
        "tests/test_4rx_browser_reliability.py", "tests/test_4lg_research.py", "tests/test_4ln_browser.py",
        "tests/test_4uy_internet_browser.py"]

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
    bad = [lab for lab, f, old, new in MUT if originals[f].count(old) != 1]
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
