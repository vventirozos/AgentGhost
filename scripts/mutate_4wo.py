#!/usr/bin/env python3
r"""§4WO battery — the address patterns (markup between street and number, shared with egress;
the suburb absorbed beside a masked address in stored text) and the postcode restore script.
A no-op control must SURVIVE, a known-bad control must DIE.
      python3 scripts/mutate_4wo.py [-jN] [all|rerun K1 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EG = "src/ghost_agent/memory/egress.py"
RR = "src/ghost_agent/memory/recall_rules.py"
RS = "scripts/restore_4wo_postcode.py"

SEP_NEW = r'''                sep = rf"{_MARKUP_SEP}(?:{_STREET_WORDS}{_MARKUP_SEP})?(?:{_NUMBER_WORDS}(?:{_MARKUP_SEP})?)?"'''
SEP_OLD = r'''                sep = rf"[\s,.\-/_#]+(?:{_STREET_WORDS}[\s,.\-/_#]+)?(?:{_NUMBER_WORDS}[\s,.\-/_#]*)?"'''
MSEP = r'''_MARKUP_SEP = r"(?:[\s,.\-/_#*|`]|</?[a-z]+\s*/?>)+"'''
PAIR = r'''                           for p in (rf"{_mark}{_gap}{s_}\w{{0,2}}(?!\w)", rf"(?<!\w){s_}\w{{0,2}}{_gap}{_mark}")]'''

MUT = [
    ("CONTROL no-op", RR, "        self._addr_pats = address_patterns(_addr_vals)\n",
     "        self._addr_pats = address_patterns(_addr_vals)  # no-op\n"),
    ("CONTROL known-bad", EG, r'''                pats.add(rf"(?<![\w\d]){num}[a-z]?{sep}{stem}\w*")''', "                pass"),
    # ── (b) markup separator ─────────────────────────────────────────────────
    ("B1 sep-old", EG, SEP_NEW, SEP_OLD),
    ("B2 no-html-tags", EG, MSEP, r'''_MARKUP_SEP = r"(?:[\s,.\-/_#*|`])+"'''),
    ("B3 no-pipes-stars", EG, MSEP, r'''_MARKUP_SEP = r"(?:[\s,.\-/_#`]|</?[a-z]+\s*/?>)+"'''),
    ("B4 no-hash", EG, MSEP, r'''_MARKUP_SEP = r"(?:[\s,.\-/_*|`]|</?[a-z]+\s*/?>)+"'''),
    ("B4b parens-colon-tilde", EG, MSEP, r'''_MARKUP_SEP = r"(?:[\s,.\-/_#*|():`~]|</?[a-z]+\s*/?>)+"'''),
    ("B5 percent-is-a-number", EG, r'''(?!\s?%(?![0-9a-fk]{{2}}))")''', r'''")'''),
    ("B6 encoded-comma-is-a-percent", EG, r'''(?!\s?%(?![0-9a-fk]{{2}}))")''', r'''(?!\s?%)")'''),
    ("B7 hash-a-number-word-too", EG, r'''_NUMBER_WORDS = r"(?:no|nr|number|numero|arithmos|ar)\.?"''', r'''_NUMBER_WORDS = r"(?:no|nr|number|numero|arithmos|ar|#)\.?"'''),
    ("B8 street-ending-any-word-char", EG, r'''{stem}[^\W\d_]*{sep}{num}''', r'''{stem}\w*{sep}{num}'''),
    # ── (a) suburb absorption ────────────────────────────────────────────────
    ("A1 no-absorb", RR, '''        if self._area_pats and "[home address]" in s:''', "        if False:"),
    ("A2 absorb-after-only", RR, PAIR, r'''                           for p in (rf"{_mark}{_gap}{s_}\w*(?!\w)",)]'''),
    ("A3 absorb-anywhere", RR, PAIR, r'''                           for p in (rf"{s_}\w*",)]'''),
    ("A4 any-word-ending", RR, PAIR, r'''                           for p in (rf"{_mark}{_gap}{s_}\w*(?!\w)", rf"(?<!\w){s_}\w*{_gap}{_mark}")]'''),
    ("A5 gap-crosses-sentences", RR, r'''        _gap = rf"{_g}(?:\n{_g})?"''', r'''        _gap = r"[\s,.;:\-/|*()]*"'''),
    ("A5b gap-takes-clauses", RR, r'''        _g = r"[ \t,\-/|*]*"''', r'''        _g = r"[ \t,;:\-/|*()]*"'''),
    ("A10 city-is-a-suburb", RR, '''                if len([x for x in _parts[k + 1:] if x.strip()]) < 2:''', '''                if False:'''),
    ("A6 one-pass", RR, '''            for _ in range(3):                           # "Kalopetres [home address], Kalopetres" folds twice''',
     "            for _ in range(1):"),
    ("A7 city-as-suburb", RR, '''                if rest and len(rest) >= 4 and not re.search(r"\\d", rest):''',
     '''                if rest and not re.search(r"\\d", rest):'''),
    ("A8 every-part", RR, '''                if got is None:
                    continue''', '''                if got is None:
                    got = part'''),
    ("A9 no-newline", RR, r'''        _gap = rf"{_g}(?:\n{_g})?"''', r'''        _gap = _g'''),
    # ── (c) restore script ───────────────────────────────────────────────────
    ("C1 two-postcodes-ok", RS, "    if len(pcs) != 1:", "    if not pcs:"),
    ("C2 postcode-twice", RS, "    if _PC.search(cur):", "    if False:"),
    ("C3 any-address", RS, "    if not parts or not all(", "    if not parts or all("),
    ("C3b substring-match", RS, '''r"(?<!\\w)" + r"\\s+".join(map(re.escape, p.lower().split())) + r"(?!\\w)"''', '''re.escape(p.lower())'''),
    ("C4 dry-run-writes", RS, '''    if not a.apply:
        print("(dry run)")
        return 0''', '''    if False:
        return 0'''),
    ("C5 prints-value", RS, '''    print(f"restored : {shape(new)}")''', '''    print(f"restored : {new}")'''),
    ("A11 area-through-decode", RR, '''                got = _scrub_plain(s, self._area_pats, "[home address]")''', '''                got = scrub_text(s, self._area_pats, "[home address]")'''),
    ("C8 suffix-match", RS, '''           if re.search(r"(?<!\\w)" + r"\\s+".join(map(re.escape, p.lower().split())) + r"$", before)]''',
     '''           if before.endswith(p.lower())]'''),
    ("C7 postcode-before-place", RS, '''    if after_pc and not after_pc.startswith(","):''', "    if False:"),
    ("C6 no-home-check", RS, '''    if not (mem / "user_profile.json").is_file():''', "    if False:"),
]

FORCE: dict = {}
#: the repair script is loaded from its path, which coverage does not map: its own test file only
ONLY: dict = {m[0]: ["tests/test_4wo_address.py"] for m in MUT if m[1] == RS}
PINS = ["tests/test_4wo_address.py", "tests/test_4wn_episodes.py", "tests/test_4wn_repair.py",
        "tests/test_4wm_recall.py", "tests/test_4wm_stores.py", "tests/test_4wl_home_area.py",
        "tests/test_4lh_open_items.py", "tests/test_4lb_prompt_context.py", "tests/test_4li_final_review.py",
        "tests/test_4mg_review.py", "tests/test_4uy_internet_egress.py", "tests/test_egress_gate_consumer_4gi.py",
        "tests/test_egress_failclosed_4gi.py", "tests/test_4va_search_engines.py", "tests/test_4si_containment_pins.py",
        "tests/test_subject_photos_review_fixes.py", "tests/test_4wm_extraction.py"]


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
