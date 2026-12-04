#!/usr/bin/env python3
r"""§4VW battery — a long request re-reads only what is new (`core/agent.py`: STATE_KEEP_MIN_CHARS, the
keep-once rule in `_compose_injection`, `_section_line_changes`, the long-section diff in `_state_changes`,
`_prompt_prints` / `_prompt_change_note` / `_note_prompt_reuse` and its call; `core/effort.py`: `apply`'s
think_off_too and the main loop's use of it). Coverage-selected, parallel (scripts/battery_cov.py); the real
src/ is never mutated. A no-op control must SURVIVE, a known-bad control must DIE.
    python3 scripts/mutate_4vw.py [-jN] [all|rerun M1 M2 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AG = "src/ghost_agent/core/agent.py"
EF = "src/ghost_agent/core/effort.py"
IS = "src/ghost_agent/core/isolation.py"
MUT = [
    ('CONTROL no-op', AG, 'def _section_line_changes(base: str, cur: str, label: str = "") -> str:', 'def _section_line_changes(base: str, cur: str, label: str = "") -> str:  # no-op'),
    ('CONTROL known-bad', AG, 'STATE_KEEP_MIN_CHARS = 2000', 'STATE_KEEP_MIN_CHARS = 10 ** 9'),
    ('K1 only-listings-kept', AG, "                    and (k.startswith(\"sandbox_state\") or len(t) >= STATE_KEEP_MIN_CHARS)}", "                    and (k.startswith(\"sandbox_state\"))}"),
    ('K2 every-new-section-kept', AG, "                    and (k.startswith(\"sandbox_state\") or len(t) >= STATE_KEEP_MIN_CHARS)}", "                    and True}"),
    ('K3 empty-in-base-not-new', AG, "                    if t and not _base.get(k)          # absent, or empty in the first block", "                    if t and k not in _base"),
    ('K4 kept-again-every-turn', AG, "                    if t and not _base.get(k)          # absent, or empty in the first block", "                    if t"),
    ('K5 kept-unframed', AG, '                _nt = _render_volatile_block("".join(_new.values()), kept=True)', '                _nt = "".join(_new.values())'),
    ('D1 no-line-diff', AG, '            d = _section_line_changes(base[k], t, _section_label(k, base[k]))\n            if not d:', '            d = ""\n            if not d:'),
    ('D2 diff-whatever-its-size', AG, '            if len(d) < len(t) // 2:\n                t = d', '            if True:\n                t = d'),
    ('D3 mood-diffed', AG, '        elif k != "mood_tone" and len(base.get(k) or "") >= STATE_KEEP_MIN_CHARS:', '        elif len(base.get(k) or "") >= STATE_KEEP_MIN_CHARS:'),
    ('D4 short-sections-diffed', AG, '        elif k != "mood_tone" and len(base.get(k) or "") >= STATE_KEEP_MIN_CHARS:', '        elif k != "mood_tone" and base.get(k):'),
    ('D5 no-context-line', AG, '        if before and before not in shown:            # r3: never the same place line twice', '        if False:            # r3: never the same place line twice'),
    ('D6 removed-lines-dropped', AG, '            if fewer[ln] > 0:\n                fewer[ln] -= 1\n                removed.append(ln)', '            if False:\n                fewer[ln] -= 1\n                removed.append(ln)'),
    ('D7 blank-change-reported', AG, '            if not d:\n                continue                    # r1: no line changed', '            if not d:\n                pass                    # r1: no line changed'),
    ('D8 removed-under-now', AG, '            lines.append(f"− {ln[:200]}"', '            lines.append(f"+ {ln[:200]}"'),
    ('E1 report-drops-the-level', AG, '            out = _effort.apply(payload, level, think_off_too=True)', '            out = _effort.apply(payload, level)'),
    ('E2 think-off-ignored-by-apply', EF, '    if thinking_off(payload) and not think_off_too:\n        return payload', '    if thinking_off(payload):\n        return payload'),
    ('E3 every-call-keeps-the-level', EF, '    if thinking_off(payload) and not think_off_too:\n        return payload', '    if False:\n        return payload'),
    ('P1 note-never-called', AG, '                    self._note_prompt_reuse(payload, req_id)            # §4VW: an avoidable re-read, named', '                    pass'),
    ('P2 settings-ignored', AG, '    if ps != cs:\n        why.append(', '    if False:\n        why.append('),
    ('P3 floor-logged', AG, '    if first < len(pm) - 1:', '    if first < len(pm):'),
    ('P4 earlier-change-missed', AG, '    if first < len(pm) - 1:', '    if first < len(pm) - 2:'),
    ('P5 shorter-history-missed', AG, '    first = next((i for i, (a, b) in enumerate(zip(pm, cm)) if a != b), min(len(pm), len(cm)))', '    first = next((i for i, (a, b) in enumerate(zip(pm, cm)) if a != b), len(pm))'),
    ('P6 kwargs-not-printed', AG, '    return (_h([kw, payload.get("tools")]),', '    return (_h([payload.get("tools")]),'),
    ('P7 prints-not-stored', AG, '            reg[rid] = (cur, said | kinds)', '            reg[rid] = (prev, said | kinds)'),
    ('P8 reset-forgets-prints', AG, '        for attr in ("_state_anchors", "_prompt_prints"):', '        for attr in ("_state_anchors",):'),
    ('P9 unbounded', AG, '            while len(reg) > _STATE_ANCHOR_MAX_REQUESTS:\n                reg.popitem(last=False)\n            if kinds - said:', '            while False:\n                reg.popitem(last=False)\n            if kinds - said:'),
    ('P10 note-not-logged', AG, '                pretty_log("Prompt Reuse", note, icon=Icons.WARN, level="WARNING")', '                pass'),
    ('R1 moved-line-is-a-change', AG, '    if not more and not fewer:\n        return ""\n    had, still = set(a), set(b)', '    if False:\n        return ""\n    had, still = set(a), set(b)'),
    ('R2 copy-fewer-unsaid', AG, '            lines.append(f"− {ln[:200]}" + ("   (one copy fewer — the line itself still appears)"\n                                             if ln in still else ""))', '            lines.append(f"− {ln[:200]}")'),
    ('R3 added-uncounted', AG, '            if more[ln] > 0:\n                more[ln] -= 1\n                added.append(ln)', '            if ln.strip():\n                added.append(ln)'),
    ('R4 briefing-one-key', AG, '                                _ds_parts.append((f"briefing:{_proj_id}", _briefing + "\\n"))', '                                _ds_parts.append(("briefing", _briefing + "\\n"))'),
    ('R5 retired-listing-unnamed', AG, '        return f"{first} {under[:120]}".strip() if under else first', '        return first'),
    ('R6 kept-block-has-pending', AG, '    added = "" if kept else _added()\n    if kept:', '    added = "" if kept else _added()\n    if False:'),
    ('R7 think-switch-printed', AG, '          if k != _mp.THINK_KEY and not (k in off and off[k] == v)}', '          if not (k in off and off[k] == v)}'),
    ('R8 printed-unshaped', AG, '        payload = _mp.shape(payload, _mp.main()) or payload     # as sent; no log line (not a send)', '        pass'),
    ('R9 every-note-logged', AG, '            if kinds - said:', '            if note:'),
    ('R10 shorter-history-unworded', AG, '        if first >= len(cm):\n            why.append(', '        if False:\n            why.append('),
    ('R11 isolate-shares-prints', IS, '                      "_prompt_prints"):      # §4VW: the previous call\'s prompt prints', '                      ):      # §4VW: the previous call\'s prompt prints'),
    ('R12 briefing-unnamed', AG, '            return f"{first} — {m.group(1).strip()[:80]}"', '            return first'),
    ('R13 diff-header-unnamed', AG, '            d = _section_line_changes(base[k], t, _section_label(k, base[k]))', '            d = _section_line_changes(base[k], t)'),
    ('R14 causes-filed-as-one', AG, '                                               ("history", "re-read from there" in note\n                                                or "history is shorter" in note)) if hit)', '                                               ("history", False)) if hit)'),
    ('R15 gone-called-untrue', AG, '"\\"−\\" = gone from it (removed, replaced, or dropped from a shortened list — not by "', '"\\"−\\" = no longer holds (removed, replaced, or dropped from a shortened list — not by "'),
    ('R16 place-line-repeated', AG, '        if before and before not in shown:            # r3: never the same place line twice', '        if before:            # r3: never the same place line twice'),
    ('R17 added-copy-unsaid', AG, '            lines.append(f"+ {ln}" + ("   (one more copy of a line it already had)" if ln in had else ""))', '            lines.append(f"+ {ln}")'),
    ('R18 profile-switch-printed', AG, '          if k != _mp.THINK_KEY and not (k in off and off[k] == v)}', '          if k != _mp.THINK_KEY}'),
    ('R19 replaced-level-hidden', AG, '          if k != _mp.THINK_KEY and not (k in off and off[k] == v)}', '          if k != _mp.THINK_KEY and k not in off}'),
    ('R20 call-id-unprinted', AG, 'm.get("reasoning_content"), m.get("name"), m.get("tool_call_id")]))', 'm.get("reasoning_content"), m.get("name")]))'),
]
_NEW = ["tests/test_4vw_prompt_reuse.py"]
#: module-level constants: the coverage map names no test for them
FORCE: dict = {lab: _NEW for lab in ('CONTROL known-bad', 'R4 briefing-one-key', 'P1 note-never-called',
                                     'E1 report-drops-the-level')}
ONLY: dict = {}
PINS = ["tests/test_4vw_prompt_reuse.py", "tests/test_4rc_state_anchor.py", "tests/test_4rb_reasoning_effort.py",
        "tests/test_4rc_effort_default.py", "tests/test_4vm_model_profile.py", "tests/test_4rv_conv_keep.py",
        "tests/test_4tc_tone_line.py", "tests/test_volatile_block_provenance.py", "tests/test_report_turn_no_think.py",
        "tests/test_4ub_mood_fixes.py"]
CONTROL_PINS = ["tests/test_4vw_prompt_reuse.py", "tests/test_4rc_state_anchor.py"]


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
            return list(CONTROL_PINS), f"{len(CONTROL_PINS)} control files"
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
