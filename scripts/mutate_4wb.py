#!/usr/bin/env python3
r"""§4WB battery — a request that picked an effort level keeps its conversation across its own side calls
(`core/agent.py` `_call_level`, `_level_lookup`, `_level_source`, `_own_saved_conv`, the near-head exit in
`_slot_switch_before`, the save line; `core/effort.py` `fetch_level_leads`, `level_leads_head`,
`refresh_server_default`, `forget_server_default`). Coverage-selected, parallel (scripts/battery_cov.py);
the real src/ is never mutated. A no-op control must SURVIVE, a known-bad control must DIE.
    python3 scripts/mutate_4wb.py [-jN] [all|rerun M1 M2 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AG = "src/ghost_agent/core/agent.py"
EF = "src/ghost_agent/core/effort.py"
_NAMED = ('            level = kw.get(_mp.EFFORT_KEY)\n            if level in _effort.LEVELS:\n'
          '                # §4WB: a level the call names')
_BOOK = '        self._slot_level = cur_level\n        from .llm import checkpoint_span_passed\n'
_UNLAB = ('            saved_level = _head_saves.meta_field(hs["dir"], ckey, "effort") or _effort.known_server_default() or None\n')
_NEWER = ('        elif (_effort.known_server_default() in ("", level) and _head_saves.stored_tokens(hs["dir"], _plain)\n'
          '                and _conv_saved_at(hs["dir"], _plain) > _conv_saved_at(hs["dir"], ckey)):\n')
_OUT = ('            await self._outside_slot_restore(llm, hs, payload, _late)\n'
        '            # §4WB (review r2): what this call leaves in the slot is at ITS level — unbooked,\n'
        '            # the request\'s side-call save filed an xhigh state with no level (read as the\n'
        '            # server\'s own, and refused by the request\'s next call)\n'
        '            self._slot_level = _olevel\n')
_PLANX = '        if self._other_levels_head(hs.get("key"), cur_level):\n'
_NEARIF = ('        if not key or level is None or not _effort.level_leads_head():\n            return False\n')
_NEARRET = '        return known is not None and known != level\n'
_WARM = ('                if _near_n and self._other_levels_head(_near_key, _hs.get("effort")):\n'
         '                    _near_n = None')
_GAP = ('                if now - GhostAgent._level_lookup_at < LEVEL_LOOKUP_GAP_S:\n                    return')
_REC = '            _levels.pop(key, None)\n            _levels[key] = _plan_level\n'
_FORGET = ('                if seen is not None and _level_source(seen) != _level_source(now):\n')
_SRC = '    return (getattr(profile, "name", None), getattr(profile, "effort", None), server_model)\n'
_LOOK = ('            if not _model_boot.booted():\n                return\n'
         '            if _effort.level_is_in_head() and not _effort.known_server_default():\n')
_KICK = '        self._level_lookup(llm)\n        if cur_level is not None and hs.get("effort")'
_WHO = ('    return "this request\'s next call" if str(why).startswith("this request\'s ") else "its next request"\n')
_LEADS = '        return found[0].start() < at\n'
_STORE = ('        if leads is not None:\n            with _server_default_lock:\n'
          '                if _server_default["gen"] == gen:\n                    _server_default["leads"] = leads\n')
_FOUND = '        found = [m for m in re.finditer(spec.sentence_re, text) if spec.agent_level(m.group(1)) == probe]\n'
MUT = [
    ('CONTROL no-op', AG, '    def _level_lookup(llm) -> None:', '    def _level_lookup(llm) -> None:  # no-op'),
    ('CONTROL known-bad', AG, _NAMED,
     '            level = kw.get(_mp.EFFORT_KEY)\n            if False:\n                # §4WB: a level the call names'),
    # the call's level
    ('L1 default-first', AG, _NAMED,
     '            level = kw.get(_mp.EFFORT_KEY)\n            if level in _effort.LEVELS and _effort.known_server_default():\n'
     '                # §4WB: a level the call names'),
    ('L2 any-word', AG, _NAMED,
     '            level = kw.get(_mp.EFFORT_KEY)\n            if level:\n                # §4WB: a level the call names'),
    ('L3 unknown-is-medium', AG, '            return _effort.known_server_default() or None\n',
     '            return _effort.known_server_default() or "medium"\n'),
    ('L4 unknown-is-empty', AG, '            return _effort.known_server_default() or None\n',
     '            return _effort.known_server_default()\n'),
    # the booking, and a file with no level
    ('B1 unknown-keeps-booking', AG, _BOOK,
     '        if cur_level is not None:\n            self._slot_level = cur_level\n        from .llm import checkpoint_span_passed\n'),
    ('B2 never-booked', AG, _BOOK, '        from .llm import checkpoint_span_passed\n'),
    ('U1 unlabelled-is-any-level', AG, _UNLAB, '            saved_level = _head_saves.meta_field(hs["dir"], ckey, "effort")\n'),
    ('U2 default-over-the-label', AG, _UNLAB,
     '            saved_level = _effort.known_server_default() or _head_saves.meta_field(hs["dir"], ckey, "effort") or None\n'),
    ('B3 outside-not-booked', AG, _OUT, '            await self._outside_slot_restore(llm, hs, payload, _late)\n'),
    ('B4 no-plan-not-booked', AG, '            if not owner or owner == key:\n                # §4WB r2', '            if False:\n                # §4WB r2'),
    ('B5 no-key-not-booked', AG, '            if not owner:\n                self._slot_level = self._call_level(payload)     # §4WB r2/r3', '            if False:\n                self._slot_level = self._call_level(payload)     # §4WB r2/r3'),
    ('B6 no-plan-books-under-another', AG, '            if not owner or owner == key:\n                # §4WB r2', '            if True:\n                # §4WB r2'),
    ('B7 no-key-books-under-another', AG, '            if not owner:\n                self._slot_level = self._call_level(payload)     # §4WB r2/r3', '            if True:\n                self._slot_level = self._call_level(payload)     # §4WB r2/r3'),
    ('R1 level-file-always-first', AG, _NEWER, '        elif False:\n'),
    ('R2 plain-always-first', AG, _NEWER,
     '        elif (_effort.known_server_default() in ("", level) and _head_saves.stored_tokens(hs["dir"], _plain)):\n'),
    ('R3 older-wins', AG, _NEWER,
     '        elif (_effort.known_server_default() in ("", level) and _head_saves.stored_tokens(hs["dir"], _plain)\n'
     '                and _conv_saved_at(hs["dir"], _plain) < _conv_saved_at(hs["dir"], ckey)):\n'),
    ('R4 unusable-plain-first', AG, _NEWER,
     '        elif (_head_saves.stored_tokens(hs["dir"], _plain)\n'
     '                and _conv_saved_at(hs["dir"], _plain) > _conv_saved_at(hs["dir"], ckey)):\n'),
    ('X1 failed-plan-head-goes-in', AG, _PLANX, '        if False:\n'),
    ('X2 any-plan-refused', AG, _PLANX, '        if _effort.level_leads_head():\n'),
    ('W6 deadline-line-old', AG, 'left of the deadline; "\n                           f"{_conv_next(why)} re-reads it"',
     'left of the deadline; "\n                           f"its next request re-reads it"'),
    ('G5 forget-held-back', AG, '                    GhostAgent._level_lookup_at = float("-inf")      # (r2: not held back by a call\'s look-up just before)\n', ''),
    # the server's level: dropped and asked for
    ('F1 any-profile-change', AG, _FORGET, '                if seen is not None and seen != now:\n'),
    ('F2 never-forget', AG, _FORGET, '                if False:\n'),
    ('F3 first-sync-forgets', AG, _FORGET, '                if seen is None or _level_source(seen) != _level_source(now):\n'),
    ('F4 no-lookup-after', AG,
     '                    GhostAgent._level_lookup(getattr(self.context, "llm_client", None))\n', ''),
    ('F5 source-no-effort', AG, _SRC, '    return (getattr(profile, "name", None), server_model)\n'),
    ('F6 source-no-model', AG, _SRC, '    return (getattr(profile, "name", None), getattr(profile, "effort", None))\n'),
    ('F7 source-no-name', AG, _SRC, '    return (getattr(profile, "effort", None), server_model)\n'),
    ('K1 lookup-unbooted', AG, _LOOK, '            if _effort.level_is_in_head() and not _effort.known_server_default():\n'),
    ('K2 lookup-when-known', AG, _LOOK,
     '            if not _model_boot.booted():\n                return\n            if _effort.level_is_in_head():\n'),
    ('K3 lookup-not-in-head', AG, _LOOK,
     '            if not _model_boot.booted():\n                return\n            if not _effort.known_server_default():\n'),
    ('K4 no-kick', AG, _KICK, '        if cur_level is not None and hs.get("effort")'),
    ('K5 kick-only-unnamed', AG, _KICK,
     '        if cur_level is None:\n            self._level_lookup(llm)\n        if cur_level is not None and hs.get("effort")'),
    ('K7 raw-url', AG, '                from .llm import _node_key\n                _effort.server_default(_node_key(getattr(llm, "upstream_url", "")))\n',
     '                _effort.server_default(getattr(llm, "upstream_url", ""))\n'),
    ('K6 lookup-of-nobody', AG, 'GhostAgent._level_lookup(getattr(self.context, "llm_client", None))', 'GhostAgent._level_lookup(None)'),
    # another level's head
    ('N1 near-always', AG, _NEARIF, '        if True:\n            return False\n'),
    ('N2 leads-ignored', AG, _NEARIF, '        if not key or level is None:\n            return False\n'),
    ('N3 unknown-call-level', AG, _NEARIF, '        if not key or not _effort.level_leads_head():\n            return False\n'),
    ('N4 same-level-skipped', AG, _NEARRET, '        return known is not None\n'),
    ('N5 unrecorded-skipped', AG, _NEARRET, '        return known != level\n'),
    ('N6 switch-ignores-it', AG, '            if self._other_levels_head(_near, cur_level):\n', '            if False:\n'),
    ('N7 switch-skips-any-near', AG, '            if self._other_levels_head(_near, cur_level):\n', '            if _effort.level_leads_head():\n'),
    ('N8 warm-up-ignores-it', AG, _WARM, '                if False:\n                    _near_n = None'),
    ('N9 warm-up-skips-any-near', AG, _WARM, '                if _near_n and _effort.level_leads_head():\n                    _near_n = None'),
    ('G1 no-back-off', AG, _GAP, '                if False:\n                    return'),
    ('G2 never-again', AG, _GAP, '                if GhostAgent._level_lookup_at > 0:\n                    return'),
    ('G3 stamp-not-kept', AG, '                GhostAgent._level_lookup_at = now\n', ''),
    ('P1 level-not-recorded', AG, _REC, '            _levels.pop(key, None)\n'),
    ('P2 unbounded', AG, '            while len(_levels) > 32:\n                _levels.pop(next(iter(_levels)))\n', ''),
    ('P3 replanned-not-newest', AG, _REC, '            _levels[key] = _plan_level\n'),
    ('P4 newest-dropped', AG, '            while len(_levels) > 32:\n                _levels.pop(next(iter(_levels)))\n',
     '            while len(_levels) > 32:\n                _levels.popitem()\n'),
    # the save lines
    ('W1 always-request', AG, _WHO, '    return "its next request"\n'),
    ('W2 always-call', AG, _WHO, '    return "this request\'s next call"\n'),
    ('W3 any-this', AG, _WHO, '    return "this request\'s next call" if str(why).startswith("this ") else "its next request"\n'),
    ('W4 failure-line-old', AG, 'f"not saved before {why} ({detail}) — {_conv_next(why)} "', 'f"not saved before {why} ({detail}) — its next request "'),
    ('W5 success-line-old', AG, 'f"({detail}) — {_conv_next(why)} restores it"', 'f"({detail}) — its next request restores it"'),
    # effort.py
    ('E1 leads-inverted', EF, _LEADS, '        return found[0].start() > at\n'),
    ('E2 leads-always', EF, _LEADS, '        return True\n'),
    ('E3 leads-never', EF, _LEADS, '        return False\n'),
    ('E4 any-sentence', EF, _FOUND, '        found = list(re.finditer(spec.sentence_re, text))\n'),
    ('E5 no-mark-check', EF, '        if at < 0 or not found:\n            return None\n', '        if not found:\n            return None\n'),
    ('E6 no-sentence-is-after', EF, '        if at < 0 or not found:\n            return None\n',
     '        if at < 0:\n            return None\n        if not found:\n            return False\n'),
    ('E7 last-sentence', EF, _LEADS, '        return found[-1].start() < at\n'),
    ('E8 leads-not-kept', EF, _STORE, ''),
    ('E9 unknown-overwrites', EF, '        if leads is not None:\n            with _server_default_lock:\n', '        if True:\n            with _server_default_lock:\n'),
    ('E10 forget-keeps-leads', EF, 'level="", at=0.0, leads=False, gen=', 'level="", at=0.0, gen='),
    ('E11 leads-not-in-head', EF, '    if not level_is_in_head():\n        return False\n    with _server_default_lock:\n'
     '        return bool(_server_default.get("leads"))', '    with _server_default_lock:\n        return bool(_server_default.get("leads"))'),
    ('E13 mark-not-sent', EF, '        asked = _render(base_url, timeout, {_mp.EFFORT_KEY: probe}, system=_HEAD_MARK)\n',
     '        asked = _render(base_url, timeout, {_mp.EFFORT_KEY: probe})\n'),
    ('E14 render-ignores-system', EF, '    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": "U"}]}',
     '    body = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]}'),
    ('T1 thinking-off-beside-unknown', AG, '                    return off if _effort.known_server_default() else None\n', '                    return off\n'),
    ('E16 old-level-kept', EF, '            if _server_default["gen"] != gen:\n                return ""', '            if False:\n                return ""'),
    ('E17 old-leads-kept', EF, '                if _server_default["gen"] == gen:\n                    _server_default["leads"] = leads\n',
     '                if True:\n                    _server_default["leads"] = leads\n'),
    ('E18 forget-not-counted', EF, 'leads=False, gen=_server_default["gen"] + 1)', 'leads=False, gen=_server_default["gen"])'),
    ('E19 no-second-read', EF, '        for _ in range(2):', '        for _ in range(1):'),
    ('E20 last-match-always', EF, '    return (found[0] if first else found[-1]) if found else None', '    return found[-1] if found else None'),
    ('E21 first-match-always', EF, '    return (found[0] if first else found[-1]) if found else None', '    return found[0] if found else None'),
    ('E15 raw-word', EF, _FOUND, '        found = [m for m in re.finditer(spec.sentence_re, text) if m.group(1) == probe]\n'),
]
PINS = ["tests/test_4wb_level_booking_and_side_call.py", "tests/test_4rv_conv_keep.py", "tests/test_4rwg_side_call.py",
        "tests/test_4sa_head_review_fixes.py", "tests/test_4rc_effort_default.py", "tests/test_4vm_model_profile.py",
        "tests/test_4ro_head_saves.py", "tests/test_4ud_head_saves.py", "tests/test_4sc_cut_write_slot.py",
        "tests/test_outside_call_conv_keep_4vy.py", "tests/test_4vx_public_head.py"]
CONTROL_PINS = ["tests/test_4wb_level_booking_and_side_call.py"]
FORCE: dict = {}
ONLY: dict = {}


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
