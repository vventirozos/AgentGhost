#!/usr/bin/env python3
r"""§4VY battery — outside calls under GHOST_CONV_KEEP save the kept conversation first
(`api/routes.py` `api_slot_outside_call`; `core/agent.py` `_conv_before_outside` and the §4VY conversation
restore in `_slot_switch_before`'s outside branch). Coverage-selected, parallel (scripts/battery_cov.py);
the real src/ is never mutated. A no-op control must SURVIVE, a known-bad control must DIE.
    python3 scripts/mutate_4vy.py [-jN] [all|rerun M1 M2 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AG = "src/ghost_agent/core/agent.py"
RT = "src/ghost_agent/api/routes.py"
LL = "src/ghost_agent/core/llm.py"
MUT = [
    ('CONTROL no-op', AG, '    async def _conv_before_outside(self, label: str) -> str:', '    async def _conv_before_outside(self, label: str) -> str:  # no-op'),
    ('CONTROL known-bad', RT, '        why = f"{fg} request(s) live" if fg > 0 or streams > 0 else ""', '        why = ""'),
    ('R1 old-refusal', RT, '        if not why and slot_kept(llm):\n            _displace', '        if not why and slot_kept(llm) and False:\n            _displace'),
    ('R2 always-displace', RT, '            if (conv_keep_enabled() and callable(getattr(llm, "before_background_dispatch", None))\n                    and callable(_displace)):', '            if callable(_displace):'),
    ('R3 no-hook-check', RT, '            if (conv_keep_enabled() and callable(getattr(llm, "before_background_dispatch", None))\n                    and callable(_displace)):', '            if (conv_keep_enabled() and callable(_displace)):'),
    ('R4 result-ignored', RT, '                why = await _displace(label)\n', '                await _displace(label)\n'),
    ('R5 no-disconnect', RT, '                if not why and await request.is_disconnected():', '                if False:'),
    ('R6 no-label', RT, '            _log_outside_call(f"call refused ({label or \'unlabelled\'}): {why}")', '            _log_outside_call(f"call refused: {why}")'),
    ('R7 live-skipped', RT, '        why = f"{fg} request(s) live" if fg > 0 or streams > 0 else ""', '        why = f"{fg} request(s) live" if fg > 0 else ""'),
    ('R8 label-blank', RT, '            _log_outside_call(f"call refused ({label or \'unlabelled\'}): {why}")', '            _log_outside_call(f"call refused ({label}): {why}")'),
    ('S1 no-conv-restore', AG, '            if (_conv and _okey and not background_dispatch() and self._turn_holder_ok()\n', '            if (False and _okey and not background_dispatch() and self._turn_holder_ok()\n'),
    ('S2 restore-when-off', AG, '            if (_conv and _okey and not background_dispatch() and self._turn_holder_ok()\n', '            if (_okey and not background_dispatch() and self._turn_holder_ok()\n'),
    ('S3 mark-kept', AG, '                llm._outside_slot_dirty = getattr(llm, "_outside_call_live", False) is True\n                if _olevel', '                if _olevel'),
    ('S4 mark-always-cleared', AG, '                llm._outside_slot_dirty = getattr(llm, "_outside_call_live", False) is True\n                if _olevel', '                llm._outside_slot_dirty = False\n                if _olevel'),
    ('S5 head-after-conv', AG, '                if _olevel is not None:\n                    self._slot_level = _olevel\n                return\n            await self._outside_slot_restore', '                if _olevel is not None:\n                    self._slot_level = _olevel\n            await self._outside_slot_restore'),
    ('S6 no-holder-check', AG, '            if (_conv and _okey and not background_dispatch() and self._turn_holder_ok()\n', '            if (_conv and _okey and not background_dispatch()\n'),
    ('S7 no-level-set', AG, '                if _olevel is not None:\n                    self._slot_level = _olevel\n                return\n            await self._outside_slot_restore', '                return\n            await self._outside_slot_restore'),
    ('B1 bg-flag-ignored', AG, '            if (_conv and _okey and not background_dispatch() and self._turn_holder_ok()', '            if (_conv and _okey and self._turn_holder_ok()'),
    ('B2 bg-flag-not-set', LL, '        _tok = _BACKGROUND_DISPATCH.set(True)          # §4VY review r1', '        _tok = _BACKGROUND_DISPATCH.set(False)          # §4VY review r1'),
    ('B3 bg-flag-not-reset', LL, '        finally:\n            _BACKGROUND_DISPATCH.reset(_tok)\n', '        finally:\n            pass\n'),
    ('G1 no-recheck', RT, '                if not why:\n                    # review r1: that check awaited', '                if False:\n                    # review r1: that check awaited'),
    ('G2 recheck-no-kept', RT, '                    elif slot_kept(llm):\n                        why = "a conversation took the slot during the save"', '                    elif False:\n                        why = "a conversation took the slot during the save"'),
    ('A3 no-post-live', AG, '        if _request_live():\n            return "a request started during the conversation save"', '        if False:\n            return "a request started during the conversation save"'),
    ('G3 recheck-no-streams', RT, '                    if (int(getattr(llm, "foreground_requests", 0) or 0) > 0\n                            or int(getattr(llm, "_main_streams_open", 0) or 0) > 0):\n                        why = "a request started during the conversation save"', '                    if (int(getattr(llm, "foreground_requests", 0) or 0) > 0):\n                        why = "a request started during the conversation save"'),
    ('A4 failed-granted', AG, '        if not saved and not note.get("skipped"):', '        if False:'),
    ('K1 skip-refused', AG, '        if not saved and not note.get("skipped"):', '        if not saved:'),
    ('K2 floor-unmarked', AG, '                _conv_save_skip("under the floor")            # §4VY r2: re-reads faster than a restore\n', ''),
    ('K3 moved-unmarked', AG, '                _conv_save_skip("moved on")                   # §4VY r2: nothing of it to lose\n', ''),
    ('K4 box-not-reset', AG, '        finally:\n            _CONV_SAVE_NOTE.reset(tok)\n', '        finally:\n            pass\n'),
    ('K5 no-box', AG, '        tok = _CONV_SAVE_NOTE.set(note)', '        tok = _CONV_SAVE_NOTE.set(None)'),
    ('K6 skip-dropped', AG, '    note = _CONV_SAVE_NOTE.get()\n    if isinstance(note, dict):\n        note["skipped"] = why', '    note = _CONV_SAVE_NOTE.get()\n    if False:\n        note["skipped"] = why'),
    ('A2 no-stop', AG, '            saved = await self._conv_displace(llm, f"an outside \'{label or \'unlabelled\'}\' call",\n                                              stop=_request_live)', '            saved = await self._conv_displace(llm, f"an outside \'{label or \'unlabelled\'}\' call")'),
    ('A6 streams-ignored', AG, '            return (int(getattr(llm, "foreground_requests", 0) or 0) > 0\n                    or int(getattr(llm, "_main_streams_open", 0) or 0) > 0)\n        # review r3', '            return (int(getattr(llm, "foreground_requests", 0) or 0) > 0)\n        # review r3'),
    ('K8 read-moved-unmarked', AG, '                _conv_save_skip("moved on")                   # §4VY r4: its state is gone already\n', ''),
    ('K9 discard-unmarked', AG, '                _conv_save_skip("moved on")                   # §4VY r4: the slot holds another call\'s state\n', ''),
]
_NEW = ["tests/test_outside_call_conv_keep_4vy.py"]
FORCE: dict = {}
ONLY: dict = {}
PINS = ["tests/test_outside_call_conv_keep_4vy.py", "tests/test_outside_call_4rq.py", "tests/test_4rv_conv_keep.py",
        "tests/test_4ro_head_saves.py", "tests/test_4vx_public_head.py", "tests/test_4ud_head_saves.py",
        "tests/test_4rp_slot_keep.py", "tests/test_4sa_head_review_fixes.py", "tests/test_4rwg_side_call.py"]
CONTROL_PINS = ["tests/test_outside_call_conv_keep_4vy.py", "tests/test_outside_call_4rq.py"]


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
