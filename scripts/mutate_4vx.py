#!/usr/bin/env python3
r"""§4VX battery — the owner's public-reply head and the save floor counted from the head a state opens with
(`core/agent.py`: `_head_payload(public=)`, `_public_head_plan`, `_public_head_before`, its call in
`_slot_switch_before`, `_side_head_refresh` and the tick's call, `_state_head_tokens`; `core/head_saves.py`:
PUBLIC and its age cap). Coverage-selected, parallel (scripts/battery_cov.py); the real src/ is never mutated.
A no-op control must SURVIVE, a known-bad control must DIE.
    python3 scripts/mutate_4vx.py [-jN] [all|rerun M1 M2 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AG = "src/ghost_agent/core/agent.py"
HS = "src/ghost_agent/core/head_saves.py"
MUT = [
    ('CONTROL no-op', AG, '    def _state_head_tokens(self, llm, hs: Dict[str, Any]) -> int:', '    def _state_head_tokens(self, llm, hs: Dict[str, Any]) -> int:  # no-op'),
    ('CONTROL known-bad', AG, '        _, sys_pub = self._head_system_text(_public_profile(profile))', '        _, sys_pub = self._head_system_text(profile)'),
    ('P1 no-base-check', AG, '        msgs = list(base.get("messages") or []) if isinstance(base, dict) else []', '        msgs = list(base.get("messages") or [])'),
    ('P2 no-level', AG, '        return self._warm_up_effort({**base, "messages": [{"role": "system", "content": sys_pub}] + msgs[1:]})', '        return {**base, "messages": [{"role": "system", "content": sys_pub}] + msgs[1:]}'),
    ('P3 plan-of-owner-head', AG, '            payload = await self._public_head_payload()\n        except Exception as e:  # noqa: BLE001\n            logger.debug("public-reply head plan skipped', '            payload, _, _ = await self._head_payload(self._RequestState(self))\n        except Exception as e:  # noqa: BLE001\n            logger.debug("public-reply head plan skipped'),
    ('P6 tools-rebuilt', AG, '        return self._warm_up_effort({**base, "messages": [{"role": "system", "content": sys_pub}] + msgs[1:]})', '        return self._warm_up_effort({**base, "tools": [dict(t) for t in base.get("tools") or []], "messages": [{"role": "system", "content": sys_pub}] + msgs[1:]})'),
    ('P7 base-overwritten', AG, '        if not member:\n            self._head_payload_base = payload          # §4RW-f', '        if True:\n            self._head_payload_base = payload          # §4RW-f'),
    ('C1 never-dropped', AG, '                    if not call.done() and (int(getattr(llm, "foreground_requests", 0) or 0) > 0', '                    if False and (int(getattr(llm, "foreground_requests", 0) or 0) > 0'),
    ('C2 dropped-not-retried', AG, '                        call.cancel()\n                        await asyncio.gather(call, return_exceptions=True)\n                        setattr(self, f"{pre}_head_tried", None)', '                        call.cancel()\n                        await asyncio.gather(call, return_exceptions=True)'),
    ('C3 dropped-then-saved', AG, '                        logger.info("%s prefill dropped after %.0fs — a request came in; the next quiet "\n                                    "tick makes it", name, time.time() - t0)\n                        return True', '                        logger.info("%s prefill dropped after %.0fs — a request came in; the next quiet "\n                                    "tick makes it", name, time.time() - t0)'),
    ('C4 outside-not-seen', AG, '                                            or getattr(llm, "_outside_call_live", False) is True):', '                                            or False):'),
    ('C5 marks-not-set', AG, '                        note_main_slot_prompt(llm, hs["payload"], f"{name} prefill (dropped)",\n                                              background=True)', '                        pass'),
    ('C6 marks-foreground', AG, '                        note_main_slot_prompt(llm, hs["payload"], f"{name} prefill (dropped)",\n                                              background=True)', '                        note_main_slot_prompt(llm, hs["payload"], f"{name} prefill (dropped)",\n                                              background=False)'),
    ('M1 miss-said-once', AG, '            if getattr(self, "_public_head_miss_said", None) != hs["key"]:', '            if not getattr(self, "_public_head_miss_said", None):'),
    ('O1 outside-takes-all', AG, '        if (outside_slot_dirty(llm) and isinstance(hs, dict) and _head_saves.enabled()\n                and _opens(payload, getattr(llm, "_head_ref", None))):', '        if (outside_slot_dirty(llm) and isinstance(hs, dict) and _head_saves.enabled()):'),
    ('K1 public-is-member', HS, 'PUBLIC = "public"', 'PUBLIC = "member"'),
    ('K2 public-is-owner', HS, 'PUBLIC = "public"', 'PUBLIC = "owner"'),
    ('K3 no-age-cap', HS, 'MEMBER: 14 * 86400.0, PUBLIC: 14 * 86400.0, CONV', 'MEMBER: 14 * 86400.0, CONV'),
    ('P4 plan-not-kept', AG, '        self._public_head_last = hs\n        return hs', '        return hs'),
    ('P5 no-tag', AG, '        hs["shape"], hs["payload"], hs["tag"] = shape, payload, head_bind_tag(payload)', '        hs["shape"], hs["payload"], hs["tag"] = shape, payload, None'),
    ('B1 never-wanted', AG, '        self._public_head_wanted = True\n        hs = await self._public_head_plan(llm)', '        hs = await self._public_head_plan(llm)'),
    ('B2 no-open-check', AG, '        if not opens_with_head(payload, hs["shape"]):\n            if getattr(self, "_public_head_miss_said", None) != hs["key"]:', '        if False:\n            if getattr(self, "_public_head_miss_said", None) != hs["key"]:'),
    ('B3 no-level-check', AG, '        if level is not None and hs.get("effort") not in (None, level):\n            logger.info("public-reply head: planned', '        if False:\n            logger.info("public-reply head: planned'),
    ('B4 no-file-check', AG, '        if not hs["have"]:\n            logger.info("public-reply head: no file yet', '        if False:\n            logger.info("public-reply head: no file yet'),
    ('B5 unposted-falls-back', AG, '        if res is None:\n            return True                      # (`_restore_when_idle` wrote why', '        if res is None:\n            return False                      # (`_restore_when_idle` wrote why'),
    ('B6 no-release', AG, '            release_slot_session(llm)               # (the restore itself marked the file used)', '            pass'),
    ('B7 no-reuse-check', AG, '            expect_restore_reuse(llm, payload, hs["key"], "head", int(hs["n_tokens"]))', '            pass'),
    ('B9 always-resumes', AG, '            _rest = ("it re-reads its part past the head" if resumes else\n                     f"replaced {n:,} tokens of the previous conversation")\n            pretty_log("Head Disk", f"restored the owner\'s public-reply', '            _rest = ("it re-reads its part past the head" if True else\n                     f"replaced {n:,} tokens of the previous conversation")\n            pretty_log("Head Disk", f"restored the owner\'s public-reply'),
    ('S1 every-surface', AG, '        if reply_is_public() and await self._public_head_before(', '        if await self._public_head_before('),
    ('S2 never-called', AG, '        if reply_is_public() and await self._public_head_before(', '        if False and await self._public_head_before('),
    ('S3 never-resumes', AG, '                llm, payload, _late, cur_level, _whose, bool(next_request or _same or _after_side)):', '                llm, payload, _late, cur_level, _whose, False):'),
    ('R1 refresh-as-member', AG, '        public = kind == _head_saves.PUBLIC\n        pre = ', '        public = False\n        pre = '),
    ('R3 saved-as-member', AG, '                    hs.get("identity", ""), kind)\n                if ok:\n                    _who', '                    hs.get("identity", ""), _head_saves.MEMBER)\n                if ok:\n                    _who'),
    ('R4 tick-never-calls', AG, '            if await self._public_head_refresh():\n                last_total = None\n                continue', '            if False:\n                last_total = None\n                continue'),
    ('R5 wanted-by-members-file', AG, '                    or _head_saves.has_kind(d, kind, within_s=MEMBER_HEAD_RECENT_S)):', '                    or _head_saves.has_kind(d, _head_saves.MEMBER, within_s=MEMBER_HEAD_RECENT_S)):'),
    ('R6 shared-attrs', AG, '        pre = "_public" if public else "_member"', '        pre = "_member"'),
    ('R7 public-refresh-is-member', AG, '        return await self._side_head_refresh(_head_saves.PUBLIC)', '        return await self._side_head_refresh(_head_saves.MEMBER)'),
    ('R2 short-bound', AG, 'hs["payload"], is_background=True, timeout=PUBLIC_HEAD_MAKE_S if public else 300.0,', 'hs["payload"], is_background=True, timeout=300.0,'),
    ('R8 label-shared', AG, '                task_label="main-prefix-public" if public else "main-prefix-members"))', '                task_label="main-prefix-members"))'),
    ('F1 always-owner-head', AG, '        if getattr(llm, "_head_displaced", False) is not True:\n            n_head = _head_saves', '        if True:\n            n_head = _head_saves'),
    ('F2 public-counts-nothing', AG, '            return int(_head_saves.stored_tokens(pub["dir"], pub["key"]) or 0)', '            return 0'),
    ('F3 any-tag', AG, '        if (isinstance(pub, dict) and isinstance(tag, str) and tag and tag == pub.get("tag")', '        if (isinstance(pub, dict) and isinstance(tag, str) and tag'),
    ('F4 any-server', AG, '                and pub.get("identity") == hs.get("identity")):\n            return int(', '                and True):\n            return int('),
    ('F5 untagged-matches', AG, '        if (isinstance(pub, dict) and isinstance(tag, str) and tag and tag == pub.get("tag")', '        if (isinstance(pub, dict) and tag == pub.get("tag")'),
    ('F6 else-owner', AG, '            return int(_head_saves.stored_tokens(pub["dir"], pub["key"]) or 0)\n        return 0', '            return int(_head_saves.stored_tokens(pub["dir"], pub["key"]) or 0)\n        return int(_head_saves.stored_tokens(hs["dir"], hs["key"]) or 0)'),
]
_NEW = ["tests/test_4vx_public_head.py"]
#: module-level constants: the coverage map names no test for them
FORCE: dict = {lab: _NEW for lab in ('K1 public-is-member', 'K2 public-is-owner', 'K3 no-age-cap')}
ONLY: dict = {}
PINS = ["tests/test_4vx_public_head.py", "tests/test_4ud_head_saves.py", "tests/test_4ro_head_saves.py",
        "tests/test_4rv_conv_keep.py", "tests/test_4rwg_side_call.py", "tests/test_4rp_slot_keep.py",
        "tests/test_4sa_head_review_fixes.py", "tests/test_outside_call_4rq.py"]
CONTROL_PINS = ["tests/test_4vx_public_head.py", "tests/test_4ud_head_saves.py"]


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
