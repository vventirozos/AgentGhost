#!/usr/bin/env python3
r"""§4VV battery — the request frame says when a request really ended (`utils/logging.py`: the STREAMING
marker, `_STREAMING`, `_print_request_end`, `close_streamed_request`; `core/agent.py`: handle_chat's hand-off marker,
the drain's close and the unstarted tail's close, the three named stop reasons, the report-turn title), the Slack
status tailer's own-tag END (`slack_bot/main.py` `scan_log_line`) and the 📤 icon in both client tables.
Coverage-selected, parallel (scripts/battery_cov.py); the real src/ is never mutated. A no-op control must SURVIVE,
a known-bad control must DIE.      python3 scripts/mutate_4vv.py [-jN] [all|rerun M1 M2 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LG = "src/ghost_agent/utils/logging.py"
AG = "src/ghost_agent/core/agent.py"
SB = "interface/externals/slack_bot/main.py"
JS = "interface/static/app.js"
TS = "interface/externals/clockwork_ghost/turnstatus.py"
_POP = '            _state = _REQ_STATE.pop(req_id, None) or {}\n            if _state:\n                _STREAMING[req_id]'
_OTHER = '        if isinstance(armed, str) and m and m.group(1) != armed:'
MUT = [
    ('CONTROL no-op', LG, 'def close_streamed_request(req_id: str) -> bool:', 'def close_streamed_request(req_id: str) -> bool:  # no-op'),
    ('CONTROL known-bad', LG, '        _mirror(req_id, "answer streaming",', '        _mirror(req_id, "request finished",'),
    ('S1 hand-off-prints-END', AG, 'special_marker=("STREAMING" if _stream_owns_unregister else "END"))', 'special_marker="END")'),
    ('S1b every-turn-hands-off', AG, 'special_marker=("STREAMING" if _stream_owns_unregister else "END"))', 'special_marker="STREAMING")'),
    ('S2 hand-off-keeps-the-state', LG, _POP, _POP.replace('_REQ_STATE.pop(req_id, None) or {}', 'dict(_REQ_STATE.get(req_id) or {})')),
    ('S3 nothing-kept-for-the-close', LG, _POP, _POP.replace('if _state:', 'if False:')),
    ('S4 unbounded', LG, '                while len(_STREAMING) > _STREAMING_MAX:', '                while False:'),
    ('S5 newest-evicted', LG, '                    _STREAMING.pop(next(iter(_STREAMING)))', '                    _STREAMING.pop(next(reversed(_STREAMING)))'),
    ('S6 console-says-finished', LG, '            f"handed to the client · the request is still running")', '            f"request finished")'),
    ('S7 console-line-closes-the-box', LG, '            f"{rcol}│{RESET}  {rcol}{tag}{RESET}  {DIM}{_clock()}{RESET}  "\n            f"{_icon_cell(Icons.STREAM_OUT)}', '            f"{rcol}└─{RESET}  {rcol}{tag}{RESET}  {DIM}{_clock()}{RESET}  "\n            f"{_icon_cell(Icons.STREAM_OUT)}'),
    ('S8 mirror-hand-off-unworded', LG, '                f"handed to the client at {delta} — the request is still running",', '                f"first token at {delta}",'),
    ('C1 closes-more-than-once', LG, '        st = _STREAMING.pop(req_id, None)', '        st = _STREAMING.get(req_id)'),
    ('C2 close-at-zero', LG, '                           _fmt_secs(time.monotonic() - float(st["started"])).strip(),', '                           "+0.00s",'),
    ('C3 close-loses-origin', LG, '        origin = st.get("origin")\n        _print_request_end', '        origin = None\n        _print_request_end'),
    ('C4 close-prints-nothing', LG, '    if not st or st.get("started") is None:\n        return False', '    if True:\n        return False'),
    ('E1 mirror-end-loses-origin', LG, '            delta + (f" origin={origin}" if origin else ""),', '            delta,'),
    ('E2 console-end-loses-origin', LG, '        + (f" {DIM}·{RESET} {rcol}{BOLD}{origin}{RESET}" if origin else ""))', '        )'),
    ('A1 drain-does-not-close', AG, '                _glog.close_streamed_request(req_id)                     # §4VV: the frame closes HERE', '                pass'),
    ('A2 unstarted-tail-does-not-close', AG, '            _glog.close_streamed_request(req_id)                         # §4VV: and close the frame', '            pass'),
    ('R1 loop-unnamed', AG, '                                self.context._breaker_reason = LOOP_REASON_CROSS_TURN', '                                pass'),
    ('R2 think-loop-unnamed', AG, '                        self.context._breaker_reason = LOOP_REASON_THINKING   # §4VV: named', '                        pass'),
    ('R3 blocked-calls-unnamed', AG, '                    self.context._breaker_reason = (\n                        "its tool calls would not finish', '                    self.context._breaker_reason_x = (\n                        "its tool calls would not finish'),
    ('R3b time-refusal-called-blocked', AG, 'if set(_row_codes) == {"deadline_wait"}', 'if False'),
    ('T1 forced-final-called-budget', AG, '                            "Forced Final",   # §4VV: was "Turn Budget" whatever forced it\n                            "forced final produced NO ANSWER (empty', '                            "Turn Budget",\n                            "forced final produced NO ANSWER (empty'),
    ('R4 member-refusals-unnamed', AG, '                    self.context._breaker_reason = "the tool calls were refused in several rounds in a row"   # §4VV: named', '                    pass'),
    ('R5 no-progress-unnamed', AG, '                            self.context._breaker_reason = "the same action kept repeating without progress"   # §4VV: named', '                            pass'),
    ('R6 loops-get-the-check-head', AG, '        head_key = "no_answer_loop" if stopped_by in LOOP_STOP_REASONS else "no_answer_stopped"', '        head_key = "no_answer_stopped"'),
    ('R7 every-stop-gets-the-loop-head', AG, '        head_key = "no_answer_loop" if stopped_by in LOOP_STOP_REASONS else "no_answer_stopped"', '        head_key = "no_answer_loop"'),
    ('R9 think-cap-not-a-loop', AG, 'LOOP_STOP_REASONS = frozenset({LOOP_REASON_CROSS_TURN, LOOP_REASON_THINKING, LOOP_REASON_THINK_CAP})', 'LOOP_STOP_REASONS = frozenset({LOOP_REASON_CROSS_TURN, LOOP_REASON_THINKING})'),
    ('R10 closed-task-loop-says-check', AG, '               if head_key == "no_answer_loop"\n               else f"\\n\\nThe reply', '               if False\n               else f"\\n\\nThe reply'),
    ('R11 preflight-unnamed', AG, '\n                        self.context._breaker_reason = "a check blocked its tool calls twice"   # §4VV: named', '\n                        pass'),
    ('R12 preflight-repeat-unnamed', AG, '\n                                self.context._breaker_reason = "a check blocked its tool calls twice"   # §4VV: named', '\n                                pass'),
    ('R13 loop-head-unnamed', AG, '    if stopped_by and head_key in ("no_answer_stopped", "no_answer_loop"):', '    if stopped_by and head_key == "no_answer_stopped":'),
    ('R8 thinking-loop-not-a-loop', AG, 'LOOP_STOP_REASONS = frozenset({LOOP_REASON_CROSS_TURN, LOOP_REASON_THINKING, LOOP_REASON_THINK_CAP})', 'LOOP_STOP_REASONS = frozenset({LOOP_REASON_CROSS_TURN, LOOP_REASON_THINK_CAP})'),
    ('RT report-turn-called-budget', AG, '                        pretty_log("Report Turn",   # §4VV', '                        pretty_log("Turn Budget",   # §4VV'),
    ('K1 any-end-ends-it', SB, _OTHER, '        if False:'),
    ('K2 arm-forgets-the-tag', SB, '            return (m.group(1) if m and m.group(2) == rid8 else True), None', '            return True, None'),
    ('K3 status-forgets-the-tag', SB, '            return armed, ("status", emoji, status_text)', '            return True, ("status", emoji, status_text)'),
    ('K4 colour-not-stripped', SB, '        clean = _ANSI_RE.sub("", line)\n        m = _FRAME_TAG_RE.match(clean)', '        clean = line\n        m = _FRAME_TAG_RE.match(clean)'),
    ('K5 frameless-end-ignored', SB, _OTHER, '        if isinstance(armed, str) and (not m or m.group(1) != armed):'),
    ('F1 failed-setup-keeps-the-flag', AG, '                            _stream_owns_unregister = False\n                            raise', '                            raise'),
    ('K6 another-mirror-end-ends-it', SB, '        if mm and mm.group(1) != rid8:', '        if False:'),
    ('I1 web-icon-missing', JS, "    '📤': 'accent',   // STREAM_OUT (§4VV: the answer starts streaming)\n", ''),
    ('I2 handheld-icon-missing', TS, '    "📤": "accent",   # STREAM_OUT (§4VV)\n', ''),
]
_NEW = ["tests/test_4vv_request_frame.py"]
_SL = _NEW + ["tests/test_slack_bot_owner_lock.py"]
#: module-level lines and whole-file tables: the coverage map names no test for them
FORCE: dict = {lab: _NEW for lab in ('CONTROL known-bad', 'R1 loop-unnamed', 'RT report-turn-called-budget',
                                     'R8 thinking-loop-not-a-loop', 'R9 think-cap-not-a-loop')}
ONLY: dict = {'I1 web-icon-missing': ["tests/test_web_icon_map_drift.py", "tests/test_clockwork_turnstatus.py"],
              'I2 handheld-icon-missing': ["tests/test_clockwork_turnstatus.py", "tests/test_web_icon_map_drift.py"],
              'K1 any-end-ends-it': _SL, 'K2 arm-forgets-the-tag': _SL, 'K3 status-forgets-the-tag': _SL,
              'K4 colour-not-stripped': _SL, 'K5 frameless-end-ignored': _SL,
              'K6 another-mirror-end-ends-it': _SL}
PINS = ["tests/test_4vv_request_frame.py", "tests/test_log_timing_visibility.py", "tests/test_logging_framework.py",
        "tests/test_log_beautify.py", "tests/test_logging_stream_fixes.py", "tests/test_logging_durable_mirror.py",
        "tests/test_logging_origin_colors.py", "tests/test_slack_bot_owner_lock.py", "tests/test_stream_forced_final_retry.py",
        "tests/test_finalize_stream_pins.py", "tests/test_4km_open_items.py", "tests/test_thinking_loop_guards.py",
        "tests/test_report_turn_no_think.py", "tests/test_4mo_turn_loop.py", "tests/test_aborted_turn_record.py",
        "tests/test_4kl_member_capability.py", "tests/test_second_cap_reports.py", "tests/test_4oa_long_turns.py",
        "tests/test_4ec_dispatch_pins.py", "tests/test_4jj_search_yield_steer.py",
        "tests/test_profile_delete_and_idempotency.py"]
CONTROL_PINS = ["tests/test_4vv_request_frame.py", "tests/test_log_timing_visibility.py"]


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
