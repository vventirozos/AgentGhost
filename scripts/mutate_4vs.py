#!/usr/bin/env python3
r"""§4VS battery — fixes from the review of the live log of 2026-11-26..30: the render budget, the deadline
wording and a refused wait asked again, the model in a turn record, a node's old failures after an answered
ping, the owner's age against the stored birth date, a Slack thread reply without a mention, the step line
of a search.
Coverage-selected, parallel (scripts/battery_cov.py); the real src/ is never mutated. A no-op control must
SURVIVE, a known-bad control must DIE.      python3 scripts/mutate_4vs.py [-jN] [all|rerun M1 M2 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RB = "src/ghost_agent/core/render_budget.py"
AG = "src/ghost_agent/core/agent.py"
MB = "src/ghost_agent/core/model_boot.py"
LL = "src/ghost_agent/core/llm.py"
IN = "src/ghost_agent/tools/introspect.py"
AT = "src/ghost_agent/memory/attribution.py"
PR = "src/ghost_agent/memory/profile.py"
BU = "src/ghost_agent/core/bus.py"
ME = "src/ghost_agent/tools/memory.py"
PG = "src/ghost_agent/core/progress.py"
SL = "interface/externals/slack_bot/main.py"
MUT = [
    ('CONTROL no-op', RB, 'def _loads(text):', 'def _loads(text):  # no-op'),
    ('CONTROL known-bad', RB, '        if cap and done >= cap:', '        if False:'),
    # 1 — render budget
    ('B1 render-of-result-new-lineage', RB, '            root = roots.get(src, src)\n            roots.setdefault(src, root)', '            root = src\n            roots.setdefault(src, root)'),
    ('B2 off-by-one-lineage', RB, '        if cap and done >= cap:', '        if cap and done > cap:'),
    ('B3 off-by-one-fresh', RB, '    if cap and fresh >= cap:', '    if cap and fresh > cap:'),
    ('B4 head-anywhere', RB, '_SPENT_RE = re.compile(r"(?m)^(?:SUCCESS: Image generated|ERROR: the face swap did not work)")', '_SPENT_RE = re.compile(r"(?:SUCCESS: Image generated|ERROR: the face swap did not work)")'),
    ('B4b failed-swap-free', RB, '_SPENT_RE = re.compile(r"(?m)^(?:SUCCESS: Image generated|ERROR: the face swap did not work)")', '_SPENT_RE = re.compile(r"(?m)^(?:SUCCESS: Image generated)")'),
    ('B4c banner-hides', RB, '        if not _SPENT_RE.search(text[:_HEAD_WINDOW]):', '        if not _SPENT_RE.match(text):'),
    ('B5 scene-text-read', RB, '            head = text.split("![generated image](", 1)[0]', '            head = text or text.split("![generated image](", 1)[0]'),
    ('B6 no-args-no-record', RB, '            m = _EDITED_FROM_RE.search(head)\n            src = _base(m.group(1)) if m else ""', '            src = ""'),
    ('B7 lineage-also-fresh', RB, '            edits[root] = edits.get(root, 0) + 1', '            edits[root] = edits.get(root, 0) + 1\n            fresh += 1'),
    ('B8 lineage-default', RB, '    return _int_env("GHOST_IMAGE_EDIT_TRIES", 2)', '    return _int_env("GHOST_IMAGE_EDIT_TRIES", 3)'),
    ('B9 fresh-default', RB, '    return _int_env("GHOST_IMAGE_FRESH_RENDERS", 3)', '    return _int_env("GHOST_IMAGE_FRESH_RENDERS", 4)'),
    ('B10 zero-blocks', RB, '        if cap and done >= cap:', '        if done >= cap:'),
    ('B11 synthetic-counted', RB, '        if isinstance(t, dict) and not t.get("_synthetic"):\n            if image_ids', '        if isinstance(t, dict):\n            if image_ids'),
    ('B12 args-dropped-by-the-loop', RB, '            out.append(c if getattr(c, "call_args", None) is not None else str(c or ""))', '            out.append(str(c or ""))'),
    ('B13 synonym-ignored', RB, '    for k in REF_KEYS:\n        v = args.get(k)', '    for k in REF_KEYS[:1]:\n        v = args.get(k)'),
    ('B14 raw-args-ignored', RB, '    if isinstance(args, str):\n        args = _loads(args)\n    if not isinstance(args, dict):', '    if not isinstance(args, dict):'),
    ('B14b list-as-text-ignored', RB, '        if isinstance(v, str) and v.lstrip().startswith("["):', '        if False:'),
    ('B14c strict-json', RB, '        return json.loads(text, strict=False)', '        return json.loads(text)'),
    ('B15 result-root-is-self', RB, '                roots.setdefault(n, root or n)', '                roots.setdefault(n, n)'),
    ('B16 case-kept', RB, 'os.path.basename(text.strip())).casefold()', 'os.path.basename(text.strip()))'),
    ('B16c percent-kept', RB, '        text = unquote(text)', '        pass'),
    ('B16d path-kept', RB, 'os.path.basename(text.strip())).casefold()', '(text.strip())).casefold()'),
    ('B17 wired-off', AG, '                if _cname == "image_generation":\n                    try:\n                        from . import render_budget as _rbud', '                if False:\n                    try:\n                        from . import render_budget as _rbud'),
    ('B17b any-tool-budgeted', AG, '                if _cname == "image_generation":\n                    try:\n                        from . import render_budget as _rbud', '                if True:\n                    try:\n                        from . import render_budget as _rbud'),
    ('B18 block-runs-anyway', AG, '                    tools_run_this_turn.append({**err_msg, "_synthetic": True})   # no strike: showing what exists is the right turn\n                    continue', '                    tools_run_this_turn.append({**err_msg, "_synthetic": True})   # no strike: showing what exists is the right turn'),
    ('B19 args-row-uses-text-record', RB, '        src = first_reference(args) if args is not None else ""', '        src = ""\n        args = None'),
    # 2 — deadline
    ('D1 no-at-least', AG, '    line = f"{_span(deadline_s)}, at least {_span(effective_report_floor(deadline_s))} kept for the reply"', '    line = f"{_span(deadline_s)}, {_span(effective_report_floor(deadline_s))} kept for the reply"'),
    ('D2 repeat-never-final', AG, '                        if _dl_refused_before:', '                        if False:'),
    ('D3 first-refusal-final', AG, '                        if _dl_refused_before:', '                        if True:'),
    ('D4 mixed-batch-counts', AG, '            _dl_refused_before = (len(tool_calls or []) == 1\n                                  and refused_wait_just_before(tools_run_this_turn))', '            _dl_refused_before = refused_wait_just_before(tools_run_this_turn)'),
    ('D5 any-earlier-refusal', AG, '        return bool(t.get("_synthetic")) and str(t.get("content") or "").lstrip().startswith(DEADLINE_REFUSAL_HEAD)\n    return False', '        if bool(t.get("_synthetic")) and str(t.get("content") or "").lstrip().startswith(DEADLINE_REFUSAL_HEAD):\n            return True\n    return False'),
    ('D6 real-row-counts', AG, '        return bool(t.get("_synthetic")) and str(t.get("content") or "").lstrip().startswith(DEADLINE_REFUSAL_HEAD)', '        return str(t.get("content") or "").lstrip().startswith(DEADLINE_REFUSAL_HEAD)'),
    ('D7 any-synthetic-counts', AG, '        return bool(t.get("_synthetic")) and str(t.get("content") or "").lstrip().startswith(DEADLINE_REFUSAL_HEAD)', '        return bool(t.get("_synthetic"))'),
    # 3 — turn record
    ('M1 label-kept', AG, '                traj_kwargs["model"] = _sm["server_model"]', '                pass'),
    ('M2 label-not-recorded', AG, '                if _label and _label != _sm["server_model"]:\n                    _extra["model_label"] = _label', '                if False:\n                    _extra["model_label"] = _label'),
    ('M3 profile-not-recorded', AG, '            if _sm.get("profile"):\n                _extra["model_profile"] = _sm["profile"]', '            if False:\n                _extra["model_profile"] = _sm["profile"]'),
    ('M4 extension-kept', MB, '            name = name[:-len(ext)]\n            break', '            break'),
    ('M5 path-kept', MB, '    name = os.path.basename(str(cur.get("server_model") or ""))', '    name = str(cur.get("server_model") or "")'),
    ('M6 profile-without-model', MB, '    if name:\n        out["server_model"] = name\n        if cur.get("profile"):', '    if True:\n        out["server_model"] = name\n        if cur.get("profile"):'),
    # 4 — node reading
    ('N1 ping-resets-failures', LL, '            state["last_ping_ok_at"] = time.time()', '            state["last_ping_ok_at"] = time.time()\n            state["failures"] = 0'),
    ('N1b ping-makes-entry', LL, '        state = self._states.get(node_url)\n        if state is not None:', '        state = self._get_state(node_url)\n        if state is not None:'),
    ('N2 ping-not-recorded', LL, '        elif url:\n            self.circuit_breaker.record_ping_ok(url)', '        elif False:\n            self.circuit_breaker.record_ping_ok(url)'),
    ('N2b real-call-is-a-ping', LL, '            self.circuit_breaker.record_success(url)\n        elif url:', '            self.circuit_breaker.record_success(url)\n        if url:'),
    ('N3 one-ping-is-enough', IN, '    if not failed_at or ping_at - failed_at < PING_RECOVERY_S or t - ping_at > PING_FRESH_S:', '    if not failed_at or ping_at - failed_at < 0 or t - ping_at > PING_FRESH_S:'),
    ('N3b stale-ping-counts', IN, '    if not failed_at or ping_at - failed_at < PING_RECOVERY_S or t - ping_at > PING_FRESH_S:', '    if not failed_at or ping_at - failed_at < PING_RECOVERY_S:'),
    ('N3c recovery-window', IN, 'PING_RECOVERY_S = 600.0', 'PING_RECOVERY_S = 540.0'),
    ('N4 never-past', IN, '    if since:\n        return (f"{n} call(s) failed', '    if False:\n        return (f"{n} call(s) failed'),
    ('N5 open-not-covered', IN, '    since = _answered_pings_since(st, now) if (n or state in ("open", "half_open")) else ""', '    since = _answered_pings_since(st, now) if (n and state not in ("open", "half_open")) else ""'),
    ('N6 real-call-dropped-from-line', IN, '(f"last completed real call {ok}" if ok else "no completed real call yet"))', '("no completed real call yet"))'),
    # 5 — age
    ('A2 conflict-written', PR, '                    return (f"Error: CONFLICT — nothing was written. The stored', '                    (f"Error: CONFLICT — nothing was written. The stored'),
    ('A3 agreeing-age-stored', PR, '                        return (f"Unchanged: the stored {_held[0]} = {_held[2]} already gives the age "', '                        (f"Unchanged: the stored {_held[0]} = {_held[2]} already gives the age "'),
    ('A4 only-age-key', PR, '            if target_key in AGE_KEYS:', '            if target_key == "age":'),
    ('A4b root-not-shared', PR, '                if self.birth_age(_fields) is None and cat in _OWNER_CATEGORIES:', '                if False:'),
    ('A4c any-category-shares-root', PR, '                if self.birth_age(_fields) is None and cat in _OWNER_CATEGORIES:', '                if self.birth_age(_fields) is None:'),
    ('A5 exact-date-tolerant', PR, '        return abs(int(said) - int(held[1])) <= (0 if exact else 1)', '        return abs(int(said) - int(held[1])) <= 1'),
    ('A6 approximate-strict', PR, '        return abs(int(said) - int(held[1])) <= (0 if exact else 1)', '        return abs(int(said) - int(held[1])) <= 0'),
    ('A7 note-on-agreement', PR, '        if not held or self._ages_agree(said, held):\n            return ""', '        if not held:\n            return ""'),
    ('A8 two-numbers-judged', PR, '    if len(nums) == 1 and 0 < int(nums[0]) <= 130:', '    if nums and 0 < int(nums[0]) <= 130:'),
    ('A9 implausible-age', PR, '        n = int(m.group(1))\n        if 0 < n <= 130:', '        n = int(m.group(1))\n        if 0 < n:'),
    ('A10c at-heart-and-in', PR, '(?![\\w-])(?!\\s+(?:at\\s+heart|in\\b))", re.IGNORECASE | re.MULTILINE)', '(?![\\w-])", re.IGNORECASE | re.MULTILINE)'),
    ('A10 question-is-a-statement', PR, '        if "?" in re.split(r"[.!\\n]", text[m.end():])[0]:', '        if False:'),
    ('A10b fiction-is-a-statement', PR, '    if _NOT_ABOUT_THE_WRITER_RE.search(text):\n        return None', '    if False:\n        return None'),
    ('B20 every-row-is-a-render', RB, '            if image_ids is not None and str(t.get("tool_call_id") or "") not in image_ids:\n                continue', '            if False:\n                continue'),
    ('B21 call-not-noted', AG, '                            _rbud.note_image_call(_rb_rid, tool.get("id"))', '                            pass'),
    ('B22 unbounded-memo', RB, '        while len(_calls) > _MAX_REQUESTS:\n            _calls.popitem(last=False)', '        pass'),
    ('B23 ids-shared-across-requests', RB, '        return set(_calls.get(rid) or ())', '        return set().union(*_calls.values()) if _calls else set()'),
    ('A10d old-fashioned', PR, '(?![\\w-])(?!\\s+(?:at', '(?!\\w)(?!\\s+(?:at'),
    ('A11 member-gets-note', AG, '                if last_user_content and should_fetch_memory and not requester_is_member():\n                    try:\n                        _pm_age', '                if last_user_content and should_fetch_memory:\n                    try:\n                        _pm_age'),
    ('A12 note-not-added', AG, '                            fetched_context = (fetched_context or "") + "\\n\\n" + _age_note + "\\n"', '                            pass'),
    ('A13 other-birth-key', PR, 'BIRTH_KEYS = ("birthdate", "birthday", "dob", "date_of_birth")', 'BIRTH_KEYS = ("birthday", "dob", "date_of_birth")'),
    ('A14 dedup-kept-on-refusal', BU, '            self._publish_lru.pop(sig, None)\n        elif', '            pass\n        elif'),
    ('A15 dedup-kept-on-unchanged', BU, '            self._publish_lru.pop(sig, None)            # nothing was written either', '            pass            # nothing was written either'),
    ('A16 unchanged-is-ok', BU, '                                      else f"unchanged: {_msg}" if isinstance(_msg, str)\n                                      and _msg.startswith("Unchanged:") else "ok")', '                                      else "ok")'),
    ('A17 conflict-is-a-failure', ME, '        if _pleg0.startswith("error: Error: CONFLICT"):', '        if False:'),
    ('A18 direct-conflict-is-a-failure', ME, '    if isinstance(msg, str) and msg.startswith("Error: CONFLICT"):', '    if False:'),
    ('A19 direct-unchanged-is-success', ME, '    if isinstance(msg, str) and msg.startswith("Unchanged:"):', '    if False:'),
    ('A20 bus-unchanged-is-success', ME, '        if isinstance(_pleg, str) and _pleg.startswith("unchanged: "):', '        if False:'),
    # 6 — slack
    ('S1 hint-every-time', SL, '    mark[1] = True\n    return True', '    return True'),
    ('S2 anyone-in-thread', SL, '    mark = row.get(str(user)) if row else None', '    mark = next(iter(row.values()), None) if row else None'),
    ('S3 mention-also-hinted', SL, '    if any(tok in text for tok in ("<@", "&lt;@", "<!", "&lt;!")):\n        return False', '    if False:\n        return False'),
    ('S3b here-hinted', SL, '    if any(tok in text for tok in ("<@", "&lt;@", "<!", "&lt;!")):', '    if any(tok in text for tok in ("<@", "&lt;@")):'),
    ('S3c label-form-hinted', SL, '    if any(tok in text for tok in ("<@", "&lt;@", "<!", "&lt;!")):', '    if any(tok in text for tok in ("<@", "<!")):'),
    ('S5 edits-hinted', SL, '    if event.get("subtype") not in (None, "thread_broadcast", "file_share"):\n        return False', '    if False:\n        return False'),
    ('S6 upload-not-hinted', SL, '    if event.get("subtype") not in (None, "thread_broadcast", "file_share"):', '    if event.get("subtype") not in (None, "thread_broadcast"):'),
    ('S6b broadcast-not-hinted', SL, '    if event.get("subtype") not in (None, "thread_broadcast", "file_share"):', '    if event.get("subtype") not in (None, "file_share"):'),
    ('S7 maintenance-hinted', SL, '    if maintenance_text():\n        return False\n    mark[1] = True', '    mark[1] = True'),
    ('S8 gate-skipped', SL, '    if not is_authorized_message({**event, "subtype": None}, OWNER_ID, OPEN_CHANNEL):\n        return False', '    if False:\n        return False'),
    ('S9 never-armed', SL, '    note_answered_thread(event.get("channel"), thread_ts, event.get("user"))\n', '    pass\n'),
    ('S10 sent-to-agent', SL, '                logger.warning("thread hint failed: %s", exc)\n        return', '                logger.warning("thread hint failed: %s", exc)'),
    ('S11 unbounded', SL, '    while len(_ANSWERED_THREADS) > _ANSWERED_THREADS_MAX:\n        _ANSWERED_THREADS.popitem(last=False)', '    pass'),
    ('S12 dm-thread-armed', SL, '    if not (channel and thread_ts and user) or not _is_open_surface(channel):\n        return\n    key', '    if not (channel and thread_ts and user):\n        return\n    key'),
    ('S13 no-window', SL, '    if not mark or mark[1] or time.time() - mark[0] > THREAD_HINT_WINDOW_S:', '    if not mark or mark[1]:'),
    ('S14 failed-post-spends', SL, '                thread_hint_failed(event)\n', '                pass\n'),
    ('S15 first-message-hinted', SL, '    if thread_ts == event.get("ts"):\n        return False', '    if False:\n        return False'),
    # 8 — step line
    ('P1 digest-off', PG, '        digest = (_search_digest(raw[:20000])\n', '        digest = (""\n'),
    ('P2b action-key-misses', PG, 'if str(c.get("tool") or "").split(".", 1)[0] in _SEARCH_LIST_TOOLS else "")', 'if str(c.get("tool") or "") in _SEARCH_LIST_TOOLS else "")'),
    ('P2 digest-for-any-tool', PG, 'if str(c.get("tool") or "").split(".", 1)[0] in _SEARCH_LIST_TOOLS else "")', 'if True else "")'),
    ('P4 titles-counted-short', PG, '            + f"{len(found)} search result(s) listed. Their titles: "', '            + f"{len(titles)} search result(s) listed. Their titles: "'),
    ('P5 own-negative', PG, '". (Titles only: what was found to read. The answer is in the pages.)")', '". (Titles only, not the answer.)")'),
    ('P6 page-headings-counted', PG, '    found = list(_RESULT_TITLE_RE.finditer(listing))', '    found = list(_RESULT_TITLE_RE.finditer(result))'),
    ('P7 title-cut-before-redaction', PG, '    titles = [_clip(_redact(" ".join(m.group(1).split())), _DIGEST_TITLE_CHARS) for m in found[:_DIGEST_TITLES]]', '    titles = [_redact(_clip(" ".join(m.group(1).split()), _DIGEST_TITLE_CHARS)) for m in found[:_DIGEST_TITLES]]'),
    ('P8 note-dropped', PG, '_clip(_redact(note), _DIGEST_NOTE_CHARS)} " if note else "")', '_clip(_redact(note), _DIGEST_NOTE_CHARS)} " if False else "")'),
    ('P9 note-not-redacted', PG, '_clip(_redact(note), _DIGEST_NOTE_CHARS)} " if note else "")', '_clip(note, _DIGEST_NOTE_CHARS)} " if note else "")'),
    ('P10 pages-not-said', PG, 'of the pages and returned their text" if opened else "")', 'of the pages and returned their text" if False else "")'),
    ('P11 section-mid-line', PG, '    cut = re.search(r"(?m)^" + re.escape(_PAGES_SECTION), result)', '    cut = re.search(re.escape(_PAGES_SECTION), result)'),
    ('P12 five-titles', PG, '_DIGEST_TITLES = 4', '_DIGEST_TITLES = 5'),
]
# (S4 "a bot's reply is hinted" and S16 "a private channel's reply is hinted" were dropped as EQUIVALENT: the
#  authorisation gate refuses a bot, and nothing arms a thread outside a C… channel, so neither check in
#  `thread_hint_due` can be observed alone; both are kept as the function's own statement of its rule.
#  P3 went with the cut it mutated: the digest is bounded by its parts.)
FORCE: dict = {lab: ["tests/test_4vs_log_review_fixes.py"] for lab in (
    "S9 never-armed", "A10c at-heart-and-in", "A10d old-fashioned", "A10 question-is-a-statement",
    "A10b fiction-is-a-statement", "N3c recovery-window", "B5 scene-text-read", "B20 every-row-is-a-render", "B21 call-not-noted",
    "B22 unbounded-memo", "B23 ids-shared-across-requests")}
# the no-op control over every covering test (1264) timed out beside five other trees: it runs the pin files
ONLY: dict = {"CONTROL no-op": None}
PINS = [
    "tests/test_4vs_log_review_fixes.py", "tests/test_blind_regeneration_guard.py",
    "tests/test_client_deadline_report_2026_09_21.py", "tests/test_4nv_log_lines.py", "tests/test_4uy_progress.py",
    "tests/test_slack_bot_maintenance.py", "tests/test_slack_bot_owner_lock.py", "tests/test_4sy_health_internals.py",
]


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
            return list(PINS), f"all {len(PINS)} pin files"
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
