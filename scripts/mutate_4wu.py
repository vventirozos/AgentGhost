#!/usr/bin/env python3
r"""§4WU battery — self-knowledge: the deploy record (torn line, lock, lost log, cut snapshot, one read),
the readers (this start's record only, the switch), the changelog ids, the timeline, the manual caps,
the tool's declared outcomes and the turn loop / corpus readers of them. A no-op control must SURVIVE,
a known-bad control must DIE.
      python3 scripts/mutate_4wu.py [-jN] [all|rerun K1 …|check]
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SK = "src/ghost_agent/core/self_knowledge.py"
IN = "src/ghost_agent/tools/introspect.py"
AG = "src/ghost_agent/core/agent.py"
FS = "src/ghost_agent/tools/file_system.py"
OH = "src/ghost_agent/distill/outcome_heuristics.py"
PA = "src/ghost_agent/core/project_advancer.py"
PT = "src/ghost_agent/core/project_turns.py"
RL = "src/ghost_agent/core/reply_language.py"
LB = "src/ghost_agent/tools/labs.py"
HI = "src/ghost_agent/tools/health_internals.py"

MUT = [
    ("CONTROL no-op", SK, "_BUILD_DIR_GRACE_S = 600.0", "_BUILD_DIR_GRACE_S = 600.0  # no-op"),
    ("CONTROL known-bad", SK, 'if cur.get("boot") != BOOT_ID:', "if True:"),
    # ── recording ────────────────────────────────────────────────────────────
    ("R1 torn-line-joined", SK, 'lead = "" if fh.read(1) == b"\\n" else "\\n"', 'lead = ""'),
    ("R2 no-flock", SK, "fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)", "pass"),
    ("R3 young-build-pruned", SK, "if now_ts - d.stat().st_mtime < _BUILD_DIR_GRACE_S:", "if False:"),
    ("R4 dead-build-kept", SK, "        if d.name.startswith(\".build-\"):\n            try:",
     "        if d.name.startswith(\".build-\"):\n            continue\n            try:"),
    ("R5 cut-snapshot-kept", SK, "if (final / MANUAL_FILE).is_file():", "if final.is_dir():"),
    ("R6 lost-log-is-first", SK, "modified\": []}\n            if prev.get(\"version\"):",
     "modified\": []}\n            if False:"),
    ("R7 restart-no-diff", SK, 'if prev.get("version") != version and known_files:', "if False:"),
    ("R8 restart-line-silent", SK, "    if row.get(\"restarted\"):\n        head +=", "    if False:\n        head +="),
    ("R9 two-reads", SK, "files = {rel: _sha(data) for rel, data in code.items()}", "files = hash_code(root)"),
    ("R10 diff-vs-lost-list", SK, '                row["files_unknown"] = True', "                pass"),
    ("R11 version-vs-current", SK, '        last = rows[-1]["version"] if rows else None',
     '        last = (prev.get("version") or rows[-1]["version"]) if rows else None'),
    # ── readers ──────────────────────────────────────────────────────────────
    ("B1 any-boot-served", SK, 'if cur.get("boot") != BOOT_ID:', 'if not cur.get("boot"):'),
    ("B2 switch-ignored", SK, "    if not enabled():\n        raise NotReady(f\"switched off",
     "    if False:\n        raise NotReady(f\"switched off"),
    ("Q1 query-named-files-only", SK,
     '" ".join((r.get("modified") or []) + (r.get("added") or [])\n'
     '                                            + (r.get("removed") or []))',
     '" ".join(r.get("removed") or [])'),
    ("P1 package-prefix-dead", SK,
     '    for prefix in ("src/ghost_agent/", "ghost_agent/", "ghost_agent."):\n        key = key.removeprefix(prefix)',
     "    pass"),
    ("P2 package-uncapped", SK, "        text = \"\\n\".join(out)\n        if len(text) > MANUAL_SECTION_MAX_CHARS:",
     "        text = \"\\n\".join(out)\n        if False:"),
    ("P3 overview-uncapped", SK, "    max_chars = MANUAL_OVERVIEW_MAX_CHARS if max_chars is None else max_chars", "    pass"),
    ("H1 bad-hours-silent", SK, 'hours_note = f"; hours={_clip(repr(hours), 40)} ignored (it must be a positive number)"', 'hours_note = ""'),
    ("H2 header-uncapped", SK, 'f"; last {hours_used:g} hours"', 'f"; last {float(hours):g} hours"'),
    ("U1 unreadable-silent", SK, "            unreadable += 1\n            continue", "            continue"),
    # ── the tool ─────────────────────────────────────────────────────────────
    ("I1 undeclared-text", IN, "        return ToolOutcome.ok(text, world_changed=False)", "        return text"),
    ("I2 miss-is-ok", IN,
     '        return ToolOutcome.failed(str(e), world_changed=False, reason_code="self_knowledge_miss")',
     "        return ToolOutcome.ok(str(e), world_changed=False)"),
    ("I3 not-ready-is-ok", IN,
     "        return ToolOutcome.failed(SELF_KNOWLEDGE_NOT_READY.format(why=str(e)), world_changed=False,\n"
     '                                  reason_code="self_knowledge_not_ready")',
     "        return ToolOutcome.ok(SELF_KNOWLEDGE_NOT_READY.format(why=str(e)), world_changed=False)"),
    # ── turn loop / corpus ───────────────────────────────────────────────────
    ("T1 introspect-not-content", OH, '"news_headlines",\n                            "introspect"})',
     '"news_headlines"})'),
    ("T2 unresolved-by-text", OH,
     '    if _st is not None and getattr(result, "declared", False):\n        return False\n    _t = str(result or "")',
     '    _t = str(result or "")'),
    ("T3 code-read-is-self-report", AG, "in _SELF_REPORT_TOOLS and not _reads_own_code(lt):", "in _SELF_REPORT_TOOLS:"),
    ("T4 any-introspect-reads-code", AG,
     '                and str(args.get("action") or "").strip().lower() in SELF_KNOWLEDGE_ACTIONS)',
     "                )"),
    ("T5 loop-unresolved-by-text", AG, 'or is_unres(outcome if getattr(outcome, "declared", False) else str_res))',
     "or is_unres(str_res))"),
    # ── self-analysis prompt ─────────────────────────────────────────────────
    ("A1 manual-uncapped-in-prompt", PA, "_sk.manual_overview(system_dir, max_chars=_sk.PROMPT_MANUAL_MAX_CHARS)",
     "_sk.manual_overview(system_dir, max_chars=10 ** 9)"),
    # ── review r2 ────────────────────────────────────────────────────────────
    ("M1 dup-ids-from-top", SK, "    for e in reversed(entries):\n        base, n", "    for e in entries:\n        base, n"),
    ("M1b dup-ids-collide", SK, "        while e[\"id\"] in used:", "        while e[\"id\"] in used and n < 2:"),
    ("M2 changes-uncapped", SK, "        if n_shown and used + 2 + len(it[2]) > budget:", "        if False:"),
    ("M3 body-uncut", SK, "        if len(body) > CHANGES_BODY_MAX_CHARS:", "        if False:"),
    ("M4 echo-unclipped", SK, '    return t if len(t) <= n else t[:n] + "…"', "    return t"),
    ("N1 restart-all-baseline", SK, '                if _old_ids is not None:\n                    row["baseline"]',
     '                if False:\n                    row["baseline"]'),
    ("N2 no-fsync", SK, "        os.fsync(fh.fileno())     # before current.json", "        pass  # before current.json"),
    ("N7 hours-on-clamped-time", SK, "            d = _key_dt(it[4])\n            if d is not None and len(it[4]) == 10:",
     "            d = _key_dt(it[0])\n            if d is not None and len(it[0]) == 10:"),
    ("N8 pending-at-now", SK, "            when, own = _pending_key, _now_iso", "            when, own = _now_iso, _now_iso"),
    ("N9 cap-without-trailer", SK, "    budget = CHANGES_MAX_CHARS - 120", "    budget = CHANGES_MAX_CHARS"),
    ("N3b recovery-back", SK, "        prev_files = prev.get(\"files\")",
     "        if rows and prev.get(\"version\") and prev.get(\"version\") != last:\n            _append_row(store / DEPLOYS_FILE, dict(rows[0], version=prev[\"version\"], parent=last)); rows = read_deploys(system_dir); last = prev[\"version\"]\n        prev_files = prev.get(\"files\")"),
    ("N10 no-cut-mark", SK, "        out.append(it[2] if len(it[2]) <= room else it[2][:max(0, room - 8)].rstrip() + \" … (cut)\")",
     "        out.append(it[2][:room])"),
    ("P5a same-version-note-arrives", SK, '                                    if prev.get("version") != version else [])', '                                    if True else [])'),
    ("P5b boot-line-zero-files", SK, '    if summary.get("files_unknown"):\n        return (f"version {v}', '    if False:\n        return (f"version {v}'),
    ("P5c stale-tmp-kept", SK, "                stale.unlink()", "                pass"),
    ("P5d prune-in-place", SK, "            if trash != d:\n                os.rename(d, trash)", "            if False:\n                os.rename(d, trash)"),
    ("Q2 path-query-ignored", SK, "            if line is None:\n                start = max(1, hits[0] - READ_QUERY_CONTEXT)", "            if False:\n                start = max(1, hits[0] - READ_QUERY_CONTEXT)"),
    ("Q3 tool-drops-query", IN, "_sk.read_code, system_dir, path, line, limit, query)", "_sk.read_code, system_dir, path, line, limit)"),
    ("Q4 query-overrides-line", SK, "            if line is None:\n                start = max(1, hits[0] - READ_QUERY_CONTEXT)", "            if True:\n                start = max(1, hits[0] - READ_QUERY_CONTEXT)"),
    ("Q5 package-path-miss", SK, "            out = _list_dir(snap, cur, d, files)", "            out = ''"),
    ("Q6 dir-any-name", SK, "    if s and not any(f.startswith(s + \"/\") for f in files):", "    if False:"),
    ("Q7 marker-in-code-counts", OH, "    return _ATTEMPT_ABORTED_RE.search(_CODE_SPAN_RE.sub(\" \", text))", "    return _ATTEMPT_ABORTED_RE.search(text)"),
    ("Q8 own-path-any", SK, "        return rel if p.is_file() and not p.is_symlink() else None", "        return rel"),
    ("Q9 own-hint-off", FS, "        if _own:\n            own_hint", "        if False:\n            own_hint"),
    ("Q10 basename-before-dir", SK, "        if d and _norm_path(path) not in files:", "        if d and resolve_path(snap, path)[0] is None:"),
    ("Q11 cap-no-room", SK, "        if used + len(row) + 1 > READ_MAX_CHARS - 80:", "        if used + len(row) + 1 > READ_MAX_CHARS:"),
    ("Q12 own-any-relative", SK, "    if not (s.startswith((\"src/ghost_agent/\", \"ghost_agent/\"))", "    if False and not (s.startswith((\"src/ghost_agent/\", \"ghost_agent/\"))"),
    ("X1 no-answered-set", OH, '    "self_knowledge_miss",\n})', '})'),
    ("X2 any-status", OH, 'and str(getattr(getattr(result, "status", None), "value", "")) in ("rejected", "failed"))', ')'),
    ("X3 undeclared-counts", OH, 'return (bool(getattr(result, "declared", True))', 'return (True'),
    ("X4 refusal-ignored", OH, "            if is_answered_refusal(c):\n                code = code or", "            if False:\n                code = code or"),
    ("X5 wall-hides-failure", OH, "                return \"\"\n            break\n        return code", "                continue\n            break\n        return code"),
    ("X6 no-shape-exception", AG, "        if code and unacknowledged_total_failure(tools=tools", "        if False and unacknowledged_total_failure(tools=tools"),
    ("X7 rule-ignored", AG, "    return not _turn_refusal(execution_failure_count, last_was_failure, tools, final, request)", "    return True"),
    ("X8 quoted-upstream", PT, "    return UPSTREAM_ABORT_MARKER in abort_markers_in(text) and", "    return UPSTREAM_ABORT_MARKER in text and"),
    ("X9 quoted-language", RL, "        if abort_marker_in(str(reply or \"\")) is not None or system_authored_reply(reply):", "        if \"[ATTEMPT_ABORTED_\" in str(reply or \"\") or system_authored_reply(reply):"),
    ("X10 markers-whole-text", OH, '    return frozenset(_ATTEMPT_ABORTED_RE.findall(_CODE_SPAN_RE.sub(" ", text)))', '    return frozenset(_ATTEMPT_ABORTED_RE.findall(text))'),
    ("X11 no-strike-gate", AG, "    if not (execution_failure_count and execution_failure_count > 0 and last_was_failure):\n        return \"\"", "    if not last_was_failure:\n        return \"\""),
    ("X12 label-ok", AG, '            return f"refused ({refused})"', '            return "ok"'),
    ("X13 label-over-terminal", AG, "        if refused and not exec_terminal:", "        if refused:"),
    ("X14 emitter-no-refused", AG, '            _refused = "" if exec_terminal else str(refused or "")', '            _refused = ""'),
    ("X20 census-catch", "src/ghost_agent/core/failure_census.py", 'NOT_A_CATCH = frozenset({"ended_refused"})', 'NOT_A_CATCH = frozenset()'),
    ("X21 tag-on-passed", AG, "        if refused and traj.outcome == Outcome.UNKNOWN.value:", "        if refused:"),
    ("X15 ring-no-refused", AG, '                        "refused": _refused,\n', ''),
    ("X16 row-no-tag", AG, '            traj.extra["refused"] = str(refused)', '            pass'),
    ("X17 record-no-refused", AG, "                refused=_turn_refused,\n", "                refused='',\n"),
    ("X18 census-no-column", "src/ghost_agent/core/failure_census.py", '    out["ended_refused"] = bool((traj.get("extra") or {}).get("refused"))', '    out["ended_refused"] = False'),
    ("Y1 no-host-id-gate", LB, "        if not host_id:\n            return res\n        t_asked", "        t_asked"),
    ("Y2 other-host-closed", LB, '\n                                   or r.get("host_id") != host_id)]', ')]'),
    ("Y15 no-host-closed", LB, '                                   or r.get("host_id") != host_id)]', '                                   or (r.get("host_id") and r["host_id"] != host_id))]'),
    ("Y16 maintenance-unbounded", "src/ghost_agent/core/dream.py", "            await _lwait(reconcile_inventory(self.context), 120.0)", "            await reconcile_inventory(self.context)"),
    ("Y3 leftovers-closed", LB, ' >= t_asked or r.get("leftovers")', ' >= t_asked'),
    ("Y4 listed-closed", LB, 'if not (r["lab_id"] in listed or float(r["created_at"]) >= t_asked', 'if not (float(r["created_at"]) >= t_asked'),
    ("Y11 new-row-closed", LB, ' or float(r["created_at"]) >= t_asked', ''),
    ("Y5 bad-listing-trusted", LB, '        if st != 200 or not isinstance(body, dict) or not isinstance(body.get("labs"), list):\n            return res', '        if not isinstance(body, dict) or not isinstance(body.get("labs"), list):\n            return res'),
    ("Y12 no-maintenance", "src/ghost_agent/core/dream.py", "            await _lwait(reconcile_inventory(self.context), 120.0)", "            pass"),
    ("Y13 health-repairs", HI, "        from .labs import unlisted_records\n", "        from .labs import reconcile_inventory as unlisted_records\n"),
    ("Y17 health-asks-health", HI, "unlisted_records(context, known_host_ok=True)", "unlisted_records(context)"),
    ("Y18 reconcile-uses-kept", LB, '(_LAST_HOST_ID.get("id") if known_host_ok else "")', '_LAST_HOST_ID.get("id")'),
    ("Y6 retired-by-asking", LB, '            (res["retired"] if after.get("destroyed_at") else res["still_open"]).append(r["lab_id"])', '            res["retired"].append(r["lab_id"])'),
    ("Y7 no-boot-pass", LB, "            await reconcile_inventory(context)          # §4WY", "            pass          # §4WY"),
    ("Y8 health-records-only", HI, '        if rec.get("asked"):\n            text = f"labs configured', '        if False:\n            text = f"labs configured'),
    ("Y14 no-stale-count", HI, "            if stale:\n", "            if False:\n"),
    ("Y9 no-unchecked", HI, '        out.unchecked.append("the labs host (no usable answer; the lab count is from my records)")\n', ''),
    ("Y10 owner-scoped-list", LB, '        st, body = await _call(context, "GET", "/v1/labs", origin=origin, timeout=20)', '        st, body = await _call(context, "GET", "/v1/labs", origin=origin, timeout=20, params={"owner": "x"})'),
    ("N4 clock-order-by-time", SK, "        if _p is not None and (_d is None or _d <= _p):", "        if False:"),
    ("N5 query-reads-label", SK, "        items.append((str(when), 0, text, f\"{e['date']} {e['title']}\\n{e['body']}\", own))",
     "        items.append((str(when), 0, text, text, own))"),
    ("N6 file-at-snapshot-path", SK, "    elif final.exists() or final.is_symlink():\n        final.unlink()", "    pass"),
    ("G1 public-self-analysis", PA, '        if reply_is_public() or requester_is_member():\n            return ""',
     '        if False:\n            return ""'),
    ("G2 refused-read-waits", AG, '        return (getattr(content, "status", None) is OutcomeStatus.OK and isinstance(args, dict)',
     "        return (isinstance(args, dict)"),
]

FORCE: dict = {}
#: the concurrency pin runs the record in subprocesses, which coverage does not map
ONLY: dict = {"R2 no-flock": ["tests/test_4wu_self_knowledge.py"],
              # an AST pin reads the source; coverage cannot pick it
              "X7 rule-ignored": ["tests/test_4wx_answered_refusal.py"],
              "X17 record-no-refused": ["tests/test_4wx_answered_refusal.py"],
              # X20: a module constant, which coverage cannot pick
              "X20 census-catch": ["tests/test_4wx_answered_refusal.py"],
              "Y12 no-maintenance": ["tests/test_4wy_lab_records.py"],
              "Y16 maintenance-unbounded": ["tests/test_4wy_lab_records.py"]}
PINS = ["tests/test_4wy_lab_records.py", "tests/test_4wx_answered_refusal.py", "tests/test_spawn_bg.py", "tests/test_4wu_self_knowledge.py", "tests/test_4ud_mood.py", "tests/test_4tb_set_mood.py",
        "tests/test_4tc_set_mood.py", "tests/test_4tc_tone_line.py"]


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
