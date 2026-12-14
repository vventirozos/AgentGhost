#!/usr/bin/env python3
"""§4XO battery — the live 3D-Minecraft autoadvance fixes (2026-12-12): module pages probed through a running
service (`_execute_web_artifact`), the "no page loads it" note (`_scripts_no_page_loads`), module imports in the
claim ledger (`code_claims._credit_served_scripts`), loaded test pages exercised (`task_state.untested_pages`),
the verifier's task-turn skip line, the log mask's names (`progress._mask_figure`), a whole navigate preview
counts as a read (`_browser_loaded_but_never_extracted` / `_whole_preview`).

Coverage-selected and parallel (scripts/battery_cov.py): each mutant runs only the tests that execute its anchor,
in its own tree copy OUTSIDE the repo — the real src/ is never mutated. A no-op control must SURVIVE, a known-bad
control must DIE; every anchor must match exactly once.    python3 scripts/mutate_4xo.py [-jN] [all | rerun M1 …]
"""
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AG = "src/ghost_agent/core/agent.py"
CC = "src/ghost_agent/core/code_claims.py"
TS = "src/ghost_agent/core/task_state.py"
PG = "src/ghost_agent/core/progress.py"
EX = "src/ghost_agent/tools/execute.py"
PT = "src/ghost_agent/core/project_turns.py"
RG = "src/ghost_agent/tools/registry.py"
MN = "src/ghost_agent/main.py"
LB = "src/ghost_agent/tools/labs.py"

MUT = [
    ("CONTROL no-op", AG, "#: §4XO-1: a page that runs ES modules", "#: §4XO-1 (no-op): a page that runs ES modules"),
    ("CONTROL known-bad", PG, '        return m.group(0)\n    return "#"', '        return m.group(0)\n    return m.group(0)'),
    # 1. module pages through a running service
    ("A1 modular-off", AG, "                _modular = bool(_MODULE_PAGE_RE.search(_head))", "                _modular = False"),
    ("A2 fetch-only", AG, "                if _fetchy or _modular:", "                if _fetchy:"),
    ("A3 unserved-module-skipped", AG, "                    if _surl is None and not _fetchy:\n                        continue",
     "                    if False:\n                        continue"),
    ("A4 no-importmap", AG, "(?:module|importmap)\\b\", re.I)", "(?:module)\\b\", re.I)"),
    ("A5 case", AG, "(?:module|importmap)\\b\", re.I)", "(?:module|importmap)\\b\")"),
    ("A6 quoted-only", AG, "\\btype\\s*=\\s*[\\\"']?(?:module|importmap)", "\\btype\\s*=\\s*[\\\"'](?:module|importmap)"),
    # 2. the "that load did not run it" line (the probe always runs)
    ("B1 line-unwired", AG, "            return _pc.note_for(res, wrote_html, keys) + _unrun", "            return _pc.note_for(res, wrote_html, keys)"),
    ("E1 leaf", AG, '                        if _lbl in ("ptask", "leaf") else "an isolated or test run")',
     '                        if _lbl == "ptask" else "an isolated or test run")'),
    # 7. a whole navigate preview gets its own (truthful) steer on the tools-kept ladder
    ("G1 whole-unread", AG, "            return str(args.get(\"url\") or \"\").strip() if _whole_preview(", "            return \"\" if _whole_preview("),
    ("G7 lowered-url", AG, "                            f\"url={_whole_nav!r}, actions=", "                            f\"url='{_atarget}', actions="),
    ("G2 cut-is-whole", AG, "    return bool(m) and not m.group(1)", "    return bool(m)"),
    ("G3 any-length-line", AG, 'r"^LENGTH: \\d+( \\(truncated\\))?\\n--- PAGE TEXT \\(capped preview\\) ---$"',
     'r"LENGTH: \\d+( \\(truncated\\))?"'),
    ("G4 first-load", AG, "    for r in reversed(list(tools_run or [])):\n        if not isinstance(r, dict) or r.get(\"_synthetic\")",
     "    for r in list(tools_run or []):\n        if not isinstance(r, dict) or r.get(\"_synthetic\")"),
    ("G5 other-url", AG, "        if str(args.get(\"url\") or \"\").strip().lower()[:200] != tgt:\n            continue\n        if str(args.get(\"operation\")",
     "        if False:\n            continue\n        if str(args.get(\"operation\")"),
    ("G6 steer-unwired", AG, "                        _whole_nav = _last_load_was_whole(tools_run_this_turn, _atarget)",
     "                        _whole_nav = False"),
    # 3. module imports in the claim ledger
    ("C1 inline-modules", CC, "            refs += [(rel, pdir) for body in _INLINE_MODULE_RE.findall(ptext) for rel in _IMPORT_REL_RE.findall(_code_only(body))]\n", ""),
    ("C2 no-follow", CC, "                    nxt += [(rel, sdir) for rel in _IMPORT_REL_RE.findall(_code_only(texts.get(key)))]",
     "                    pass"),
    ("C3 depth-1", CC, "_IMPORT_DEPTH = 5", "_IMPORT_DEPTH = 1"),
    ("C4 texts-unread", CC, "                    key = next((k for k in texts if isinstance(k, str) and isinstance(texts.get(k), str)",
     "                    key = next((k for k in () if isinstance(k, str) and isinstance(texts.get(k), str)"),
    ("C5 disk-unread", CC, "                        found = _host_pages(want, led, texts, served)", "                        found = []"),
    ("C6 any-inline", CC, "\\btype\\s*=\\s*[\"']?module(?=[\"'\\s>])[^>]*>(.*?)</script>", "[^>]*>(.*?)</script>"),
    ("C7 shim-is-module", CC, "module(?=[\"'\\s>])", "module\\b"),
    ("C8 no-reexport", CC, '    r"""|export[ \\t]{0,40}[\\w$*{}][\\w$*{}\\s,]{0,2000}?[ \\t\\n]{0,40}from[ \\t]{0,40})"""\n', '    r""")"""\n'),
    ("C16 anywhere", CC, '    r"""^[ \\t]{0,200}(?:import', '    r"""(?:import'),
    ("C17 html-comments-kept", CC, '            ptext = _HTML_COMMENT_RE.sub("", str(texts.get(pk) or ""))', '            ptext = str(texts.get(pk) or "")'),
    ("C9 sdir-page", CC, "                    sdir = key.rsplit(\"/\", 1)[0] if \"/\" in key else \"\"", "                    sdir = pdir"),
    # C10 is EQUIVALENT (round 1): a later write replaces the record, so write_idx > i never holds here
    ("C10 late-write", CC, "                        if rec[\"write_idx\"] > i or not k.endswith(_SCRIPT_EXTS):\n                            continue\n                        if k == want or (not exact and k.endswith(\"/\" + want)):\n                            rec[\"run_idx\"], rec[\"run_ok\"] = i, True\n                    # follow",
     "                        if not k.endswith(_SCRIPT_EXTS):\n                            continue\n                        if k == want or (not exact and k.endswith(\"/\" + want)):\n                            rec[\"run_idx\"], rec[\"run_ok\"] = i, True\n                    # follow"),
    # 4. loaded test pages are exercised
    ("D1 test-pages-off", TS, "                    if uses or (is_test_path(p) and _url_names_page(url, p)):", "                    if uses:"),
    ("D2 any-page", TS, "                    if uses or (is_test_path(p) and _url_names_page(url, p)):", "                    if True:"),
    # 6. the log mask's names (an allow-list)
    ("F1 any-length", PG, '    if (re.fullmatch(r"\\d{1,4}", m.group(0)) and', '    if (True and'),
    ("F2 three-digits", PG, 're.fullmatch(r"\\d{1,4}", m.group(0))', 're.fullmatch(r"\\d{1,3}", m.group(0))'),
    ("F3 letter-before", PG, " and not (m.start() and text[m.start() - 1].isalnum())", ""),
    ("F4 any-tail", PG, "            and _NAME_TAIL_RE.match(text, m.start())):", "            ):"),
    ("F9 any-video", PG, "(?:240|360|480|576|720|1080|1440|2160|4320)[pi]", "\\d{3,4}[pi]"),
    ("F10 long-ordinal", PG, '    r"|\\d?(?:1st', '    r"|\\d*(?:1st'),
    ("F5 no-dims", PG, '    r"(?:[1-4]D|', '    r"(?:'),
    ("F6 tail-end", PG, "1[123]th)(?![A-Za-z0-9])\")", "1[123]th)\")"),
    ("F7 any-D", PG, "(?:[1-4]D|", "(?:\\d+D|"),
    ("F8 sizes", PG, "|\\d+(?:[KMGT]i?B|[kKMG]?Hz|fps|px|ms)", ""),
    ("C11 line-comments-kept", CC, '        elif t.startswith("//", i):\n            j = t.find("\\n", i)\n            i = n if j < 0 else j\n', ""),
    ("C12 block-comments-kept", CC, '        elif t.startswith("/*", i):\n            j = t.find("*/", i + 2)\n            out.append(" ")\n            i = n if j < 0 else j + 2\n', ""),
    ("C13 strings-unknown", CC, '        if c in "\\"\'`":\n            j = i + 1', '        if False:\n            j = i + 1'),
    ("C14 template-kept", CC, 'out.append(t[i:j + 1] if c != "`" else', 'out.append(t[i:j + 1] if True else'),
    ("C15 escape", CC, '                if t[j] == "\\\\":\n                    j += 1', '                if False:\n                    j += 1'),
    ("B2 mix-not-scripts", AG, "    if not scripts or len(scripts) != len(written):\n        return \"\"\n    # (by basename", "    if not scripts:\n        return \"\"\n    # (by basename"),
    ("B3 all-missed", AG, "    missed = sorted({Path(f).name for f in scripts if Path(f).name.casefold() not in keys})", "    missed = sorted({Path(f).name for f in scripts}) if not any(Path(f).name.casefold() in keys for f in scripts) else []"),
    ("B7 no-cjs", AG, '(".js", ".mjs", ".cjs"))]\n    if not scripts or len(scripts) != len(written):', '(".js", ".mjs"))]\n    if not scripts or len(scripts) != len(written):'),
    ("B4 case", AG, "if Path(f).name.casefold() not in keys})", "if Path(f).name not in keys})"),
    ("B5 plural", AG, '    it = "them" if len(missed) > 1 else "it"', '    it = "it"'),
    ("B6 on-throw", AG, '            _unrun = "" if block else _unrun_scripts_note(written, keys, pages)', '            _unrun = _unrun_scripts_note(written, keys, pages)'),
    ("R20 root-index", TS, '                                                          or not path.endswith("/index.html")))', '                                                          or True))'),
    ("R21 short-tail", TS, '    tail_ok = path.endswith(p) or (p.endswith(path) and (path == p or path.count("/") >= 2', '    tail_ok = path.endswith(p) or (p.endswith(path) and (path == p or False'),
    # review rounds 1–3
    ("R17 folder-url", TS, '    if path.endswith("/"):\n        path += "index.html"', '    if False:\n        path += "index.html"'),
    ("R18 encoded", TS, "        path = unquote(urlparse(str(url or \"\")).path)", "        path = urlparse(str(url or \"\")).path"),
    ("F11 3-digit-teens", PG, '[04-9]th)|1[123]th)(?!', '[04-9]th|1[123]th))(?!'),
    ("R16 runner-short-url", "src/ghost_agent/tools/browser_runner.py", '                if "Failed to load resource" not in str(mtext):\n                    u = "/".join(', '                if True:\n                    u = "/".join('),
    ("R5 no-404", AG, '    r"|^\\s*• \\[error\\] (?:https?://(?:127', '    r"|^\\s*• \\[error\\] NEVER(?:https?://(?:127'),
    ("R6 any-host-404", AG, "|(?![\\w.-]+:)(?![\\w-]+(?:\\.[\\w-]+)+(?::\\d+)?/))", "|)"),
    ("R7 404-hint", AG, '    elif any("status of 404" in ln for ln in lines):', '    elif False:'),
    ("R8 any-url-tests", TS, "                    if uses or (is_test_path(p) and _url_names_page(url, p)):", "                    if uses or is_test_path(p):"),
    # R9 basename: removed — the clause was redundant (battery round 1 survivor, equivalent)
    # log re-read (thinking included)
    ("L1 task-turn-never", EX, 'return str(getattr(context, "turn_origin_label", "") or "") in ("ptask", "leaf")', 'return False'),
    ("L2 leaf-not-task", EX, 'in ("ptask", "leaf")', 'in ("ptask",)'),
    ("L3 banner-ignores-task", EX, "    if task_turn:\n        # §4XO (req 79, 23:28): a project task", "    if False:\n        # §4XO (req 79, 23:28): a project task"),
    ("L4 handback-200", PT, "UNCLOSED_HANDBACK_CHARS = 1200", "UNCLOSED_HANDBACK_CHARS = 200"),
    ("L5 dash-tip-off", EX, "        if content:\n            # §4XO (req 79): `filename='-'`", "        if False:\n            # §4XO (req 79): `filename='-'`"),
    ("L6 reach-sentence-gone", RG, "A workspace server you started with the `run` tool (where='workspace') is reachable from this browser", "A server is reachable from this browser"),
    ("L7 tor-get-back", RG, "launch with proxy=os.environ.get('TOR_PROXY', 'socks5://127.0.0.1:9050') (the variable", "launch with proxy=os.environ['TOR_PROXY'] (the variable"),
    ("L8 repair-old-wording", CC, 'f"Actually RUN it now: execute the file or its tests (web code: load the page or test page that "', 'f"Actually RUN it now: execute the file or its tests (a web app: its click check "'),
    # round 2: second log segment + deploy (req e0d3c676)
    ("M1 alert-ignores-job", AG, "    jobs = _open_promoted_jobs(rows)\n    if jobs:", "    jobs = _open_promoted_jobs(rows)\n    if False:"),
    ("M2 task-job-woken", MN, '    return str((entry or {}).get("started_by") or "").startswith(TASK_TURN_RID_PREFIX)', '    return False'),
    ("M4 raw-exit-line", MN, "    code = await _job_exit_reading(entry, sup)\n    return (f\"{entry.get('id')}", "    code = entry.get('exit_code')\n    return (f\"{entry.get('id')}"),
    ("M5 exit-no-fails", MN, "        return _normalise_exit(str(entry.get(\"command\") or \"\"), code, tail, _fails)", "        return _normalise_exit(str(entry.get(\"command\") or \"\"), code, tail, [])"),
    ("M6 handback-head", PT, "            _said = _said_all[:UNCLOSED_HANDBACK_CHARS]", "            _said = head[:UNCLOSED_HANDBACK_CHARS]"),
    ("K1 keep-override-ok", LB, "        _own = _static_site_override(det.get(\"template\"), app)\n        if _own:", "        _own = \"\"\n        if _own:"),
    ("K2 cmd-allowed", LB, '    if str(app.get("cmd") or "").strip():\n        own.append("cmd")', '    if False:\n        own.append("cmd")'),
    ("K3 workdir-allowed", LB, '    if app.get("workdir") not in (None, "") and os.path.normpath', '    if False and os.path.normpath'),
    ("K4 port-allowed", LB, '    if app.get("port") not in (None, "") and _norm_cfg("port", app["port"]) != _STATIC_SITE["port"]:', '    if False:'),
    ("K5 member-allowed", LB, '    if app.get("member") not in (None, "") and str(app["member"]) != _STATIC_SITE["member"]:', '    if False:'),
    ("K6 any-template", LB, '    if str(template or "") != "static-site" or not isinstance(app, dict):', '    if not isinstance(app, dict):'),
    ("D1 deploy-unchecked", LB, "            _other = await _deploy_serves_other(context, origin, lab_id, root, _a2)", "            _other = \"\""),
    ("D2 always-same", LB, "    return not (got.startswith(mine[:min(len(mine), len(got))]) or mine.startswith(got))", "    return False"),
    ("D3 whitespace-kept", LB, '        return _re.sub(r"\\s+", "", t)[:512]', '        return t.strip()[:512]'),
    ("D6 non-200-judged", LB, "        if st != 200 or not isinstance(body, dict) or body.get(\"status\") != 200:\n            return \"\"", "        if not isinstance(body, dict):\n            return \"\""),
    ("K8 rekeep-override-ok", LB, "            _own = _static_site_override(det.get(\"template\"), app)\n            if _own:\n                return bad(_own)\n            change", "            _own = \"\"\n            if _own:\n                return bad(_own)\n            change"),
    ("K7 no-replace", LB, "            _broken = _static_site_broken(det.get(\"template\"), have)\n            if _broken:", "            _broken = _static_site_broken(det.get(\"template\"), have)\n            if False:"),
    ("K13 cmd-only-replaced", LB, "                _fix = await _static_site_cmd_fix(context, origin, have) if _inplace else {}", "                _fix = {}"),
    ("M11 unresolved-closes", AG, '        if st.endswith("rejected") or (st.endswith("unresolved") and rc != "run_exit_unknown"):\n            continue', '        if st.endswith("rejected"):\n            continue'),
    ("M12 alias-ignored", AG, '            got = str(a.get("job_id") or a.get("id") or a.get("job") or a.get("name") or "")', '            got = ""'),
    ("M14 task-silent-off", MN, "            if jid not in _DEFER_LOGGED and not _started_by_task_turn(entry):", "            if jid not in _DEFER_LOGGED:"),
    ("M15 failed-is-ok", MN, '                    ok=_code in (0, None) and str(entry.get("state") or "") == "done")', '                    ok=True)'),
    ("K10 broken-workdir", LB, '    if os.path.normpath("/" + str(have.get("workdir") or "/app").strip("/")) != "/app":', '    if False:'),
    ("K11 broken-cmd", LB, '    if "nginx" not in str(have.get("cmd") or ""):', '    if False:'),
    ("K12 broken-any-template", LB, '    if str(template or "") != "static-site" or not isinstance(have, dict):\n        return ""\n    why', '    if not isinstance(have, dict):\n        return ""\n    why'),
    ("D7 check-any-template", LB, '            if _sd == 200 and isinstance(_dd, dict) and _dd.get("template") == "static-site":', '            if _sd == 200 and isinstance(_dd, dict):'),
    ("M3 skip-unwired", MN, "        if _started_by_task_turn(entry):\n            # §4XO (job-5072f5bb)", "        if False:\n            # §4XO (job-5072f5bb)"),
    ("M7 no-owner-record", MN, "                content=(f\"finished ({entry.get('state')}{f', exit {_code}' if _code is not None else ''}) after \"", "                content=(f\"\""),
    ("M8 task-alert-same", AG, "        if task_turn:\n            return head + (\n                f\"This is a project task's turn", "        if False:\n            return head + (\n                f\"This is a project task's turn"),
    ("M9 collect-ignored", AG, "        if got:\n            open_ = [j for j in open_ if j != got]", "        if False:\n            open_ = [j for j in open_ if j != got]"),
    ("M10 call-args-ignored", AG, '            a = getattr(r.get("content"), "call_args", None)', '            a = None'),
    ("R1 running-never-added", PT, "    RUNNING_TASK_TURNS.add(rid)       # §4XO r9", "    pass       # §4XO r9"),
    ("R2 running-never-dropped", PT, "    finally:\n        RUNNING_TASK_TURNS.discard(rid)", "    finally:\n        pass"),
    ("R3 running-not-asked", MN, "        if _started_by_task_turn(entry) and _task_turn_running(entry):", "        if False:"),
    ("K15 port-not-broken", LB, "    if _norm_cfg(\"port\", have.get(\"port\") or 8080) != _STATIC_SITE[\"port\"]:", "    if False:"),
    ("K16 fix-cmd-only", LB, '    want = {"cmd": tpl["cmd"], "port": _STATIC_SITE["port"], "health": tpl.get("health") or {"http": "/"}}', '    want = {"cmd": tpl["cmd"]}'),
    ("K17 no-try-again", LB, "                if _inplace and _fix is None:", "                if False:"),
    ("K18 deploy-always-replace", LB, "                    _fixable = _br and _static_site_cmd_only(_dd.get(\"app\"))", "                    _fixable = False"),
    ("M16 refused-closes", AG, '        if st.endswith("rejected") or (st.endswith("unresolved")', '        if (st.endswith("unresolved")'),
    ("M17 unknown-exit-open", AG, ' and rc != "run_exit_unknown"):', '):'),
    ("S1 cd-root-flagged", "src/ghost_agent/sandbox/services.py", "                and not _cd_sub)", "                )"),
    ("S2 cd-unresolved", "src/ghost_agent/sandbox/services.py", '                _cd_sub = (_tgt.startswith(_root + "/")', '                _cd_sub = (True'),
    ("S4 second-cd", "src/ghost_agent/sandbox/services.py", '                           and not re.search(r"(?:^|[;&|])\\s*cd\\s", _rest)', '                           and True'),
    ("S3 hint-no-route", "src/ghost_agent/sandbox/services.py", 'f"placeholder, not an address to hand on. " + STATIC_PUBLISH_ROUTE', 'f"placeholder, not an address to hand on. "'),
    ("T1 rules-header-always", "src/ghost_agent/core/agent.py", "            merged, header=(TASK_TURN_RULES_HEADER if _is_task_turn(self.context)", "            merged, header=(TASK_TURN_RULES_HEADER if False"),
    ("T2 steer-intro-always", "src/ghost_agent/core/agent.py", "                            + (TASK_TURN_RULES_INTRO if _is_task_turn(self.context)", "                            + (TASK_TURN_RULES_INTRO if False"),
    ("T3 jobs-task-text", "src/ghost_agent/tools/delegate.py", "                         if _in_task_turn(context) else", "                         if False else"),
    ("T4 served-root", "src/ghost_agent/core/agent.py", '                wdn = file_server_root(e.get("command"), wd).rstrip("/") if wd.strip() else ""', '                wdn = wd.rstrip("/")'),
    ("T5 dir-flag", "src/ghost_agent/sandbox/services.py", "        return posixpath.normpath(posixpath.join(cur, d.group(2)))", "        return cur"),
    ("T6 reads-count", "src/ghost_agent/distill/outcome_heuristics.py", "                if str(step.get(\"action\") or \"\").lower() in _READ_STEPS:\n                    continue", "                pass"),
    ("T7 collect-wording", "src/ghost_agent/tools/runs.py", "collect it \"\n                    \"when it has ended (collect does not wait — `run status` shows when it has).\",", "collect it \"\n                    \"when it has ended.\","),
    ("T8 task-no-log", "src/ghost_agent/tools/delegate.py", "                          \"lands.\")) + (f\" Live output so far: {log} (file_system \"", "                          \"lands.\" + (f\" Live output so far: {log} (file_system \""),
    ("T9 cd-segment", "src/ghost_agent/sandbox/services.py", "            cur = posixpath.normpath(posixpath.join(cur, m.group(2)))\n            continue", "            continue"),
    ("X1 no-wrap-join", "src/ghost_agent/utils/constraints.py", '    masked = _join_wraps(masked)', '    pass'),
    ("X2 no-abbrev", "src/ghost_agent/utils/constraints.py", '    masked = re.sub(r"\\b(?i:e\\.g|i\\.e|vs|approx|cf)\\.(?=\\s)|\\b(?i:etc)\\.(?=\\s+[a-z(])", _hide, masked)', '    pass'),
    ("X3 no-tech-acronyms", "src/ghost_agent/utils/constraints.py", '    "AABB", "CDN", "CI", "CORS", "CPU", "DB", "DOM", "ES", "ESM", "FPS", "GB", "GIF", "HUD", "ID", "JPEG",', ''),
    ("X4 join-after-sentence", "src/ghost_agent/utils/constraints.py", '{39,}[^\\n.!?:;\\s][ \\t]*$")', '{39,}[^\\n][ \\t]*$")'),
    ("X5 plain-cut", "src/ghost_agent/utils/constraints.py", '        for cleaned in _rule_windows(re.sub(r"\\s+", " ", clause)):', '        for cleaned in [re.sub(r"\\s+", " ", clause)[:_MAX_CLAUSE_CHARS]]:'),
    ("X6 heading-joins", "src/ghost_agent/utils/constraints.py", '_WRAP_RE = re.compile(r"(?![ \\t]*#)', '_WRAP_RE = re.compile(r"'),
    ("X7 join-onto-rule", "src/ghost_agent/utils/constraints.py", ' and not _is_trigger(nxt)):', '):'),
    ("X8 covered-at-edge", "src/ghost_agent/utils/constraints.py", '        if at + 30 <= covered:', '        if at < covered:'),
    ("Y1 narrative-no-scope", "src/ghost_agent/workspace/recognition.py", "        and _narrative_scope_fits(narrative_scope, active_project_id or \"\")\n", ""),
    ("Y2 scope-mine-optional", "src/ghost_agent/workspace/recognition.py", "    return bool(mine) and not other", "    return not other"),
    ("Y3 scope-other-ok", "src/ghost_agent/workspace/recognition.py", "    return bool(mine) and not other", "    return bool(mine)"),
    ("Y4 scope-not-recorded", "src/ghost_agent/workspace/narrative.py", "            if self._persist(template):\n                self._remember_scope(_scope)", "            if self._persist(template):\n                pass"),
    ("Y5 goto-any-count", "src/ghost_agent/core/code_claims.py", "                    if len(_found) == 1:", "                    if _found:"),
    ("Y6 goto-dir-credit", "src/ghost_agent/core/code_claims.py", "                        and _credited(_sk, cr, web=True):", "                        and _credited(_sk, cr, web=False):"),
    ("Y7 goto-comments", "src/ghost_agent/core/code_claims.py", "else _py_without_comments(_st))", "else _st)"),
    ("Y14 goto-query", "src/ghost_agent/core/code_claims.py", '_found = {g.split("?", 1)[0].split("#", 1)[0] for g in _GOTO_RE.findall(_body)}', "_found = set(_GOTO_RE.findall(_body))"),
    ("Y8 goto-off", "src/ghost_agent/core/code_claims.py", "                        gotos += list(_found)", "                        pass"),
    ("Y9 brief-task-turn-off", "src/ghost_agent/core/prompts.py", "        if nxt and suppress_next_task and task_turn:", "        if nxt and suppress_next_task and task_turn and False:"),
    ("Y10 disk-mime", "src/ghost_agent/core/page_check.py", '_DISK_MODULE_RE = re.compile(r"from origin', '_DISK_MODULE_RE = re.compile(r"Failed to load module script|from origin'),
    ("Y11 disk-cap", "src/ghost_agent/core/page_check.py", "len(errs) < _BLOCK_LINE_CAP and ", ""),
    ("Y12 disk-off", "src/ghost_agent/core/page_check.py", "    if block and _only_disk_module_refusal(block):", "    if block and False:"),
    ("Y13 disk-uncaught", "src/ghost_agent/core/page_check.py", '    if "UNCAUGHT JS EXCEPTIONS" in text:\n        return False\n', ""),
    ("Y15 no-read-seed", "src/ghost_agent/core/code_claims.py", "            _seed_text_from_read(texts, args, t)\n", ""),
    ("Y16 ranged-read-seeds", "src/ghost_agent/core/code_claims.py", 'if any(args.get(k) not in (None, "", 0) for k in ("start_line", "end_line", "offset", "limit")):\n        return', "if False:\n        return"),
    ("Y17 no-loader", "src/ghost_agent/core/code_claims.py", "            val = rest[j + 1] if w in _NODE_PRELOAD_OPTS else \"\"", "            val = \"\""),
    ("Y18 no-loader-eq", "src/ghost_agent/core/code_claims.py", "            if not val and \"=\" in w and w.split(\"=\", 1)[0] in _NODE_PRELOAD_OPTS:", "            if False:"),
    ("Y19 no-meta-url", "src/ghost_agent/core/code_claims.py", "                        _add_path(cr, rel, base)", "                        pass"),
    ("Y20 no-node-imports", "src/ghost_agent/core/code_claims.py", "                        _add_path(cr, tgt, \"\")", "                        pass"),
    ("Y21 node-imports-raw", "src/ghost_agent/core/code_claims.py", "                    for rel in _IMPORT_REL_RE.findall(_code_only(text)):\n                        tgt", "                    for rel in _IMPORT_REL_RE.findall(text):\n                        tgt"),
    ("Y22 scratch-old-rule", "src/ghost_agent/core/code_claims.py", 'if any(not _SCRATCH_PATH_RE.match(str(r["path"])) for r in led.values()):', "if any(not _SCRATCH_PATH_RE.match(str(p)) for p in never + failed):"),
    ("Y23 refusal-closed-off", "src/ghost_agent/core/project_turns.py", "    if own_closed:\n", "    if False:\n"),
    ("Y24 no-folder-default", "src/ghost_agent/tools/labs.py", "            folder = \".\"\n", "            pass\n"),
    ("Y25 subdir-dot-refused", "src/ghost_agent/tools/labs.py", "        if subdir in (\".\", \"./\"):\n            subdir = \"\"", "        if False:\n            subdir = \"\""),
    ("Y26 problems-in-project", "src/ghost_agent/tools/labs.py", 'if not str(p.get("folder") or "").strip() and not (isinstance(pid, str) and pid):', 'if not str(p.get("folder") or "").strip():'),
    ("Y27 topic-prior-first", "src/ghost_agent/core/agent.py", "                if isinstance(project_id, str) and project_id.strip():\n                    try:\n                        _topic = self._active_project_title(", "                if False:\n                    try:\n                        _topic = self._active_project_title("),
    ("Y28 short-command-topic", "src/ghost_agent/core/episode_facts.py", "            if trigger_needs_topic(txt) or len(txt) < SHORT_TRIGGER_CHARS:", "            if trigger_needs_topic(txt):"),
    ("Y29 deliverable-prefix-kept", "src/ghost_agent/core/task_kind.py", '    rel = re.sub(r"^(?:workspace/)?projects/[^/]+/(?=[^/])", "", rel)\n', ""),
    ("Y30 rule-dedupe-exact", "src/ghost_agent/tools/projects.py", "                if not _rule_already_kept(clause, req_constraints):", "                if clause.lower() not in {c.lower() for c in req_constraints}:"),
    ("Y31 rule-dedupe-no-tolerance", "src/ghost_agent/tools/projects.py", "        if missing == 0 or (len(words) > 3 and missing * 5 <= len(words)):", "        if missing == 0:"),
    ("Y36 rule-dedupe-loose", "src/ghost_agent/tools/projects.py", "        if missing == 0 or (len(words) > 3 and missing * 5 <= len(words)):", "        if missing * 3 <= len(words):"),
    ("Y37 rule-dedupe-short-loose", "src/ghost_agent/tools/projects.py", "        if missing == 0 or (len(words) > 3 and missing * 5 <= len(words)):", "        if missing == 0 or missing * 5 <= len(words) + 2:"),
    ("Y38 no-plural-fold", "src/ghost_agent/tools/projects.py", "        out.add(w[:-1] if len(w) > 3 and w.endswith(\"s\") and not w.endswith(\"ss\") else w)", "        out.add(w)"),
    ("Y32 no-heading", "src/ghost_agent/utils/constraints.py", "                if heading and (bullet or cont) and re.match(r\"[a-z(]\", clause):", "                if False:"),
    ("Y34 heading-any-case", "src/ghost_agent/utils/constraints.py", "                if heading and (bullet or cont) and re.match(r\"[a-z(]\", clause):", "                if heading and (bullet or cont):"),
    ("Y35 sentence-heading", "src/ghost_agent/utils/constraints.py", "            heading = (bare if len(bare) <= 40 and not re.search(r\"[.!?;:,]$\", bare)", "            heading = (bare if len(bare) <= 40"),
    ('Y39 no-hook', 'src/ghost_agent/tools/execute.py', '        _arg_note = unknown_suite_note(str(kwargs.get("command") or ""), _run.get("root"), _run.get("ws"))', '        _arg_note = ""'),
    ('Y43 no-in-tuple', 'src/ghost_agent/tools/run_args.py', '    for m in re.finditer(rf"\\b{v}\\s+in\\s*', '    for m in [] and re.finditer(rf"\\b{v}\\s+in\\s*'),
    ('Y44 no-reversed-eq', 'src/ghost_agent/tools/run_args.py', '|[\'\\"]([^\'\\"\\n]{{1,40}})[\'\\"]\\s*==\\s*{v}\\b"', '"'),
    ('Y45 cd-ignored', 'src/ghost_agent/tools/run_args.py', '            cwd = nxt\n', '            pass\n'),
    ('Y46 outside-ok', 'src/ghost_agent/tools/run_args.py', '    return p if _inside(p, ws) else None', '    return p'),
    ('Y47 no-timeout-strip', 'src/ghost_agent/tools/run_args.py', '        if words and words[0] in ("timeout",):', '        if False:'),
    ('Y48 no-env-strip', 'src/ghost_agent/tools/run_args.py', '            words = words[1:]                                  # FOO=1 python3 …', '            break'),
    ('Y40 default-not-accepted', 'src/ghost_agent/tools/run_args.py', '        accepted = names + re.findall(', '        accepted = names + 0 * re.findall('),
    ('Y41 two-words-enough', 'src/ghost_agent/tools/run_args.py', 'n)) < 3:', 'n)) < 2:'),
    ('Y42 always-fold', 'src/ghost_agent/tools/run_args.py', '        if arg in accepted or (folded and arg.lower()', '        if arg in accepted or (True and arg.lower()'),
    ('Y49 redirect-kept', 'src/ghost_agent/tools/run_args.py', '            if re.match(r"^(?:\\d*[<>]|&>)", w):', '            if False:'),
    ('Y50 redirect-target-kept', 'src/ghost_agent/tools/run_args.py', '                skip = bool(re.fullmatch(', '                skip = False and bool(re.fullmatch('),
    ('Y51 variable-arg', 'src/ghost_agent/tools/run_args.py', 'rest[1].startswith(("-", "$", "`"))', 'rest[1].startswith(("-",))'),
    ('Y52 cd-drops-notes', 'src/ghost_agent/tools/run_args.py', '                break                                         # a folder it cannot follow', '                return ""                                     # a folder it cannot follow'),
    ('Y53 short-opts-only', 'src/ghost_agent/core/code_claims.py', '                                  r"(?:-{1,2}[\\w-]+(?:=[^\\s\'\\"]+)?\\s+)*(?:-[ce]|--eval)\\s+([\'\\"])")', '                                  r"(?:-\\w+\\s+)*-[ce]\\s+([\'\\"])")'),
    ('Y54 no-inline-js-imports', 'src/ghost_agent/core/code_claims.py', '        if cwd is not None and any(w.rsplit("/", 1)[-1] in _JS_RUNTIMES for w in words[:8]):', '        if False:'),
    ('Y56 raw-code-not-stripped', 'src/ghost_agent/core/code_claims.py', '            body = _code_only(code)', '            body = code'),
    ('Y57 unclosed-generic', 'src/ghost_agent/tools/projects.py', '    if batch.stop_reason == "task_unclosed":\n', '    if False:\n'),
    ('Y58 disk-verdict', 'src/ghost_agent/core/page_check.py', '    if m.group(0).startswith(_FROM_DISK_LINE.split("{pages}", 1)[0]) and _FROM_DISK_MARK in m.group(0):\n', '    if False:\n'),
    ('Y59 no-goto-vars', 'src/ghost_agent/core/code_claims.py', '    out = []\n    for name in set(_GOTO_VAR_RE', '    return []\n    for name in set(_GOTO_VAR_RE'),
    ('Y63 looked-ignored', 'src/ghost_agent/core/project_turns.py', '    if getattr(watch, "looked", False):\n        return ""', '    if False:\n        return ""'),
    ('Y64 no-2d', 'src/ghost_agent/core/project_turns.py', '(?:webgl2?|experimental-webgl|2d)', '(?:webgl2?|experimental-webgl)'),
    ('Y65 any-file', 'src/ghost_agent/core/project_turns.py', '        if not str(rel).lower().endswith(_DRAW_FILES):\n            continue', '        if False:\n            continue'),
    ('Y66 never-looks', 'src/ghost_agent/core/project_turns.py', '                            watch.looked = True           # §4XO run 1', '                            pass                          # §4XO run 1'),
    ('Y67 any-close', 'src/ghost_agent/core/project_turns.py', '    if not (isinstance(closed, list) and any(str(c).strip() for c in closed)):\n        return res', '    if False:\n        return res'),
    ('Y68 error-head', 'src/ghost_agent/core/project_turns.py', '    return bool(head) and not head.startswith(("error", "system error", "status: blocked", "system block"))', '    return True'),
    ('Y69 failure-looks', 'src/ghost_agent/core/project_turns.py', '    if ToolOutcome.coerce(res).status is not OutcomeStatus.OK:', '    if False:'),
    ('Y71 no-tuple', 'src/ghost_agent/core/code_claims.py', '                            r"|(?m:^\\s*[(\\[]?\\s*(?:\\w+\\s*,\\s*)+" + n + r"\\b[\\w\\s,)\\]]*=(?!=))"\n                            r"|(?m:^\\s*[(\\[]?\\s*" + n + r"\\s*,[\\w\\s,)\\]]*=(?!=))"', '                            r"|(?!x)x"'),
    ('Y72 kwarg-rebinds', 'src/ghost_agent/core/code_claims.py', 'r"|(?m:^\\s*[(\\[]?\\s*" + n + r"\\s*,[\\w\\s,)\\]]*=(?!=))"', 'r"|\\b" + n + r"\\s*,[^\\n=]*=(?!=)"'),
    ('Y61 any-literal', 'src/ghost_agent/core/code_claims.py', '        elif vals and all(lits):', '        elif vals and any(lits):'),
    ('Y62 unknown-dropped', 'src/ghost_agent/core/code_claims.py', '        elif vals:\n            out.append("\\x00" + name)', '        elif vals:\n            pass'),
    ('Y73 params-trusted', 'src/ghost_agent/core/code_claims.py', '    n = re.escape(name)\n    for m in re.finditer(r"\\bdef', '    return True\n    n = re.escape(name)\n    for m in re.finditer(r"\\bdef'),
    ('Y74 default-ok', 'src/ghost_agent/core/code_claims.py', '                return False                               # a default: a value no call shows', '                pass                                       # a default: a value no call shows'),
    ('Y75 any-call', 'src/ghost_agent/core/code_claims.py', '            if not (len(args) > pos and args[pos] == name) and f"{name}={name}" not in args:\n                return False', '            if False:\n                return False'),
    ('Y76 no-calls-ok', 'src/ghost_agent/core/code_claims.py', '        if not calls:\n            return False', '        if not calls:\n            continue'),
    ('Y70 rebound-ignored', 'src/ghost_agent/core/code_claims.py', '        if rebound or not _params_pass_through(body, name):\n            out.append', '        if not _params_pass_through(body, name):\n            out.append'),
    ('Y77 refused-writes', 'src/ghost_agent/core/code_claims.py', ' and not _EXEC_REFUSED_RE.search(str(tool.get("content") or "")[:400]):', ':'),
    ('Y78 no-mjs', 'src/ghost_agent/tools/execute.py', '"mjs": "node", ', ''),
    ('Y79 no-cjs', 'src/ghost_agent/tools/execute.py', '"cjs": "node", ', ''),
    ('Y80 no-geometry', 'src/ghost_agent/core/project_turns.py', '|\\b(?:Instanced)?BufferGeometry\\b', ''),
    ('Y81 no-position', 'src/ghost_agent/core/project_turns.py', '|setAttribute\\(\\s*[\'\\"]position[\'\\"]', ''),
    ('Y82 geometry-unbounded', 'src/ghost_agent/core/project_turns.py', '|\\b(?:Instanced)?BufferGeometry\\b', '|(?:Instanced)?BufferGeometry'),
    ('Y83 any-attribute', 'src/ghost_agent/core/project_turns.py', '[\'\\"]position[\'\\"]', '[\'\\"]\\w+'),
    ('Y84 stop-again', 'src/ghost_agent/core/prompts.py', '"it. Fixing what this task delivered (a check or a look that found it wrong) is still this turn\'s "\n                "work; then report what you did. ***")', '"it. Report what you did and stop. ***")'),
    ('Y85 defects-fine', 'src/ghost_agent/tools/vision.py', '"to see is not a problem. It is ALSO true when what was asked about is there but drawn wrong: "', '"to see is not a problem. It is false when what was asked about is there but drawn wrong: "'),
    ('Y86 unreachable-unwired', 'src/ghost_agent/core/agent.py', '        if unreachable_answered(tools, final or ""):   # §4XO run 2', '        if False:   # §4XO run 2'),
    ('Y87 unreachable-unsaid', 'src/ghost_agent/distill/outcome_heuristics.py', '            return seen and bool(_UNREACHABLE_SAID_RE.search(str(final_response or "")))   # a call succeeded', '            return seen   # a call succeeded'),
    ('Y88 unreachable-only-refusals', 'src/ghost_agent/distill/outcome_heuristics.py', '            return seen and bool(_UNREACHABLE_SAID_RE.search(str(final_response or "")))   # a call succeeded\n        return False', '            return seen and bool(_UNREACHABLE_SAID_RE.search(str(final_response or "")))   # a call succeeded\n        return seen and bool(_UNREACHABLE_SAID_RE.search(str(final_response or "")))'),
    ('Y89 unreachable-other-fail', 'src/ghost_agent/distill/outcome_heuristics.py', '            if name == "browser" and _UNREACHABLE_RE.match(text):\n                seen = True\n                continue\n            if _looks_like_tool_error(text, name) or \\\n                    str(getattr(getattr(c, "status", None), "value", "")) in ("failed", "rejected", "partial"):\n                return False', '            if name == "browser" and _UNREACHABLE_RE.match(text):\n                seen = True\n                continue'),
    ('Y90 unreachable-any-refusal', 'src/ghost_agent/distill/outcome_heuristics.py', 'r"Refused navigation: \\S+ is a tailnet address\\.")', 'r"")'),
    ('Y91 defect-words', 'src/ghost_agent/core/code_claims.py', '|though|torn|tears?|tearing"\n    r"|stretched|garbled|distorted|glitch(?:es|y)?|artifacts?|artefacts?|flicker(?:s|ing)?|mis-?oriented)', '|though)'),
    ('Y92 stream-unreachable', 'src/ghost_agent/core/agent.py', ' or unreachable_answered(tools, final or ""))', ')'),
    ('Y93 stream-refusal', 'src/ghost_agent/core/agent.py', '        if _turn_refusal(execution_failure_count, last_was_failure, tools, final, request):\n            return True\n        if not (execution_failure_count', '        if not (execution_failure_count'),
    ('Y94 refused-syntax', 'src/ghost_agent/core/code_claims.py', '|Syntax Error Detected:', ''),
    ('Y95 refused-security', 'src/ghost_agent/core/code_claims.py', '|Security Error:', ''),
    ('Y96 esm-import', 'src/ghost_agent/tools/execute.py', '\n                 r"""|\\bfrom\\s*[\'"]\\./""" + re.escape(base) + r"""[\'"]"""', ''),
    ('Y97 mjs-guard', 'src/ghost_agent/tools/execute.py', 're.search(r"\\.[mc]?js$", base)', 'base.endswith(".js")'),
    ('Y98 instanced', 'src/ghost_agent/core/project_turns.py', '\\b(?:Instanced)?BufferGeometry\\b', '\\bBufferGeometry\\b'),
    ('Y99 draw-files', 'src/ghost_agent/core/project_turns.py', '".mjs", ".cjs", ".ts", ".jsx", ".tsx")', '".mjs")'),
    ('Z1 no-node-credit', 'src/ghost_agent/core/code_claims.py', '    if any(True for _ in _live_matches(_RUNS_JS_RE, text)):', '    if False:'),
    ('Z2 node-anywhere', 'src/ghost_agent/core/code_claims.py', '    if any(True for _ in _live_matches(_RUNS_JS_RE, text)):', '    if _RUNS_JS_RE.search(text):'),
    ('Z4 one-part', 'src/ghost_agent/core/code_claims.py', '(?:[\'"][\\w.\\-]+[\'"]\\s*/\\s*){0,6}', ''),
    ('Z5 any-ext', 'src/ghost_agent/core/code_claims.py', '[\'"][\\w.\\-/]+\\.[mc]?js[\'"]""")', '[\'"][\\w.\\-/]+\\.\\w+[\'"]""")'),
    ('Z8 cwd-resolve', 'src/ghost_agent/core/code_claims.py', '                cr["suffix"].add(sfx)', '                _add_path(cr, sfx, cwd)'),
    ('Z9 no-follow', 'src/ghost_agent/core/code_claims.py', '        _follow_rel_imports(cr, frontier, scripts)\n', '\n'),
    ('Z10 comments-count', 'src/ghost_agent/core/code_claims.py', '_JS_PATH_PARTS_RE.finditer(_py_without_comments(text))', '_JS_PATH_PARTS_RE.finditer(text)'),
    ('Z11 check-runs', 'src/ghost_agent/core/code_claims.py', '(?!\\s*[\'"](?:--check|-c|--version|-v|--help|-h)[\'"])', ''),
    ('Z12 bundler-runs', 'src/ghost_agent/core/code_claims.py', 'r"""(?!\\s*[\'"][^\'"\\n]*(?:node_modules/\\.bin|esbuild|webpack|rollup|vite|tsc|terser|uglify|babel)[^\'"\\n]*[\'"])"""', 'r""""""'),
    ('Z13 bare-goto', 'src/ghost_agent/core/code_claims.py', '|\\bpage\\.goto\\s*\\(""")', '|\\.goto\\s*\\(""")'),
    ('Z14 no-pytest-reach', 'src/ghost_agent/core/code_claims.py', '                if a.endswith(".py"):\n                    _credit_spawned(cr, a, cwd, scripts)', '                if False:\n                    _credit_spawned(cr, a, cwd, scripts)'),
    ('Z15 no-nodeid-split', 'src/ghost_agent/core/code_claims.py', '                a = a.split("::", 1)[0]                  # `pytest tests/x.py::test_one`', '                pass'),
    ('Z16 any-argv', 'src/ghost_agent/core/code_claims.py', '    r"""\\(\\s*\\[\\s*[\'"]node[\'"]\\s*,', '    r"""\\[\\s*[\'"]node[\'"]\\s*,'),
    ('Z17 no-playwright', 'src/ghost_agent/core/code_claims.py', '|\\b(?:sync|async)_playwright\\s*\\(|\\bpuppeteer', '|\\bpuppeteer'),
    ('Z18 rooted-path', 'src/ghost_agent/core/code_claims.py', '            sfx = _norm(n.lstrip("/"), "")', '            sfx = _norm(n, "")'),
    ('Z21 vision-no-holes', 'src/ghost_agent/tools/vision.py', 'holes where the sky or background shows THROUGH a "\n                "surface that should be solid (ground, walls), ', ''),
    ('Z23 no-verdict-ok', 'src/ghost_agent/tools/vision.py', '            if not _has_verdict(analysis):', '            if False:'),
    ('Z25 no-problem-steer', 'src/ghost_agent/tools/vision.py', '            if _shows_problem(analysis):', '            if False:'),
    ('Z19 look-ask-blank', 'src/ghost_agent/core/project_turns.py', ' — ask whether anything is drawn WRONG (holes where the "\n             "background shows through a surface, torn or stretched faces), not only whether it is blank. "', '. "'),
    ('Z20 run-no-where', 'src/ghost_agent/core/project_turns.py', 'where=workspace`), take', '), take'),
    ('Z22 hole-words', 'src/ghost_agent/core/code_claims.py', '|\\b(?:has|have|with|shows?|are|is|leaves?)\\s+', '|\\b(?:zzzq)\\s+'),
    ('Z24 any-json', 'src/ghost_agent/tools/vision.py', '        if isinstance(v, dict) and ("answer" in v or "shows_problem" in v):', '        if isinstance(v, dict):'),
    ('Z26 problem-any', 'src/ghost_agent/tools/vision.py', '    return sp is True or (isinstance(sp, str) and sp.strip().lower() == "true")', '    return sp is True'),
    ('Z27 first-object-only', 'src/ghost_agent/tools/vision.py', '        i = t.find("{", max(end, i + 1))', '        return found'),
    ('Z28 cap-retry', 'src/ghost_agent/tools/vision.py', '            if not _has_verdict(analysis) and _hit_token_cap(resp_data):', '            if False:'),
    ('Z29 see-through-negated', 'src/ghost_agent/core/code_claims.py', '(?<!no\\s)(?<!without\\s)\\bsee-?through', '\\bsee-?through'),
    ('Z30 own-parser', 'src/ghost_agent/core/code_claims.py', '    v = find_verdict(t[head.end():])', '    import json as _j\n    b = t[head.end():]\n    try:\n        v = _j.loads(b[b.find("{"):b.rfind("}") + 1])\n    except ValueError:\n        v = None'),
    ('Z31 look-describe', 'src/ghost_agent/core/project_turns.py', '`vision_analysis "\n             "action=verify_ui` on it', '`vision_analysis` on it'),
    ('Z32 never-sandbox-only', 'src/ghost_agent/tools/runs.py', '                return not _netns[0]', '                return False'),
    ('Z33 ignore-host-netns', 'src/ghost_agent/tools/runs.py', '                return not _netns[0]', '                return True'),
    ('Z34 no-brief-note', 'src/ghost_agent/core/prompts.py', '                    if r.get("sandbox_only"):', '                    if False:'),
    ('Z35 read-each-row', 'src/ghost_agent/tools/runs.py', '                if not _netns:\n                    _netns.append(bool(_svc._binds_host_netns()))', '                _netns.insert(0, bool(_svc._binds_host_netns()))'),
    ('Z36 published-ignored', 'src/ghost_agent/tools/runs.py', '                if is_published_port(int(r["port"]), published_ports=_svc._published_ports()):\n                    return False', '                pass'),
    ('Z37 prune-never', 'src/ghost_agent/core/llm_recording.py', '            elif (today - d).days >= days:', '            elif False:'),
    ('Z38 prune-today', 'src/ghost_agent/core/llm_recording.py', '            if keep is not None and f == keep:\n                live.append((d, f))', '            if False:\n                live.append((d, f))'),
    ('Z39 no-cap', 'src/ghost_agent/core/llm_recording.py', '            if total <= cap:\n                break', '            break'),
    ('Z40 no-day-prune', 'src/ghost_agent/core/llm_recording.py', '            if _new_day:\n                prune_recordings(root, keep=path)', '            pass'),
    ('Z41 swap-in-place', 'scripts/decision_replay.py', '    p = copy.deepcopy(payload)', '    p = payload'),
    ('Z42 down-agent-idle', 'scripts/decision_replay.py', '                busy = 1\n            if busy <= 0:', '                busy = 0\n            if busy <= 0:'),
    ('Z43 error-counts', 'scripts/decision_replay.py', '"decided": (not err) and decide(resp)', '"decided": bool(err) or decide(resp)'),
    ('Z44 any-model-ok', 'scripts/decision_replay.py', '    if by not in ("", "main", "vision") and not any_model:', '    if False:'),
    ('Z45 tools-unswapped', 'scripts/decision_replay.py', '    if p.get("tools"):\n        p["tools"] = _walk(p["tools"])', '    pass'),
    ('Z46 unshaped', 'scripts/decision_replay.py', '    body = dict(shape_main(body, quiet=True))', '    body = dict(body)'),
    ('Z47 cut-counts', 'scripts/decision_replay.py', '            if not err and fin == "length":', '            if False:'),
    ('Z48 restore-ungated', 'scripts/decision_replay.py', '    gate.wait()\n    if gate.owner_seen:\n        return False', '    pass'),
    ('Z49 world-readable', 'src/ghost_agent/core/llm_recording.py', '        os.chmod(path, 0o600)', '        pass'),
    ('Z50 day-only-prune', 'src/ghost_agent/core/llm_recording.py', '_prune_now = _new_day or self._since_prune >= _PRUNE_EVERY', '_prune_now = _new_day'),
    ('Z51 sweep-any', 'scripts/decision_replay.py', '    for f in Path(d).glob("replay-*.bin"):', '    for f in Path(d).glob("*.bin"):'),
    ('Z52 busy-slot-ok', 'scripts/decision_replay.py', '        return not any(bool((r or {}).get("is_processing")) for r in rows)', '        return True'),
    ('Z54 no-stream-meta', 'src/ghost_agent/core/llm.py', '                                    kind="chat_completion_stream", **_rec_meta)\n                    finally:', '                                    kind="chat_completion_stream")\n                    finally:'),
    ('Z55 no-shape-diff', 'src/ghost_agent/core/llm.py', '            if diff:\n                meta["sent_changed"] = diff', '            pass'),
    ('Z56 double-record', 'src/ghost_agent/core/llm.py', '                                _rec_done = True\n                                self._maybe_record_call(', '                                self._maybe_record_call('),
    ('Z57 profile-ignored', 'scripts/decision_replay.py', '        if live and live != rec_prof:', '        if False:'),
    ('Z53 no-aborted-record', 'src/ghost_agent/core/llm.py', '                        if _rec_on and not _rec_done and not _rec_http_error:', '                        if False:'),
    ('Z58 no-attempt-reset', 'src/ghost_agent/core/llm.py', '                        _rec_done, _rec_http_error, _rec_clean = False, False, False\n', ''),
    ('Z59 http-error-recorded', 'src/ghost_agent/core/llm.py', '                            _rec_http_error = True    # review r1: nothing generated — not a step to replay', '                            pass'),
    ('Z60 empty-is-aborted', 'src/ghost_agent/core/llm.py', 'ended=("empty" if _rec_clean else "aborted")', 'ended="aborted"'),
    ('Z61 hint-ignored', 'src/ghost_agent/core/llm_recording.py', '            req_id = str(meta.pop("request_id_hint", "") or "")', '            meta.pop("request_id_hint", None); req_id = ""'),
    ('Z62 all-history', 'src/ghost_agent/core/agent.py', '    if turn_tools is not None:\n        messages = _turn_tool_messages(messages, turn_tools)', '    pass'),
    ('Z63 gate-no-turn', 'src/ghost_agent/core/agent.py', 'messages, last_user_content or "", _sbx, turn_tools=tools_run_this_turn,', 'messages, last_user_content or "", _sbx,'),
    ('Z64 no-supervisor-block', 'src/ghost_agent/tools/execute.py', '                if _sb:\n                    return ToolOutcome.rejected(_format_error(_sb), reason_code="supervisor_files_blocked")', '                pass'),
    ('Z65 exec-ok', 'src/ghost_agent/tools/execute.py', 'unlink_?|write_text|write_bytes)\\b|-(?:delete|exec|execdir)\\b|', 'unlink_?|write_text|write_bytes)\\b|-(?:delete|execdir)\\b|'),
    ('Z66 no-since', 'src/ghost_agent/core/agent.py', '    if since is not None:\n        from ..utils.host_paths import stat_agent_path as _sap_new', '    if False:\n        from ..utils.host_paths import stat_agent_path as _sap_new'),
    ('Z67 cd-root-ignored', 'src/ghost_agent/tools/execute.py', '    names = bool(_SUPERVISOR_ABS_RE.search(cmd)) or (at_root and bool(_SUPERVISOR_REL_RE.search(cmd)))', '    names = bool(_SUPERVISOR_ABS_RE.search(cmd)) or bool(_SUPERVISOR_REL_RE.search(cmd))'),
    ('Z68 no-comment-strip', 'src/ghost_agent/tools/execute.py', '    cmd = _strip_shell_comments(command)', '    cmd = str(command or "")'),
    ('Z69 run-skips', 'src/ghost_agent/tools/runs.py', '    if sb:\n        return _out(f"RUN ERROR: {sb}"', '    if False:\n        return _out(f"RUN ERROR: {sb}"'),
    ('Z70 xargs-ok', 'src/ghost_agent/tools/execute.py', 'unlink|shred|tee|xargs|rmtree', 'unlink|shred|tee|rmtree'),
    ('Z71 sow-listed', 'src/ghost_agent/memory/scratchpad.py', '|^_(?:session|promotion)_\\w+$|^_state_of_work:")', '|^_(?:session|promotion)_\\w+$")'),
    ('Z72 clear-wipes-sow', 'src/ghost_agent/tools/memory.py', '    return str(key or "").startswith(_SCRATCH_RESERVED_PREFIXES) or is_internal_key(key)', '    return str(key or "").startswith(_SCRATCH_RESERVED_PREFIXES)'),
    ('Z73 stale-kept', 'src/ghost_agent/core/task_state.py', '        if v is not None:\n            clear_state_of_work(scratchpad, sid)', '        pass'),
    ('Z74 lab-http-ignored', 'src/ghost_agent/core/turn_state_check.py', '        if (str(r.get("name") or "").strip().lower() == "lab" and not r.get("_synthetic")', '        if (str(r.get("name") or "").strip().lower() == "zz" and not r.get("_synthetic")'),
    ('Z75 lab-any-status', 'src/ghost_agent/core/turn_state_check.py', '\\]\\s+HTTP\\s+[23]\\d\\d[ \\t]*(?:\\n|$)")', '\\]\\s+HTTP\\s+\\d\\d\\d[ \\t]*(?:\\n|$)")'),
    ('Z76 first-bracket', 'src/ghost_agent/core/turn_state_check.py', '_LAB_HTTP_OK_RE = re.compile(r"^\\[lab_[0-9a-f]{8}/[^\\n]*\\]', '_LAB_HTTP_OK_RE = re.compile(r"^\\[lab_[0-9a-f]{8}/[^\\]]*\\]'),
    ('Z77 status-unanchored', 'src/ghost_agent/core/turn_state_check.py', '\\]\\s+HTTP\\s+[23]\\d\\d[ \\t]*(?:\\n|$)")', '\\]\\s+HTTP\\s+[23]\\d\\d")'),
    ('Z78 no-probe', 'src/ghost_agent/core/turn_state_check.py', '                     or _LAB_DEPLOY_PROBE_OK_RE.match(str(r.get("content") or "").lstrip()))):', '                     or False)):'),
    ('Z79 no-row-warning', 'src/ghost_agent/core/project_turns.py', '                    if SCREEN_WARNING_MARK not in _rs:\n                        store.update_task(tid, result_summary=f"{_rs} {_screen}".strip())', '                    pass'),
    ('Z80 summary-no-warning', 'src/ghost_agent/core/project_turns.py', '                summary = f"{summary[:400]} {_screen}"', '                summary = summary[:400]'),
    ('Z81 claim-in-warning', 'src/ghost_agent/core/project_turns.py', '    said = f"{seen.group(1)} saw \\"{seen.group(2)}\\"" if seen else body', '    said = body'),
    ('Z82 profile-default', 'scripts/decision_replay.py', '    profile, why, _sure = mp.choose_main("", path)\n    mp.set_main(profile, why)', '    profile, why, _sure = mp.choose_main("", path)'),
    ('Z83 any-tool-off', 'scripts/decision_replay.py', '        if names and any(("*" in names or n in names) and', '        if names and any((n in names) and'),
    ('Z84 no-note-look', 'src/ghost_agent/core/project_turns.py', '                            watch.note_look(res)          # §4XO run 8', '                            pass'),
    ('Z85 any-clean-clears', 'src/ghost_agent/core/project_turns.py', '        self.view_only_clear = "" if self.last_write > mark else ev', '        self.view_only_clear = ""'),
    ('Z86 write-ignored', 'src/ghost_agent/core/project_turns.py', '        self.view_only_clear = "" if self.last_write > mark else ev', '        self.view_only_clear = ev'),
    ('Z87 record-ignores-view', 'src/ghost_agent/core/project_turns.py', '            if not _screen and watch.view_only_clear:', '            if False:'),
    ('Z88 note-old-wording', 'src/ghost_agent/tools/vision.py', 'Do not explain it away: a guessed "', '"'),
    ('Z89 mark-not-refreshed', 'src/ghost_agent/core/project_turns.py', '            self.screen_problem = (first, self.code_write)', '            self.screen_problem = (first, self.screen_problem[1] if self.screen_problem else self.code_write)'),
    ('Z90 any-write-is-fix', 'src/ghost_agent/core/project_turns.py', '                        self.code_write = max(self.code_write, self.last_write)   # §4XO run 8 r1 #8', '                        pass'),
    ('Z91 no-defect-filter', 'src/ghost_agent/core/project_turns.py', '        elif _DRAW_DEFECT_RE.search(ev):', '        elif True:'),
    ('Z92 open-at-close-off', 'src/ghost_agent/core/project_turns.py', '            if status == "DONE" and not _screen and watch.screen_problem is not None:', '            if False:'),
    ('Z93 failed-labelled', 'src/ghost_agent/core/project_turns.py', '            _screen = screen_warning_of(reply) if status == "DONE" else ""      # r1 #5: DONE only', '            _screen = screen_warning_of(reply)'),
    ('Z94 lift-off', 'src/ghost_agent/core/project_turns.py', '            if self.view_only_clear and self.code_write > self._view_mark:', '            if False:'),
    ('Z95 display-tail', 'src/ghost_agent/core/prompts.py', '            if _wi > 0:', '            if False:'),
    ('Z96 batch-silent', 'src/ghost_agent/tools/projects.py', '    if warned:', '    if False:'),
    ("X9 no-nfc", "src/ghost_agent/utils/constraints.py", 'unicodedata.normalize("NFC", _strip_selfplay_wrapper(text or ""))', '_strip_selfplay_wrapper(text or "")'),
    ("M19 case-kept", AG, '        act = str(a.get("action") or a.get("operation") or "").strip().lower()', '        act = str(a.get("action") or a.get("operation") or "")'),
    ("K19 none-is-empty", LB, "                if _inplace and _fix is None:", "                if _inplace and not _fix:"),
    ("M18 alias-collect-only", AG, '        elif name == "jobs" and act in ("collect", "result", "get", "fetch"):', '        elif name == "jobs" and act == "collect":'),
]
PINS = ["tests/test_trajectory_failure_heuristic.py", "tests/test_participant_constraint_steer.py", "tests/test_4sx_r13_review.py", "tests/test_4sx_c_run_tool.py", "tests/test_4lr_services.py", "tests/test_sandbox_services.py", "tests/test_4xo_live_fixes.py", "tests/test_navigate_extract_steer.py", "tests/test_4uu_coding.py", "tests/test_verifier_web_exec.py",
        "tests/test_4uy_code_claims.py", "tests/test_4wf_project_flow.py", "tests/test_4uy_progress.py",
        "tests/test_4ut_progress.py", "tests/test_lab_deploy_errors_6043a546.py", "tests/test_4ul_autopilot_turns.py",
        "tests/test_execute_playwright_anonymity.py"]


def _tests():
    pat = r"page_check\|_execute_web_artifact\|code_claims\|untested_pages\|mask_figures\|_record_late_verdict\|never_extracted\|4xo\|4XO\|serves_other\|promotion_banner\|_resume_after_job"
    out = subprocess.run(["grep", "-l", pat] + sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py"))),
                         capture_output=True, text=True).stdout.split()
    return sorted({os.path.relpath(t, ROOT) for t in out} | set(PINS))


def main():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import battery_cov as BC
    args = sys.argv[1:] or ["all"]
    workers = 6
    if args[0].startswith("-j"):
        workers = int(args[0][2:])
        args = args[1:] or ["all"]
    if args[0] == "rerun":
        want = set(args[1:])
        batch = [m for m in MUT if m[0].split(" ")[0] in want or m[0].startswith("CONTROL")]
    else:
        batch = MUT
    srcs = sorted({m[1] for m in MUT})
    originals = {f: open(os.path.join(ROOT, f)).read() for f in srcs}
    bad = [(lab, originals[f].count(old)) for lab, f, old, _new in batch if originals[f].count(old) != 1]
    if bad:
        print("ANCHORS NOT UNIQUE: " + ", ".join(f"{lab}={n}" for lab, n in bad), flush=True)
        sys.exit(2)
    full = _tests()
    cov = BC.build_map(srcs, full, log=lambda m: print(m, flush=True))
    sel = {lab: BC.tests_for(cov, f, old, originals[f]) for lab, f, old, _new in batch}
    union = sorted({i for v in sel.values() if v for i in v})

    def select(label, f, old):
        if label.startswith("CONTROL no-op"):
            return union, f"cov {len(union)} tests (all covering)"
        ids = sel.get(label)
        if ids:
            return ids, f"cov {len(ids)} tests"
        return PINS, f"fallback {len(PINS)} files"
    print(f"{len(full)} test files; {len(batch)} mutants; {len(union)} covering tests; {workers} trees", flush=True)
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
