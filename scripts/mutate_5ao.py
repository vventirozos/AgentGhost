#!/usr/bin/env python3
"""Mutation battery for the §5AO fixes (the API and auth layer), §R R2.

Runs against a COPY of the repo, never the live tree:

    rsync -a --exclude __pycache__ --exclude .git src tests scripts interface docs pytest.ini bin /tmp/m5ao/tree/
    cp -R /tmp/m5ao/tree /tmp/m5ao/pristine
    PYTHONPATH=src python scripts/mutate_5ao.py --tree /tmp/m5ao/tree [--slice a:b] [--list]

One mutant per run, py_compile before a verdict is trusted, __pycache__ purged, signals
trapped, every mutated file restored from the pristine copy and hash-checked after every
mutant. Every mutant runs the same test set: the harness never names the expected killer.
"""
import hashlib, os, re, shutil, signal, subprocess, sys, time

ARGV = sys.argv
TREE = ARGV[ARGV.index("--tree") + 1]
PRISTINE = os.path.join(os.path.dirname(TREE.rstrip("/")), "pristine")
PY = sys.executable

CALLERS = "src/ghost_agent/api/callers.py"
BODIES = "src/ghost_agent/api/bodies.py"
APP = "src/ghost_agent/api/app.py"
ROUTES = "src/ghost_agent/api/routes.py"
PROJ = "src/ghost_agent/api/projects_routes.py"
GAME = "src/ghost_agent/api/game_routes.py"
LIMIT = "src/ghost_agent/api/body_limit.py"
SESS = "src/ghost_agent/core/sessions.py"
TURNS = "src/ghost_agent/core/turns.py"
LLM = "src/ghost_agent/core/llm.py"
MEM = "src/ghost_agent/tools/memory.py"
ACT = "src/ghost_agent/core/autonomous_activity.py"
ULOG = "src/ghost_agent/utils/logging.py"
IFACE = "interface/server.py"
PUSH = "interface/webpush_notify.py"
BOT = "interface/externals/slack_bot/main.py"
HAND = "interface/externals/clockwork_ghost/agentapi.py"
CLI = "interface/externals/cli/ghost"
SW = "interface/static/sw.js"
LIVEJS = "interface/static/dash/live.js"
SHAREDJS = "interface/static/dash/shared.js"

TESTS = sorted(
    {f"tests/{f}" for f in os.listdir(os.path.join(TREE, "tests")) if f.startswith("test_5ao_")}
    | {"tests/test_4gi_api_routes.py", "tests/test_4gj_round4_routes.py", "tests/test_4gk_round5_routes.py",
       "tests/test_requester_role.py", "tests/test_auth_rejection_logging.py",
       "tests/test_4xx_session_forget.py", "tests/test_outside_call_4rq.py",
       "tests/test_4sb_queue_routes.py", "tests/test_autonomous_activity.py"})
TESTS += [f"tests/{f}" for f in sorted(os.listdir(os.path.join(TREE, "tests")))
          if f.startswith(("test_data_routes_", "test_interface_review_")) and "classic_page" not in f
          and "key_storage" not in f]
TESTS = [t for t in TESTS if os.path.exists(os.path.join(TREE, t))]

# (label, file, old, new)
MUTANTS = [
    ("CONTROL no-op docstring", CALLERS, "One rule for the whole API", "One rule for the entire API"),
    ("CONTROL known-bad: the gate lets everyone in", CALLERS,
     "            if not key_ok(configured, supplied):", "            if False:"),
    # ── review round 1 (R3: the previous round's fixes first) ──
    ("r1: the queue routes read the probe header only", ROUTES,
     "    return _caller_kind(request.headers)      # §5AO: the one parser (a `probe-` request id is a probe too)",
     '    return "probe" if (request.headers.get("X-Ghost-Origin") or "").strip().lower() == "probe" else '
     '("member" if request.headers.get("X-Ghost-Requester") == "member" else "owner")'),
    ("r1: a probe sees the owner's turn preview", ROUTES, '            if t.kind != "probe":\n                row["preview"], row["session_id"] = "", ""', '            if False:\n                row["preview"], row["session_id"] = "", ""'),
    ("r1: a probe delete of an unstored id forgets the notes", ROUTES,
     '            if _sess is None:\n                raise HTTPException(status_code=404, detail="session not found")\n', ""),
    ("r1: a probe takes the id of the owner's first request", ROUTES,
     "                if _gtr_sess(agent).in_session_not_probe(str(_session_id)):", "                if False:"),
    ("r1: any running turn refuses a probe's session", TURNS,
     'any(t.session_id == sid and t.kind != "probe" for t in self._turns.values())',
     "any(t.session_id == sid for t in self._turns.values())"),
    ("r1: the owner's write leaves the session a probe's", SESS,
     "        elif sess.kind and not _clean_kind(kind):\n            sess.kind = \"\"", "        elif False:\n            sess.kind = \"\""),
    ("r1: this turn's own message is dropped as a replay", SESS,
     'if m.get("role") == "user" and i != _own and _since.get(k, 0) > 0:', 'if m.get("role") == "user" and _since.get(k, 0) > 0:'),
    ("r1: every copy of a replayed message is dropped", SESS, "                    _since[k] -= 1\n", ""),
    ("r1: eviction takes a running session", SESS,
     "                        if callable(_busy) and _busy(p.stem):  # pylint: disable=not-callable", "                        if False:"),
    ("r1: the routes do not wire the running check", ROUTES,
     "            store.is_busy = lambda sid: _gtr_busy(agent).in_session(sid)", "            pass"),
    ("r1: a repeated delete keeps its old place", SESS,
     "                self._deleted_at.pop(str(session_id), None)      # newest last: pruning takes the oldest\n", ""),
    ("r1: a byte-order mark is refused", BODIES, 'raw.decode("utf-8-sig")', 'raw.decode("utf-8")'),
    ("r1: depth 64 again", BODIES, "MAX_DEPTH = 256 ", "MAX_DEPTH = 64 "),
    ("r1: load judges the kept rule on the spelling only", ROUTES,
     "            if _landed and _is_kept_top(sandbox_dir, _landed[0]):", "            if False:"),
    ("r1: a `..` member reaches the wipe", ROUTES,
     '                        part in ("", ".", "..")\n', '                        part in ("", ".")\n'),
    ("r1: an empty or `.` step reaches the wipe", ROUTES,
     '                        part in ("", ".", "..")\n', '                        part in ("..",)\n'),
    ("r1: a name no filesystem holds reaches the wipe", ROUTES,
     '                        or len(part.encode("utf-8", "surrogatepass")) > _MAX_LOAD_NAME_BYTES\n', ""),
    ("r1: load depth 100 again", ROUTES, "_MAX_LOAD_PATH_DEPTH = 64", "_MAX_LOAD_PATH_DEPTH = 100"),
    ("r1: no cap on path steps", ROUTES, "        if components > _MAX_LOAD_COMPONENTS:", "        if False:"),
    ("r1: no cap on session values", ROUTES,
     '                if raw.count(b",") + raw.count(b"{") + raw.count(b"[") > _MAX_LOAD_SESSION_VALUES:', "                if False:"),
    ("r1: a NaN in a saved session reaches the answer", ROUTES,
     '                    session = _scrub_json(json.loads(raw.decode("utf-8-sig")))',
     '                    session = json.loads(raw.decode("utf-8-sig"))'),
    ("r1: two members, one file: success", ROUTES,
     "                if _key in written and os.path.lexists(extracted_path):", "                if False:"),
    ("r1: wiped claimed before anything is removed", ROUTES,
     "        _wipe_for_load(sandbox_dir, report)         # sets `wiped` when it removed something",
     '        report["wiped"] = True\n        _wipe_for_load(sandbox_dir, report)'),
    ("r1: the answer drops the note", ROUTES, '                **({"note": " ".join(notes)} if notes else {}), **more}', "                **more}"),
    ("r1: omitted.json not counted", ROUTES,
     "                omitted_at_save = len(_rows) if isinstance(_rows, list) else 0", "                omitted_at_save = 0"),
    ("r1: a save during a load is served", ROUTES, "    if lock is not None and lock.locked():", "    if False:"),
    ("r1: an upload during a load is served", ROUTES,
     "async def upload_file(request: Request, file: UploadFile = File(...)):\n    agent = get_agent(request)\n    _refuse_during_a_load(agent)\n",
     "async def upload_file(request: Request, file: UploadFile = File(...)):\n    agent = get_agent(request)\n"),
    ("r1: two dots inside a name refused again", ROUTES,
     '    return "." not in parts and ".." not in parts and bool(parts[-1])',
     '    return "." not in parts and ".." not in name and bool(parts[-1])'),
    ("r1: a `..` step in a transfer name passes", ROUTES,
     '    return "." not in parts and ".." not in parts and bool(parts[-1])',
     '    return "." not in parts and bool(parts[-1])'),
    ("r1: a backslash `..` step passes", ROUTES,
     '    parts = name.replace("\\\\", "/").split("/")\n    return "." not in parts and ".."', '    parts = name.split("/")\n    return "." not in parts and ".."'),
    ("r1: a hard link is a member file", ROUTES,
     "                and os.lstat(file_path).st_nlink == 1)", "                and True)"),
    ("r1: an archived release takes edits", "src/ghost_agent/memory/projects.py",
     "                if caller_edit and _archived_release:", "                if False:"),
    ("r1: PATCH archive forgets what it archived from", "src/ghost_agent/memory/projects.py",
     '                    _prev_meta["archived_from"] = _prev_up\n', "                    pass\n"),
    ("r1: the release dossier is caller metadata", "src/ghost_agent/tools/projects.py",
     '                         "release",                                      # §5AO', '                         # "release",  §5AO'),
    ("r1: ack refused although the end marker is in", IFACE,
     '    if not (task.get("done") or task.get("saw_done")):', '    if not task.get("done"):'),
    ("r1: bot follows nothing percent-encoded", BOT, '    if "%" in name:', '    if "%" in name:\n        return None\n    if False:'),
    ("r1: bot takes a decoded name unjudged", BOT, "    return name if _plain_name(name) else None", "    return name"),
    ("r1: handheld takes a decoded name unjudged", HAND, "    return name if _plain_name(name) else None", "    return name"),
    ("r1: decoded `..` passes", BOT, 'seg in ("", ".", "..") or seg != seg.strip()', 'seg in ("", ".") or seg != seg.strip()'),
    ("r1: CLI rates the id it sent", CLI,
     'self.turns.append({"req_id": stop_id(request_id, _reported if _sent == request_id else "",\n                                                 is_probe_api(self.api)),',
     'self.turns.append({"req_id": request_id,'),
    ("r2: CLI rating forgets the probe prefix", CLI,
     'self.turns.append({"req_id": stop_id(request_id, _reported if _sent == request_id else "",\n                                                 is_probe_api(self.api)),',
     'self.turns.append({"req_id": stop_id(request_id, _reported if _sent == request_id else "", False),'),
    ("r1: CLI says restored over a partial load", CLI,
     '    if d.get("status") == "partial" or left or missing:', "    if False:"),
    # ── the gate ──
    ("gate: a route with no row is open to a probe", CALLERS,
     'return POLICY.get((str(method or "").upper(), route_path or ""), _OWNER_ONLY)',
     'return POLICY.get((str(method or "").upper(), route_path or ""), _OWNER_AND_PROBE)'),
    ("gate: member rule not applied", CALLERS, "            if kind == MEMBER and not rule.member:", "            if False:"),
    ("gate: probe rule not applied", CALLERS, "            if kind == PROBE and not rule.probe:", "            if False:"),
    ("gate: probe before member", CALLERS,
     "    if requester_role(headers.get(\"x-ghost-requester\")) == REQUESTER_MEMBER:\n        return MEMBER\n", ""),
    ("gate: probe request id not a probe", CALLERS,
     '    if is_probe_request_id((headers.get("x-request-id") or "").strip()):\n        return PROBE\n', ""),
    ("gate: probe header not a probe", CALLERS,
     '    if (headers.get("x-ghost-origin") or "").strip().lower() == ORIGIN_PROBE:\n        return PROBE\n', ""),
    ("gate: service token opens every route", CALLERS,
     "                if not (rule.game and _game_token_ok(", "                if not (_game_token_ok("),
    ("gate: service token opens nothing", CALLERS,
     "                if not (rule.game and _game_token_ok(", "                if not (False and _game_token_ok("),
    ("gate: last value of a repeated header", CALLERS,
     '            headers.setdefault(k.decode("latin-1").lower(), v.decode("latin-1"))',
     '            headers[k.decode("latin-1").lower()] = v.decode("latin-1")'),
    ("gate: missing key passes", CALLERS, "    if not supplied:\n        return False\n", "    if not supplied:\n        return True\n"),
    ("gate: memory/correct open to a probe", CALLERS,
     '    ("POST", "/api/memory/correct"): _OWNER_ONLY,', '    ("POST", "/api/memory/correct"): _OWNER_AND_PROBE,'),
    ("gate: workspace/load open to a probe", CALLERS,
     '    ("POST", "/api/workspace/load"): _OWNER_ONLY,', '    ("POST", "/api/workspace/load"): _OWNER_AND_PROBE,'),
    ("gate: ack open to a probe", CALLERS,
     '    ("POST", "/api/notifications/ack"): _OWNER_ONLY,', '    ("POST", "/api/notifications/ack"): _OWNER_AND_PROBE,'),
    ("gate: sessions list open to a member", CALLERS,
     '    ("GET", "/api/sessions"): _OWNER_AND_PROBE, ', '    ("GET", "/api/sessions"): _MEMBER_TOO, '),
    ("gate: health public", CALLERS, '    ("GET", "/api/health"): _OWNER_AND_PROBE,', '    ("GET", "/api/health"): _PUBLIC,'),
    ("gate: not installed", APP, "    app.add_middleware(CallerGate)\n", ""),
    ("gate: log keeps control bytes", CALLERS,
     '    return _CONTROL_RE.sub("?", str(value or ""))[:limit]', '    return str(value or "")[:limit]'),
    ("gate: suite marker alone lowers the level", CALLERS,
     '_ip in ("127.0.0.1", "::1", "localhost") and SELF_TEST_UA in _ua', "SELF_TEST_UA in _ua"),
    ("role: an unknown mark is the owner", ULOG,
     "    return REQUESTER_OWNER if v == REQUESTER_OWNER else REQUESTER_MEMBER", "    return REQUESTER_OWNER"),
    ("route: the key check on the route always passes", ROUTES,
     "    if not _key_ok(agent.context.args.api_key, api_key):", "    if False:"),
    # ── bodies ──
    ("body: NaN accepted", BODIES, "parse_constant=_no_constant, ", ""),
    ("body: overflow accepted", BODIES, ", parse_float=_finite_float)", ")"),
    ("body: depth not checked", BODIES, "    if _deeper_than(value, MAX_DEPTH):", "    if False:"),
    ("body: surrogate accepted", BODIES, '    if "\\\\ud" in text or "\\\\uD" in text:', "    if False:"),
    ("body: a list passes as the object", BODIES,
     "    if not isinstance(value, dict):\n        raise BadBody(\"the body must be a JSON object\")\n", ""),
    ("body: any truthy value is a flag", BODIES,
     "    if isinstance(v, bool):\n        return v\n    raise BadBody(f\"{name} must be true or false\")",
     "    return bool(v)"),
    ("body: the 400 handler not installed", APP, "    app.add_exception_handler(BadBody, bad_body_response)", "    pass"),
    ("body: project routes parse the body themselves", PROJ, "route_class=StrictJSONRoute,", ""),
    ("body: game routes parse the body themselves", GAME, " route_class=StrictJSONRoute,", ""),
    ("body: any X-Request-ID accepted", ROUTES, "    if not _REQUEST_ID_RE.fullmatch(raw):", "    if False:"),
    # ── sessions ──
    ("sess: probe may use the owner's session in chat", ROUTES,
     '            if _caller == _PROBE and _existing is not None and _existing.kind != "probe":', "            if False:"),
    ("sess: probe may read/delete the owner's session", ROUTES,
     '    if sess is not None and _caller_kind(request.headers) == _PROBE and sess.kind != "probe":', "    if False:"),
    ("sess: delete skips the probe check", ROUTES,
     "            _refuse_probe_on_owner_session(request, _sess)\n", "            pass\n"),
    ("sess: a probe's chat session is stored as the owner's", ROUTES,
     '                              kind=("probe" if _caller == _PROBE else ""),', '                              kind="",'),
    ("sess: a probe's created session is the owner's", ROUTES,
     '                                 kind=("probe" if _caller_kind(request.headers) == _PROBE else ""))',
     '                                 kind="")'),
    ("sess: the owner's list shows probe sessions", SESS,
     '                    if kinds != "all" and (_kind == "probe") != (kinds == "probe"):', "                    if False:"),
    ("sess: a probe lists every session", ROUTES,
     '            "probe" if _caller_kind(request.headers) == _PROBE else "all" if include_probe else "owner"))',
     '            "all" if include_probe or _caller_kind(request.headers) == _PROBE else "owner"))'),
    ("sess: append not under the lock", SESS,
     "        with self._lock:\n            ok = self._append_turn(", "        if True:\n            ok = self._append_turn("),
    ("sess: a cleared session is written back", SESS,
     "        if started_at is not None and _deleted is not None and _deleted >= started_at:", "        if False:"),
    ("sess: chat passes no start time", ROUTES,
     "                              started_at=_sess_started, base_len=_sess_base)", "                              base_len=_sess_base)"),
    ("sess: delete leaves no tombstone", SESS,
     "                self._deleted_at[str(session_id)] = time.monotonic()\n", "                pass\n"),
    ("sess: a second turn stores the first one's message again", SESS,
     "        if type(base_len) is int and 0 <= base_len < len(sess.messages):", "        if False:"),
    ("sess: chat passes no base length", ROUTES,
     "                              started_at=_sess_started, base_len=_sess_base)", "                              started_at=_sess_started)"),
    ("sess: get answers another id's file", SESS,
     "            if str(d.get(\"id\") or session_id) != str(session_id):", "            if False:"),
    ("sess: append overwrites another id's file", SESS,
     "            if path.exists() and self._foreign(path, session_id):", "            if False:"),
    ("sess: delete removes another id's file", SESS,
     "            if path is None or not path.exists() or self._foreign(path, session_id):",
     "            if path is None or not path.exists():"),
    ("sess: create never evicts", SESS,
     "        self._evict(keep=sess.id)       # empty creates count toward the cap as they are made\n", ""),
    ("sess: eviction takes the oldest, empty or not", SESS,
     "                        groups[_probe].sort(key=lambda r: r[:3])", "                        groups[_probe].sort(key=lambda r: r[1:3])"),
    ("sess: eviction may drop the one just written", SESS,
     "                    if p.stem == keep:\n                        continue\n                    try:\n                        _busy = self.is_busy", "                    try:\n                        _busy = self.is_busy"),
    ("sess: eviction tells nobody", SESS, "                    if callable(_hook):", "                    if False:"),
    ("sess: the route wires no eviction hook", ROUTES,
     "            store.on_evict = lambda sid: _forget_conversation(context, sid)", "            pass"),
    ("sess: delete keeps the holds", ROUTES,
     "    forget_conversation_marks(session_id, key)      # §5AO: holds, handed-back marks, open previews\n", ""),
    ("marks: holds kept", MEM, "        _HOLDS.pop(sid, None)\n", ""),
    ("marks: handed-back kept", MEM, "            _HANDED_BACK.pop(_k, None)\n", "            pass\n"),
    ("marks: previews kept", MEM, "                _FORGET_PLANS.pop(_t, None)\n", "                pass\n"),
    ("marks: every conversation's handed-back mark cleared", MEM,
     "        for _k in [k for k in _HANDED_BACK if k[0] == sid]:", "        for _k in list(_HANDED_BACK):"),
    # ── stop ──
    ("stop: a probe stops the owner's turn", ROUTES,
     '    if _turn is not None and _caller == _PROBE and _turn.kind != "probe":', "    if False:"),
    ("stop: a probe's own id is not found", ROUTES,
     "        _rid = PROBE_REQUEST_PREFIX + _rid\n", "        pass\n"),
    ("stop: the owner's missing id is looked up as a probe's", ROUTES,
     "    if _rid and _caller == _PROBE and _reg.get(_rid) is None and not is_probe_request_id(_rid):",
     "    if _rid and _reg.get(_rid) is None and not is_probe_request_id(_rid):"),
    ("stop: a hard stop leaves the waiting request without an answer", ROUTES,
     "        if not _gtr_stop(agent).task_was_stopped(asyncio.current_task()):\n            raise\n", "        raise\n"),
    ("stop: every cancel is answered 409", ROUTES,
     "        if not _gtr_stop(agent).task_was_stopped(asyncio.current_task()):\n            raise\n", ""),
    ("stop: the registry marks no task", TURNS, "            self._stopped_tasks.add(turn.task)", "            pass"),
    # ── notices ──
    ("ack: answered ok when not saved", ROUTES,
     "    if not save_consumer_offset(consumers_path, consumer, watermark):", "    if save_consumer_offset(consumers_path, consumer, watermark) and False:"),
    ("ack: a failed save reports saved", ACT, '        logger.warning("consumer watermark save failed: %s", e)\n        return False',
     '        logger.warning("consumer watermark save failed: %s", e)\n        return True'),
    ("ack: any consumer name", ROUTES, "    if not isinstance(name, str) or not _CONSUMER_RE.fullmatch(name):", "    if False:"),
    ("ack: a non-integer watermark", ROUTES, "    if type(watermark) is not int:", "    if False:"),
    # ── outside call ──
    ("outside: a start never expires", LLM,
     "    if isinstance(started, (int, float)) and time.monotonic() - started > OUTSIDE_CALL_MAX_S:", "    if False:"),
    ("outside: expiry leaves the flag set", LLM, '        note_outside_call(llm, "end", "no end received")\n', ""),
    ("outside: never live", LLM,
     "        logger.warning(\"an outside call never ended: closed after %.0f s\", OUTSIDE_CALL_MAX_S)\n        return False\n    return True",
     "        logger.warning(\"an outside call never ended: closed after %.0f s\", OUTSIDE_CALL_MAX_S)\n        return False\n    return False"),
    # ── review round 2 ──
    ("r2: the task routes edit a release", PROJ,
     "    if not release_ok and store.is_a_release(proj):", "    if False:"),
    ("r2: a probe edits the owner's project", PROJ,
     "    if _request_origin(request) == \"probe\" and not (proj.get(\"metadata\") or {}).get(\"probe_created\"):\n        raise HTTPException(403, \"a probe changes only a project it created\")",
     "    if False:\n        raise HTTPException(403, \"a probe changes only a project it created\")"),
    ("r2: an archived release is not a release", "src/ghost_agent/memory/projects.py",
     "        return (status == ProjectStatus.ARCHIVED.value\n                and str(meta.get(\"archived_from\") or \"\").upper() == ProjectStatus.RELEASED.value)",
     "        return False"),
    # EQUIVALENT, not run: "the tool's archive-with-fields edits as the system" (`caller_edit=True` in the
    # tool's `update status=ARCHIVED` + fields). The tool's own release guard refuses that call before it
    # reaches the store (run 4: survived with 1202 passed), so the store rule there is a second layer.
    ("r2: an archive with metadata forgets where it came from", "src/ghost_agent/memory/projects.py",
     "                            merged[\"archived_from\"] = _prev_up      # as below, when the edit carries metadata too",
     "                            pass"),
    ("r2: archiving an archived release is an error again", "src/ghost_agent/memory/projects.py",
     "                if (caller_edit and _archived_release and set(fields) == {\"status\"}\n                        and status_norm == ProjectStatus.ARCHIVED.value):",
     "                if False:"),
    ("r2: the save writes what a load refuses (files)", ROUTES,
     "                    if _too_long:\n                        file_names = [n for n in file_names if n not in set(_too_long)]", "                    pass"),
    ("r2: the plan ignores the room under the sandbox", ROUTES,
     "                if not _loadable_member(rel, _room) and _loadable_member(rel):", "                if False:"),
    ("r3: the save does not know the room under the sandbox", ROUTES,
     "                _save_room = _load_path_room(sandbox_dir)", "                _save_room = None"),
    ("r3: a probe resumes or switches the owner's project", PROJ,
     "    proj = _owners_project_for_writing(store, pid, request, release_ok=True)     # a probe un-archived the owner's project",
     "    proj = store.get_project(pid)"),
    ("r3: a probe moves a conversation to the owner's project", PROJ,
     "    _owners_project_for_writing(store, pid, request, release_ok=True)     # a probe moves no conversation to the owner's project",
     "    pass"),
    ("r3: probes share the owner's session cap", SESS,
     "for _probe, cap in ((False, MAX_SESSIONS), (True, MAX_PROBE_SESSIONS)):", "for _probe, cap in ((False, MAX_SESSIONS - counts[True]), (True, MAX_PROBE_SESSIONS)):"),
    ("r3: archiving the archived tears down again", PROJ,
     '        archiving = str(proj.get("status") or "").upper() != "ARCHIVED"', "        archiving = True"),
    ("r2: a probe sees the owner's running tools", ROUTES, "                row[\"tools_now\"] = []\n", ""),
    ("r2: the static copy of a page takes the stored key", "interface/static/key.js",
     "    if (typeof win.GHOST_API_KEY !== 'string') return '';\n", ""),
    ("r2: the static copy of a page may be framed", IFACE,
     '            response.headers["X-Frame-Options"] = "DENY"\n            response.headers["Referrer-Policy"] = "no-referrer"\n', "            pass\n"),
    ("r2: a drop after the end marker is a failed reply", IFACE,
     '                    if t.get("saw_done"):\n                        t["upstream_ended"] = True      # its end marker is in the buffer\n                    else:',
     "                    if True:"),
    ("r2: a stop that names no turn marks a finished reply", IFACE,
     '        hit = [t for t in tasks if t.get("session_id") == session and not t.get("done")\n               and',
     '        hit = [t for t in tasks if t.get("session_id") == session\n               and'),
    ("r1i: the cookie alone proves the key", IFACE,
     '        proved = _key_matches(request.headers.get("x-ghost-key")) or _key_matches(cookie)\n        allowed = proved or _page_token_matches(cookie)',
     '        proved = _key_matches(request.headers.get("x-ghost-key")) or _key_matches(cookie) or _page_token_matches(cookie)\n        allowed = proved'),
    ("r1i: a stop word through the inbox marks nothing", IFACE, "    await _note_inbox_stop(request, resp)\n", ""),
    ("r1i: the stored key is not read", "interface/static/key.js",
     "            const kept = store.getItem(KEY_STORE) || '';", "            const kept = '';"),
    ("r3: a deep body is a bare 500 at the interface", IFACE,
     "    except (ValueError, UnicodeError, RecursionError):", "    except (ValueError, UnicodeDecodeError):"),
    ("r3: a body the agent cannot be sent is passed on", IFACE,
     '        json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")\n        return body', "        return body"),
    ("r3: a missing upload part is the framework's 422", IFACE,
     "app.add_exception_handler(_RequestValidationError, _form_error_handler)", "pass"),
    ("r4: a new empty session goes first", SESS,
     "                    if _n == 0 and _now_s - _st.st_mtime < EMPTY_SESSION_GRACE_S:", "                    if False:"),
    ("r4: a changed file is not read again", SESS,
     "                    if _hit and _hit[0] == _sig:", "                    if _hit:"),
    ("r4: every file is parsed on every append", SESS,
     "                        _facts[p.name] = (_sig, _n, _probe)\n", ""),
    ("r4: one unreadable entry switches eviction off", SESS,
     "                    except OSError:\n                        continue            # gone, or a dangling link", "                    except ZeroDivisionError:\n                        continue            # gone, or a dangling link"),
]

FILES = sorted({m[1] for m in MUTANTS})


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def restore():
    for rel in FILES:
        shutil.copyfile(os.path.join(PRISTINE, rel), os.path.join(TREE, rel))


def purge():
    for root, dirs, _ in os.walk(TREE):
        for d in list(dirs):
            if d == "__pycache__":
                shutil.rmtree(os.path.join(root, d), ignore_errors=True)
                dirs.remove(d)


def _sig(*_):
    restore()
    sys.exit("interrupted: tree restored")


for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(s, _sig)


def run_tests():
    import tempfile
    env = dict(os.environ, PYTHONPATH="src", GHOST_API_KEY="test-key", GHOST_HOME=tempfile.mkdtemp(prefix="m5ao-"))
    env.pop("FORCE_COLOR", None)
    try:
        r = subprocess.run([PY, "-m", "pytest", "-x", "-q", "--no-header", "-p", "no:cacheprovider",
                            "-n", "6", "--dist", "loadfile", *TESTS],
                           cwd=TREE, env=env, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return "KILLED", "the test run hung (timeout)"
    finally:
        shutil.rmtree(env["GHOST_HOME"], ignore_errors=True)
    out = r.stdout + r.stderr
    if "ERROR collecting" in out or "SyntaxError" in out:
        return "INVALID", out[-600:]
    m = re.search(r"(\d+) (failed|error)", out)
    if r.returncode != 0 and m:
        return "KILLED", f"{m.group(1)} failing: " + " ".join(re.findall(r"(?:FAILED|ERROR) (\S+)", out)[:3])
    if r.returncode == 0:
        return "SURVIVED", out.strip().splitlines()[-1][:120]
    return "INVALID", out[-600:]


if "--list" in ARGV:
    for i, m in enumerate(MUTANTS):
        print(i, m[0])
    sys.exit(0)

lo, hi = 0, len(MUTANTS)
if "--slice" in ARGV:
    a, b = ARGV[ARGV.index("--slice") + 1].split(":")
    lo, hi = int(a or 0), int(b or len(MUTANTS))

base = {rel: sha(os.path.join(PRISTINE, rel)) for rel in FILES}
restore()
purge()
try:
    for i in range(lo, hi):
        label, rel, old, new = MUTANTS[i]
        t0 = time.time()
        p = os.path.join(TREE, rel)
        src = open(p, encoding="utf-8").read()
        if src.count(old) != 1:
            print(f"[{i:3d}] MISSING   {label}  (anchor count {src.count(old)})", flush=True)
            continue
        open(p, "w", encoding="utf-8").write(src.replace(old, new))
        purge()
        ok = True
        if rel.endswith(".py") or rel == CLI:
            c = subprocess.run([PY, "-c", "import sys; compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')", p],
                               capture_output=True, text=True)
            if c.returncode != 0:
                ok = False
                print(f"[{i:3d}] INVALID   {label}  (compile: {c.stderr[-200:]})", flush=True)
        if ok:
            verdict, detail = run_tests()
            print(f"[{i:3d}] {verdict:9s} {label}  ({time.time()-t0:.0f}s) {detail}", flush=True)
        restore()
        purge()
        for r_, h in base.items():
            assert sha(os.path.join(TREE, r_)) == h, f"restore failed for {r_}"
finally:
    restore()
    purge()
