#!/usr/bin/env python3
"""§4XL battery — the agent-side fixes of the labs review round (leaf id per attempt, the lab wait of a task turn,
the silent-host notice, delete destroys production last, the live record, the removed actions).
Each mutant runs in its OWN copy of src/ outside the repo (PYTHONPATH points at the copy): the real src/ is never
mutated. No-op must SURVIVE, known-bad must DIE.
    python3 scripts/mutate_4xl.py [-jN] [all|check|rerun ID …]
"""
import concurrent.futures as cf
import os, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PT = 'src/ghost_agent/core/project_turns.py'
L = 'src/ghost_agent/tools/labs.py'
R = 'src/ghost_agent/tools/runs.py'
P = 'src/ghost_agent/tools/projects.py'
M = 'src/ghost_agent/memory/projects.py'
MUT = [
    ('CONTROL known-bad', L, '    if action in REMOVED_ACTIONS:\n        return ToolOutcome(', '    if False:\n        return ToolOutcome('),
    ('CONTROL no-op', PT, 'def task_leaf_id(', 'def task_leaf_id(  # no-op\n        '),
    # L1
    ('A1 leaf-id-stable', PT, '    return f"ptask-{str(task_id)[:12]}-a{secrets.token_hex(4)}"', '    return f"ptask-{str(task_id)[:12]}"'),
    ('A2 leaf-id-no-attempt-mark', PT, '    return f"ptask-{str(task_id)[:12]}-a{secrets.token_hex(4)}"', '    return f"ptask-{str(task_id)[:12]}-{secrets.token_hex(4)}"'),
    ('A3 turn-uses-task-id', PT, '    _leaf_id = task_leaf_id(tid)', '    _leaf_id = f"ptask-{str(tid)[:12]}"'),
    # L2
    ('B1 seen-not-kept', PT, '            _lab_seen[0], _lab_seen[1] = take_seen(_leaf_id.rsplit("-a", 1)[0])', '            take_seen(_leaf_id.rsplit("-a", 1)[0])'),
    ('B2 seen-not-taken', PT, '            _lab_seen[0], _lab_seen[1] = take_seen(_leaf_id.rsplit("-a", 1)[0])', '            _lab_seen[0], _lab_seen[1] = "", 0'),
    ('B3 wait-unwired', PT, '        if status == "IN_PROGRESS" and unattended and _lab_seen[0]:', '        if False:'),
    # (dropping `status == "IN_PROGRESS"` there is EQUIVALENT: every closed status returned above it)
    ('B5 no-max-rounds', PT, '        if rounds_of(store, project_id, tid) >= MAX_ROUNDS:', '        if False:'),
    ('B6 max-rounds-plus-one', PT, '        if rounds_of(store, project_id, tid) >= MAX_ROUNDS:', '        if rounds_of(store, project_id, tid) > MAX_ROUNDS:'),
    ('B7 no-hold', PT, '        set_hold(store, project_id, tid, code, said, need)     # the hold BEFORE the claim is released', '        pass'),
    ('B8 rounds-kept-after-give-up', PT, "            clear_rounds(store, project_id, tid)          # the owner's retry gets its waits again", '            pass'),
    ('B9 gave-up-not-needs-user', PT, '            plan.update_status(tid, TaskStatus.NEEDS_USER, result=_why, wait=("owner", code, _why))', '            plan.update_status(tid, TaskStatus.FAILED, result=_why)'),
    ('B10 steer-any-code', L, '                and str(getattr(out, "reason_code", "") or "") in REASON_TO_WAIT):', '                and True):'),
    ('B11 steer-outside-build', L, '        if (action == "create" and BUILD_KEY.get()', '        if (action == "create"'),
    ('B12 steer-any-action', L, '        if (action == "create" and BUILD_KEY.get()', '        if (BUILD_KEY.get()'),
    ('B13 steer-unwired', L, '        out = _lab_wait_steer(out, action)', '        pass'),
    ('B14 steer-prepended', L, '            return _with_text(out, str(out) + LAB_WAIT_STEER)', '            return _with_text(out, LAB_WAIT_STEER + str(out))'),
    ('B15 steer-plain-str', L, '            return _with_text(out, str(out) + LAB_WAIT_STEER)', '            return str(out) + LAB_WAIT_STEER'),
    # L4
    ('C1 notice-at-first', R, '            if polls >= 2 and not m.get("unknown_notified"):', '            if polls >= 1 and not m.get("unknown_notified"):'),
    ('C2 notice-at-third', R, '            if polls >= 2 and not m.get("unknown_notified"):', '            if polls >= 3 and not m.get("unknown_notified"):'),
    ('C3 notice-every-sweep', R, '            if polls >= 2 and not m.get("unknown_notified"):', '            if polls >= 2:'),
    ('C4 notified-unmarked', R, '                reg.set_meta(r["run_id"], unknown_notified=now)', '                pass'),
    ('C5 not-cleared-on-answer', R, '            reg.set_meta(row["run_id"], unknown_polls=None, unknown_since=None, unknown_notified=None)', '            pass'),
    ('C6 polls-not-counted', R, '            polls = int(m.get("unknown_polls") or 0) + 1', '            polls = 1'),
    ('C7 adopt-logs-every-time', R, '        if type(e).__name__ not in _ADOPT_QUIET:', '        if True:'),
    # L5
    ('D1 kept-lab-in-first-loop', P, '        if str(lab.get("lifetime") or "") != "kept" or not hard:\n            await _one(lab)', '        if True:\n            await _one(lab)'),
    ('D2 kept-destroyed-despite-left', P, '            if rep["live_left"]:\n                rep["notes"].append(f"kept lab {lab.get(\'lab_id\')}: left running', '            if False:\n                rep["notes"].append(f"kept lab {lab.get(\'lab_id\')}: left running'),
    ('D3 app-not-counted', P, '                    if _state not in _runs._ENDED:\n                        rep["live_left"].append(', '                    if False:\n                        rep["live_left"].append('),
    ('D4 app-check-error-passes', P, '            rep["live_left"].append("app runs (could not be checked)")', '            pass'),
    ('D5 delete-stops-app-first', P, '            if row["lifetime"] == "app":\n                # archive: production stays up.', '            if row["lifetime"] == "app" and not hard:\n                # archive: production stays up.'),
    ('D6 archive-app-not-kept-up', P, '                if not hard:\n                    rep["kept_up"].append(label)\n                continue', '                continue'),
    ('D7 kept-never-destroyed', P, '        if str(lab.get("lifetime") or "") == "kept" and hard:\n            if rep["live_left"]:', '        if False:\n            if rep["live_left"]:'),
    ('B16 rounds-not-reset', PT, '                if rounds_of(store, project_id, tid):\n                    clear_rounds(store, project_id, tid)', '                pass'),
    ('B17 stale-note-kept', PT, '            _drop_stale(_leaf_id.rsplit("-a", 1)[0])', '            pass'),
    ('A4 later-attempt-refused', R, '    base = leaf.rsplit("-a", 1)[0]\n    return leaf.startswith("ptask-") and any(', '    return False\n    return leaf.startswith("ptask-") and any('),
    ('A6 restart-loses-the-tag', R, '            and old.rsplit("-a", 1)[0] == cur.rsplit("-a", 1)[0]):\n        return cur', '            and old.rsplit("-a", 1)[0] == cur.rsplit("-a", 1)[0]):\n        return None'),
    ('A7 restart-keeps-dead-tag', R, '            and old.rsplit("-a", 1)[0] == cur.rsplit("-a", 1)[0]):\n        return cur', '            and old.rsplit("-a", 1)[0] == cur.rsplit("-a", 1)[0]):\n        return old'),
    ('A8 any-build-takes-the-tag', R, '    if (old.startswith("ptask-") and cur.startswith("ptask-")\n            and old.rsplit("-a", 1)[0] == cur.rsplit("-a", 1)[0]):', '    if (old.startswith("ptask-") and cur.startswith("ptask-")):'),
    ('A9 wall-strict-change', R, '    _leaf = str(_leaf_meta().get("leaf") or "")\n    if _leaf and not _leaf_started(_leaf, row):\n        # review: an autopilot build (leaf) stops/restarts only the runs IT started', '    _leaf = str(_leaf_meta().get("leaf") or "")\n    if _leaf and _leaf not in (_row_leaf(row), _row_started_leaf(row)):\n        # review: an autopilot build (leaf) stops/restarts only the runs IT started'),
    ('A10 only-started-leaf-half', R, '    mine = (_row_leaf(row), _row_started_leaf(row))\n    if leaf in mine:', '    mine = (_row_started_leaf(row),)\n    if leaf in (_row_leaf(row), _row_started_leaf(row)):'),
    ('B18 rounds-reset-on-any-exit', PT, '            if not _lab_seen[0] and not exit_kind:', '            if not _lab_seen[0]:'),
    ('C8 silent-line-every-sweep', R, '        if first_unseen or _told:', '        if True:'),
    ('C9 silent-line-never', R, '        if first_unseen or _told:', '        if False:'),
    ('C10 silent-line-reads-down-notice', R, '        if first_unseen or _told:', '        if first_unseen or out.get("notified"):'),
    ('D8 unchecked-called-still-there', P, '(f"its kept lab could not be checked — {str(_note)[:120]}" if _state == "unknown"', '(f"its kept lab is still there" if _state == "unknown"'),
    ('F4 410-not-rejected', L, '    rejected = status in (400, 401, 403, 404, 410) or code in', '    rejected = status in (400, 401, 403, 404) or code in'),
    ('F5 removed-code-not-rejected', L, '                                                               "not_keepable", "removed")', '                                                               "not_keepable")'),
    ('A5 any-task-may-stop', R, 'any(str(x).startswith("ptask-") and str(x).rsplit("-a", 1)[0] == base', 'any(str(x).startswith("ptask-")'),
    ('E7 app-op-does-not-clear', R, '        _app_gone(context, row, state)                    # §4XL L6: this path probes without `_probed`', '        pass'),
    ('G1 gone-never-an-answer', L, '    out = _gone_is_the_answer(context, out, action, lab_id, owner or origin)', '    pass  #'),
    ('G2 any-action-gone-ok', L, '        if action not in ("status", "destroy") or str(getattr(out, "reason_code", "") or "") != "lab_unknown_lab":', '        if str(getattr(out, "reason_code", "") or "") != "lab_unknown_lab":'),
    ('G3 any-error-gone-ok', L, '        if action not in ("status", "destroy") or str(getattr(out, "reason_code", "") or "") != "lab_unknown_lab":', '        if action not in ("status", "destroy"):'),
    ('G4 open-row-is-gone', L, '        if not row or not row.get("destroyed_at"):\n            return out', '        if not row:\n            return out'),
    ('G5 stale-leftovers-note-never-gone', L, '        if not row or not row.get("destroyed_at"):\n            return out', '        if not row or not row.get("destroyed_at") or row.get("leftovers"):\n            return out'),
    ('G6 host-changed-is-gone', L, '        if by.startswith("host_changed"):\n            return out', '        if False:\n            return out'),
    ('G7 anyones-destroy-answers-status', L, '        elif by and by == str(caller or ""):', '        elif by:'),
    ('G8 own-destroy-compared-to-owner-only', L, '    out = _gone_is_the_answer(context, out, action, lab_id, owner or origin)', '    out = _gone_is_the_answer(context, out, action, lab_id, owner)'),
    ('G9 destroy-held-to-status-rule', L, '        if action == "destroy":\n            text = (f"{lab_id} is GONE', '        if action == "destroy" and by == str(caller or ""):\n            text = (f"{lab_id} is GONE'),
    ('G10 destroyed-row-still-belongs', L, '        if (action == "destroy" and row.get("destroyed_at")\n', '        if (False and row.get("destroyed_at")\n'),
    ('G11 wall-open-for-every-action', L, '        if (action == "destroy" and row.get("destroyed_at")\n', '        if (row.get("destroyed_at")\n'),
    ('G12 wall-open-for-an-open-row', L, '        if (action == "destroy" and row.get("destroyed_at")\n', '        if (action == "destroy"\n'),
    ('G14 wall-open-for-host-changed', L, """                and not str(row.get("destroyed_by") or "").startswith("host_changed")):""", '                and True):'),
    ('G15 gone-pass-before-the-probe-rule', L, """        if who == "probe" and row and str(row.get("origin") or "") != "probe":\n            return f"{lab_id} was not made by a probe — a probe touches only labs it made."\n        if not theirs:""", '        if not theirs:'),
    # L6
    ('E1 gone-on-any-state', R, '        if state != "lost" or row.get("backend") != "labs_app" or not owner.startswith("project:"):', '        if row.get("backend") != "labs_app" or not owner.startswith("project:"):'),
    ('E2 gone-any-lab', R, '        if callable(clear) and clear(owner[len("project:"):], lab_id=str(row.get("place") or "")):', '        if callable(clear) and clear(owner[len("project:"):], lab_id=""):'),
    ('E3 probe-does-not-clear', R, '        _app_gone(context, row, state)\n    _keep_app_address(reg, row, detail)\n    return state, note, detail', '    _keep_app_address(reg, row, detail)\n    return state, note, detail'),
    ('E4 sweep-does-not-clear', R, '        _app_gone(context, row, state)\n        _keep_app_address(reg, row, detail)', '        _keep_app_address(reg, row, detail)'),
    ('E5 clear-ignores-lab', M, '            if isinstance(live, dict) and (not lab_id or not live.get("lab_id")', '            if isinstance(live, dict) and (True or not live.get("lab_id")'),
    ('E6 clear-returns-false', M, '    def clear_live(self, project_id: str, lab_id: str = "") -> bool:', '    def clear_live(self, project_id: str, lab_id: str = "") -> bool:\n        return False'),
    # removal + host codes + U1
    ('F1 removed-not-rejected', L, '"sent.", status=OutcomeStatus.REJECTED, reason_code="lab_removed", world_changed=False)', '"sent.", status=OutcomeStatus.FAILED, reason_code="lab_removed", world_changed=False)'),
    ('F2 new-refusals-failed', L, '    rejected = status in (400, 401, 403, 404, 410) or code in ("owner_only", "bad_request", "app_exists",\n                                                               "not_keepable", "removed")', '    rejected = status in (400, 401, 403, 404) or code in ("owner_only", "bad_request")'),
    ('F3 put-hint-gone', L, '                               + " To publish a whole new version use `lab deploy` (params.folder) instead of "\n                                 "putting files one by one; nothing needs copying into /data.",', '                               ,'),
]
PINS = ["tests/test_4xl_labs_fixes.py", "tests/test_4sx_d2_inventory.py", "tests/test_4sx_d3_kept.py",
        "tests/test_4ul_autopilot_turns.py", "tests/test_4sx_d4_autopilot_labs.py", "tests/test_4ud_labs.py",
        "tests/test_project_delete_and_guard.py", "tests/test_project_delete_ungated.py"]
PY = os.environ.get("GHOST_TEST_PYTHON") or sys.executable


def _run(m, base):
    lab, f, old, new = m
    tree = tempfile.mkdtemp(prefix="mut4xl-", dir=base)
    try:
        shutil.copytree(os.path.join(ROOT, "src"), os.path.join(tree, "src"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        p = os.path.join(tree, f)
        s = open(p).read()
        open(p, "w").write(s.replace(old, new, 1))
        env = dict(os.environ, PYTHONPATH=os.path.join(tree, "src"), PYTHONDONTWRITEBYTECODE="1",
                   GHOST_API_KEY="x", GHOST_HOME=tempfile.mkdtemp(prefix="gh-", dir=tree))
        env.pop("FORCE_COLOR", None)
        r = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *PINS], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=900)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        first = next((ln for ln in r.stdout.splitlines() if ln.startswith("FAILED") or ln.startswith("ERROR")), "")
        return lab, r.returncode, tail, first
    finally:
        shutil.rmtree(tree, ignore_errors=True)


def main():
    args = sys.argv[1:] or ["all"]
    workers = 6
    if args[0].startswith("-j"):
        workers = int(args[0][2:]); args = args[1:] or ["all"]
    originals = {f: open(os.path.join(ROOT, f)).read() for f in sorted({m[1] for m in MUT})}
    bad = [(lab, originals[f].count(old)) for lab, f, old, new in MUT if originals[f].count(old) != 1]
    if args[0] == "check" or bad:
        print("anchors:", "OK" if not bad else bad); sys.exit(1 if bad else 0)
    want = set(args[1:])
    batch = [m for m in MUT if m[0].split(" ")[0] in want or m[0].startswith("CONTROL")] if args[0] == "rerun" else MUT
    base = tempfile.mkdtemp(prefix="battery4xl-")
    killed = survived = 0
    wrong = []
    with cf.ThreadPoolExecutor(workers) as ex:
        for lab, rc, tail, first in ex.map(lambda m: _run(m, base), batch):
            dead = rc == 1
            if rc not in (0, 1):
                wrong.append(f"{lab}: pytest exit {rc} ({tail})")
            if lab == "CONTROL no-op":
                if dead:
                    wrong.append(f"no-op control DIED: {first or tail}")
                print(f"{'ok ' if not dead else 'BAD'} {lab}: {'survived' if not dead else 'died'}")
                continue
            killed += dead; survived += (not dead)
            print(f"{'KILLED  ' if dead else 'SURVIVED'} {lab}  {first[:150] if dead else tail}")
    shutil.rmtree(base, ignore_errors=True)
    n = len([m for m in batch if m[0] != "CONTROL no-op"])
    print(f"\n{killed}/{n} killed, {survived} survived" + ("".join("\n  " + w for w in wrong)))
    sys.exit(1 if (survived or wrong) else 0)


if __name__ == "__main__":
    main()
