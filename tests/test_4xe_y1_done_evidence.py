"""§4XE (fixer Y1): the DONE / evidence decisions of a project task turn — THE RULE (one sentence, used by the
gate, the hold, the refusal, the task prompt and the docs): "The LAST run of the project's code after the task's
last edit must have SUCCEEDED."

- per TASK, not per turn: the task's last-edit and first-claim times are kept on the task (`TASK_EDITS_EVENT`)
- a check has a result (ok / fail / pending), by an EXIT CODE (r4, operator): execute (exit), a request that
  reaches the project's running server (curl / the browser), `run collect` (or status / logs once finished) of a job
  started after the edit whose command is the project's; an install only when the task wrote nothing. A server's
  start / restart / status / logs is never a check (the refusal says how to check it)
- the verdict reads the LAST check; the wording names the case (failed / no result / old run / nothing ran /
  only a started server); a last run that FAILED is held as failed (no recheck hold)
- code_claims: a collect backs only the writes before its job started; a server's files are backed by a request
  that reached its port (the gate's reader, `reaches_local`)
- stale deliverable: what touches a file names it exactly (no folder of a server, no URL suffix)

The reviewer's r1 repros (scratchpad xe_r1/a) are here with their assertions flipped.

Behaviour over the real watch, the real run registry (temp memory dir) and, where a run is started, the real `run`
tool over the fake sandbox of the §4XD tests.
"""
from __future__ import annotations

import contextlib
import os
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghost_agent.core import project_turns as PT  # noqa: E402
from ghost_agent.core import request_scope as RS  # noqa: E402
from ghost_agent.core import task_deliverable as TD  # noqa: E402
from ghost_agent.core import code_claims as CC  # noqa: E402
from ghost_agent.memory.run_registry import registry_for  # noqa: E402
from ghost_agent.tools import runs as R  # noqa: E402
from ghost_agent.tools.outcome import OutcomeStatus as S, ToolOutcome  # noqa: E402

WRITE = ("file_system", {"operation": "write", "path": "app.py", "content": "x"},
         ToolOutcome("SUCCESS: Wrote app.py", status=S.OK, world_changed=True))


@pytest.fixture
def ctx(tmp_path):
    """A project request's context (owner project:p1) with a real run registry, installed as the request scope."""
    mem = tmp_path / "memory"
    mem.mkdir()
    c = SimpleNamespace(args=SimpleNamespace(labs_host="", labs_key_file=""), memory_dir=mem,
                        sandbox_dir=tmp_path / "sbx", sandbox_manager=None, tor_proxy=None,
                        current_project_id="p1", conversation_key="", project_store=None, scratchpad=None)
    tok = RS.install(RS.RequestScope(project_id="p1", origin="unattended", context=c))
    yield c
    RS.reset(tok)


def _row(ctx, name, *, started, lifetime="job", state="running", note="", command="pytest -q", backend="jobs",
         ref=None, port=None, owner="project:p1"):
    """A run row of project p1 that started at ``started`` (wall clock)."""
    reg = registry_for(ctx)
    rid = reg.add(name=name, place="workspace", lifetime=lifetime, command=command, port=port, owner=owner,
                  origin="autopilot", backend=backend, backend_ref=ref or name)
    with contextlib.closing(sqlite3.connect(str(reg.path))) as c, c:
        c.execute("UPDATE runs SET started_at=? WHERE run_id=?", (started, rid))
    if state != "running":
        reg.set_state(rid, state, note)
    return rid


#: §4XE r5 A: a start time after every edit a test makes (a server started before the edit runs the old code)
LATER = 60.0


def _live(ctx, port=8100, name="web", command="python app.py", started=None, **kw):
    """§4XE r5: a LIVE server of project p1 holding ``port``, started now (or at ``started``)."""
    return _row(ctx, name, started=time.time() if started is None else started, lifetime="server",
                backend="services", command=command, port=port, **kw)


@pytest.fixture
def own(ctx):
    """The request scope of project p1 with its own live server on :8100 (started after the test's edits)."""
    _live(ctx, started=time.time() + LATER)
    return ctx


def _watch(**kw):
    return PT._TurnWatch("p1", "t1", unattended=True, description=kw.pop("description", "fix app → app.py"),
                         kind=kw.pop("kind", "build"), **kw)


def _collect_ok(name="t"):
    return R._out(f"[run {name} exited exit=0]\nEXIT CODE: 0\nok", S.OK, changed=False)


def _refusal(w):
    return str(w.done_gate("task_update", {"task_id": "t1", "status": "DONE", "result": "done"}) or "")


# ── THE RULE: the LAST check after the last edit decides ───────────────────────────────────────────────────────

def _ex(code: int):
    return ToolOutcome(f"EXIT CODE: {code}\n" + ("ok" if code == 0 else "Traceback"),
                       status=S.OK if code == 0 else S.FAILED)


def test_a_later_failure_after_a_success_wins():
    """r1 #6 flipped: a failing run after a passing one — the last run FAILED."""
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "python app.py"}, _ex(0), touches=True)
    w.note("execute", {"command": "pytest -q"}, _ex(1), touches=True)
    ref = _refusal(w)
    assert not w.verified
    assert "the last run after your last edit FAILED: `pytest -q` (exit 1)" in ref
    assert "Fix it and run it again, or close the task FAILED" in ref


def test_a_later_success_after_a_failure_wins():
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "pytest -q"}, _ex(1), touches=True)
    w.note("execute", {"command": "pytest -q"}, _ex(0), touches=True)
    assert w.verified and _refusal(w) == ""


def test_a_failed_run_is_said_held_and_verdicted_as_failed():
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "python -m pytest -q"}, _ex(1), touches=True)
    st, note = w.close_verdict("t1")
    assert st.value == "NEEDS_USER" and "FAILED: `python -m pytest -q` (exit 1)" in note
    assert note.endswith("not closed unattended") and "no verification command ran" not in note
    _refusal(w)
    held = w.held[PT._canon("t1")]
    # r4: held AS FAILED — not a kind the owner's next run closes on its files (`HOLD_KINDS_RECHECKED`)
    from ghost_agent.core.project_advancer import HOLD_KINDS_RECHECKED
    assert held["kind"] == PT.FAILED_CHECK_HOLD not in HOLD_KINDS_RECHECKED and "(exit 1)" in held["why"]


def test_a_promoted_execute_still_running_has_no_result_yet():
    """r1 #9 flipped: a still-running (promoted) execute is no result — never "FAILED", never "close FAILED"."""
    from ghost_agent.tools.execute import _promoted_result
    w = _watch()
    w.note(*WRITE)
    res = _promoted_result({"id": "job-abc12345", "log": "/tmp/x.log", "deadline_at": 0}, 600, "partial",
                           "job-abc12345")
    assert res.status is S.UNRESOLVED
    w.note("execute", {"command": "pytest -q"}, res, touches=True)
    ref = _refusal(w)
    assert not w.verified
    assert "`job-abc12345` (`pytest -q`) has no result yet — check it again with `run status` / `run collect`" in ref
    assert "FAILED" not in ref


def test_a_stored_failed_execute_reads_by_its_exit():
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "python app.py"}, "EXIT CODE: 2\nTraceback", touches=True)
    assert "FAILED: `python app.py` (exit 2)" in _refusal(w)


def test_nothing_ran_since_the_edit_vs_during_the_task():
    w = _watch()
    w.note(*WRITE)
    ref = _refusal(w)
    assert "nothing of this project ran since your last edit" in ref and "close the task FAILED" not in ref
    assert "nothing of this project ran during this task" in _refusal(_watch(description="Restart the API"))


def test_a_write_after_a_run_in_the_same_command_leaves_nothing_since_the_edit():
    w = _watch()
    w.note("execute", {"command": "pytest -q; echo x > app.py"}, _ex(1), touches=True)
    assert w.last_write > 0 and "nothing of this project ran since your last edit" in _refusal(w)


def test_a_run_that_is_not_the_projects_is_not_a_check(tmp_path):
    (tmp_path / "app.py").write_text("print(1)")
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    w.note("execute", {"command": "python3 -c 'print(1)'"}, _ex(0))
    assert not w.verified
    w.note("execute", {"command": "python3 app.py"}, _ex(0))
    assert w.verified


# ── `run`: start / restart by its command; collect / logs / status of a run started after the edit ────────────

_START_OK = R._out("[run web started — server in the workspace, port 8100, run_x]", S.OK, changed=True)
#: a start that listens on no port (`sleep 3600` never binds one)
_PORTLESS = R._out("[run idle started — server in the workspace, portless, run_1]", S.OK, changed=True)
_SLOW = R._out("[run web started] NOT listening on :8100 yet after ~6 s; its process is running", S.UNRESOLVED,
               changed=True, code="run_not_listening_yet")


def test_a_start_of_an_unrelated_program_is_not_a_check(tmp_path):
    """r1 #1 flipped: `run start` of `sleep 3600` is no run of the project's code (r4: no start is)."""
    args = {"action": "start", "name": "idle", "command": "sleep 3600", "lifetime": "server"}
    res = R._out("[run idle started — server in the workspace, portless, run_1]", S.OK, changed=True)
    for root in (None, tmp_path):
        (tmp_path / "app.py").write_text("x")
        w = _watch(root=root)
        w.note(*WRITE)
        w.note("run", args, res)
        assert not w.verified and "a started server is not a check" in _refusal(w)


def test_a_slow_start_has_no_result_yet_in_the_gate_and_in_the_claim(ctx):
    """r1 #2 → r4: a slow start is no check (no pending either) and backs no claim; its status is no check."""
    args = {"action": "start", "name": "web", "command": "pip install -r requirements.txt && python app.py",
            "lifetime": "server"}
    w = _watch()
    w.note(*WRITE)
    w.note("run", args, _SLOW)
    ref = _refusal(w)
    assert not w.verified and w.last is None and "a started server is not a check" in ref and "FAILED" not in ref
    tr = [{"name": "file_system", "arguments": WRITE[1], "content": "SUCCESS: Wrote 1 chars to 'app.py'."},
          {"name": "run", "arguments": dict(args, where="workspace"), "content": _SLOW}]
    assert "never run" in CC.unbacked_claim_note("I tested it and it works.", tr)[0]
    _row(ctx, "web", started=time.time() + 1, lifetime="server", backend="services", command="python app.py")
    w.note("run", {"action": "status", "name": "web"}, R._out("web: listening", S.OK, changed=False))
    assert not w.verified


@pytest.mark.parametrize("res", [
    R._out("RUN ERROR: the server web did not come up", S.FAILED, changed=True, code="run_service_failed"),
    R._out("RUN UNRESOLVED — state unknown", S.UNRESOLVED, changed=False, code="run_no_answer"),
    R._refuse("`command` is required"),
    R._refuse("a run named 'web' is already running", "run_exists"),
])
def test_a_start_that_did_not_come_up_is_said_by_its_case(res, ctx):
    """r4: a start that failed is no check either way — nothing ran, never "FAILED" (its curl would say so)."""
    _row(ctx, "web", started=time.time() - 60, lifetime="server", backend="services", command="python app.py")
    for act in ("start", "restart"):
        w = _watch()
        w.note(*WRITE)
        w.note("run", {"action": act, "name": "web", "command": "python app.py", "lifetime": "server"}, res)
        ref = _refusal(w)
        assert not w.verified and "nothing of this project ran" in ref and "FAILED" not in ref, (act, str(res))


def test_a_started_job_is_not_a_check_its_collect_is(ctx):
    w = _watch()
    w.note(*WRITE)
    w.note("run", {"action": "start", "name": "t", "command": "pytest", "lifetime": "job", "where": "workspace"},
           R._out("[run t started — job]", S.OK, changed=True))
    assert not w.verified and "job t is still running — collect it (run collect name=t) when it finishes" in \
        _refusal(w)                                      # r6: not "nothing ran"
    _row(ctx, "t", started=time.time() + 1, state="exited", note="exit 0")
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok())
    assert w.verified


def test_a_restart_judges_the_command_its_run_row_stored(own, tmp_path):
    ctx = own
    """r4: a restart is no check, whatever its row runs; the request that reaches it after is."""
    (tmp_path / "app.py").write_text("x")
    restarted = R._out("[run web restarted — port 8100, run_y]", S.OK, changed=True)
    _row(ctx, "web", started=time.time() - 60, lifetime="server", backend="services", command="python3 app.py")
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    w.note("run", {"action": "restart", "name": "web"}, restarted)
    assert not w.verified and "a started server is not a check" in _refusal(w)
    w.note("browser", {"action": "navigate", "url": "http://127.0.0.1:8100/"}, ToolOutcome.ok("STATUS: OK"))
    assert w.verified


def test_a_collect_of_a_job_started_after_the_edit_is_a_check_by_its_exit(ctx):
    w = _watch()
    w.note(*WRITE)
    _row(ctx, "t", started=time.time() + 1, state="exited", note="exit 0")
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok())
    assert w.verified
    w.note("run", {"action": "collect", "name": "t"},
           R._out("[run t exited exit=1]\nEXIT CODE: 1\nTraceback", S.FAILED, changed=False, code="run_job_failed"))
    assert not w.verified and "FAILED: `run collect name=t` (exit 1)" in _refusal(w)
    w.note("run", {"action": "collect", "name": "t"},
           R._out("[run t exited]\nEXIT CODE: none", S.UNRESOLVED, changed=False, code="run_exit_unknown"))
    assert not w.verified and "`run collect name=t` has no result yet" in _refusal(w)
    w.note("run", {"action": "collect", "name": "t"}, "[run t exited exit=1]\nEXIT CODE: 1\nTraceback")
    assert "FAILED" in _refusal(w)                       # a stored text by its exit


def test_a_collect_of_a_job_started_before_the_edit_says_run_it_again(ctx):
    _row(ctx, "t", started=time.time() - 60, state="exited", note="exit 0")
    w = _watch()
    w.note(*WRITE)
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok())
    ref = _refusal(w)
    assert not w.verified
    assert "`run collect name=t` read a run that started before your last edit — run it again" in ref
    assert "close the task FAILED" not in ref


def test_a_collect_whose_run_is_not_on_record_is_not_said_failed(ctx):
    """r1 #10 flipped: an unknown row is not a failure."""
    w = _watch()
    w.note(*WRITE)
    w.note("run", {"action": "collect", "name": "tests"},
           R._out("[run tests exited exit=0]\nEXIT CODE: 0", S.OK, changed=False), touches=True)
    ref = _refusal(w)
    assert not w.verified and "is not on record here" in ref
    assert "did not succeed" not in ref and "close the task FAILED" not in ref


def test_logs_and_status_of_a_server_started_after_the_edit(ctx):
    """r4: a server's logs / status are no check (running, or ended); a FINISHED job's are its exit (r3 F)."""
    w = _watch()
    w.note(*WRITE)
    _row(ctx, "web", started=time.time() + 1, lifetime="server", backend="services")
    w.note("run", {"action": "logs", "name": "web"}, R._out("[run web logs]\nserving", S.OK, changed=False))
    assert not w.verified and w.last is None
    _row(ctx, "dead", started=time.time() + 1, lifetime="server", backend="services", state="failed", note="crash")
    w.note("run", {"action": "status", "name": "dead"}, R._out("dead: failed", S.OK, changed=False))
    assert w.last is None and "FAILED" not in _refusal(w)
    _row(ctx, "j", started=time.time() + 1, state="exited", note="exit 0")
    w2 = _watch()
    w2.note(*WRITE)
    w2.note("run", {"action": "logs", "name": "j"}, R._out("[run j logs]\nok", S.OK, changed=False))
    assert w2.verified


def test_the_jobs_and_manage_services_names_count_like_run(ctx, tmp_path):
    (tmp_path / "app.py").write_text("x")
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    _row(ctx, "job-abc123", started=time.time() + 1, state="exited", note="exit 0")
    w.note("jobs", {"action": "collect", "job_id": "job-abc123"}, _collect_ok("job-abc123"))
    assert w.verified
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    w.note("manage_services", {"action": "start", "name": "Web", "command": "python3 app.py"}, _START_OK)
    assert not w.verified and "a started server is not a check" in _refusal(w)   # r4: as `run start`
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    _row(ctx, "named", started=time.time() + 1, state="exited", note="exit 0", ref="job-def456")
    w.note("jobs", {"action": "result", "id": "job-def456"}, _collect_ok("named"))
    assert w.verified                                    # a run row filed under its backend id


def test_a_run_name_is_looked_up_once_per_turn(ctx, monkeypatch):
    """m4: one registry lookup per run name per turn for collects (a start / restart / logs / status re-read)."""
    calls = []
    real = PT.run_row_of
    monkeypatch.setattr(PT, "run_row_of", lambda *a, **k: calls.append(a[1].get("name")) or real(*a, **k))
    _row(ctx, "t", started=time.time() - 60, state="exited", note="exit 0")
    w = _watch()
    w.note(*WRITE)
    for _ in range(5):
        w.note("run", {"action": "collect", "name": "t"}, _collect_ok())
    assert calls == ["t"]


async def test_logs_of_a_real_server_count_only_when_it_started_after_the_edit(tmp_path):
    """The real `run` tool over the §4XD fake sandbox: r4 — a server's logs are no check, old or fresh."""
    from test_4xd_runs_x1 import _ctx, _sandbox, _start
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    tok = RS.install(RS.RequestScope(conversation_key=c.conversation_key, origin="owner", context=c))
    try:
        w = PT._TurnWatch("p1", "t1", unattended=True, description="x → app.py", kind="build")
        assert (await _start(c, name="old")).status is S.OK
        time.sleep(0.01)
        w.note(*WRITE)
        w.note("run", {"action": "logs", "name": "old"}, await R.tool_run(c, action="logs", name="old"))
        assert not w.verified and "nothing of this project ran since your last edit" in _refusal(w)
        time.sleep(0.01)
        assert (await _start(c, name="fresh")).status is S.OK
        w.note("run", {"action": "logs", "name": "fresh"}, await R.tool_run(c, action="logs", name="fresh"))
        assert not w.verified and w.last is None
    finally:
        RS.reset(tok)


# ── per TASK, not per turn ──────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def task(tmp_path):
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "psb")
    pid = store.create_project("P")
    tid = store.add_task(pid, "fix app → app.py")
    return store, pid, tid


def _turn(task, **kw):
    store, pid, tid = task
    return PT._TurnWatch(pid, tid, unattended=True, description=kw.pop("description", "fix app → app.py"),
                         kind="build", store=store, **kw)


def _refuse_task(w):
    return str(w.done_gate("task_update", {"task_id": w.task_id, "status": "DONE", "result": "d"}) or "")


def test_a_later_turn_reads_a_job_started_in_an_earlier_turn_of_the_task(ctx, task):
    """r1 #3 flipped: turn 1 started the job (and timed out), turn 2 collects it — during the task, a check."""
    t1 = _turn(task, description="Run the benchmark")
    t1.first_claim_at = time.time() - 120
    t1.keep_task_edits()
    _row(ctx, "bench", started=time.time() - 30, state="exited", note="exit 0")
    t2 = _turn(task, description="Run the benchmark")
    t2.note("run", {"action": "collect", "name": "bench"}, _collect_ok("bench"))
    assert t2.verified and _refuse_task(t2) == ""


def test_an_install_in_a_later_turn_does_not_close_code_an_earlier_turn_wrote(task):
    """r1 #4 flipped: the TASK wrote app.py (turn 1); an install in turn 2 is not its run."""
    t1 = _turn(task)
    t1.note(*WRITE)
    t1.keep_task_edits()
    t2 = _turn(task)
    assert not t2.wrote_nothing()
    t2.note("execute", {"command": "pip install -r requirements.txt"}, _ex(0))
    assert not t2.verified and "nothing of this project ran since your last edit" in _refuse_task(t2)
    t2.note("execute", {"command": "python app.py"}, _ex(0), touches=True)
    assert t2.verified


def test_a_collect_in_a_later_turn_of_a_job_started_before_the_tasks_edit_is_old(ctx, task):
    _row(ctx, "t", started=time.time() - 60, state="exited", note="exit 0")
    t1 = _turn(task)
    t1.note(*WRITE)
    t1.keep_task_edits()
    t2 = _turn(task)
    t2.note("run", {"action": "collect", "name": "t"}, _collect_ok())
    assert not t2.verified and "started before your last edit — run it again" in _refuse_task(t2)


def test_the_task_edits_are_kept_once_and_only_when_they_change(task):
    store, pid, tid = task
    count = lambda: len([e for e in store.list_events(pid, limit=50) if e["type"] == PT.TASK_EDITS_EVENT])
    t1 = _turn(task)
    t1.keep_task_edits()
    t1.keep_task_edits()
    assert count() == 1                                  # the first claim, once
    t2 = _turn(task)
    first = t2.first_claim_at
    t2.keep_task_edits()
    assert count() == 1 and first == t1.first_claim_at   # nothing changed: nothing written
    t2.note(*WRITE)
    t2.keep_task_edits()
    assert count() == 1 and _turn(task).last_write_at == t2.last_write_at   # r2 m5: only the newest kept


# ── installs, scratch writes ────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cmd", ["pip install -r requirements.txt", "python3 -m pip install flask",
                                 "uv pip install x", "cd web && npm ci", "pnpm install", "pip -q install flask",
                                 "npm --silent ci"])
def test_an_install_is_the_run_of_a_task_that_writes_nothing(cmd):
    w = _watch(description="Install the dependencies")
    w.note("execute", {"command": cmd}, _ex(0))
    assert w.verified, cmd
    w = _watch(description="Install the dependencies")
    w.note("execute", {"command": cmd}, _ex(1))
    assert not w.verified and "FAILED" in _refusal(w)
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": cmd}, _ex(0))
    assert not w.verified, cmd


@pytest.mark.parametrize("cmd", ["pip install x || true", "pip install x; true", "pip install x | tail -3",
                                 "pip list", "npm test", "pip --version", "echo pip install", "python -m pytest"])
def test_a_masked_install_or_no_install_is_not_one(cmd):
    """m5: `|| true` / `; true` / a pipe hide the install's exit."""
    assert not PT.installs_something(cmd), cmd


def test_a_redirect_to_a_scratch_file_is_not_a_project_write(tmp_path):
    (tmp_path / "app.py").write_text("x")
    w = _watch(root=tmp_path)
    w.note("execute", {"command": "python3 app.py > /tmp/out.txt"}, _ex(0))
    assert w.last_write < 0 and w.verified


def test_a_check_after_the_refused_done_is_seen_by_the_hold():
    w = _watch(description="Install the dependencies")
    _refusal(w)
    held = dict(w.held[PT._canon("t1")])
    w.note("execute", {"command": "pip install x"}, _ex(0))
    assert w.checked_since(held)


def test_the_task_prompt_and_the_refusal_say_the_rule():
    proj = {"id": "p1", "title": "P"}
    nxt = SimpleNamespace(id="t1", description="fix → app.py", kind="build")
    unattended = PT.task_turn_prompt(proj, nxt, "coding", "unattended")
    assert PT.UNATTENDED_CHECK_RULE in unattended
    assert PT.UNATTENDED_CHECK_RULE.startswith("The LAST run of the project's code after the task's last edit "
                                               "must have SUCCEEDED")
    assert PT.UNATTENDED_CHECK_RULE in _refusal(_watch())


async def test_the_wrapped_run_tool_books_a_start_by_its_command(tmp_path, own):
    """The real wrapper (§4XC G deferred touch): r4 — no start books; the curl that reaches it does."""
    (tmp_path / "app.py").write_text("x")

    async def run(**kw):
        return _PORTLESS if kw.get("name") == "idle" else _START_OK

    async def execute(**kw):
        return _ex(0)
    w = _watch(root=tmp_path)
    tools = PT._wrap_tools({"run": run, "execute": execute}, w)
    w.note(*WRITE)
    await tools["run"](action="start", name="idle", command="sleep 3600", lifetime="server")
    await tools["run"](action="start", name="web", command="python3 app.py", lifetime="server")
    assert not w.verified
    await tools["execute"](command="curl -s http://localhost:8100/")
    assert w.verified


# ── code_claims ─────────────────────────────────────────────────────────────────────────────────────────────────

_W = {"name": "file_system", "arguments": {"operation": "write", "path": "bench.py", "content": "print(1)\n"},
      "content": "SUCCESS: Wrote 10 chars to 'bench.py'."}
_PROMOTED = {"name": "execute", "arguments": {"command": "python bench.py"},
             "content": ToolOutcome("Still running after 60s — promoted to background job job-abc123 "
                                    "(run collect name=job-abc123)", status=S.UNRESOLVED)}


def test_a_collect_of_a_job_this_request_did_not_start_backs_no_write(ctx):
    """r1 #5 flipped: the job ran the OLD bench.py."""
    _row(ctx, "bj", started=time.time() - 3600, command="python bench.py", state="exited", note="exit 0")
    ok = {"name": "run", "arguments": {"action": "collect", "name": "bj"}, "content": _collect_ok("bj")}
    assert CC.unbacked_code_writes([_W, ok]) == (["bench.py"], [])
    assert CC.unbacked_claim_note("I ran the benchmark and it works.", [_W, ok])[0] != ""


def test_a_collect_backs_only_the_writes_before_its_job_started():
    start = {"name": "run", "arguments": {"action": "start", "name": "bj", "command": "python bench.py",
                                          "lifetime": "job", "where": "workspace"},
             "content": R._out("[run bj started — job]", S.OK, changed=True)}
    ok = {"name": "run", "arguments": {"action": "collect", "name": "bj"}, "content": _collect_ok("bj")}
    assert CC.unbacked_code_writes([_W, start, ok]) == ([], [])
    assert CC.unbacked_code_writes([start, _W, ok]) == (["bench.py"], [])


def test_a_promoted_execute_collected_counts_for_the_claim():
    ok = {"name": "run", "arguments": {"action": "collect", "name": "job-abc123"}, "content": _collect_ok("job-abc123")}
    assert CC.unbacked_code_writes([_W, _PROMOTED, ok]) == ([], [])
    bad = {"name": "jobs", "arguments": {"action": "collect", "job_id": "job-abc123"},
           "content": R._out("[run job-abc123 exited exit=1]\nEXIT CODE: 1", S.FAILED, changed=False,
                             code="run_job_failed")}
    assert CC.unbacked_code_writes([_W, _PROMOTED, bad]) == ([], ["bench.py"])
    assert CC.unbacked_code_writes([_W, _PROMOTED]) == (["bench.py"], [])
    assert CC.unbacked_code_writes([_PROMOTED, _W, ok]) == (["bench.py"], [])


def test_a_restart_of_a_server_started_in_an_earlier_turn_counts(ctx):
    """r4: its restart backs nothing; a request to its port after the restart backs what its row runs."""
    rst = {"name": "run", "arguments": {"action": "restart", "name": "web"},
           "content": R._out("[run web restarted — port 8100, run_y]", S.OK, changed=True)}
    curl = {"name": "execute", "arguments": {"command": "curl -s http://localhost:8100/"}, "content": _ex(0)}
    assert CC.unbacked_code_writes([_W, rst, curl]) == (["bench.py"], [])     # no run row: unknown
    _row(ctx, "web", started=time.time() - 600, lifetime="server", backend="services", command="python bench.py",
         port=8100)
    assert CC.unbacked_code_writes([_W, rst]) == (["bench.py"], [])
    assert CC.unbacked_code_writes([_W, rst, curl]) == ([], [])
    rid = _row(ctx, "lw", started=time.time() - 600, lifetime="server", backend="labs", command="python bench.py")
    with contextlib.closing(sqlite3.connect(str(registry_for(ctx).path))) as c, c:
        c.execute("UPDATE runs SET place='lab_0123abcd/web' WHERE run_id=?", (rid,))
    lab = dict(rst, arguments={"action": "restart", "name": "lw", "where": "lab_0123abcd/web"})
    assert CC.unbacked_code_writes([_W, lab, curl]) == (["bench.py"], [])  # a lab's run is not the workspace file


@pytest.mark.parametrize("content", [
    _SLOW,
    "[run web started — server in the workspace, port 8100, run_x] NOT listening on :8100 yet after ~6 s; its "
    "process is running (still starting?). Nothing was stopped.",
])
def test_a_slow_start_live_or_stored_is_pending(content, own):
    """r4: a slow start (live or stored) backs nothing — "never run" — until a request reaches its port."""
    slow = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                         "where": "workspace", "lifetime": "server"}, "content": content}
    assert CC.unbacked_code_writes([_W, slow]) == (["bench.py"], [])
    note, failed = CC.unbacked_claim_note("I tested it and it works.", [_W, slow])
    assert "never run" in note and failed
    curl = {"name": "execute", "arguments": {"command": "curl -s localhost:8100/health"}, "content": _ex(0)}
    assert CC.unbacked_code_writes([_W, slow, curl]) == ([], [])


def test_a_started_server_and_an_unanswered_start_read_as_they_are(own):
    """r4: a started server backs nothing; the curl of its port backs it by its exit, the browser when it loaded."""
    ms = {"name": "manage_services", "arguments": {"action": "start", "name": "web", "command": "python bench.py"},
          "content": R._out("[run web started — server in the workspace, port 8100, run_x]", S.OK, changed=True)}
    assert CC.unbacked_code_writes([_W, ms]) == (["bench.py"], [])
    assert CC.unbacked_claim_note("I tested it and it works.", [_W, ms])[0] != ""
    stored = dict(ms, content="[run web started — server in the workspace, port 8100, run_x] listening")
    assert CC.unbacked_code_writes([_W, stored]) == (["bench.py"], [])

    def x(cmd, code=0):
        return {"name": "execute", "arguments": {"command": cmd}, "content": _ex(code)}
    assert CC.unbacked_code_writes([_W, stored, x("curl -s http://localhost:8100/")]) == ([], [])
    assert CC.unbacked_code_writes([_W, stored, x("curl -sf http://localhost:8100/", 22)]) == ([], ["bench.py"])
    assert CC.unbacked_code_writes([_W, stored, x("curl -s http://localhost:9999/")]) == (["bench.py"], [])
    assert CC.unbacked_code_writes([_W, stored, x("curl -s http://example.org:8100/")]) == (["bench.py"], [])
    page = {"name": "browser", "arguments": {"action": "navigate", "url": "http://127.0.0.1:8100/"},
            "content": ToolOutcome.ok("STATUS: OK")}
    assert CC.unbacked_code_writes([_W, stored, page]) == ([], [])
    assert CC.unbacked_code_writes([_W, stored, dict(page, content=_browser_err())]) == (["bench.py"], [])
    other = dict(ms, content=R._out("RUN UNRESOLVED — state unknown", S.UNRESOLVED, changed=False,
                                    code="run_no_answer"))
    assert CC.unbacked_code_writes([_W, other, x("curl -s http://localhost:8100/")]) == (["bench.py"], [])


def test_an_ok_execute_that_quotes_a_promotion_is_not_one():
    quoted = {"name": "execute", "arguments": {"command": "cat job.log"},
              "content": ToolOutcome("EXIT CODE: 0\n... promoted to background job job-abc123 ...", status=S.OK)}
    ok = {"name": "run", "arguments": {"action": "collect", "name": "job-abc123"}, "content": _collect_ok("job-abc123")}
    assert CC.unbacked_code_writes([_W, quoted, ok]) == (["bench.py"], [])


def test_a_refused_execute_that_names_a_job_is_not_a_promotion():
    refused = {"name": "execute", "arguments": {"command": "python bench.py"},
               "content": ToolOutcome.rejected("Error: refused — like promoted to background job job-abc123")}
    ok = {"name": "run", "arguments": {"action": "collect", "name": "job-abc123"}, "content": _collect_ok("job-abc123")}
    assert CC.unbacked_code_writes([_W, refused, ok]) == (["bench.py"], [])


# ── the stale-deliverable gate: what touches a file names it EXACTLY ───────────────────────────────────────────

@pytest.fixture
def proj(tmp_path):
    root = tmp_path / "projects" / "p1"
    (root / "site").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)
    old = time.time() - 86400
    for rel in ("index.html", "docs/index.html", "report.md"):
        (root / rel).write_text("<html>old</html>")
        os.utime(root / rel, (old, old))
    return root


def _stale(root, touched, desc="Check the dashboard renders → index.html"):
    return TD.stale_deliverable_problem(root, desc, since=time.time() - 3600, touched=touched)


def _booked(root, name, kwargs, res, rid=None):
    rid = rid or f"r-{name}-{time.time()}-{os.urandom(3).hex()}"
    TD.note_tool_evidence(rid, name, kwargs, res, str(root))
    return TD.touched_in(rid)


def test_the_stale_refusal_names_every_way_the_table_counts(proj):
    msg = _stale(proj, set())
    assert msg
    for _tools, phrase, _book in TD.DELIVERABLE_TOUCHES:
        assert phrase in msg, phrase


def test_a_server_start_touches_no_file_it_does_not_name(proj):
    """r1 #7 flipped: `run start` of `sleep 3600` in the project folder touches nothing."""
    touched = _booked(proj, "run", {"action": "start", "name": "idle", "command": "sleep 3600",
                                    "lifetime": "server"}, R._out("[run idle started — server]", S.OK, changed=True))
    assert _stale(proj, touched, "Write the quarterly report → report.md")


def test_a_url_touches_only_the_file_at_its_exact_path(proj):
    """r1 #8 flipped: the ROOT page /index.html is not docs/index.html."""
    touched = _booked(proj, "browser", {"action": "navigate", "url": "http://localhost:8000/index.html"}, OK)
    assert _stale(proj, touched, "Update the docs page → docs/index.html")
    assert _stale(proj, touched) is None
    touched = _booked(proj, "browser", {"action": "navigate", "url": "http://localhost:8000/docs/index.html"}, OK)
    assert _stale(proj, touched, "Update the docs page → docs/index.html") is None


OK = ToolOutcome("ok", status=S.OK)
_STARTED = R._out("[run web started — server]", S.OK, changed=True)


@pytest.mark.parametrize("name,kwargs,res,counts", [
    ("browser", {"action": "navigate", "url": "file:///workspace/projects/p1/index.html"}, OK, True),
    ("browser", {"action": "navigate", "url": "http://localhost:8100/index.html"}, OK, True),
    ("browser", {"action": "navigate", "url": "http://localhost:8100/projects/p1/index.html"}, OK, True),
    ("browser", {"action": "navigate", "url": "http://localhost:8100/other.html"}, OK, False),
    ("browser", {"action": "navigate", "url": "http://localhost:8100/myindex.html"}, OK, False),
    ("browser", {"action": "navigate", "url": "https://example.com/index.html"}, OK, False),
    ("browser", {"action": "close", "url": "http://localhost:8100/index.html"}, OK, False),
    ("browser", {"action": "navigate", "url": "http://localhost:8100/index.html"},
     ToolOutcome("Error: timeout", status=S.FAILED), False),
    ("browser", {"action": "open", "path": "index.html"}, OK, True),
    ("run", {"action": "start", "name": "web", "command": "python3 -m http.server $PORT", "where": "workspace",
             "lifetime": "server"}, _STARTED, False),
    ("run", {"action": "start", "name": "web", "command": "python3 check.py index.html", "where": "workspace",
             "lifetime": "server"}, _STARTED, True),
    ("run", {"action": "start", "name": "web", "command": "python3 check.py index.html", "where": "workspace",
             "lifetime": "server"}, _SLOW, False),
    ("run", {"action": "start", "name": "web", "command": "python3 check.py index.html", "where": "workspace",
             "lifetime": "server"}, R._out("RUN ERROR: no", S.FAILED, changed=True, code="run_start_failed"), False),
    ("run", {"action": "start", "name": "web", "command": "python3 check.py index.html", "where": "lab_0123abcd/w",
             "lifetime": "server", "port": 80}, _STARTED, False),
    ("run", {"action": "start", "name": "t", "command": "python3 check.py index.html", "where": "workspace",
             "lifetime": "job"}, R._out("[run t started — job]", S.OK, changed=True), False),
    ("manage_services", {"action": "start", "name": "web", "command": "python3 check.py index.html"}, _STARTED, True),
    ("execute", {"command": "curl -s http://localhost:8100/index.html"}, ToolOutcome("EXIT CODE: 0\n<html>",
                                                                                     status=S.OK), True),
    ("execute", {"command": "python3 -c \"import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/"
                            "index.html')\""}, ToolOutcome("EXIT CODE: 0\n", status=S.OK), True),
    ("execute", {"command": "cat index.html"}, ToolOutcome("EXIT CODE: 0\n<html>", status=S.OK), True),
    ("run", {"action": "collect", "name": "nope"}, R._refuse("no run 'nope' here", "run_unknown"), False),
    ("file_system", {"operation": "read", "path": "index.html"}, OK, True),
])
def test_each_way_of_the_table_books_the_file(proj, name, kwargs, res, counts):
    touched = _booked(proj, name, kwargs, res)
    assert (_stale(proj, touched) is None) is counts, (name, kwargs, touched)


def test_a_restart_and_a_collect_book_by_the_command_the_run_row_stored(proj, ctx):
    _row(ctx, "web", started=time.time(), lifetime="server", backend="services", command="python3 check.py index.html")
    assert _stale(proj, _booked(proj, "run", {"action": "restart", "name": "web"},
                                R._out("[run web restarted]", S.OK, changed=True))) is None
    _row(ctx, "chk", started=time.time(), command="python3 check.py index.html", state="exited", note="exit 0")
    assert _stale(proj, _booked(proj, "run", {"action": "collect", "name": "chk"}, _collect_ok("chk"))) is None
    assert _stale(proj, _booked(proj, "run", {"action": "collect", "name": "chk"},
                                R._out("[run chk exited exit=1]\nEXIT CODE: 1", S.FAILED, changed=False,
                                       code="run_job_failed")))
    _row(ctx, "j", started=time.time(), command="python3 other.py", state="exited", note="exit 0")
    assert _stale(proj, _booked(proj, "run", {"action": "collect", "name": "j"}, _collect_ok("j")))
    assert _stale(proj, _booked(proj, "run", {"action": "restart", "name": "nope"},
                                R._out("[run nope restarted]", S.OK, changed=True)))
    rid0 = _row(ctx, "lw", started=time.time(), lifetime="server", backend="labs", command="cat index.html")
    with contextlib.closing(sqlite3.connect(str(registry_for(ctx).path))) as c, c:
        c.execute("UPDATE runs SET place='lab_0123abcd/web' WHERE run_id=?", (rid0,))
    assert _stale(proj, _booked(proj, "run", {"action": "restart", "name": "lw"},
                                R._out("[run lw restarted]", S.OK, changed=True)))


def test_the_registry_wraps_every_tool_of_the_table(mock_context, monkeypatch):
    from ghost_agent.tools import projects as P
    from ghost_agent.tools import registry as REG
    wrapped = []

    def rec(name, fn, context, folder_of):
        wrapped.append(name)
        return fn
    monkeypatch.setattr(P, "with_task_evidence", rec)
    tools = REG.get_available_tools(mock_context)
    assert set(TD.EVIDENCE_TOOLS) <= set(tools)
    assert sorted(wrapped) == sorted(TD.EVIDENCE_TOOLS)


def test_a_real_project_folder_is_named_after_its_project(tmp_path):
    """The evidence folder is `project_scoped_sandbox`'s projects/<id>, so a `file:///workspace/projects/<id>/…`
    path resolves into it."""
    from ghost_agent.tools.file_system import project_scoped_sandbox
    c = SimpleNamespace(sandbox_dir=tmp_path, current_project_id="0123456789ab")
    host, _wd = project_scoped_sandbox(c)
    assert Path(host).name == "0123456789ab" and Path(host).parent.name == "projects"


# ── battery round 3: survivors turned into tests ────────────────────────────────────────────────────────────────

def test_an_install_of_a_task_that_wrote_nothing_needs_no_project_file(tmp_path):
    """v09 — "install flask" names no file of the project; for a task that wrote nothing it is still its run."""
    (tmp_path / "app.py").write_text("x")
    w = _watch(root=tmp_path, description="Install flask")
    w.note("execute", {"command": "pip install flask"}, _ex(0))
    assert w.verified


def test_installs_something_with_a_trailing_separator():
    assert PT.installs_something("pip install x;") and PT.installs_something("true; pip install x")


def test_a_failed_lab_exec_is_named_by_its_command():
    """v10 — the refusal names the lab command that failed."""
    w = _watch()
    w.note(*WRITE)
    w.note("lab", {"action": "exec", "cmd": "curl -s localhost:8080/health"},
           ToolOutcome("EXIT CODE: 7\nrefused", status=S.FAILED))
    assert "FAILED: `curl -s localhost:8080/health` (exit 7)" in _refusal(w)


async def test_the_wrapped_run_tool_books_a_collect(ctx):
    """v14 — a deferred call with no touch test (a collect) is booked at once."""
    async def run(**kw):
        return _collect_ok()
    w = _watch()
    tools = PT._wrap_tools({"run": run}, w)
    w.note(*WRITE)
    _row(ctx, "t", started=time.time() + 1, state="exited", note="exit 0")
    await tools["run"](action="collect", name="t")
    assert w.verified


def test_a_refused_collect_is_not_an_old_run(ctx):
    """v20 — a refused call read nothing: no "not on record" reason."""
    w = _watch()
    w.note(*WRITE)
    w.note("run", {"action": "collect", "name": "x"}, R._refuse("the labs host refused", "run_wall"))
    ref = _refusal(w)
    assert "not on record" not in ref and "nothing of this project ran since your last edit" in ref


def test_a_restart_runs_the_stored_command_not_a_passed_one(ctx, tmp_path):
    """v23 — `run restart` runs what its row stored; a `command` argument is not what ran."""
    (tmp_path / "app.py").write_text("x")
    _row(ctx, "idle", started=time.time() - 60, lifetime="server", backend="services", command="sleep 3600")
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    w.note("run", {"action": "restart", "name": "idle", "command": "python3 app.py"}, _PORTLESS)
    assert not w.verified


def test_logs_of_a_running_job_are_not_its_result(ctx):
    """v30 — a running job has no result: its logs are not one."""
    _row(ctx, "j", started=time.time() + 1)
    w = _watch()
    w.note(*WRITE)
    w.note("run", {"action": "logs", "name": "j"}, R._out("[run j logs]\nstep 3", S.OK, changed=False))
    assert not w.verified


def test_a_server_row_that_is_not_running_is_not_live(ctx):
    """v32 — a state other than running (with no end time yet) is not a live server."""
    rid = _row(ctx, "web", started=time.time() + 1, lifetime="server", backend="services")
    with contextlib.closing(sqlite3.connect(str(registry_for(ctx).path))) as c, c:
        c.execute("UPDATE runs SET state='failed', ended_at=NULL WHERE run_id=?", (rid,))
    w = _watch()
    w.note(*WRITE)
    w.note("run", {"action": "status", "name": "web"}, R._out("web: failed", S.OK, changed=False))
    assert not w.verified


def test_an_old_run_in_a_task_that_wrote_nothing_says_this_task(ctx):
    """v33"""
    _row(ctx, "t", started=time.time() - 60, state="exited", note="exit 0")
    w = _watch(description="Run the benchmark")
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok())
    assert "read a run that started before this task — run it again" in _refusal(w)


def test_an_old_run_read_before_the_last_edit_is_not_the_reason(ctx):
    """v39 — after a later edit the reason is that nothing ran since it."""
    _row(ctx, "t", started=time.time() - 60, state="exited", note="exit 0")
    w = _watch()
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok())
    w.note(*WRITE)
    ref = _refusal(w)
    assert "started before" not in ref and "nothing of this project ran since your last edit" in ref


def test_a_check_before_the_refused_done_is_not_one_after_it():
    """v41"""
    w = _watch(description="Install the dependencies")
    w.note("execute", {"command": "pip install x"}, _ex(0))
    w.note("execute", {"command": "pip install y"}, _ex(1))
    _refusal(w)
    held = dict(w.held[PT._canon("t1")])
    assert not w.checked_since(held)
    w.note("execute", {"command": "pip install y"}, _ex(0))
    assert w.checked_since(held)


def test_a_scratch_write_does_not_void_a_check(tmp_path):
    """v47 / m5 — a file put in /tmp is not the project's."""
    (tmp_path / "app.py").write_text("x")
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    w.note("execute", {"command": "python3 app.py"}, _ex(0))
    w.note("execute", {"command": "echo 1 > /tmp/x.py"}, _ex(0))
    assert w.verified


def test_logs_of_a_run_touch_no_file(proj, ctx):
    """d09 — only start / restart / collect read the command as what ran."""
    _row(ctx, "chk", started=time.time(), command="python3 check.py index.html", state="exited", note="exit 0")
    assert _stale(proj, _booked(proj, "run", {"action": "logs", "name": "chk"}, R._out("[run chk logs]\nok", S.OK,
                                                                                     changed=False)))


def test_a_lab_start_under_a_workspace_runs_name_is_not_it():
    """c10 — a lab's start of the same name is not the workspace run (r4: and no start backs anything)."""
    ws = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                       "where": "workspace", "lifetime": "server"},
          "content": R._out("RUN ERROR: did not come up", S.FAILED, changed=True, code="run_service_failed")}
    lab = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                        "where": "lab_0123abcd/web", "lifetime": "server"}, "content": _START_OK}
    curl = {"name": "execute", "arguments": {"command": "curl -s http://localhost:8100/"}, "content": _ex(0)}
    assert CC.unbacked_code_writes([_W, ws, lab, curl]) == (["bench.py"], [])


# ── round-2 review (§4XE r2): the reviewer's repros as tests, and the minors ──────────────────────────────────────

def _fix(name="app.py"):
    return ("file_system", {"operation": "write", "path": name, "content": "y"},
            ToolOutcome(f"SUCCESS: Wrote {name}", status=S.OK, world_changed=True))


_JOB_T = {"action": "start", "name": "t", "command": "pytest -q", "lifetime": "job", "where": "workspace"}


def test_r2_a_job_rerun_after_a_fix_is_read_afresh(ctx):
    """M1 (test_A): a start of the name drops its cached row — the collect after it reads the new job."""
    w = _watch()
    w.note(*WRITE)
    w.note("run", _JOB_T, R._out("[run t started — job]", S.OK, changed=True))
    time.sleep(0.05)
    _row(ctx, "t", started=time.time(), state="exited", note="exit 1")
    w.note("run", {"action": "collect", "name": "t"},
           R._out("[run t exited exit=1]\nEXIT CODE: 1\nTraceback", S.FAILED, changed=False, code="run_job_failed"))
    time.sleep(0.05)
    w.note(*_fix())
    time.sleep(0.05)
    w.note("run", _JOB_T, R._out("[run t started — job]", S.OK, changed=True))
    _row(ctx, "t", started=time.time() + 0.5, state="exited", note="exit 0")
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok())
    assert w.verified, _refusal(w)


def _promoted(jid="job-abc12345"):
    from ghost_agent.tools.execute import _promoted_result
    return _promoted_result({"id": jid, "log": "/tmp/x.log", "deadline_at": 0}, 90, "partial", jid)


def test_r2_a_promoted_install_collected_is_an_install(ctx):
    """m1 (test_B): after an edit, an install's collect is not a check; for a task that wrote nothing it is."""
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "pip install -r requirements.txt"}, _promoted())
    _row(ctx, "job-abc12345", started=time.time() + 1, state="exited", note="exit 0",
         command="pip install -r requirements.txt")
    w.note("run", {"action": "collect", "name": "job-abc12345"}, _collect_ok("job-abc12345"))
    assert not w.verified
    w = _watch(description="Install the dependencies")
    w.note("execute", {"command": "pip install -r requirements.txt"}, _promoted())
    w.note("run", {"action": "collect", "name": "job-abc12345"}, _collect_ok("job-abc12345"))
    assert w.verified


def test_r2_a_collect_of_a_job_that_runs_nothing_of_the_project_is_not_a_check(ctx, tmp_path):
    """m1 (test_B2)"""
    (tmp_path / "app.py").write_text("x")
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    w.note("run", {"action": "start", "name": "z", "command": "sleep 1; echo hi", "lifetime": "job",
                   "where": "workspace"}, R._out("[run z started — job]", S.OK, changed=True))
    _row(ctx, "z", started=time.time() + 1, state="exited", note="exit 0", command="sleep 1; echo hi")
    w.note("run", {"action": "collect", "name": "z"}, _collect_ok("z"))
    assert not w.verified
    _row(ctx, "y", started=time.time() + 1, state="exited", note="exit 0", command="python3 other.py")
    w.note("run", {"action": "collect", "name": "y"}, _collect_ok("y"))
    assert not w.verified                                # a program, but not the project's
    _row(ctx, "x", started=time.time() + 1, state="exited", note="exit 0", command="python3 app.py")
    w.note("run", {"action": "collect", "name": "x"}, _collect_ok("x"))
    assert w.verified


def test_r2_a_bind_address_is_not_a_request_of_this_machine(ctx, tmp_path):
    """m2: `--host 0.0.0.0` asks nothing (it was read as a local URL); `curl http://0.0.0.0:8000/` does."""
    (tmp_path / "app.py").write_text("x")
    _live(ctx, 8000, started=time.time() + LATER)
    for cmd, ok in (("python3 serve.py --host 0.0.0.0", False), ("python3 serve.py --bind 0.0.0.0:8000", False),
                    ("python3 serve.py --host localhost", False), ("python3 probe.py http://localhost:8000/", True),
                    ("curl -s http://0.0.0.0:8000/", True), ("curl -s localhost:8000/health", True)):
        w = _watch(root=tmp_path)
        w.note(*WRITE)
        w.note("execute", {"command": cmd}, _ex(0))
        assert w.verified is ok, cmd


def test_r2_status_of_a_server_that_is_not_the_projects_is_not_a_check(ctx, tmp_path):
    """m3 (test_D) → r4: no server's status is a check, the project's or not."""
    (tmp_path / "app.py").write_text("x")
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    _row(ctx, "idle", started=time.time() + 1, lifetime="server", backend="services", command="sleep 3600")
    w.note("run", {"action": "status", "name": "idle"}, R._out("idle: running", S.OK, changed=False))
    _row(ctx, "web", started=time.time() + 1, lifetime="server", backend="services", command="python3 app.py")
    w.note("run", {"action": "status", "name": "web"}, R._out("web: running", S.OK, changed=False))
    assert not w.verified and w.last is None


@pytest.mark.parametrize("url", ["http://localhost:8100/", "http://localhost:8100"])
def test_r2_the_root_address_touches_the_index(proj, url):
    """m4 (test_H)"""
    assert _stale(proj, _booked(proj, "browser", {"action": "navigate", "url": url}, OK)) is None
    touched = _booked(proj, "browser", {"action": "navigate", "url": "http://localhost:8100/docs/"}, OK)
    assert _stale(proj, touched, "Update the docs page → docs/index.html") is None and _stale(proj, touched)


def test_r2_status_after_the_models_own_stop_changes_nothing(ctx, tmp_path):
    """M3 (test_I) → r4: a server's status never changes the verdict — stopped by a call or ended on its own."""
    (tmp_path / "app.py").write_text("x")
    from ghost_agent.memory.run_registry import registry_for as _reg
    for state in ("stopped", "replaced", "exited", "lost"):
        w = _watch(root=tmp_path)
        w.note(*WRITE)
        w.note("execute", {"command": "python3 app.py --selftest"}, _ex(0))
        time.sleep(0.02)
        rid = _row(ctx, f"web{state}", started=time.time(), lifetime="server", backend="services",
                   command="python3 app.py")
        w.note("run", {"action": "start", "name": f"web{state}", "command": "python3 app.py", "lifetime": "server"},
               _START_OK)
        _reg(ctx).set_state(rid, state, "by run stop" if state == "stopped" else "crash")
        w.note("run", {"action": "status", "name": f"web{state}"}, R._out("web: " + state, S.OK, changed=False))
        assert w.verified, (state, _refusal(w))


def test_r2_a_write_and_run_in_one_promoted_execute_then_collect(ctx, tmp_path):
    """M2 (test_J): the promoted job is the execute's own run — after its write; its collect resolves it."""
    (tmp_path / "app.py").write_text("x")
    cmd = "cat > test_app.py <<'EOF'\nimport app\ndef test_x(): assert True\nEOF\npython -m pytest -q"
    _row(ctx, "job-abc12345", started=time.time(), command=cmd, state="exited", note="exit 0")
    time.sleep(0.01)
    w = _watch(root=tmp_path)
    w.note("execute", {"command": cmd}, _promoted())
    assert "`job-abc12345` (" in _refusal(w)            # the pending run is named by its job
    w.note("run", {"action": "collect", "name": "job-abc12345"}, _collect_ok("job-abc12345"))
    assert w.verified, _refusal(w)


def test_r2_a_promoted_job_collected_after_a_later_edit_is_old(ctx):
    w = _watch()
    w.note("execute", {"command": "pytest -q"}, _promoted(), touches=True)
    w.note(*WRITE)
    w.note("run", {"action": "collect", "name": "job-abc12345"}, _collect_ok("job-abc12345"))
    assert not w.verified and "started before your last edit" in _refusal(w)


async def test_r2_the_wrapper_stamps_an_edit_at_the_calls_start_and_reads_rows_off_the_loop(ctx, tmp_path,
                                                                                           monkeypatch):
    """M2 + m6: the job promoted inside a call started after the call began (its edit); the run row is read in a
    worker thread."""
    import threading
    (tmp_path / "app.py").write_text("x")
    cmd = "echo 'x' > app.py && python3 app.py"
    threads = []
    real = PT.run_row_of
    monkeypatch.setattr(PT, "run_row_of", lambda *a, **k: threads.append(threading.current_thread()) or real(*a, **k))

    async def execute(**kw):
        time.sleep(0.01)                                 # promoted after the command ran a while
        _row(ctx, "job-abc12345", started=time.time(), command=cmd, state="exited", note="exit 0")
        return _promoted()

    async def run(**kw):
        return _collect_ok("job-abc12345") if kw["action"] == "collect" else R._out("web: running", S.OK,
                                                                                     changed=False)
    w = _watch(root=tmp_path)
    tools = PT._wrap_tools({"execute": execute, "run": run}, w)
    await tools["execute"](command=cmd)
    w._promoted.clear()                                  # as in a later turn: only the run row is known
    await tools["run"](action="collect", name="job-abc12345")
    assert w.verified, _refusal(w)
    _row(ctx, "web", started=time.time() + 1, lifetime="server", backend="services", command="python3 app.py")
    await tools["run"](action="status", name="web")
    assert w.verified and len(threads) == 2
    assert all(t is not threading.main_thread() for t in threads)


def test_r2_a_move_of_a_project_file_is_a_write_wherever_it_goes():
    """m7"""
    assert PT.shell_check_events("mv app.py /tmp/app.py") == ["w"]
    assert PT.shell_check_events("mv notes.md /tmp/notes.md") == []
    assert PT.shell_check_events("rm /tmp/x") == ["w"]


def test_r2_task_edits_are_not_shown_and_are_dropped_when_the_task_closes(task):
    """m5"""
    from ghost_agent.core.prompts import build_project_briefing
    store, pid, tid = task
    t1 = _turn(task)
    t1.note(*WRITE)
    t1.keep_task_edits()
    assert store.latest_task_event(pid, tid, (PT.TASK_EDITS_EVENT,))
    assert PT.TASK_EDITS_EVENT not in build_project_briefing(store, pid, max_events=20)
    store.update_task(tid, status="DONE")
    _turn(task).keep_task_edits()
    assert store.latest_task_event(pid, tid, (PT.TASK_EDITS_EVENT,)) is None


@pytest.mark.parametrize("text,hollow", [
    ("1. 2. 3.\n4. 5. 6.\n7. 8. 9.", True),
    ("| a | b |\n|---|---|\n|---|---|\n|---|---|", True),
    ("well-known state-of-the art built-in long-term day-to-day user-facing well-tested high-level low-cost", False),
])
def test_r2_the_word_count_of_a_document_uses_words(text, hollow):
    """The command path regex had replaced the word regex (`_WORD_RE` defined twice)."""
    assert (TD.hollow_document_reason(text, "README.md") is not None) is hollow


def test_r2_a_restart_reads_its_row_afresh(ctx, tmp_path):
    """r02: a name read before it had a row (not on record) — after its restart, its collect reads the row now."""
    (tmp_path / "app.py").write_text("x")
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok("t"))
    assert "not on record" in _refusal(w)
    _row(ctx, "t", started=time.time() + 1, state="exited", note="exit 0", command="python3 app.py")
    w.note("run", {"action": "restart", "name": "t"}, R._out("[run t restarted — job]", S.OK, changed=True))
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok("t"))
    assert w.verified


def test_r2_with_no_folder_known_a_cd_elsewhere_is_not_the_project():
    """r17"""
    w = _watch()
    w.note(*_fix("main.py"))
    w.note("run", {"action": "start", "name": "web", "command": "cd /tmp && uvicorn main:app", "lifetime": "server"},
           _START_OK)
    assert not w.verified


def test_r2_an_ok_run_that_quotes_a_promotion_is_not_one(tmp_path):
    """r37: only an UNRESOLVED execute was promoted."""
    (tmp_path / "app.py").write_text("x")
    w = _watch(root=tmp_path)
    w.note("execute", {"command": "python3 app.py"},
           ToolOutcome("EXIT CODE: 0\n... promoted to background job job-abc12345 ...", status=S.OK))
    w.note(*WRITE)
    w.note("run", {"action": "collect", "name": "job-abc12345"}, _collect_ok("job-abc12345"))
    assert "not on record" in _refusal(w)


def test_r3_the_project_status_lists_no_task_edit_marks_and_keeps_five_real_events(task):
    """§4XE: the status briefing's recent events skip the per-task edit marks and still show the five newest real ones"""
    from ghost_agent.tools.projects import _briefing
    store, pid, tid = task
    for i in range(5):
        store.log_event(pid, None, "note", {"n": i})
    t1 = _turn(task)
    t1.note(*WRITE)
    t1.keep_task_edits()
    types = [e["type"] for e in _briefing(store, pid)["recent_events"]]
    assert PT.TASK_EDITS_EVENT not in types
    assert len(types) == 5


# ── round-3 review (§4XE r3): gate and claims read the same events ───────────────────────────────────────────────

def test_r3_a_promoted_heredoc_write_and_run_is_backed_by_its_collect():
    """(test_A) the job ran the file its own command wrote first."""
    cmd = "cat > bench.py <<'EOF'\nprint(1)\nEOF\npython bench.py"
    prom = {"name": "execute", "arguments": {"command": cmd},
            "content": ToolOutcome("Still running after 60s — promoted to background job job-abc123 "
                                   "(run collect name=job-abc123)", status=S.UNRESOLVED)}
    ok = {"name": "run", "arguments": {"action": "collect", "name": "job-abc123"}, "content": _collect_ok("job-abc123")}
    assert CC.unbacked_code_writes([prom, ok]) == ([], [])


def _browser_err(msg="Timeout 30000ms exceeded waiting for selector '#go'"):
    return ToolOutcome.failed(f"--- BROWSER RESULT ---\nSTATUS: ERROR\n{msg}", world_changed=False,
                              reason_code="browser_error")


def _page(tmp_path):
    (tmp_path / "index.html").write_text("<h1>x</h1>")
    w = _watch(root=tmp_path, description="Build the landing page → index.html")
    w.note("file_system", {"operation": "write", "path": "index.html", "content": "x"},
           ToolOutcome("SUCCESS: Wrote index.html", status=S.OK, world_changed=True))
    return w


def test_r3_a_browser_error_after_a_passing_load_changes_nothing(tmp_path):
    """M2 (test_B)"""
    w = _page(tmp_path)
    w.note("browser", {"action": "navigate", "url": "file:///workspace/projects/p1/index.html"},
           ToolOutcome.ok("--- BROWSER RESULT ---\nSTATUS: OK\ntitle x"), touches=True)
    w.note("browser", {"action": "click", "selector": "#go"}, _browser_err(), touches=True)
    assert w.verified and _refusal(w) == ""


def test_r3_a_partial_interact_is_no_failed_run(tmp_path):
    """M2 (test_B2)"""
    w = _page(tmp_path)
    part = ToolOutcome.partial("--- BROWSER RESULT ---\n  [0] ✓ navigate\n  [2] ✗ click: no element matches "
                               "'#signup'", world_changed=True, reason_code="browser_interact_partial")
    w.note("browser", {"action": "interact", "url": "http://localhost:8100/"}, part, touches=True)
    ref = _refusal(w)
    assert "close the task FAILED" not in ref and "nothing of this project ran since your last edit" in ref


@pytest.mark.parametrize("code", ["sandbox_unavailable", "run_internal", "run_registry_unavailable"])
def test_r3_a_run_infrastructure_error_changes_nothing(code):
    """M2: "RUN ERROR: the sandbox is not running" is not the code failing; a passing run before it stands."""
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "pytest -q"}, _ex(0), touches=True)
    w.note("run", {"action": "start", "name": "web", "command": "python app.py", "lifetime": "server"},
           R._out("RUN ERROR: the sandbox is not running", S.FAILED, changed=False, code=code))
    assert w.verified
    w = _watch()
    w.note("execute", {"command": "tail log"}, ToolOutcome.failed("Error: the sandbox is not running"))
    w.note(*WRITE)
    w.note("execute", {"command": "pytest -q"}, ToolOutcome.failed("Error: the sandbox is not running"),
           touches=True)
    assert "nothing of this project ran since your last edit" in _refusal(w)


def test_r3_a_collect_of_a_job_stopped_by_a_call_changes_nothing(ctx):
    """C (test_C)"""
    for state in ("stopped", "expired", "replaced"):
        w = _watch()
        w.note(*WRITE)
        time.sleep(0.02)
        _row(ctx, f"train{state}", started=time.time(), state=state, note="stopped by run", command="python app.py")
        w.note("run", {"action": "collect", "name": f"train{state}"},
               R._out(f"[run train {state}]\nEXIT CODE: none", S.FAILED, changed=False, code="run_job_failed"))
        assert "FAILED" not in _refusal(w), state


def test_r3_a_passing_run_in_an_earlier_turn_carries_to_the_next(task):
    """D (test_D): turn 1 ran app.py after its edit; turn 2 may close on it — until it edits again."""
    t1 = _turn(task)
    t1.note(*WRITE)
    t1.note("execute", {"command": "python app.py"}, _ex(0), touches=True)
    t1.keep_task_edits()
    t2 = _turn(task)
    assert t2.verified and _refuse_task(t2) == ""
    t2.note(*WRITE)
    assert not t2.verified and "nothing of this project ran since your last edit" in _refuse_task(t2)
    t2.keep_task_edits()
    assert not _turn(task).verified                      # the carried check was before the newer edit


def test_r3_a_failing_run_in_an_earlier_turn_carries_too(task):
    t1 = _turn(task)
    t1.note(*WRITE)
    t1.note("execute", {"command": "pytest -q"}, _ex(1), touches=True)
    t1.keep_task_edits()
    assert "FAILED: `pytest -q` (exit 1)" in _refuse_task(_turn(task))


def _wrote_bench(w):
    w.note("file_system", {"operation": "write", "path": "bench.py", "content": "x"},
           ToolOutcome("SUCCESS: Wrote bench.py", status=S.OK, world_changed=True))


@pytest.mark.parametrize("answer,ok", [
    (("run", {"action": "status", "name": "web"}, R._out("web: running (port 8100)", S.OK, changed=False)), None),
    (("run", {"action": "logs", "name": "web"}, R._out("[run web logs]\nready", S.OK, changed=False)), None),
    (("execute", {"command": "curl -s http://localhost:8100/health"}, _ex(0)), True),
    (("browser", {"action": "navigate", "url": "http://127.0.0.1:8100/"}, ToolOutcome.ok("STATUS: OK")), True),
    (("execute", {"command": "curl -s http://localhost:8100/health"}, _ex(7)), False),
    (("browser", {"action": "navigate", "url": "http://127.0.0.1:8100/"}, _browser_err()), None),
    (("run", {"action": "status", "name": "web"}, R._out("web: exited (crash)", S.OK, changed=False)), None),
])
def test_r3_the_gate_and_the_claim_read_the_same_answer_of_a_slow_start(answer, ok, own):
    """r4: one reader (`reaches_local`) for both — a request that reached the server decides by its exit; a
    server's status / logs and a browser error are nothing (True = backed, False = FAILED, None = nothing ran)."""
    for start in (_SLOW, _START_OK):
        w = _watch()
        _wrote_bench(w)
        w.note("run", {"action": "start", "name": "web", "command": "python bench.py", "where": "workspace",
                       "lifetime": "server"}, start)
        w.note(*answer)
        ref = _refusal(w)
        assert w.verified is (ok is True), answer
        assert ("FAILED" in ref) is (ok is False), ref
        st = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                           "where": "workspace", "lifetime": "server"}, "content": start}
        ans = {"name": answer[0], "arguments": answer[1], "content": answer[2]}
        assert CC.unbacked_code_writes([_W, st, ans]) == {True: ([], []), False: ([], ["bench.py"]),
                                                           None: (["bench.py"], [])}[ok]
        assert (CC.unbacked_claim_directive("I tested it and it works.", [_W, st, ans]) == "") is (ok is True)


def test_r3_a_write_after_the_slow_start_is_not_backed_by_its_answer():
    slow = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                         "where": "workspace", "lifetime": "server"}, "content": _SLOW}
    curl = {"name": "execute", "arguments": {"command": "curl -s http://localhost:8100/"}, "content": _ex(0)}
    assert CC.unbacked_code_writes([slow, _W, curl]) == (["bench.py"], [])


@pytest.mark.parametrize("note,verdict", [("exit 0", True), ("exit 2", False)])
def test_r3_status_of_a_finished_job_is_its_exit(ctx, note, verdict):
    """F (test_F)"""
    w = _watch(description="Train the model with train.py")
    w.note(*WRITE)
    time.sleep(0.02)
    _row(ctx, "train", started=time.time(), state="exited", note=note, command="python app.py")
    w.note("run", {"action": "status", "name": "train"}, R._out(f"train: exited ({note})", S.OK, changed=False))
    assert w.verified is verdict
    if not verdict:
        assert "FAILED: `run status name=train (exit 2)`" in _refusal(w)


@pytest.mark.parametrize("cmd", ["pip install -r requirements.txt && python -c 'import flask; print(1)'",
                                 "npm ci && node -e 'require(\"express\")'",
                                 "pip install -r requirements.txt && pip check",
                                 "pip install flask requests && python3 -c 'import flask, requests'"])
def test_r3_an_install_with_a_sanity_check_is_the_install_of_a_task_that_wrote_nothing(cmd, tmp_path):
    """M3 (test_G): by the command's exit."""
    (tmp_path / "requirements.txt").write_text("flask\n")
    w = _watch(root=tmp_path, description="Install the dependencies")
    w.note("execute", {"command": cmd}, _ex(0))
    assert w.verified, cmd
    w = _watch(root=tmp_path, description="Install the dependencies")
    w.note("execute", {"command": cmd}, _ex(1))
    assert "FAILED" in _refusal(w), cmd


def test_r3_the_prompt_shows_its_events_even_behind_many_task_edits(task):
    """The filter runs BEFORE the limit."""
    from ghost_agent.core.prompts import build_project_briefing
    store, pid, tid = task
    tids = [store.add_task(pid, f"t{i}") for i in range(6)]
    store.log_event(pid, tid, "note_marker", {"what": "the shown one"})
    for t in tids:
        store.log_event(pid, t, PT.TASK_EDITS_EVENT, {"first_claim_at": 1.0, "last_write_at": None})
    assert "note_marker" in build_project_briefing(store, pid, max_events=3)


def test_r3_the_owners_close_drops_the_task_edits(task):
    """Every close path: at the store's status change, not only in the watch."""
    store, pid, tid = task
    t1 = _turn(task)
    t1.note(*WRITE)
    t1.keep_task_edits()
    assert store.latest_task_event(pid, tid, (PT.TASK_EDITS_EVENT,))
    store.update_task(tid, status="FAILED")
    assert store.latest_task_event(pid, tid, (PT.TASK_EDITS_EVENT,)) is None
    t2 = store.add_task(pid, "other")
    store.log_event(pid, t2, PT.TASK_EDITS_EVENT, {"first_claim_at": 1.0})
    store.update_task(t2, status="IN_PROGRESS")
    assert store.latest_task_event(pid, t2, (PT.TASK_EDITS_EVENT,))   # an open status keeps them


def test_r3_an_install_that_also_writes_a_project_file_is_a_write():
    """s02: `pip install x && echo … > app.py` edits the project — the install is no check of that edit."""
    w = _watch(description="Install the dependencies")
    w.note("execute", {"command": "pip install flask && echo 'x' > app.py"}, _ex(0))
    assert w.last_write > 0 and not w.verified


def test_r3_a_slow_starts_answer_does_not_clear_another_pending_run():
    """s07 → r4: a server's status clears no pending run (it is nothing)."""
    w = _watch()
    _wrote_bench(w)
    w.note("run", {"action": "start", "name": "web", "command": "python bench.py", "where": "workspace",
                   "lifetime": "server"}, _SLOW, touches=True)
    w.note("execute", {"command": "pytest -q"}, _promoted(), touches=True)
    w.note("run", {"action": "status", "name": "web"}, R._out("web: running", S.OK, changed=False), touches=False)
    assert not w.verified and "`job-abc12345`" in _refusal(w)


def test_r3_a_stored_failed_curl_does_not_answer_a_slow_start(own):
    """s12: a stored row has no status — its exit decides (r4: the last run FAILED)."""
    w = _watch()
    _wrote_bench(w)
    w.note("run", {"action": "start", "name": "web", "command": "python bench.py", "where": "workspace",
                   "lifetime": "server"}, _SLOW, touches=True)
    w.note("execute", {"command": "curl -s http://localhost:8100/"}, "EXIT CODE: 7\ncurl: (7) refused")
    assert not w.verified and "FAILED: `curl -s http://localhost:8100/` (exit 7)" in _refusal(w)


def test_r3_a_collect_of_a_server_is_not_a_check(ctx):
    """s17: collect reads a job's exit; a server has none."""
    w = _watch()
    w.note(*WRITE)
    _row(ctx, "web", started=time.time() + 1, lifetime="server", backend="services", command="python app.py")
    w.note("run", {"action": "collect", "name": "web"}, R._out("[run web — running]", S.OK, changed=False))
    assert not w.verified


@pytest.mark.parametrize("cmd", ["python app.py", "cd web && npm start", "uvicorn main:app --port $PORT",
                                 "python3 -m http.server $PORT"])
def test_a_start_of_the_projects_server_is_not_a_check(cmd, tmp_path, own):
    """§4XE r4 (operator: exit codes only): a start that came up is not a check — the refusal says how to check
    it; a request that reaches it (curl / the browser) is."""
    (tmp_path / "app.py").write_text("x")
    (tmp_path / "web").mkdir()
    for root in (None, tmp_path):
        w = _watch(root=root)
        w.note(*WRITE)
        w.note("run", {"action": "start", "name": "web", "command": cmd, "lifetime": "server"}, _START_OK)
        ref = _refusal(w)
        assert not w.verified, (cmd, root)
        assert ("a server was started after your last edit, but a started server is not a check — reach it with "
                "curl -f (fail on HTTP errors) or the browser, or run its tests") in ref and "FAILED" not in ref
        w.note("execute", {"command": "curl -sf http://localhost:8100/"}, _ex(0))
        assert w.verified, (cmd, root)


# ── round-4 review (§4XE r4, operator: EXIT CODES ONLY): a server signal is never a check ───────────────────────

@pytest.fixture
def served(tmp_path, monkeypatch):
    """The real `run` tool over the §4XD fake sandbox whose server starts slowly (`Slow`), wrapped for a project
    turn with a fake file_system / execute / browser: (handler, watch, tools, execute exit codes, browser
    outcomes)."""
    import ghost_agent.sandbox.services as svc
    from test_4xd_runs_x1 import _ctx, _sandbox
    from test_4xd_runs_x1_r2 import Slow
    monkeypatch.setattr(svc.time, "sleep", lambda s: None)
    h = Slow()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    tok = RS.install(RS.RequestScope(conversation_key=c.conversation_key, origin="owner", context=c))
    root = tmp_path / "proj"
    root.mkdir()
    (root / "server.js").write_text("x")
    w = PT._TurnWatch("p1", "t1", unattended=True, description="build the server → server.js", kind="build",
                      root=root, context=c)
    exits, pages = [], []

    async def fs(**kw):
        return ToolOutcome(f"SUCCESS: Wrote {kw.get('path')}", status=S.OK, world_changed=True)

    async def run(**kw):
        return await R.tool_run(c, **kw)

    async def execute(**kw):
        return _ex(exits.pop(0) if exits else 0)

    async def browser(**kw):
        return pages.pop(0) if pages else ToolOutcome.ok("--- BROWSER RESULT ---\nSTATUS: OK")
    yield h, w, PT._wrap_tools({"run": run, "file_system": fs, "execute": execute, "browser": browser}, w), exits, \
        pages
    RS.reset(tok)


_R4_START = dict(action="start", name="web", command="npm install && node server.js", where="workspace",
                 lifetime="server")


async def test_r4_a_slow_start_that_crashed_then_status_is_not_a_success(served):
    """test_A"""
    h, w, tools, _e, _p = served
    await tools["file_system"](operation="write", path="server.js", content="x")
    assert (await tools["run"](**_R4_START)).reason_code == "run_not_listening_yet"
    h.alive = False
    assert "exited" in str(await tools["run"](action="status", name="web"))
    assert not w.verified and w.last is None and "a started server is not a check" in _refusal(w)


async def test_r4_the_claim_check_reads_a_crashed_slow_start_as_never_run(served, tmp_path):
    """test_A2"""
    h, w, tools, _e, _p = served
    c = RS.current_scope().context
    r = await R.tool_run(c, **_R4_START)
    h.alive = False
    s = await R.tool_run(c, action="status", name="web")
    tr = [{"name": "file_system", "arguments": {"operation": "write", "path": "server.js", "content": "x"},
           "content": "SUCCESS: Wrote 1 chars to 'server.js'."},
          {"name": "run", "arguments": _R4_START, "content": r},
          {"name": "run", "arguments": {"action": "status", "name": "web"}, "content": s}]
    note, _ = CC.unbacked_claim_note("I tested it and the server works.", tr)
    assert "never run" in note


async def test_r4_status_after_an_edit_that_followed_the_start_is_no_check(served):
    """test_B"""
    h, w, tools, _e, _p = served
    await tools["file_system"](operation="write", path="server.js", content="x")
    await tools["run"](**_R4_START)
    await tools["file_system"](operation="write", path="server.js", content="y")
    h.listens = True
    await tools["run"](action="status", name="web")
    assert not w.verified and w.last is None


async def test_r4_logs_of_a_dead_server_leave_the_failure_standing(served):
    """test_C"""
    h, w, tools, exits, _p = served
    h.listens = True
    await tools["file_system"](operation="write", path="server.js", content="x")
    assert (await tools["run"](**_R4_START)).status is S.OK
    exits.append(1)
    await tools["execute"](command="npm test")
    h.alive = False
    await tools["run"](action="logs", name="web")
    assert not w.verified and "FAILED: `npm test` (exit 1)" in _refusal(w)


async def test_r4_a_status_probe_with_no_answer_is_nothing(served, monkeypatch):
    """test_D"""
    h, w, tools, exits, _p = served
    h.listens = True
    await tools["file_system"](operation="write", path="server.js", content="x")
    assert (await tools["run"](**_R4_START)).status is S.OK
    exits.append(1)
    await tools["execute"](command="npm test")
    from ghost_agent.sandbox import services as SV
    monkeypatch.setattr(SV.ServiceSupervisor, "_entry_state", lambda self, e: None)
    assert "unknown" in str(await tools["run"](action="status", name="web"))
    assert not w.verified and "FAILED: `npm test` (exit 1)" in _refusal(w)


@pytest.mark.parametrize("listens", [True, False])
async def test_r4_start_then_curl_ok_closes_done(served, listens):
    h, w, tools, _e, _p = served
    h.listens = listens
    await tools["file_system"](operation="write", path="server.js", content="x")
    await tools["run"](**_R4_START)
    await tools["execute"](command="curl -sf http://localhost:8100/")
    assert w.verified and _refusal(w) == ""


async def test_r4_start_then_browser_ok_closes_done(served):
    h, w, tools, _e, pages = served
    h.listens = True
    await tools["file_system"](operation="write", path="server.js", content="x")
    await tools["run"](**_R4_START)
    pages.append(_browser_err("net::ERR_CONNECTION_REFUSED"))
    await tools["browser"](action="navigate", url="http://localhost:8100/")
    assert not w.verified                                # a browser error ran nothing
    await tools["browser"](action="navigate", url="http://localhost:8100/")
    assert w.verified and _refusal(w) == ""


async def test_r4_start_then_curl_fail_is_refused_failed(served):
    h, w, tools, exits, _p = served
    h.listens = True
    await tools["file_system"](operation="write", path="server.js", content="x")
    await tools["run"](**_R4_START)
    exits.append(7)
    await tools["execute"](command="curl -sf http://localhost:8100/")
    ref = _refusal(w)
    assert not w.verified and "FAILED: `curl -sf http://localhost:8100/` (exit 7)" in ref
    assert "Fix it and run it again, or close the task FAILED" in ref


async def test_r4_start_only_is_refused_with_how_to_check_it(served):
    h, w, tools, _e, _p = served
    h.listens = True
    await tools["file_system"](operation="write", path="server.js", content="x")
    assert (await tools["run"](**_R4_START)).status is S.OK
    await tools["run"](action="status", name="web")
    await tools["run"](action="logs", name="web")
    ref = _refusal(w)
    assert not w.verified
    assert ("a server was started after your last edit, but a started server is not a check — reach it with curl "
            "-f (fail on HTTP errors) or the browser, or run its tests") in ref and "FAILED" not in ref
    assert "curl -f (fail on HTTP errors)" in PT.UNATTENDED_CHECK_RULE


def test_r4_a_build_whose_last_run_failed_is_no_recheck_hold():
    """test_E: the owner's next run never closes a known-failed build on its files."""
    from ghost_agent.core.project_advancer import HOLD_KINDS_RECHECKED
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "pytest -q"}, _ex(1), touches=True)
    w.done_gate("task_update", {"task_id": "t1", "status": "DONE", "result": "d"})
    assert w.held[PT._canon("t1")]["kind"] not in HOLD_KINDS_RECHECKED
    w2 = _watch()                                        # nothing ran: still the recheck hold
    w2.note(*WRITE)
    w2.done_gate("task_update", {"task_id": "t1", "status": "DONE", "result": "d"})
    assert w2.held[PT._canon("t1")]["kind"] == "unverified_build"


def test_r4_a_deleted_task_drops_its_kept_edit_times(task):
    store, pid, tid = task
    t1 = _turn(task)
    t1.note(*WRITE)
    t1.keep_task_edits()
    assert store.latest_task_event(pid, tid, (PT.TASK_EDITS_EVENT,)) is not None
    assert store.delete_task(tid)
    assert store.latest_task_event(pid, tid, (PT.TASK_EDITS_EVENT,)) is None


def test_r4_a_start_before_the_last_edit_is_not_named():
    """The "started server" wording is for a start after the last edit; one before it is nothing since the edit."""
    w = _watch()
    w.note("run", {"action": "start", "name": "web", "command": "python app.py", "lifetime": "server"}, _START_OK)
    w.note(*WRITE)
    ref = _refusal(w)
    assert "nothing of this project ran since your last edit" in ref and "a started server" not in ref


def test_r4_a_request_to_a_server_that_did_not_start_backs_nothing():
    """code_claims: a failed start's port answering (another process) is no run of its code; nor is a curl still
    running (no exit)."""
    bad = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                        "where": "workspace", "lifetime": "server"},
           "content": R._out("RUN ERROR: the server web did not come up on port 8100", S.FAILED, changed=True,
                             code="run_service_failed")}
    curl = {"name": "execute", "arguments": {"command": "curl -s http://localhost:8100/"}, "content": _ex(0)}
    assert CC.unbacked_code_writes([_W, bad, curl]) == (["bench.py"], [])
    ok = dict(bad, content=_START_OK)
    hung = dict(curl, content=ToolOutcome("still running", status=S.UNRESOLVED))
    assert CC.unbacked_code_writes([_W, ok, hung]) == (["bench.py"], [])


def test_r4_a_collect_with_no_exit_backs_nothing():
    """battery r4 c07: a job collected with its exit unknown is no run of what it ran."""
    start = {"name": "run", "arguments": {"action": "start", "name": "bj", "command": "python bench.py",
                                          "lifetime": "job", "where": "workspace"},
             "content": R._out("[run bj started — job]", S.OK, changed=True)}
    unknown = {"name": "run", "arguments": {"action": "collect", "name": "bj"},
               "content": R._out("[run bj exited]\nEXIT CODE: none", S.UNRESOLVED, changed=False,
                                 code="run_exit_unknown")}
    assert CC.unbacked_code_writes([_W, start, unknown]) == (["bench.py"], [])


def test_r4_the_browser_on_the_any_address_reaches_the_server(own):
    """battery r4 m02: the browser on ``0.0.0.0:PORT`` (no scheme) asks this machine's server — an execute's bare
    ``0.0.0.0:PORT`` word is a bind address, not a request."""
    w = _watch()
    _wrote_bench(w)
    w.note("run", {"action": "start", "name": "web", "command": "python bench.py", "where": "workspace",
                   "lifetime": "server"}, _START_OK)
    w.note("browser", {"action": "navigate", "url": "0.0.0.0:8100/"}, ToolOutcome.ok("STATUS: OK"))
    assert w.verified
    st = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                       "where": "workspace", "lifetime": "server"}, "content": _START_OK}
    page = {"name": "browser", "arguments": {"action": "navigate", "url": "0.0.0.0:8100/"},
            "content": ToolOutcome.ok("STATUS: OK")}
    assert CC.unbacked_code_writes([_W, st, page]) == ([], [])


# ── round 5 (§4XE r5): a request counts only on a port the caller's own LIVE server holds ──────────────────────────

_R5_FORMS = ["http://localhost:{p}/", "http://127.0.0.1:{p}/health", "http://0.0.0.0:{p}/", "http://[::1]:{p}/",
             "localhost:{p}/api"]


def _r5_gate(url, tool="execute"):
    w = _watch()
    w.note(*WRITE)
    if tool == "browser":
        w.note("browser", {"action": "navigate", "url": url}, ToolOutcome.ok("STATUS: OK"))
    else:
        w.note("execute", {"command": f"curl -s {url}"}, _ex(0))
    return w.verified


def _r5_claim(url):
    st = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                       "where": "workspace", "lifetime": "server"}, "content": _START_OK}
    curl = {"name": "execute", "arguments": {"command": f"curl -s {url}"}, "content": _ex(0)}
    return CC.unbacked_code_writes([_W, st, curl]) == ([], [])


@pytest.mark.parametrize("form", _R5_FORMS)
def test_r5_a_request_to_the_own_live_servers_port_is_a_check(ctx, form):
    _live(ctx, command="python bench.py", started=time.time() + LATER)
    url = form.format(p=8100)
    assert _r5_gate(url) and _r5_gate(url, "browser") and _r5_claim(url)


@pytest.mark.parametrize("form", _R5_FORMS)
def test_r5_another_owners_server_or_a_lab_on_the_port_is_no_check(ctx, form):
    _live(ctx, owner="project:p2", command="python bench.py")            # another project's server
    rid = _live(ctx, name="lw", command="python bench.py")               # this project's, on a lab
    with contextlib.closing(sqlite3.connect(str(registry_for(ctx).path))) as c, c:
        c.execute("UPDATE runs SET place='lab_0123abcd/web' WHERE run_id=?", (rid,))
    url = form.format(p=8100)
    assert not _r5_gate(url) and not _r5_gate(url, "browser") and not _r5_claim(url)


def test_r5_a_port_nothing_holds_or_an_ended_server_is_no_check(ctx):
    rid = _live(ctx, port=8200, command="python bench.py")
    for url in ("http://localhost/", "http://127.0.0.1:8100/", "localhost:9999/"):
        assert not _r5_gate(url) and not _r5_gate(url, "browser") and not _r5_claim(url), url
    registry_for(ctx).set_state(rid, "exited", "crash")
    assert not _r5_gate("http://localhost:8200/")                         # it ended: not live
    assert not _r5_gate("http://localhost:8100/")                         # nothing holds :8100


def test_r5_the_default_port_is_80(ctx):
    _live(ctx, port=80, command="python bench.py", started=time.time() + LATER)
    assert _r5_gate("http://localhost/") and not _r5_gate("http://localhost:8100/")


def test_r5_a_server_of_an_earlier_turn_of_the_project_is_checked_by_a_request(ctx, task):
    """No start in this turn: the project's live server from an earlier turn holds the port."""
    t1 = _turn(task)
    t1.note(*WRITE)
    t1.keep_task_edits()
    time.sleep(0.01)
    _live(ctx)                                           # started in turn 1, after its edit
    t2 = _turn(task)
    t2.note("execute", {"command": "curl -sf http://127.0.0.1:8100/"}, _ex(0))
    assert t2.verified and _refuse_task(t2) == ""


def test_r5_a_command_that_also_runs_the_project_still_counts(ctx, tmp_path):
    """A request to a foreign port asks nothing, but what else the command runs still decides."""
    (tmp_path / "app.py").write_text("x")
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    w.note("execute", {"command": "curl -s http://localhost:9999/"}, _ex(0))
    assert not w.verified
    w.note("execute", {"command": "python3 app.py && curl -s http://localhost:9999/"}, _ex(0))
    assert w.verified


async def test_r5_the_wrapper_reads_the_ports_off_the_loop_and_again_after_a_run_call(ctx, tmp_path):
    (tmp_path / "app.py").write_text("x")
    reads = []
    real = PT.own_server_ports

    def spy(context=None):
        reads.append(1)
        return real(context)

    async def run(**kw):
        _live(ctx, started=time.time() + LATER)
        return _START_OK

    async def execute(**kw):
        return _ex(0)
    w = _watch(root=tmp_path)
    tools = PT._wrap_tools({"run": run, "execute": execute}, w)
    w.note(*WRITE)
    import unittest.mock as um
    with um.patch.object(PT, "own_server_ports", spy):
        await tools["execute"](command="curl -s http://localhost:8100/")
        await tools["execute"](command="curl -s http://localhost:8100/")
        assert not w.verified and reads == [1]                           # one read; nothing held :8100 then
        await tools["run"](action="start", name="web", command="python3 app.py", lifetime="server")
        await tools["execute"](command="curl -s http://localhost:8100/")
    assert w.verified and reads == [1, 1]


def test_r5_with_no_run_registry_a_request_is_no_check():
    """No request scope (no registry to read): no own server is known — never a false check."""
    assert not _r5_gate("http://localhost:8100/") and not _r5_claim("http://localhost:8100/")


def test_r5_a_foreign_request_naming_a_project_file_is_still_no_check(ctx, tmp_path):
    """The request's URL is left out of the file test: `curl localhost:9999/index.html` runs nothing of ours."""
    (tmp_path / "index.html").write_text("x")
    for root in (tmp_path, None):
        w = _watch(root=root, description="Build the page → index.html")
        w.note("file_system", {"operation": "write", "path": "index.html", "content": "x"},
               ToolOutcome("SUCCESS: Wrote index.html", status=S.OK, world_changed=True))
        w.note("execute", {"command": "curl -s http://localhost:9999/index.html"}, _ex(0))
        assert not w.verified, root
        # §4XE-b: `&&` — with `;` the pytest exit is hidden by the curl and the run is no check
        w.note("execute", {"command": "python3 -m pytest -q && curl -s http://localhost:9999/index.html"}, _ex(0))
        assert w.verified, root


def test_r5_a_job_on_the_port_is_no_server(ctx):
    """battery r5 p06: only a SERVER run holds a port a request checks."""
    _row(ctx, "j", started=time.time() - 1, port=8100, command="python bench.py")
    assert not _r5_gate("http://localhost:8100/") and not _r5_claim("http://localhost:8100/")


# ── round-5 review (§4XE r5 A/B): the server must run the edited code; a request is judged as it was made ───────

_APP_W = ("file_system", {"operation": "write", "path": "app.py", "content": "y"},
          ToolOutcome("SUCCESS: Wrote app.py", status=S.OK, world_changed=True))
_START_APP = ("run", {"action": "start", "name": "web", "command": "python app.py", "lifetime": "server",
                      "where": "workspace"}, _START_OK)


def test_r5_a_request_to_a_server_started_before_the_edit_is_no_check(ctx):
    """test_A: write → start → EDIT → curl, no restart — the server runs the old code."""
    w = _watch()
    w.note(*WRITE)
    _live(ctx)
    w.note(*_START_APP)
    w.note(*_APP_W)
    w.note("execute", {"command": "curl -sf http://localhost:8100/"}, _ex(0))
    ref = _refusal(w)
    assert not w.verified
    assert ("the server on :8100 was started before your last edit — restart it (run restart name=web), then "
            "reach it again") in ref and "FAILED" not in ref


def test_r5_a_restart_after_the_edit_then_a_request_closes_done(ctx):
    w = _watch()
    w.note(*WRITE)
    rid = _live(ctx)
    w.note(*_START_APP)
    w.note(*_APP_W)
    time.sleep(0.01)
    registry_for(ctx).set_state(rid, "stopped", "restarted")              # the restart: a new row, started now
    _live(ctx)
    w.note("run", {"action": "restart", "name": "web"}, R._out("[run web restarted — port 8100, r2]", S.OK,
                                                                 changed=True))
    w.note("execute", {"command": "curl -sf http://localhost:8100/"}, _ex(0))
    assert w.verified and _refusal(w) == ""


def test_r5_the_gate_and_the_claim_agree_on_an_edit_after_the_start(ctx):
    """test_A2"""
    _live(ctx, command="python bench.py")
    st = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                       "where": "workspace", "lifetime": "server"}, "content": _START_OK}
    fix = dict(_W, arguments=dict(_W["arguments"], content="print(2)\n"))
    curl = {"name": "execute", "arguments": {"command": "curl -sf http://localhost:8100/"}, "content": _ex(0)}
    w = _watch(description="bench → bench.py")
    _wrote_bench(w)
    w.note("run", st["arguments"], _START_OK)
    _wrote_bench(w)
    w.note("execute", curl["arguments"], _ex(0))
    assert not w.verified and CC.unbacked_code_writes([_W, st, fix, curl]) == (["bench.py"], [])


def test_r5_a_turn1_server_does_not_check_a_turn2_edit(ctx, task):
    """test_A3"""
    t1 = _turn(task)
    t1.note(*WRITE)
    _live(ctx)
    t1.note(*_START_APP)
    t1.keep_task_edits()
    time.sleep(0.01)
    t2 = _turn(task)
    t2.note(*_APP_W)
    t2.note("execute", {"command": "curl -sf http://127.0.0.1:8100/"}, _ex(0))
    assert not t2.verified and "was started before your last edit" in _refuse_task(t2)


def test_r5_a_stop_after_a_good_request_keeps_the_claim_backed(ctx):
    """test_B: the request ran the code while the server was live; the model's clean-up stop comes after."""
    rid = _live(ctx, command="python bench.py")
    st = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                       "where": "workspace", "lifetime": "server"}, "content": _START_OK}
    curl = {"name": "execute", "arguments": {"command": "curl -sf http://localhost:8100/"}, "content": _ex(0)}
    stop = {"name": "run", "arguments": {"action": "stop", "name": "web"},
            "content": R._out("[run web stopped]", S.OK, changed=True)}
    registry_for(ctx).set_state(rid, "stopped", "stopped by a call")
    assert CC.unbacked_claim_note("I tested it and the server works.", [_W, st, curl, stop]) == ("", False)
    # a request AFTER the stop is no run of it (its refused curl fails nothing)
    down = dict(curl, content=_ex(7))
    assert CC.unbacked_code_writes([_W, st, stop, down]) == (["bench.py"], [])
    assert CC.unbacked_code_writes([_W, st, curl, stop, down]) == ([], [])


async def test_r5_the_wrapper_reads_an_old_server_as_old(ctx, tmp_path):
    """battery r5 a04: the deferred (off-loop) touch takes only the servers started after the edit."""
    (tmp_path / "app.py").write_text("x")

    async def execute(**kw):
        return _ex(0)
    w = _watch(root=tmp_path)
    tools = PT._wrap_tools({"execute": execute}, w)
    _live(ctx, started=time.time() - LATER)
    w.note(*WRITE)
    await tools["execute"](command="curl -sf http://localhost:8100/")
    assert not w.verified and "was started before your last edit" in _refusal(w)


def test_r5_the_old_server_note_names_only_the_server_reached(ctx):
    """battery r5 a07 / a08: a request to another port names no old server; a refused request notes nothing."""
    _live(ctx, port=8200)
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "curl -sf http://localhost:9999/"}, _ex(0))
    assert ":8200" not in _refusal(w)
    w.note("execute", {"command": "curl -sf http://localhost:8200/"}, ToolOutcome.rejected("refused"))
    assert ":8200" not in _refusal(w)
    w.note("execute", {"command": "curl -sf http://localhost:8200/"}, _ex(0))
    assert "the server on :8200 was started before your last edit" in _refusal(w)


def test_r5_an_ended_server_started_after_the_edit_is_no_check(ctx):
    """battery r5 o01: the gate reads LIVE rows only."""
    rid = _live(ctx, started=time.time() + LATER, command="python bench.py")
    registry_for(ctx).set_state(rid, "exited", "crash")
    assert not _r5_gate("http://localhost:8100/")


def test_r5_a_stop_of_one_server_keeps_the_others_requests(ctx):
    """battery r5 b03"""
    _live(ctx, command="python bench.py")
    _live(ctx, port=8200, name="api", command="python api.py")
    st = {"name": "run", "arguments": {"action": "start", "name": "web", "command": "python bench.py",
                                       "where": "workspace", "lifetime": "server"}, "content": _START_OK}
    api = {"name": "run", "arguments": {"action": "start", "name": "api", "command": "python api.py",
                                        "where": "workspace", "lifetime": "server"},
           "content": R._out("[run api started — server in the workspace, port 8200, r2]", S.OK, changed=True)}
    stop = {"name": "run", "arguments": {"action": "stop", "name": "api"},
            "content": R._out("[run api stopped]", S.OK, changed=True)}
    curl = {"name": "execute", "arguments": {"command": "curl -sf http://localhost:8100/"}, "content": _ex(0)}
    assert CC.unbacked_code_writes([_W, st, api, stop, curl]) == ([], [])


# ── round-6 review (§4XE r6): the newest event names the case; a running job; the sandbox's own failure ──────────

def test_r6_a_restart_after_an_old_server_note_says_how_to_check_it(ctx, tmp_path):
    """edit → curl an old server (refused: restart it) → restart → the refusal says how to check, not "restart"."""
    (tmp_path / "app.py").write_text("x")
    _live(ctx, started=time.time() - LATER)
    w = _watch(root=tmp_path)
    w.note(*WRITE)
    w.note("execute", {"command": "curl -sf http://localhost:8100/"}, _ex(0))
    assert "restart it" in _refusal(w)
    _live(ctx, started=time.time() + LATER)             # the restart's new row
    w.note("run", {"action": "restart", "name": "web"},
           R._out("[run web restarted — port 8100, run_y]", S.OK, changed=True))
    ref = _refusal(w)
    assert "was started before your last edit" not in ref and "a started server is not a check" in ref
    w.note("execute", {"command": "curl -sf http://localhost:8100/"}, _ex(0))
    assert w.verified


def test_r6_a_rerun_after_an_old_collect_note_says_it_is_running(ctx):
    _row(ctx, "t", started=time.time() - LATER, state="exited", note="exit 0")
    w = _watch()
    w.note(*WRITE)
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok())
    assert "run it again" in _refusal(w)
    w.note("run", {"action": "start", "name": "t", "command": "pytest -q", "lifetime": "job", "where": "workspace"},
           R._out("[run t started — job in the workspace, job-abc123, run_2]", S.OK, changed=True))
    ref = _refusal(w)
    assert "run it again" not in ref and "job t is still running — collect it (run collect name=t)" in ref
    w.note("run", {"action": "collect", "name": "t"}, _collect_ok())   # the OLD row still: a newer note wins again
    assert "run it again" in _refusal(w)


def test_r6_a_training_job_started_after_the_edit_is_still_running():
    w = _watch(description="train the model → train.py")
    w.note(*WRITE)
    w.note("run", {"action": "start", "name": "train", "command": "python train.py", "lifetime": "job",
                   "where": "workspace"}, R._out("[run train started — job in the workspace, job-abc123, run_1]",
                                                 S.OK, changed=True))
    ref = _refusal(w)
    assert "job train is still running — collect it (run collect name=train) when it finishes" in ref
    assert "nothing of this project ran" not in ref and "FAILED" not in ref
    w.note(*WRITE)                                       # an edit after the start: the job runs the old code
    assert "nothing of this project ran since your last edit" in _refusal(w)


_INFRA = ToolOutcome("--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n[SANDBOX INFRA ERROR — not your code] "
                     "docker daemon wedged; Timeout", status=S.FAILED)
_DIED = ToolOutcome("--- EXECUTION RESULT ---\nEXIT CODE: 137\nSTDOUT/STDERR:\n[SANDBOX INFRA ERROR] the sandbox "
                    "container stopped or restarted while this command ran (exit 137 here is the container dying, "
                    "not your code or its memory). It is restarted on the next command; re-run it.\n",
                    status=S.FAILED)


@pytest.mark.parametrize("res", [_INFRA, _DIED, "EXIT CODE: 137\n[SANDBOX INFRA ERROR] the sandbox container died"])
def test_r6_an_execute_the_sandbox_failed_changes_nothing(res):
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "python app.py"}, _ex(0), touches=True)
    w.note("execute", {"command": "pytest -q"}, res, touches=True)
    assert w.verified and _refusal(w) == ""
    w.note("execute", {"command": "pytest -q"}, _ex(1), touches=True)
    assert "FAILED" in _refusal(w)                       # the program's own failure still is one


def test_r6_a_browser_call_waits_for_an_earlier_run_in_its_batch():
    from ghost_agent.core.agent import _batch_call_depends
    start = {"action": "start", "name": "web", "command": "python app.py"}
    assert _batch_call_depends("browser", {"action": "navigate", "url": "http://localhost:8100/"}, "run", start)
    assert not _batch_call_depends("browser", {"action": "navigate"}, "run", {"action": "status", "name": "web"})
    assert not _batch_call_depends("run", start, "browser", {"action": "navigate"})


async def test_r6_the_batch_runs_the_browser_after_the_start():
    import asyncio
    from ghost_agent.core.agent import _wire_batch_waits
    order = []

    async def call(tag, delay):
        await asyncio.sleep(delay)
        order.append(tag)
    meta = [("run",) + (None,) * 8 + ({"action": "start", "name": "web", "command": "python app.py"},),
            ("browser",) + (None,) * 8 + ({"action": "navigate", "url": "http://localhost:8100/"},)]
    coros = _wire_batch_waits([(0, call("run", 0.05)), (1, call("browser", 0))], meta)
    await asyncio.gather(*(c for _i, c in coros))
    assert order == ["run", "browser"]


def test_r6_only_the_sandbox_marker_is_infra():
    """battery r6 i02 / i03: a program's own network failure is its failure; an ok run quoting the marker is ok."""
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "python app.py"},
           ToolOutcome("EXIT CODE: 1\nurllib3.exceptions.ReadTimeoutError: read timed out", status=S.FAILED))
    assert "FAILED: `python app.py` (exit 1)" in _refusal(w)
    w.note("execute", {"command": "python app.py"},
           ToolOutcome("EXIT CODE: 0\nlog: [SANDBOX INFRA ERROR] handled and retried", status=S.OK))
    assert w.verified


# ── final review (§4XE r7): a finished job is no longer "running"; the infra marker only at the head ───────────

@pytest.mark.parametrize("cmd,read", [("pip install -r requirements.txt", "collect"), ("sleep 2; echo done", "collect"),
                                      ("sleep 2; echo done", "status"), ("sleep 2; echo done", "logs")])
def test_r7_a_finished_job_that_is_no_check_is_not_still_running(ctx, cmd, read):
    """test_A / A2: started after the edit, finished and read — but not a check (an install after an edit, a
    command that is not the project's): the normal wording, not "still running"."""
    w = _watch()
    w.note(*WRITE)
    w.note("run", {"action": "start", "name": "dl", "command": cmd, "lifetime": "job", "where": "workspace"},
           R._out("[run dl started — job in the workspace, job-abc123, run_1]", S.OK, changed=True))
    assert "job dl is still running" in _refusal(w)
    rid = _row(ctx, "dl", started=time.time() + LATER, command=cmd)
    w.note("run", {"action": "status", "name": "dl"}, R._out("[run dl — running]", S.OK, changed=False))
    assert "job dl is still running" in _refusal(w)      # still running: the wording stands
    w._rows.clear()                                      # the wrapper reads the row afresh before each call
    registry_for(ctx).set_state(rid, "exited", "exit 0")
    w.note("run", {"action": read, "name": "dl"}, R._out("[run dl exited exit=0]\nEXIT CODE: 0\ndone", S.OK,
                                                         changed=False))
    ref = _refusal(w)
    assert "still running" not in ref and "nothing of this project ran since your last edit" in ref


def test_r7_a_program_that_prints_the_marker_still_failed():
    """test_B: the marker counts only at the start of the output body (where the sandbox layer puts it)."""
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "pytest -q"}, _ex(0), touches=True)
    w.note("execute", {"command": "python check_logs.py"},
           ToolOutcome("--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\nfound: [SANDBOX INFRA ERROR] in log\n"
                       "AssertionError: log must be clean", status=S.FAILED), touches=True)
    assert not w.verified and "FAILED: `python check_logs.py` (exit 1)" in _refusal(w)


def test_r7_an_infra_error_whose_docker_text_says_not_running_changes_nothing():
    """test_C: read directly, not by the classifier's first-matching pattern."""
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "pytest -q"}, _ex(0), touches=True)
    w.note("execute", {"command": "pytest -q"},
           ToolOutcome("--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n[SANDBOX INFRA ERROR — not your code] "
                       "409 Client Error: Conflict (\"container is not running\")", status=S.FAILED), touches=True)
    assert w.verified and _refusal(w) == ""


def test_r7_another_jobs_finished_read_keeps_the_running_wording(ctx):
    """battery r7 j03: only a read of THAT job ends its "still running"."""
    w = _watch()
    w.note(*WRITE)
    w.note("run", {"action": "start", "name": "dl", "command": "sleep 9", "lifetime": "job", "where": "workspace"},
           R._out("[run dl started — job]", S.OK, changed=True))
    _row(ctx, "other", started=time.time() + LATER, state="exited", note="exit 0", command="sleep 1")
    w.note("run", {"action": "status", "name": "other"}, R._out("other: exited", S.OK, changed=False))
    assert "job dl is still running" in _refusal(w)


def test_r7_an_exit_0_run_with_the_marker_at_its_head_is_the_programs_result():
    """battery r7 k03: only a FAILED run is read for the marker (an exit 0 ran the program)."""
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": "pytest -q"},
           ToolOutcome("EXIT CODE: 0\n[SANDBOX INFRA ERROR] retried once; 3 passed", status=S.OK), touches=True)
    assert w.verified


# ── §4XE-b live check (operator 12-10: "read the real exit") — a masked exit is not a passing check ──────────────

def _ex_out(code: int, out: str):
    return ToolOutcome(f"EXIT CODE: {code}\n{out}", status=S.OK if code == 0 else S.FAILED)


def test_a_check_whose_exit_is_echoed_reads_the_printed_exit():
    """live 12-10: `python3 app/bad_check.py; echo "exit=$?"` exited 0 and the task closed DONE on exit=1"""
    w = _watch()
    w.note(*WRITE)
    w.note("execute", {"command": 'python3 app.py; echo "exit=$?"'}, _ex_out(0, "AssertionError\nexit=1"),
           touches=True)
    ref = _refusal(w)
    assert not w.verified and "FAILED: `python3 app.py; echo \"exit=$?\"` (exit 1)" in ref
    w2 = _watch()
    w2.note(*WRITE)
    w2.note("execute", {"command": 'python3 app.py; echo "exit=$?"'}, _ex_out(0, "ok\nexit=0"), touches=True)
    assert w2.verified and _refusal(w2) == ""


def test_a_check_whose_exit_is_swallowed_is_not_a_check():
    for cmd in ("python3 app.py || true", "python3 app.py; ls"):
        w = _watch()
        w.note(*WRITE)
        w.note("execute", {"command": cmd}, _ex_out(0, "x"), touches=True)
        assert not w.verified, cmd


def test_visible_exits_are_unchanged():
    for cmd in ("python3 app.py", "python3 app.py && echo ok", "pytest -q 2>&1 | tail -3", "python3 app.py || exit 1"):
        w = _watch()
        w.note(*WRITE)
        w.note("execute", {"command": cmd}, _ex_out(0, "ok"), touches=True)
        assert w.verified, cmd


@pytest.mark.parametrize("cmd,out,want", [
    ('sh c.sh; echo "a: $?"; python3 t.py; echo "b: $?"', "a: 0\nb: 1", ("fail", "1")),
    ('pytest -q 2>&1 | tail -3; echo "rc=$?"', "1 failed\nrc=1", ("fail", "1")),
    ("cd app && python3 t.py; echo $?", "out\n0\n", ("ok", "")),
    ('python3 t.py; echo "rc=$?"', "no code printed", ("unknown", "")),
])
def test_masked_exit_reader(cmd, out, want):
    assert PT.masked_exit(cmd, out) == want


@pytest.mark.parametrize("cmd,out,want", [
    ("pytest -q; echo $?", "3 passed\n42\n0\n", ("ok", "")),
    ('python t.py; echo "exit=$?"', "retrying... exit=1 from child\nall ok\nexit=0\n", ("ok", "")),
    ('python t.py; echo "code: $?"', "code: 5 tests\nok\ncode: 0\n", ("ok", "")),
    ("python -c 'print(1)'; echo $?", "1\n0\n", ("ok", "")),
    ("node t.js 2>&1; echo $?", "Error\n1\n", ("fail", "1")),
    ("set -e; pytest; echo ok", "ok", None),
])
def test_review_the_printed_code_is_read_from_the_end(cmd, out, want):
    """review r1 MAJOR: the program's own numbers came first and were taken for the exit code"""
    assert PT.masked_exit(cmd, out) == want
