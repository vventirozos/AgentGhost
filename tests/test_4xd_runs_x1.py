"""§4XD (fixer X1): the `run` tool after a sandbox rebuild and across owners.

Each test drives the real tool (`runs.tool_run`) over the real services supervisor on a fake sandbox (the
`test_sandbox_services` FakeSandbox), with a temp memory dir for the run registry.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghost_agent.core import request_scope as RS  # noqa: E402
from ghost_agent.memory.run_registry import registry_for  # noqa: E402
from ghost_agent.tools import runs as R  # noqa: E402
from ghost_agent.tools.outcome import OutcomeStatus  # noqa: E402
from test_sandbox_services import FakeSandbox, happy_handler  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src" / "ghost_agent"
RUNS_PY = SRC / "tools" / "runs.py"
CMD = "python3 -m http.server $PORT"


class _Container:
    def __init__(self, cid, started):
        self.id = cid
        self.attrs = {"State": {"StartedAt": started}}

    def reload(self):
        pass


def _ctx(tmp_path, *, sandbox=None, pid=None, conv="conv1", store=None):
    mem = tmp_path / "memory"
    mem.mkdir(exist_ok=True)
    return SimpleNamespace(args=SimpleNamespace(labs_host="", labs_key_file=""), memory_dir=mem,
                           sandbox_dir=tmp_path / "sbx", sandbox_manager=sandbox, tor_proxy=None,
                           current_project_id=pid, conversation_key=conv, project_store=store,
                           scratchpad=None)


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


class Switch:
    """A handler whose port probe answer can be flipped mid-test."""

    def __init__(self):
        self.listens = True
        self.alive = True

    def __call__(self, cmd):
        if "kill -0" in cmd and "sig TERM" not in cmd:
            return ("", 0 if self.alive else 1)
        return happy_handler(port_listens=self.listens)(cmd)


def _dies_after_start(monkeypatch, h):
    """§4XD r2 M1: the process dies right after the supervisor's start answered (the app crashed) — the run's own
    check then reads it dead. (A start whose process is still ALIVE is kept, UNRESOLVED: test_4xd_runs_x1_r2.)"""
    from ghost_agent.sandbox import services as S
    real = S.ServiceSupervisor.start

    def start(self, *a, **k):
        out = real(self, *a, **k)
        if not h.listens:
            h.alive = False
        return out
    monkeypatch.setattr(S.ServiceSupervisor, "start", start)


def _sandbox(tmp_path, handler=None):
    sb = FakeSandbox(tmp_path / "ws", handler or happy_handler())
    sb.container = _Container("c1", "2026-12-09T10:00:00Z")
    return sb


def _services(tmp_path) -> dict:
    p = tmp_path / "ws" / ".services" / "registry.json"
    return json.loads(p.read_text()) if p.exists() else {}


async def _start(ctx, name="web", command=CMD, **kw):
    return await R.tool_run(ctx, action="start", name=name, command=command, where="workspace", lifetime="server",
                            **kw)


#: §4XE r1 (operator): a promoted server follows a COPY of the folder it runs in — one running from the workspace
#: root stays with the conversation. The promotion tests run their server from its own folder.
APP_CMD = "cd /workspace/app && python3 -m http.server $PORT"


def _app_dir(tmp_path):
    d = tmp_path / "ws" / "app"
    d.mkdir(parents=True, exist_ok=True)
    (d / "main.py").write_text("# app\n")
    return d


# ---------------------------------------------------------------- B-A (CRIT): the supervisor's FAILED verdict

async def test_start_that_does_not_listen_is_failed_ended_and_stopped(tmp_path, scope, monkeypatch):
    h = Switch()
    h.listens = False
    _dies_after_start(monkeypatch, h)
    sb = _sandbox(tmp_path, h)
    c = _ctx(tmp_path, sandbox=sb)
    scope(c)
    r = await _start(c)
    assert r.status is OutcomeStatus.FAILED and r.reason_code == "run_service_failed"
    assert "service_failed_to_bind" in str(r) and "nothing is listening" in str(r)
    assert "`run restart name=web`" in str(r) and "action='restart'" not in str(r)
    reg = registry_for(c)
    assert reg.rows(live_only=True) == []                       # nothing live claims it runs
    row = reg.latest_by_name("conversation:conv1", "web")
    assert row["state"] == "failed" and "service_failed_to_bind" in row["state_note"]
    assert _services(tmp_path) == {}                           # the process was stopped, its port released
    s = await R.tool_run(c, action="status")
    assert "running" not in str(s).split("ENDED")[0]
    # fixed: the stored command comes back with `run restart`
    h.listens, h.alive = True, True
    rr = await R.tool_run(c, action="restart", name="web")
    assert rr.status is OutcomeStatus.OK, str(rr)
    assert reg.live_by_name("conversation:conv1", "web")["state"] == "running"


async def test_restart_that_does_not_listen_is_failed(tmp_path, scope, monkeypatch):
    h = Switch()
    _dies_after_start(monkeypatch, h)
    sb = _sandbox(tmp_path, h)
    c = _ctx(tmp_path, sandbox=sb)
    scope(c)
    assert (await _start(c)).status is OutcomeStatus.OK
    h.listens = False
    r = await R.tool_run(c, action="restart", name="web")
    assert r.status is OutcomeStatus.FAILED and r.reason_code == "run_service_failed", str(r)
    reg = registry_for(c)
    assert reg.rows(live_only=True) == []
    assert reg.latest_by_name("conversation:conv1", "web")["state"] == "failed"
    st = await R.tool_run(c, action="status", name="web")
    assert "failed" in str(st) and "service_failed_to_bind" in str(st)


async def test_start_answered_by_another_process_is_failed(tmp_path, scope, monkeypatch):
    from ghost_agent.sandbox import services as S
    monkeypatch.setattr(S.ServiceSupervisor, "_holder_pid", lambda self, port: 999)
    monkeypatch.setattr(S.ServiceSupervisor, "_pid_ownership", lambda self, holder, pid: False)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    r = await _start(c)
    assert r.status is OutcomeStatus.FAILED and "service_port_hijacked" in str(r)
    assert registry_for(c).rows(live_only=True) == []


# ---------------------------------------------------------------- A-M1: the release rehearsal's restart

async def test_release_rehearsal_restart_keeps_the_run_reachable(tmp_path, scope):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    pid = store.create_project("Web")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    P._release_rehearsal(c, store, pid)
    st = await R.tool_run(c, action="status")
    assert "api" in str(st) and "running" in str(st) and "replaced" not in str(st)
    stop = await R.tool_run(c, action="stop", name="api")
    assert stop.status is OutcomeStatus.OK and stop.world_changed is True, str(stop)
    assert _services(tmp_path) == {}


def _supervisor_mutations(tree: ast.AST) -> list:
    """(function, method) for every start/restart/stop/stop_all/adopt reached on a name bound from
    `get_service_supervisor(...)` / `ServiceSupervisor(...)` inside the same function."""
    found = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        names = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                f = n.value.func
                fname = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
                if fname in ("get_service_supervisor", "ServiceSupervisor"):
                    names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        for n in ast.walk(fn):
            if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in names
                    and n.attr in ("start", "restart", "stop", "stop_all", "adopt")):
                found.append((fn.name, n.attr))
    return sorted(set(found))


#: every supervisor start/restart/stop outside runs.py, and how its run rows stay right
SUPERVISOR_CALLERS = {
    ("tools/projects.py", "_release_rehearsal", "restart"): "follows",          # runs.follow_service_change
    # §4XE B-M2: a failed rehearsal stops again only what IT started anew (rows follow)
    ("tools/projects.py", "_release_rehearsal", "stop"): "follows",
    ("tools/projects.py", "_stop_project_services", "stop"): "runs_first",     # teardown step 1 stops the run rows
    ("tools/sandbox_services.py", "tool_manage_services", "start"): "not_dispatched",
    ("tools/sandbox_services.py", "tool_manage_services", "stop"): "not_dispatched",
    ("tools/sandbox_services.py", "tool_manage_services", "restart"): "not_dispatched",
    ("tools/sandbox_services.py", "tool_manage_services", "stop_all"): "not_dispatched",
    ("tools/sandbox_services.py", "tool_manage_services", "adopt"): "not_dispatched",
}


def test_every_supervisor_mutation_outside_run_keeps_the_run_row():
    seen = {}
    for p in SRC.rglob("*.py"):
        rel = str(p.relative_to(SRC))
        if rel in ("tools/runs.py", "sandbox/services.py"):
            continue
        tree = ast.parse(p.read_text())
        for fn, meth in _supervisor_mutations(tree):
            seen[(rel, fn, meth)] = tree
    assert set(seen) == set(SUPERVISOR_CALLERS), (
        f"a supervisor start/restart/stop outside run: {sorted(set(seen) ^ set(SUPERVISOR_CALLERS))} — make its "
        "run rows follow (runs.follow_service_change) and list it here")
    for key, how in SUPERVISOR_CALLERS.items():
        fn = next(n for n in ast.walk(seen[key]) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name == key[1])
        called = {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
                  for n in ast.walk(fn) if isinstance(n, ast.Call)}
        if how == "follows":
            assert "follow_service_change" in called, key
    # not_dispatched: nothing in src reaches tool_manage_services (the registry maps the name to runs' alias)
    users = [p for p in SRC.rglob("*.py") if p.name != "sandbox_services.py"
             and any(isinstance(n, (ast.Name, ast.alias)) and getattr(n, "id", getattr(n, "name", "")) ==
                     "tool_manage_services" for n in ast.walk(ast.parse(p.read_text())))]
    assert users == []
    # runs_first: the teardown stops the project's run rows before the services step
    proj = ast.parse((SRC / "tools" / "projects.py").read_text())
    teardown = [n for n in ast.walk(proj) if isinstance(n, ast.AsyncFunctionDef)
                and any(isinstance(c, ast.Name) and c.id == "_stop_project_services" for c in ast.walk(n))]
    assert teardown


def test_supervisor_mutation_enumeration_fires():
    src = ("def rogue(ctx):\n"
           "    from x import get_service_supervisor\n"
           "    sup = get_service_supervisor(ctx.sandbox_manager)\n"
           "    sup.restart('p:web')\n"
           "    return asyncio.to_thread(sup.stop, 'p:web')\n")
    assert _supervisor_mutations(ast.parse(src)) == [("rogue", "restart"), ("rogue", "stop")]


# ---------------------------------------------------------------- A-M2: promote / switch

async def test_promote_moves_the_conversation_runs_to_the_project(tmp_path, scope):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools.projects import tool_manage_projects
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), conv="conv9", store=store)
    scope(c)
    _app_dir(tmp_path)
    assert (await _start(c, name="api", command=APP_CMD)).status is OutcomeStatus.OK
    res = json.loads(await tool_manage_projects(c, action="promote_from_context", title="API work"))
    pid = res["promoted"]
    assert "api" in res.get("runs", "") and "now belong to the project" in res["runs"]
    scope(c)
    st = await R.tool_run(c, action="status")
    assert "api" in str(st) and "running" in str(st)
    again = await _start(c, name="api", port=8100)
    assert again.reason_code == "run_exists"                    # not a second server on the next port
    stop = await R.tool_run(c, action="stop", name="api")
    assert stop.status is OutcomeStatus.OK and stop.world_changed is True
    assert registry_for(c).rows(live_only=True) == []
    assert registry_for(c).latest_by_name(f"project:{pid}", "api") is not None


async def test_switch_keeps_conversation_runs_and_status_names_them(tmp_path, scope):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools.projects import tool_manage_projects
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    pid = store.create_project("Other")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), conv="conv7", store=store)
    scope(c)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    rid = registry_for(c).live_by_name("conversation:conv7", "api")["run_id"]
    res = json.loads(await tool_manage_projects(c, action="switch", project_id=pid))
    assert rid in res.get("conversation_runs", "")
    scope(c)
    st = await R.tool_run(c, action="status")
    assert rid in str(st) and "conversation" in str(st)
    assert registry_for(c).live_by_name("conversation:conv7", "api") is not None     # still the conversation's


# ---------------------------------------------------------------- A-M3: across owners, by run id

async def test_owner_turn_reaches_another_owners_run_by_id(tmp_path, scope):
    sb = _sandbox(tmp_path)
    p = _ctx(tmp_path, sandbox=sb, pid="c40d12d2bef7", conv="convP")
    scope(p)
    assert (await _start(p, name="webos")).status is OutcomeStatus.OK
    rid = registry_for(p).live_by_name("project:c40d12d2bef7", "webos")["run_id"]
    c = _ctx(tmp_path, sandbox=sb, conv="conv2")
    scope(c)
    for act in ("status", "url", "logs"):
        r = await R.tool_run(c, action=act, name=rid)
        assert r.status is OutcomeStatus.OK, (act, str(r))
        assert "project:c40d12d2bef7" in str(r)
    assert "http://127.0.0.1:" in str(await R.tool_run(c, action="url", name=rid))
    miss = await R.tool_run(c, action="url", name="webos")
    assert miss.status is OutcomeStatus.OK and miss.reason_code == "run_unknown"
    assert f"`run url name={rid}`" in str(miss) and "project:c40d12d2bef7" in str(miss)
    assert "`run status` lists" not in str(miss)
    rs = await R.tool_run(c, action="restart", name=rid)
    assert rs.status is OutcomeStatus.OK, str(rs)
    new = registry_for(p).live_by_name("project:c40d12d2bef7", "webos")
    assert new["run_id"] != rid
    # a non-owner turn: the id is the owner's route only
    scope(c, "autopilot")
    wall = await R.tool_run(c, action="status", name=new["run_id"])
    assert wall.status is OutcomeStatus.REJECTED and wall.reason_code == "run_not_allowed"


async def test_collect_by_run_id_reads_another_owners_job(tmp_path, scope):
    c = _ctx(tmp_path, conv="convB")
    reg = registry_for(c)
    rid = reg.add(name="bench", place="workspace", lifetime="job", command="python bench.py", port=None,
                  owner="conversation:convA", origin="owner", backend="jobs", backend_ref="job-99999999")
    reg.set_state(rid, "exited", "exit 0")
    scope(c)
    miss = await R.tool_run(c, action="collect", name="bench")
    assert f"`run collect name={rid}`" in str(miss)
    r = await R.tool_run(c, action="collect", name=rid)
    # the collect reached the row (no sandbox here, so its output is not read): never a name-rule refusal
    assert "[run bench exited]" in str(r) and r.reason_code not in ("run_bad_request", "run_not_allowed"), str(r)


# ---------------------------------------------------------------- A-M4: answered outcomes, one table

async def test_truthful_answers_are_not_failures(tmp_path, scope):
    from ghost_agent.distill.outcome_heuristics import _looks_like_tool_error
    sb = _sandbox(tmp_path)
    c = _ctx(tmp_path, sandbox=sb)
    scope(c)
    assert (await _start(c)).status is OutcomeStatus.OK
    outs = {
        "run_unknown": await R.tool_run(c, action="url", name="nope"),
        "run_exists": await _start(c),
    }
    await R.tool_run(c, action="stop", name="web")
    outs["run_ended"] = await R.tool_run(c, action="url", name="web")
    for code, o in outs.items():
        assert o.reason_code == code, (code, str(o))
        assert o.status is OutcomeStatus.OK and not o.is_failure, (code, str(o))
        assert not _looks_like_tool_error(o, "run") and not _looks_like_tool_error(str(o), "run"), code
    bad = await R.tool_run(c, action="start", name="x2", where="workspace", lifetime="server")   # no command
    assert bad.status is OutcomeStatus.REJECTED and bad.is_failure


def _run_codes():
    """(line, code, status-attr-or-None, via) for every reason code in runs.py: `_refuse(…, "<code>")` (default
    run_bad_request), `_out(…, code="<code>")`, `ToolOutcome(…, reason_code="<code>")`."""
    tree = ast.parse(RUNS_PY.read_text())
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        fn = n.func.id if isinstance(n.func, ast.Name) else ""
        if fn == "_refuse":
            a = n.args[1] if len(n.args) > 1 else next((k.value for k in n.keywords if k.arg == "code"), None)
            if a is None:
                out.append((n.lineno, "run_bad_request", None, fn))
            elif isinstance(a, ast.Constant):
                out.append((n.lineno, a.value, None, fn))
            elif isinstance(a, ast.IfExp):
                out += [(n.lineno, x.value, None, fn) for x in (a.body, a.orelse) if isinstance(x, ast.Constant)]
            else:
                out.append((n.lineno, "<dynamic>", None, fn))
        elif fn in ("_out", "ToolOutcome"):
            kw = {k.arg: k.value for k in n.keywords}
            v = kw.get("code" if fn == "_out" else "reason_code")
            st = n.args[1] if len(n.args) > 1 else kw.get("status")
            st = st.attr if isinstance(st, ast.Attribute) else None
            vals = ([v] if isinstance(v, ast.Constant) else
                    [x for x in (v.body, v.orelse) if isinstance(x, ast.Constant)] if isinstance(v, ast.IfExp) else [])
            for x in vals:
                if x.value is not None:
                    out.append((n.lineno, x.value, st, fn))
    return out


def test_every_run_reason_code_is_classified():
    codes = _run_codes()
    assert len({c for _, c, _, _ in codes}) >= 25
    unclassified = sorted({(ln, c) for ln, c, _, _ in codes if c not in R.RUN_REASON_CLASS})
    assert unclassified == [], f"run reason codes with no class in RUN_REASON_CLASS: {unclassified}"
    wrong = [(ln, c, st) for ln, c, st, _ in codes
             if st and getattr(OutcomeStatus, st) not in R.RUN_CLASS_STATUSES[R.RUN_REASON_CLASS[c]]]
    assert wrong == [], f"a status that disagrees with its code's class: {wrong}"
    # the one wall class is the who-may-act set
    from ghost_agent.tools.outcome import WHO_MAY_ACT_REASONS
    assert {c for c, k in R.RUN_REASON_CLASS.items() if k == "wall"} <= WHO_MAY_ACT_REASONS
    # every class `_refuse` produces has its status
    for code, cls in R.RUN_REASON_CLASS.items():
        if cls in ("answered", "refused", "wall"):
            assert R._refuse("x", code).status in R.RUN_CLASS_STATUSES[cls], code


def test_reason_code_enumeration_fires():
    src = 'def f():\n    return _refuse("x", "run_brand_new")\n'
    import ghost_agent.tools.runs as mod
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert calls[0].args[1].value not in mod.RUN_REASON_CLASS
    # and an unknown code fails closed as a refusal
    assert R._refuse("x", "run_brand_new").status is OutcomeStatus.REJECTED


# ---------------------------------------------------------------- visibility after a sandbox rebuild

async def test_server_ended_by_a_rebuild_stays_visible_and_restarts(tmp_path, scope):
    sb = _sandbox(tmp_path)
    pid = "c40d12d2bef7"
    (tmp_path / "ws" / "projects" / pid).mkdir(parents=True)
    c = _ctx(tmp_path, sandbox=sb, pid=pid)
    scope(c)
    assert (await _start(c, name="webos-coi")).status is OutcomeStatus.OK
    sb.container = _Container("c2", "2026-12-09T12:00:00Z")      # the sandbox was rebuilt
    rep = await R.reconcile(c)
    assert rep["ended"]
    s = str(await R.tool_run(c, action="status"))
    # the reason: the supervisor's own (`dead_entries`: "sandbox recreated …") or the generation mismatch
    assert "webos-coi" in s and ("rebuilt" in s or "recreated" in s) and "`run restart name=webos-coi`" in s
    sa = str(await R.tool_run(c, action="status", all=True))
    assert "webos-coi" in sa and ("rebuilt" in sa or "recreated" in sa)
    brief = R.project_running_summary(c, pid)
    assert any(b["name"] == "webos-coi" and "ENDED" in b["state"] and "run restart" in b["note"] for b in brief)
    one = str(await R.tool_run(c, action="status", name="webos-coi"))
    assert "command: " + CMD in one
    rep2 = await R.reconcile(c)
    assert rep2["untracked_services"] == []                     # the run's own row is not "outside run"
    rr = await R.tool_run(c, action="restart", name="webos-coi")
    assert rr.status is OutcomeStatus.OK, str(rr)
    assert registry_for(c).live_by_name(f"project:{pid}", "webos-coi")["state"] == "running"


async def test_restart_of_a_stopped_server_uses_the_stored_command(tmp_path, scope):
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    assert (await _start(c)).status is OutcomeStatus.OK
    assert (await R.tool_run(c, action="stop", name="web")).world_changed is True
    assert _services(tmp_path) == {}
    rr = await R.tool_run(c, action="restart", name="web")
    assert rr.status is OutcomeStatus.OK, str(rr)
    assert any(e["command"].startswith("python3 -m http.server") for e in _services(tmp_path).values())


# ---------------------------------------------------------------- minors

async def test_double_stop_is_one_answer_by_name_and_by_id(tmp_path, scope):
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    await _start(c)
    rid = registry_for(c).live_by_name("conversation:conv1", "web")["run_id"]
    assert (await R.tool_run(c, action="stop", name="web")).world_changed is True
    by_name = await R.tool_run(c, action="stop", name="web")
    by_id = await R.tool_run(c, action="stop", name=rid)
    for o in (by_name, by_id):
        assert o.status is OutcomeStatus.OK and o.world_changed is False and "already stopped" in str(o), str(o)


async def test_job_id_wall_names_the_run_id_route(tmp_path, scope):
    c = _ctx(tmp_path, conv="convB")
    rid = registry_for(c).add(name="job-1234abcd", place="workspace", lifetime="job", command="pytest", port=None,
                              owner="conversation:convA", origin="owner", backend="jobs", backend_ref="job-1234abcd")
    scope(c)
    r = await R.tool_run(c, action="stop", name="job-1234abcd")
    assert r.reason_code == "run_not_allowed" and f"`run stop name={rid}`" in str(r)
    assert "only from the conversation or project that started them" not in str(r)


async def test_stop_all_stops_only_this_owner(tmp_path, scope):
    sb = _sandbox(tmp_path)
    a = _ctx(tmp_path, sandbox=sb, conv="convA")
    b = _ctx(tmp_path, sandbox=sb, conv="convB")
    scope(a)
    await _start(a, name="one")
    await _start(a, name="two")
    scope(b)
    await _start(b, name="three")
    scope(a)
    r = await R.tool_run(a, action="stop", all=True)
    assert r.status is OutcomeStatus.OK and "one" in str(r) and "two" in str(r) and "NOT touched" in str(r)
    live = registry_for(a).rows(live_only=True)
    assert [(x["owner"], x["name"]) for x in live] == [("conversation:convB", "three")]
    scope(a, "autopilot")
    assert (await R.tool_run(a, action="stop", all=True)).reason_code == "run_not_allowed"


async def test_all_on_other_actions_is_refused(tmp_path, scope):
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    await _start(c)
    for act in ("logs", "url", "restart", "collect"):
        r = await R.tool_run(c, action=act, name="web", all=True)
        assert r.status is OutcomeStatus.REJECTED and r.reason_code == "run_all_unsupported", act


async def test_status_all_shows_an_apps_address(tmp_path, scope, monkeypatch):
    c = _ctx(tmp_path)
    reg = registry_for(c)
    rid = reg.add(name="shop", place="lab_0123abcd", lifetime="app", command="node s.js", port=3000,
                  owner="project:p1", origin="owner", backend="labs_app", backend_ref="lin/shop")

    async def fake_probe(context, row, origin):
        return "running", "", {"url": "https://shop.tail.ts.net/", "lab_id": "lab_0123abcd"}
    monkeypatch.setattr(R, "_probe", fake_probe)
    await R._probed(c, reg, reg.get(rid), "owner")
    scope(c)
    assert "https://shop.tail.ts.net/" in str(await R.tool_run(c, action="status", all=True))


async def test_url_of_a_published_workspace_server_gives_the_host_address(tmp_path, scope):
    sb = _sandbox(tmp_path)
    sb.published_service_ports = lambda: {8100}
    c = _ctx(tmp_path, sandbox=sb)
    scope(c)
    s = await _start(c, port=8100)
    assert "published to the host at http://127.0.0.1:8100" in str(s)
    u = str(await R.tool_run(c, action="url", name="web"))
    assert "on the host" in u and "not published" not in u
    # §4XO (req 5849cd38 → e0d3c676): the route the agent can run itself is named, not only a host script
    assert "template=static-site" in u and "params.app {name} only" in u and "on the owner's word" in u


def test_an_ended_row_keeps_its_recorded_end(tmp_path):
    reg = registry_for(_ctx(tmp_path))
    rid = reg.add(name="x", place="workspace", lifetime="server", command="c", port=1, owner="conversation:c",
                  origin="owner", backend="services", backend_ref="k")
    reg.set_state(rid, "stopped", "by run")
    reg.set_state(rid, "replaced", "late probe")
    assert (reg.get(rid)["state"], reg.get(rid)["state_note"]) == ("stopped", "by run")
    reg.set_state(rid, "running", "back", revive=True)
    assert reg.get(rid)["state"] == "running" and reg.get(rid)["ended_at"] is None


def test_model_facing_description_names_the_run_id_actions():
    d = R.RUN_TOOL_DEFINITION["function"]
    name_desc = d["parameters"]["properties"]["name"]["description"]
    assert "every action but start" in name_desc and "run_xxxxxxxx" in name_desc
    assert "stop" in d["parameters"]["properties"]["all"]["description"]


def test_dead_service_note_reads_a_rebuild_from_the_generation_stamp(tmp_path):
    class Svc:                                   # a supervisor with no `dead_entries` reason to give
        def _container_generation(self):
            return "c2:2026-12-09T12:00:00Z"
    assert R._dead_service_note(Svc(), {"key": "p:web", "container_id": "c1:2026-12-09T10:00:00Z"}) == \
        R.SANDBOX_REBUILT_NOTE
    assert R._dead_service_note(Svc(), {"key": "p:web", "container_id": "c2:2026-12-09T12:00:00Z"}) == \
        "its process is not running"


async def test_rehearsal_brings_back_the_row_of_a_server_that_had_ended(tmp_path, scope):
    """A-M1: the rehearsal restarts a service whose run row had ENDED (the process was gone) — the row follows the
    running process again (live), and a token that is no run's own is never followed."""
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    pid = store.create_project("Web")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    await _start(c, name="api")
    reg = registry_for(c)
    row = reg.live_by_name(f"project:{pid}", "api")
    assert R.follow_service_change(c, row["backend_ref"], "not-a-token-of-any-run") == 0
    reg.set_state(row["run_id"], "exited", "probe saw it down")
    P._release_rehearsal(c, store, pid)
    now = reg.get(row["run_id"])
    assert now["ended_at"] is None and now["state"] == "running"


async def test_by_id_status_restart_and_stop_of_a_superseded_run(tmp_path, scope):
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    await _start(c)
    old = registry_for(c).live_by_name("conversation:conv1", "web")["run_id"]
    st = await R.tool_run(c, action="status", name=old)
    assert str(st).startswith("RUNS") and "command: " + CMD in str(st)
    assert (await R.tool_run(c, action="restart", name="web")).status is OutcomeStatus.OK
    new = registry_for(c).live_by_name("conversation:conv1", "web")["run_id"]
    n = len(registry_for(c).rows(None))
    again = await R.tool_run(c, action="restart", name=old)
    assert again.reason_code == "run_not_restartable" and new in str(again)
    assert len(registry_for(c).rows(None)) == n
    stop = await R.tool_run(c, action="stop", name=old)
    assert stop.world_changed is False and f"`run stop name={new}`" in str(stop)


# ---------------------------------------------------------------- X2's supervisor interface, wired (forget, entry_states)

class Dying:
    """happy_handler, but every pid reads dead once ``dead`` is set (the process went: a crash, a rebuild)."""

    def __init__(self):
        self.dead = False

    def __call__(self, cmd):
        if self.dead and "kill -0" in cmd and "sig TERM" not in cmd:
            return ("", 1)
        return happy_handler()(cmd)


async def test_stop_of_a_dead_server_removes_its_service_entry(tmp_path, scope):
    h = Dying()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    await _start(c)
    key = registry_for(c).live_by_name("conversation:conv1", "web")["backend_ref"]
    h.dead = True
    r = await R.tool_run(c, action="stop", name="web")
    assert r.status is OutcomeStatus.OK and "was removed" in str(r) and key in str(r), str(r)
    assert key not in _services(tmp_path)


async def test_stop_by_name_and_by_id_of_an_ended_server_removes_its_dead_entry(tmp_path, scope):
    h = Dying()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    await _start(c, name="a")
    await _start(c, name="b")
    reg = registry_for(c)
    ka, kb = (reg.live_by_name("conversation:conv1", n)["backend_ref"] for n in ("a", "b"))
    rid_b = reg.live_by_name("conversation:conv1", "b")["run_id"]
    h.dead = True
    await R.reconcile(c)                                   # both rows end (exited); their dead entries remain
    assert {ka, kb} <= set(_services(tmp_path))
    by_name = await R.tool_run(c, action="stop", name="a")
    by_id = await R.tool_run(c, action="stop", name=rid_b)
    for o, k in ((by_name, ka), (by_id, kb)):
        assert o.status is OutcomeStatus.OK and "was removed" in str(o), str(o)
        assert k not in _services(tmp_path)


async def test_stop_all_removes_dead_entries_of_this_owner(tmp_path, scope):
    h = Dying()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    await _start(c, name="a")
    h.dead = True
    r = await R.tool_run(c, action="stop", all=True)
    assert r.status is OutcomeStatus.OK and "already ended: a" in str(r), str(r)
    assert _services(tmp_path) == {}


async def test_an_ended_run_whose_process_still_runs_keeps_its_entry(tmp_path, scope):
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path))
    scope(c)
    await _start(c)
    reg = registry_for(c)
    row = reg.live_by_name("conversation:conv1", "web")
    reg.set_state(row["run_id"], "exited", "a stale probe")
    r = await R.tool_run(c, action="stop", name="web")
    assert "NOT removed" in str(r) and "running" in str(r), str(r)
    assert row["backend_ref"] in _services(tmp_path)


async def test_outside_run_counts_only_running_or_unknown_services(tmp_path, scope):
    h = Dying()
    sb = _sandbox(tmp_path, h)
    c = _ctx(tmp_path, sandbox=sb)
    scope(c)
    from ghost_agent.sandbox.services import get_service_supervisor
    get_service_supervisor(sb).start("other", CMD, project_id="pppp")          # outside run, running
    assert (await R.reconcile(c))["untracked_services"] == ["pppp:other"]
    h.dead = True                                                              # dead: the supervisor's to age out
    assert (await R.reconcile(c))["untracked_services"] == []


async def test_stop_of_an_ended_run_never_removes_another_starts_entry(tmp_path, scope):
    h = Dying()
    sb = _sandbox(tmp_path, h)
    c = _ctx(tmp_path, sandbox=sb)
    scope(c)
    await _start(c)
    row = registry_for(c).live_by_name("conversation:conv1", "web")
    await R.tool_run(c, action="stop", name="web")
    from ghost_agent.sandbox.services import get_service_supervisor, split_key
    half, nm = split_key(row["backend_ref"])
    get_service_supervisor(sb).start(nm, "python3 other.py", project_id=half)     # outside run, same key
    h.dead = True
    r = await R.tool_run(c, action="stop", name=row["run_id"])
    assert r.status is OutcomeStatus.OK and "removed" not in str(r), str(r)
    assert row["backend_ref"] in _services(tmp_path)
