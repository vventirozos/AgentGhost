"""§4XD (fixer X1) review round 3: the `run` tool.

M1  (r4, coordinator's decision: the r3 recorded-stem indirection is removed) a server PROMOTED while it runs moves
    by a restart: stopped, its files moved as a dead row's, started under the project's key on the same port. Its
    saved state follows it (stop → start, restart, the conversation reusing the name never cross the data). Unknown
    state or colliding saved data: not touched, it stays with the conversation. `rekey` moves only a dead row.
M2a (r4) a process listening only on another port is kept and UNRESOLVED with the ports named — never killed for it.
M2b a server started alive but not listening is marked; `run status` / `run url` check its port and say it does
    not answer yet (and, past 10 min, to read its logs and fix or stop it) until it answers.
m   the promotion's service move runs off the event loop; the switch note shows no run ids outside the owner's
    turn; the conversation's ENDED row of a moved name offers no restart and refuses one.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghost_agent.core import request_scope as RS  # noqa: E402
from ghost_agent.memory.run_registry import registry_for  # noqa: E402
from ghost_agent.tools import runs as R  # noqa: E402
from ghost_agent.tools.outcome import OutcomeStatus  # noqa: E402
from test_4xd_runs_x1 import APP_CMD, CMD, _app_dir, _ctx, _sandbox, _services, _start  # noqa: E402
from test_sandbox_services import happy_handler  # noqa: E402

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


class Slow:
    """The process is alive; its port answers only when ``listens``."""

    def __init__(self):
        self.listens = True
        self.alive = True

    def __call__(self, cmd):
        if "kill -0" in cmd and "sig TERM" not in cmd:
            return ("", 0 if self.alive else 1)
        return happy_handler(port_listens=self.listens)(cmd)


def _sd(tmp_path) -> Path:
    return tmp_path / "ws" / ".services"


def _sup(tmp_path, h):
    from ghost_agent.sandbox.services import ServiceSupervisor
    return ServiceSupervisor(_sandbox(tmp_path, h))


# ---------------------------------------------------------------- M1 (r4): a running server moves by a restart

async def _promoted(tmp_path, scope, *, data="kept"):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), conv="conv9", store=store)
    scope(c)
    _app_dir(tmp_path)
    await _start(c, name="api", command=APP_CMD)
    ckey = next(iter(_services(tmp_path)))
    stem = ckey.replace(":", "--")
    if data:
        (_sd(tmp_path) / "state" / stem / "save.db").write_text(data)
    before = _services(tmp_path)[ckey]
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="API work"))
    return c, res, res["promoted"], stem, before


async def test_a_promoted_running_server_is_restarted_under_the_project_with_its_files(tmp_path, scope):
    """r4 D: fails where the running server kept its conversation-key files (r3) — a later `run stop` + `run start`
    in the project started on an empty state folder."""
    c, res, pid, stem, before = await _promoted(tmp_path, scope)
    assert "api (" in res["runs"] and "moved (restarted, ~" in res["runs"] and "s downtime)" in res["runs"], res
    ent = _services(tmp_path)[f"{pid}:api"]
    assert ent["port"] == before["port"] and ent["token"] != before["token"]       # restarted, same port
    assert "file_stem" not in ent
    assert (_sd(tmp_path) / "state" / f"{pid}--api" / "save.db").read_text() == "kept"
    assert not (_sd(tmp_path) / "state" / stem / "save.db").exists()
    sh = (_sd(tmp_path) / f"{pid}--api.cmd.sh").read_text()
    assert f"GHOST_SERVICE_STATE_DIR=/workspace/.services/state/{pid}--api" in sh
    c.current_project_id = pid
    scope(c)
    reg = registry_for(c)
    row = reg.live_by_name(f"project:{pid}", "api")
    assert row["backend_ref"] == f"{pid}:api" and row["backend_token"] == ent["token"]
    assert "running" in str(await R.tool_run(c, action="status", name="api"))
    assert (await R.tool_run(c, action="stop", name="api")).status is OutcomeStatus.OK
    assert (await _start(c, name="api")).status is OutcomeStatus.OK                # stop → start again
    assert (_sd(tmp_path) / "state" / f"{pid}--api" / "save.db").read_text() == "kept"


async def test_the_conversation_never_gets_the_projects_saved_data(tmp_path, scope):
    """r4 B: fails where the conversation's next start of the name got the folder holding the project's data."""
    c, res, pid, stem, _ = await _promoted(tmp_path, scope)
    c.current_project_id = pid
    scope(c)
    await R.tool_run(c, action="stop", name="api")
    c.current_project_id = None
    scope(c)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    assert not (_sd(tmp_path) / "state" / stem / "save.db").exists()
    assert (_sd(tmp_path) / "state" / f"{pid}--api" / "save.db").exists()


async def test_a_project_restart_keeps_its_state_while_the_conversation_reuses_the_name(tmp_path, scope):
    """r4 A: fails where the project's restart landed on an empty folder once the conversation reused the name."""
    c, res, pid, stem, _ = await _promoted(tmp_path, scope)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK                # the conversation's own `api`
    c.current_project_id = pid
    scope(c)
    r = await R.tool_run(c, action="restart", name="api")
    assert r.status is OutcomeStatus.OK, str(r)
    sh = (_sd(tmp_path) / f"{pid}--api.cmd.sh").read_text()
    assert f"state/{pid}--api" in sh
    assert (_sd(tmp_path) / "state" / f"{pid}--api" / "save.db").read_text() == "kept"


async def test_a_server_whose_state_is_unknown_is_not_touched_and_stays(tmp_path, scope, monkeypatch):
    from ghost_agent.sandbox.services import ServiceSupervisor
    real = ServiceSupervisor._entry_state
    flag = {"unknown": False}

    def st(self, entry, **kw):
        return None if flag["unknown"] else real(self, entry, **kw)
    monkeypatch.setattr(ServiceSupervisor, "_entry_state", st)
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), conv="conv9", store=store)
    scope(c)
    _app_dir(tmp_path)
    await _start(c, name="api", command=APP_CMD)
    before = dict(_services(tmp_path))
    flag["unknown"] = True
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="W"))
    assert "Not moved (still the conversation's): api" in res["runs"] and "state is unknown" in res["runs"], res
    assert _services(tmp_path) == before                                          # nothing stopped or moved
    assert registry_for(c).live_by_name("conversation:conv9", "api") is not None


async def test_a_server_whose_saved_data_would_collide_stays_running(tmp_path, scope):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), conv="conv9", store=store)
    scope(c)
    _app_dir(tmp_path)
    await _start(c, name="api", command=APP_CMD)
    ckey = next(iter(_services(tmp_path)))
    (_sd(tmp_path) / "state" / ckey.replace(":", "--") / "a").write_text("1")
    svc, _ = R._supervisors(c)
    real = type(svc)._both_hold_data
    type(svc)._both_hold_data = lambda self, a, b: True                       # the project's folder holds data too
    try:
        before = dict(_services(tmp_path))
        res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="W"))
    finally:
        type(svc)._both_hold_data = real
    assert "Not moved" in res["runs"] and "both hold saved data" in res["runs"], res
    assert _services(tmp_path) == before


async def test_a_failed_restart_under_the_project_is_said_and_recorded(tmp_path, scope, monkeypatch):
    from ghost_agent.sandbox.services import ServiceSupervisor
    real = ServiceSupervisor.start
    calls = []

    def start(self, name, command, **kw):
        calls.append(kw.get("project_id"))
        if "/workspace/projects/" in command and "/projects/c-" not in command:      # the start from the copy
            return "Error: the sandbox refused the launch."
        return real(self, name, command, **kw)
    monkeypatch.setattr(ServiceSupervisor, "start", start)
    c, res, pid, stem, before = await _promoted(tmp_path, scope)
    # §4XE r1 (operator): a start from the project's copy that fails restarts the ORIGINAL under the conversation
    assert "rolled back: the start from the project's copy failed" in res["runs"], res
    assert "the original runs again under the conversation (same port)" in res["runs"]
    ckey = next(k for k in _services(tmp_path) if not k.startswith(pid))
    ent = _services(tmp_path)[ckey]
    assert f"{pid}:api" not in _services(tmp_path) and ent["port"] == before["port"]
    assert ent["token"] != before["token"] and calls[-1] == ckey.partition(":")[0]
    row = registry_for(c).live_by_name("conversation:conv9", "api")
    assert row is not None and row["backend_token"] == ent["token"]
    assert (_sd(tmp_path) / "state" / stem / "save.db").read_text() == "kept"    # its data came back with it


def test_rekey_moves_only_a_dead_row(tmp_path):
    h = Slow()
    svc = _sup(tmp_path, h)
    svc.start("api", CMD, project_id="c-1")
    tok = _services(tmp_path)["c-1:api"]["token"]
    assert svc.rekey("c-1:api", "p2", tok) is None                       # running: moves by a restart only
    assert "c-1:api" in _services(tmp_path)
    (_sd(tmp_path) / "state" / "c-1--api" / "s").write_text("1")
    (_sd(tmp_path) / "state" / "p2--api").mkdir(parents=True)
    (_sd(tmp_path) / "state" / "p2--api" / "t").write_text("2")
    h.alive = False
    assert svc.rekey("c-1:api", "p2", tok) is None                       # both hold data: nothing merged
    (_sd(tmp_path) / "state" / "p2--api" / "t").unlink()
    assert svc.rekey("c-1:api", "p2", tok) == "p2:api"
    assert (_sd(tmp_path) / "state" / "p2--api" / "s").exists()


# ---------------------------------------------------------------- M2a (r4): another port is not proof of a failure

def _wrong_port(cmd):
    if "echo ---" in cmd and "ss -H -ltnp" in cmd:
        return ("LISTEN 0 128 0.0.0.0:5000 0.0.0.0:* users:((\"python3\",pid=12345,fd=3))\n---\n12345\n", 0)
    return happy_handler(port_listens=False)(cmd)


async def test_a_server_listening_only_elsewhere_is_unresolved_never_killed(tmp_path, scope):
    """A helper port (a debugger, live-reload, a side redis) is no proof the app bound the wrong port: kept, named."""
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, _wrong_port))
    scope(c)
    r = await R.tool_run(c, action="start", name="web", command="python3 app.py", where="workspace",
                         lifetime="server")
    assert r.status is OutcomeStatus.UNRESOLVED and r.reason_code == "run_not_listening_yet", str(r)
    assert "listening on 5000 but not on :8100 yet — if 5000 is the app, make it bind $PORT" in str(r)
    row = registry_for(c).live_by_name("conversation:conv1", "web")
    assert row is not None and row["state"] == "running"
    assert list(_services(tmp_path)) == ["c-59b88eb56471:web"]


async def test_a_restart_listening_only_elsewhere_is_unresolved(tmp_path, scope):
    mode = {"wrong": False}

    def h(cmd):
        return _wrong_port(cmd) if mode["wrong"] else happy_handler()(cmd)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    assert (await _start(c)).status is OutcomeStatus.OK
    mode["wrong"] = True
    r = await R.tool_run(c, action="restart", name="web")
    assert r.status is OutcomeStatus.UNRESOLVED and "listening on 5000 but not on :8100 yet" in str(r), str(r)


# ---------------------------------------------------------------- M2b: status / url probe a not-listening server

async def test_status_and_url_say_a_server_is_not_listening_until_it_answers(tmp_path, scope):
    """Fails where a slow start's row read plain "running" and `run url` handed out its address forever."""
    h = Slow()
    h.listens = False
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    r = await _start(c)
    assert r.reason_code == "run_not_listening_yet", str(r)
    reg = registry_for(c)
    row = reg.live_by_name("conversation:conv1", "web")
    assert R._meta(row).get("listen_pending_since")
    s = str(await R.tool_run(c, action="status", name="web"))
    assert "running (NOT listening on :8100 yet (" in s, s
    u = await R.tool_run(c, action="url", name="web")
    assert u.status is OutcomeStatus.UNRESOLVED and "NOT answering" in str(u), str(u)
    reg.set_meta(row["run_id"], listen_pending_since=time.time() - 700)
    s = str(await R.tool_run(c, action="status", name="web"))
    assert "still not listening on :8100 after 11 min" in s and "`run logs name=web`" in s, s
    h.listens = True
    s = str(await R.tool_run(c, action="status", name="web"))
    assert "NOT listening" not in s and "not listening" not in s and "running" in s, s
    assert not R._meta(reg.get(row["run_id"])).get("listen_pending_since")
    u = await R.tool_run(c, action="url", name="web")
    assert u.status is OutcomeStatus.OK and "NOT answering" not in str(u)


async def test_a_listening_url_clears_the_mark(tmp_path, scope):
    h = Slow()
    h.listens = False
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    await _start(c)
    h.listens = True
    u = await R.tool_run(c, action="url", name="web")
    assert u.status is OutcomeStatus.OK and "http://127.0.0.1:8100/" in str(u)
    row = registry_for(c).live_by_name("conversation:conv1", "web")
    assert not R._meta(row).get("listen_pending_since")


# ---------------------------------------------------------------- minors

async def test_the_promotion_moves_runs_off_the_event_loop(tmp_path, scope, monkeypatch):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), conv="conv9", store=store)
    scope(c)
    seen = []
    real = R.reown_conversation_runs

    def spy(context, pid, *rest):
        seen.append(threading.current_thread() is threading.main_thread())
        return real(context, pid, *rest)
    monkeypatch.setattr(R, "reown_conversation_runs", spy)
    await P.tool_manage_projects(c, action="promote_from_context", title="API work")
    assert seen == [False]


def test_the_switch_note_shows_run_ids_only_in_the_owners_turn(tmp_path):
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), conv="conv9")
    reg = registry_for(c)
    rid = reg.add(name="web", place="workspace", lifetime="server", command=CMD, port=8100,
                  owner="conversation:conv9", origin="owner", backend="services", backend_ref="c-x:web",
                  backend_token="t")
    own = R._conversation_runs_note(c, reg, "project:p1", "owner")
    other = R._conversation_runs_note(c, reg, "project:p1", "autopilot")
    assert rid in own and "web" in other and rid not in other


async def test_an_ended_row_of_a_moved_name_refuses_a_restart(tmp_path, scope):
    """Fails where the conversation's older ENDED `web` still said "`run restart name=web` starts it again" after
    the live `web` moved to the project — a second instance of a server that now lives there."""
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), conv="conv9", store=store)
    scope(c)
    _app_dir(tmp_path)
    await _start(c, command=APP_CMD)
    reg = registry_for(c)
    old = reg.live_by_name("conversation:conv9", "web")["run_id"]
    await R.tool_run(c, action="stop", name="web")
    await _start(c, command=APP_CMD)
    live = reg.live_by_name("conversation:conv9", "web")["run_id"]
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="W"))
    pid = res["promoted"]
    c.current_project_id = None
    scope(c)
    s = str(await R.tool_run(c, action="status"))
    assert "`run restart name=web`" not in s and f"moved to project {pid} as {live}" in s, s
    r = await R.tool_run(c, action="restart", name="web")
    assert r.reason_code == "run_not_restartable" and f"moved to project {pid} as {live}" in str(r), str(r)
    r = await R.tool_run(c, action="restart", name=old)
    assert r.reason_code == "run_not_restartable" and "moved to project" in str(r), str(r)


async def test_a_slow_restart_is_marked_and_status_says_so(tmp_path, scope):
    h = Slow()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    assert (await _start(c)).status is OutcomeStatus.OK
    h.listens = False
    r = await R.tool_run(c, action="restart", name="web")
    assert r.reason_code == "run_not_listening_yet", str(r)
    s = str(await R.tool_run(c, action="status", name="web"))
    assert "NOT listening on :8100 yet" in s, s




def test_a_restart_outside_run_clears_the_not_listening_mark(tmp_path):
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, Slow()))
    svc, _ = R._supervisors(c)
    svc.start("web", CMD, project_id="p1")
    e = _services(tmp_path)["p1:web"]
    reg = registry_for(c)
    rid = reg.add(name="web", place="workspace", lifetime="server", command=CMD, port=e["port"],
                  owner="project:p1", origin="owner", backend="services", backend_ref="p1:web",
                  backend_token=e["token"], meta={"listen_pending_since": time.time()})
    out = svc.restart("p1:web")
    R.follow_service_change(c, "p1:web", e["token"], out, "the release rehearsal")
    assert not R._meta(reg.get(rid)).get("listen_pending_since")


async def test_url_with_an_unanswering_sandbox_says_unknown(tmp_path, scope, monkeypatch):
    h = Slow()
    h.listens = False
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h))
    scope(c)
    await _start(c)
    from ghost_agent.sandbox.services import ServiceSupervisor
    monkeypatch.setattr(ServiceSupervisor, "_entry_state", lambda self, e, **kw: None)
    u = await R.tool_run(c, action="url", name="web")
    assert u.status is OutcomeStatus.UNRESOLVED and "UNKNOWN" in str(u) and "NOT answering" not in str(u), str(u)


def test_move_by_restart_refuses_unknown_state_and_a_stop_that_failed(tmp_path, monkeypatch):
    from ghost_agent.sandbox.services import ServiceSupervisor
    h = Slow()
    svc = _sup(tmp_path, h)
    svc.start("api", CMD, project_id="c-1")
    before = dict(_services(tmp_path))
    tok = before["c-1:api"]["token"]
    real = ServiceSupervisor._entry_state
    monkeypatch.setattr(ServiceSupervisor, "_entry_state", lambda self, e, **kw: None)
    r = svc.move_by_restart("c-1:api", "p2", tok)
    assert not r["moved"] and "unknown" in r["why"] and _services(tmp_path) == before
    monkeypatch.setattr(ServiceSupervisor, "_entry_state", real)

    def stop(self, key, project_id=None):                  # the process survived TERM+KILL: its row is put back
        self._last_kill_survived = True
        return "Service 'api' did NOT stop"
    monkeypatch.setattr(ServiceSupervisor, "stop", stop)
    r = svc.move_by_restart("c-1:api", "p2", tok)
    assert not r["moved"] and "could not be stopped" in r["why"]
    assert "p2:api" not in _services(tmp_path)                            # nothing started next to it


async def test_a_promoted_server_keeps_its_own_port(tmp_path, scope):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), conv="conv9", store=store)
    scope(c)
    _app_dir(tmp_path)
    assert (await _start(c, name="api", port=8105, command=APP_CMD)).status is OutcomeStatus.OK
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="W"))
    assert _services(tmp_path)[f"{res['promoted']}:api"]["port"] == 8105


async def test_a_promoted_server_that_is_not_running_is_moved_without_a_start(tmp_path, scope):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    h = Slow()
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h), conv="conv9", store=store)
    scope(c)
    _app_dir(tmp_path)
    await _start(c, name="api", command=APP_CMD)
    tok = next(iter(_services(tmp_path).values()))["token"]
    h.alive = False                                                       # died; its run row not probed since
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="W"))
    assert "moved (it was not running)" in res["runs"], res
    assert _services(tmp_path)[f"{res['promoted']}:api"]["token"] == tok       # re-keyed, never started


def test_a_dead_move_replaces_an_old_log_at_the_target(tmp_path):
    h = Slow()
    svc = _sup(tmp_path, h)
    svc.start("api", CMD, project_id="c-1")
    tok = _services(tmp_path)["c-1:api"]["token"]
    (_sd(tmp_path) / "c-1--api.log").write_text("mine\n")
    (_sd(tmp_path) / "p2--api.log").write_text("an old service's\n")
    h.alive = False
    assert svc.rekey("c-1:api", "p2", tok) == "p2:api"
    assert (_sd(tmp_path) / "p2--api.log").read_text() == "mine\n"


async def test_a_server_slow_after_the_move_is_moved_and_marked(tmp_path, scope):
    from ghost_agent.memory.projects import ProjectStore
    from ghost_agent.tools import projects as P
    h = Slow()
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h), conv="conv9", store=store)
    scope(c)
    _app_dir(tmp_path)
    await _start(c, name="api", command=APP_CMD)
    h.listens = False
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="W"))
    assert "moved (restarted" in res["runs"] and "not listening yet" in res["runs"], res
    row = registry_for(c).live_by_name(f"project:{res['promoted']}", "api")
    assert R._meta(row).get("listen_pending_since")
