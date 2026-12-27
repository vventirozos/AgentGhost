"""The project REST routes: every body field is bounded, and the release rule is the store's —
a generic edit (REST PATCH, the tool's update) cannot set RELEASED nor change a RELEASED
project, while the release, unrelease and resume paths still can."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ghost_agent.api import projects_routes as PR
from ghost_agent.core.planning import DependencyType
from ghost_agent.memory.projects import ProjectStore


@pytest.fixture
def world(tmp_path, monkeypatch):
    store = ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sandbox")
    context = SimpleNamespace(args=SimpleNamespace(api_key=""), project_store=store,
                              scratchpad=None, graph_memory=None, current_project_id=None)
    app = FastAPI()
    app.state.agent = SimpleNamespace(context=context)
    app.include_router(PR.projects_router)

    async def _no_teardown(ctx, pid, hard, origin):
        return {"stopped": [], "kept_up": [], "failed": [], "live_left": [], "notes": []}

    import ghost_agent.tools.projects as TP
    monkeypatch.setattr(TP, "_teardown_project", _no_teardown)
    return TestClient(app), store, context


def _project(store, title="Tide tables"):
    pid = store.create_project(title=title, kind="GENERAL", goal="charts for the harbour")
    return pid, store.add_task(pid, description="measure the tide")


def _released(store):
    """A project released the way the release action does it: dossier, then status."""
    pid, tid = _project(store, "Chart viewer")
    store.update_project(pid, status="DONE")
    assert store.set_release(pid, {"version": 1, "revision": 1, "directions": "open the viewer"})
    store.update_project(pid, status="RELEASED")
    return pid, tid


def _named(response, field):
    """A refusal that names the field: pydantic's loc, or the sentence of a 400."""
    body = response.json()
    detail = body.get("detail")
    if isinstance(detail, list):
        return any(field in [str(x) for x in err.get("loc", [])] for err in detail)
    return field in str(detail)


# ── F8: bounds on every field ────────────────────────────────────────────────

_T, _G, _X = PR.MAX_TITLE_CHARS, PR.MAX_GOAL_CHARS, PR.MAX_TASK_TEXT_CHARS
_N, _I = PR.MAX_LIST_ITEMS, PR.MAX_LIST_ITEM_CHARS
_BIG_META = {"notes": "m" * PR.MAX_METADATA_JSON_CHARS}

#: (route, field, a value over its bound, a value at its bound)
_BOUNDS = [
    ("create", "title", "", "t"),
    ("create", "title", "t" * (_T + 1), "t" * _T),
    ("create", "goal", "g" * (_G + 1), "g" * _G),
    ("create", "kind", "k" * 100, "CODING"),
    ("create", "metadata", _BIG_META, {"notes": "m" * 1000}),
    ("create", "metadata", {"a": {"b": {"c": "x" * PR.MAX_METADATA_JSON_CHARS}}}, {"a": {"b": {"c": "x"}}}),
    ("update", "title", "", "t"),
    ("update", "title", "t" * (_T + 1), "t" * _T),
    ("update", "goal", "g" * (_G + 1), "g" * _G),
    ("update", "kind", "k" * 100, "CODING"),
    ("update", "status", "s" * 100, "PAUSED"),
    ("update", "metadata", _BIG_META, {"notes": "m" * 1000}),
    ("task_create", "description", "", "d"),
    ("task_create", "description", "d" * (_X + 1), "d" * _X),
    ("task_create", "dependency_type", "bogus", "any"),
    ("task_create", "dependency_type", "", "BEST"),
    ("task_create", "alternatives", ["a"] * (_N + 1), ["a"] * _N),
    ("task_create", "alternatives", ["a" * (_I + 1)], ["a" * _I]),
    ("task_create", "postconditions", ["p"] * (_N + 1), ["p"] * _N),
    ("task_create", "postconditions", ["p" * (_I + 1)], ["p" * _I]),
    ("task_create", "parent_id", "p" * 100, None),
    ("task_create", "kind", "k" * 100, ""),
    ("task_update", "description", "", "d"),
    ("task_update", "description", "d" * (_X + 1), "d" * _X),
    ("task_update", "result_summary", "r" * (_X + 1), "r" * _X),
    ("task_update", "failure_reason", "f" * (_X + 1), "f" * _X),
    ("task_update", "alternatives", ["a"] * (_N + 1), ["a"] * _N),
    ("task_update", "postconditions", ["p" * (_I + 1)], ["p" * _I]),
    ("task_update", "status", "s" * 100, "IN_PROGRESS"),
    ("task_update", "kind", "k" * 100, ""),
]


def _send(tc, store, route, field, value):
    pid, tid = _project(store)
    if route == "create":
        return tc.post("/api/projects", json={"title": "Atlas", field: value})
    if route == "update":
        return tc.patch(f"/api/projects/{pid}", json={field: value})
    if route == "task_create":
        return tc.post(f"/api/projects/{pid}/tasks", json={"description": "sound the channel", field: value})
    return tc.patch(f"/api/projects/{pid}/tasks/{tid}", json={field: value})


@pytest.mark.parametrize("route,field,over,at", _BOUNDS,
                         ids=[f"{r}-{f}-{i}" for i, (r, f, _o, _a) in enumerate(_BOUNDS)])
def test_every_field_is_bounded_and_the_bound_itself_is_accepted(world, route, field, over, at):
    tc, store, _ctx = world
    rows_before = len(store.list_projects())
    r = _send(tc, store, route, field, over)
    assert r.status_code in (400, 422), (route, field, r.status_code, r.text[:200])
    assert _named(r, field), (route, field, r.text[:300])
    if route == "create":
        assert len(store.list_projects()) == rows_before + 1      # only the fixture's own project
    if at is not None or field == "parent_id":
        ok = _send(tc, store, route, field, at)
        assert ok.status_code in (200, 201), (route, field, ok.status_code, ok.text[:300])


def test_the_table_covers_every_field_of_every_model():
    """A field added to a model without a row above fails here."""
    models = {"create": PR.ProjectCreate, "update": PR.ProjectUpdate,
              "task_create": PR.TaskCreate, "task_update": PR.TaskUpdate}
    covered = {(route, field) for route, field, _o, _a in _BOUNDS}
    declared = {(route, name) for route, model in models.items() for name in model.model_fields}
    assert declared - covered == set()


def test_dependency_type_takes_the_values_the_plan_knows(world):
    tc, store, _ctx = world
    pid, _tid = _project(store)
    for name in DependencyType.__members__:
        r = tc.post(f"/api/projects/{pid}/tasks", json={"description": "d", "dependency_type": name.lower()})
        assert r.status_code == 201 and r.json()["task"]["dependency_type"] == name


def test_an_empty_title_no_longer_blanks_a_project(world):
    tc, store, _ctx = world
    pid, _tid = _project(store)
    assert tc.patch(f"/api/projects/{pid}", json={"title": ""}).status_code == 422
    assert store.get_project(pid)["title"] == "Tide tables"


# ── F9: the release rule lives in the store ──────────────────────────────────

@pytest.mark.parametrize("spelling", ["RELEASED", "released", " Released "])
def test_patch_cannot_set_released(world, spelling):
    tc, store, _ctx = world
    pid, _tid = _project(store)
    store.update_project(pid, status="DONE")
    r = tc.patch(f"/api/projects/{pid}", json={"status": spelling.strip()})
    assert r.status_code == 400 and "release" in r.json()["detail"].lower()
    assert store.get_project(pid)["status"] == "DONE"


_EDITS = [{"status": "ACTIVE"}, {"status": "DONE"}, {"status": "PAUSED"}, {"title": "Renamed"},
          {"goal": "another goal"}, {"kind": "CODING"}, {"metadata": {"note": "x"}},
          {"status": "ARCHIVED", "title": "Renamed while archiving"},
          {"title": "Renamed", "status": "ACTIVE"}]


@pytest.mark.parametrize("edit", _EDITS, ids=[",".join(sorted(e)) + "=" + str(list(e.values())[0])[:10] for e in _EDITS])
def test_patch_cannot_change_a_released_project(world, edit):
    tc, store, _ctx = world
    pid, _tid = _released(store)
    before = store.get_project(pid)
    r = tc.patch(f"/api/projects/{pid}", json=edit)
    assert r.status_code == 400 and "RELEASED" in r.json()["detail"], (edit, r.status_code, r.text)
    after = store.get_project(pid)
    for key in ("status", "title", "goal", "kind", "metadata"):
        assert after[key] == before[key], (edit, key)


def test_patch_may_archive_a_released_project_and_resume_restores_it(world):
    tc, store, _ctx = world
    pid, _tid = _released(store)
    store.delete_project(pid)                    # the archive action: stashes what it archived from
    assert store.get_project(pid)["status"] == "ARCHIVED"
    r = tc.post(f"/api/projects/{pid}/resume?session_id=tab-one")
    assert r.status_code == 200 and store.get_project(pid)["status"] == "RELEASED"
    r = tc.patch(f"/api/projects/{pid}", json={"status": "archived"})
    assert r.status_code == 200 and store.get_project(pid)["status"] == "ARCHIVED"


def test_the_rule_is_the_stores_and_the_lifecycle_paths_keep_working(world):
    _tc, store, _ctx = world
    pid, _tid = _released(store)                 # the release path itself set RELEASED
    assert store.get_project(pid)["status"] == "RELEASED"
    for fields in ({"status": "ACTIVE"}, {"title": "x"}, {"metadata": {"a": 1}}):
        with pytest.raises(ValueError, match="RELEASED"):
            store.update_project(pid, caller_edit=True, **fields)
    other, _ = _project(store, "Second")
    with pytest.raises(ValueError, match="release"):
        store.update_project(other, caller_edit=True, status="released")
    assert store.get_project(other)["status"] == "ACTIVE"
    # the system's own bookkeeping and the unrelease path are not a caller's edit
    assert store.update_project(pid, metadata={"last_seen": 1}) is True
    assert store.update_project(pid, status="DONE") is True
    assert store.update_project(pid, caller_edit=True, title="Editable again") is True


def test_the_tools_update_goes_through_the_same_store_rule(world, monkeypatch):
    """The tool path reaches the store with the same flag: its refusal is the store's sentence."""
    _tc, store, context = world
    import ghost_agent.tools.projects as TP
    pid, _tid = _project(store, "Tool edited")
    seen = []
    real = store.update_project

    def _spy(project_id, *a, **k):
        seen.append(dict(k))
        return real(project_id, *a, **k)

    monkeypatch.setattr(store, "update_project", _spy)
    out = asyncio.run(TP.tool_manage_projects(context, action="update", project_id=pid,
                                              title="Tool renamed"))
    assert store.get_project(pid)["title"] == "Tool renamed", out
    assert seen and all(k.get("caller_edit") is True for k in seen), seen


# ── review round 1: archive, edit, resume ────────────────────────────────────

@pytest.mark.parametrize("how", ["delete", "patch"])
def test_an_archived_release_takes_no_edit_and_comes_back_released(world, how):
    """Three calls changed a released project: archive it, PATCH it (ARCHIVED took every
    edit), resume it. And a PATCH status=ARCHIVED did not record what it archived from, so
    resume brought the release back ACTIVE."""
    tc, store, _ctx = world
    pid, _tid = _released(store)
    before = store.get_project(pid)
    if how == "delete":
        assert tc.delete(f"/api/projects/{pid}").status_code == 204
    else:
        assert tc.patch(f"/api/projects/{pid}", json={"status": "archived"}).status_code == 200
    assert store.get_project(pid)["status"] == "ARCHIVED"
    for edit in ({"title": "Changed after release"}, {"goal": "a different goal"},
                 {"metadata": {"note": "x"}}, {"status": "active"}, {"status": "done"}):
        r = tc.patch(f"/api/projects/{pid}", json=edit)
        assert r.status_code == 400, (edit, r.status_code, r.text)
    r = tc.post(f"/api/projects/{pid}/resume?session_id=tab-one")
    after = store.get_project(pid)
    assert r.status_code == 200 and after["status"] == "RELEASED"
    assert (after["title"], after["goal"]) == (before["title"], before["goal"])
    assert (after["metadata"] or {}).get("release") == (before["metadata"] or {}).get("release")


def test_the_release_dossier_is_not_metadata_a_caller_writes(world):
    tc, store, _ctx = world
    made = tc.post("/api/projects", json={"title": "Plain", "goal": "g"}).json()
    pid = made.get("id") or made.get("project", {}).get("id")
    r = tc.patch(f"/api/projects/{pid}", json={"metadata": {"release": {"version": 9}}})
    assert r.status_code == 400
    assert "release" not in (store.get_project(pid)["metadata"] or {})


def test_an_ordinary_archived_project_is_still_editable_and_resumes_as_it_was(world):
    tc, store, _ctx = world
    made = tc.post("/api/projects", json={"title": "Plain", "goal": "g"}).json()
    pid = made.get("id") or made.get("project", {}).get("id")
    was = store.get_project(pid)["status"]
    assert tc.patch(f"/api/projects/{pid}", json={"status": "archived"}).status_code == 200
    assert (store.get_project(pid)["metadata"] or {}).get("archived_from") == was
    assert tc.patch(f"/api/projects/{pid}", json={"title": "Renamed"}).status_code == 200
    assert tc.post(f"/api/projects/{pid}/resume?session_id=tab-one").status_code == 200
    got = store.get_project(pid)
    assert (got["status"], got["title"]) == (was, "Renamed")


# ── review round 2 ───────────────────────────────────────────────────────────

PROBE_H = {"X-Ghost-Origin": "probe"}


@pytest.mark.parametrize("archived", [False, True])
def test_the_task_routes_leave_a_release_as_it_is(world, archived):
    """REST added, edited and deleted tasks on a RELEASED project; the tool refused the same."""
    tc, store, _ctx = world
    pid, tid = _released(store)
    if archived:
        store.delete_project(pid)
    before = store.list_tasks(pid)
    assert tc.post(f"/api/projects/{pid}/tasks", json={"description": "added after release"}).status_code == 400
    assert tc.patch(f"/api/projects/{pid}/tasks/{tid}", json={"description": "rewritten"}).status_code == 400
    assert tc.patch(f"/api/projects/{pid}/tasks/{tid}", json={"status": "PENDING"}).status_code == 400
    assert tc.delete(f"/api/projects/{pid}/tasks/{tid}").status_code == 400
    assert store.list_tasks(pid) == before
    # an ordinary project's tasks are edited as before
    pid2, tid2 = _project(store, "Plain")
    assert tc.post(f"/api/projects/{pid2}/tasks", json={"description": "one more"}).status_code == 201
    assert tc.delete(f"/api/projects/{pid2}/tasks/{tid2}").status_code == 204


def test_the_tool_leaves_an_archived_release_as_it_is(world):
    """The model's own entry point: `update status=ARCHIVED title=…`, `task_add`, `config`
    all went through on an archived release, and resume brought the changes back RELEASED."""
    _tc, store, context = world
    import ghost_agent.tools.projects as TP
    pid, _tid = _released(store)
    store.delete_project(pid)
    before = store.get_project(pid)
    tasks = store.list_tasks(pid)
    context.current_project_id = pid
    for kw in ({"action": "update", "status": "ARCHIVED", "title": "Changed after release", "goal": "another"},
               {"action": "update", "title": "Changed after release"},
               {"action": "task_add", "description": "added after release"},
               {"action": "ledger", "ledger": "decision: changed after release"},
               {"action": "config", "config_key": "port", "config_value": "9999"}):
        out = asyncio.run(TP.tool_manage_projects(context, project_id=pid, **kw))
        assert "RELEASE" in str(out), (kw, out)
    after = store.get_project(pid)
    assert (after["title"], after["goal"], after["status"]) == (before["title"], before["goal"], "ARCHIVED")
    assert store.list_tasks(pid) == tasks
    assert (after["metadata"] or {}).get("config") == (before["metadata"] or {}).get("config")


@pytest.mark.parametrize("was", ["DONE", "PAUSED"])
def test_an_archive_that_also_carries_metadata_remembers_what_it_archived_from(world, was):
    tc, store, _ctx = world
    pid, _tid = _project(store)
    store.update_project(pid, status=was)
    r = tc.patch(f"/api/projects/{pid}", json={"status": "ARCHIVED", "metadata": {"note": "kept"}})
    assert r.status_code == 200
    meta = store.get_project(pid)["metadata"]
    assert (meta.get("archived_from"), meta.get("note")) == (was, "kept")
    assert tc.post(f"/api/projects/{pid}/resume?session_id=tab-one").status_code == 200
    assert store.get_project(pid)["status"] == was


def test_archiving_an_archived_release_again_changes_nothing_and_is_not_an_error(world):
    tc, store, _ctx = world
    pid, _tid = _released(store)
    store.delete_project(pid)
    before = store.get_project(pid)
    assert tc.patch(f"/api/projects/{pid}", json={"status": "ARCHIVED"}).status_code == 200
    after = store.get_project(pid)
    assert (after["status"], after["metadata"].get("archived_from")) == ("ARCHIVED", "RELEASED")
    assert after["title"] == before["title"]


def test_a_probe_changes_only_a_project_a_probe_made(world):
    tc, store, _ctx = world
    pid, tid = _project(store, "The owner's plan")
    before = (store.get_project(pid), store.list_tasks(pid))
    assert tc.patch(f"/api/projects/{pid}", json={"title": "Renamed by a probe"}, headers=PROBE_H).status_code == 403
    assert tc.patch(f"/api/projects/{pid}", json={"status": "DONE"}, headers=PROBE_H).status_code == 403
    assert tc.post(f"/api/projects/{pid}/tasks", json={"description": "x"}, headers=PROBE_H).status_code == 403
    assert tc.patch(f"/api/projects/{pid}/tasks/{tid}", json={"description": "x"}, headers=PROBE_H).status_code == 403
    assert tc.delete(f"/api/projects/{pid}/tasks/{tid}", headers=PROBE_H).status_code == 403
    assert (store.get_project(pid), store.list_tasks(pid)) == before
    assert tc.get(f"/api/projects/{pid}", headers=PROBE_H).status_code == 200           # reading stays
    # its own project: everything works
    made = tc.post("/api/projects", json={"title": "Probe's", "goal": "g"}, headers=PROBE_H)
    assert made.status_code == 201
    mine = made.json().get("id") or made.json().get("project", {}).get("id")
    assert tc.patch(f"/api/projects/{mine}", json={"title": "Probe's own"}, headers=PROBE_H).status_code == 200
    r = tc.post(f"/api/projects/{mine}/tasks", json={"description": "a probe task"}, headers=PROBE_H)
    assert r.status_code == 201


# ── review round 3 ───────────────────────────────────────────────────────────

def test_a_probe_does_not_resume_or_switch_the_owners_project(world):
    tc, store, _ctx = world
    pid, _tid = _project(store, "The owner's plan")
    store.delete_project(pid)                                             # archived by the owner
    assert tc.post(f"/api/projects/{pid}/resume?session_id=s-elena-1", headers=PROBE_H).status_code == 403
    assert tc.post(f"/api/projects/{pid}/switch?session_id=s-elena-1", headers=PROBE_H).status_code == 403
    assert store.get_project(pid)["status"] == "ARCHIVED"
    # the owner still does all of it
    assert tc.post(f"/api/projects/{pid}/resume?session_id=s-elena-1").status_code == 200
    assert store.get_project(pid)["status"] == "ACTIVE"
    moved = tc.post(f"/api/projects/{pid}/switch?session_id=s-elena-2")
    assert moved.status_code == 200 and store.get_focus(moved.json()["session_id"]) == pid
    # and a probe on a probe's project
    mine = tc.post("/api/projects", json={"title": "Probe's", "goal": "g"}, headers=PROBE_H).json()
    mine = mine.get("id") or mine.get("project", {}).get("id")
    assert tc.post(f"/api/projects/{mine}/switch?session_id=probe-s", headers=PROBE_H).status_code == 200


def test_archiving_what_is_archived_tears_nothing_down_again(world, monkeypatch):
    tc, store, _ctx = world
    import ghost_agent.tools.projects as TP
    calls = []

    async def _td(ctx, pid, hard, origin):
        calls.append(pid)
        return {"stopped": [], "kept_up": [], "failed": [], "live_left": [], "notes": []}
    monkeypatch.setattr(TP, "_teardown_project", _td)
    pid, _tid = _project(store)
    assert tc.patch(f"/api/projects/{pid}", json={"status": "ARCHIVED"}).status_code == 200
    assert tc.patch(f"/api/projects/{pid}", json={"status": "ARCHIVED"}).status_code == 200
    assert calls == [pid]


def test_the_tools_bare_archive_update_of_an_archived_release_is_not_an_error(world):
    _tc, store, context = world
    import ghost_agent.tools.projects as TP
    pid, _tid = _released(store)
    store.delete_project(pid)
    out = asyncio.run(TP.tool_manage_projects(context, action="update", project_id=pid, status="ARCHIVED"))
    assert "Resume it first" not in str(out), out            # it is the archive action, not an edit of a release
    after = store.get_project(pid)
    assert (after["status"], after["metadata"].get("archived_from")) == ("ARCHIVED", "RELEASED")
