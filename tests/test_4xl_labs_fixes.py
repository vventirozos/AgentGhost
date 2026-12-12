"""§4XL (2026-12-11) — fixes from the end-to-end labs review (PROJECT_JOURNAL.md §4XL).

L1  a task turn's leaf id is one per ATTEMPT (the first attempt's end stopped every run the second started)
L2  an unattended task whose `lab create` was refused for a "not now" reason waits and is picked again
L4  a labs host that does not answer is told to the owner once (it was the one outage with no notice)
L5  a project delete destroys the kept (production) lab last, and only when nothing else is left running
L6  the project's "Live at <url>" record goes when the host says the kept app is gone
U1  the relative-path `put` refusal names `lab deploy`
     the second-version route (`rehearse`, `switch`, `rollback`) is gone, and says what replaced it
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from types import SimpleNamespace

import pytest

from ghost_agent.core import lab_waits as LW
from ghost_agent.core import project_turns as PT
from ghost_agent.tools import labs as L
from ghost_agent.tools import projects as P
from ghost_agent.tools import runs as R
from ghost_agent.tools.outcome import OutcomeStatus, ToolOutcome

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_4sx_d2_inventory as D2  # noqa: E402
import test_4sx_d3_kept as D3  # noqa: E402
import test_4ul_autopilot_turns as AT  # noqa: E402

# the harness fixtures of the three files this one extends
env, d2_fake, d2_scope = D2.env, D2.fake, D2.scope
ctx, fake, scope = D3.ctx, D3.fake, D3.scope
store, turns_on = AT.store, AT.turns_on


# ------------------------------------------------------------------ L1: one leaf id per attempt

def test_two_attempts_of_one_task_have_different_leaf_ids_and_one_build_key():
    a, b = PT.task_leaf_id("abcdef012345"), PT.task_leaf_id("abcdef012345")
    assert a != b                                   # the world it fails in: f"ptask-{tid}" — the same every time
    assert a.startswith("ptask-abcdef012345-a") and b.startswith("ptask-abcdef012345-a")
    # `run_leaf_turn` cuts the build key at the LAST "-a": both attempts are one build, and a task id that itself
    # starts with "a" ("ptask-a…") is not cut inside the id
    assert a.rsplit("-a", 1)[0] == b.rsplit("-a", 1)[0] == "ptask-abcdef012345"
    assert PT.task_leaf_id("a1b2c3d4e5f6").rsplit("-a", 1)[0] == "ptask-a1b2c3d4e5f6"


async def test_the_task_turn_runs_under_a_new_leaf_id_each_attempt(store, turns_on, monkeypatch):
    """Two unattended attempts of the same task: the leaf id handed to `run_leaf_turn` differs."""
    pid, tid = AT._project(store)
    seen = []
    AT._fake_turn(monkeypatch, lambda agent, kw: "stopped without closing", seen)
    c = AT._ctx(store)
    await AT._advance(c, pid, owner=True)
    store.update_task(tid, status="PENDING")
    await AT._advance(c, pid, owner=True)
    ids = [kw["leaf_id"] for kw in seen]
    assert len(ids) == 2 and ids[0] != ids[1] and all(i.startswith(f"ptask-{str(tid)[:12]}-a") for i in ids)


async def test_a_run_started_in_a_second_attempt_is_not_stopped_by_the_first_attempts_end(monkeypatch):
    """The defect itself, at the mechanism: `stop_leaf_runs` marks its leaf ended, and a start that lands under an
    ENDED leaf id is stopped by its own done-callback. With one id per attempt the second attempt's start is not
    under an ended id. (Fails when both attempts share the id: `stops` then holds the second attempt's id.)"""
    stops = []

    async def _spy(context, owner, leaf_id):
        stops.append(leaf_id)
        return []
    first, second = PT.task_leaf_id("abcdef012345"), PT.task_leaf_id("abcdef012345")
    R._LEAF_ENDED[first] = (object(), "project:p")            # what the first attempt's end leaves behind
    monkeypatch.setattr(R, "stop_leaf_runs", _spy)
    try:
        tok = LW.LEAF_ID.set(second)
        try:
            async def _start():
                return "started"
            assert await R._locked("project:p", "web", _start()) == "started"
        finally:
            LW.LEAF_ID.reset(tok)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert stops == []
        # the control: a start under the ENDED id is stopped (the instrument can fail)
        tok = LW.LEAF_ID.set(first)
        try:
            async def _start2():
                return "started"
            await R._locked("project:p", "web2", _start2())
        finally:
            LW.LEAF_ID.reset(tok)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert stops == [first]
    finally:
        R._LEAF_ENDED.pop(first, None)


# ------------------------------------------------------------------ L2: the lab wait

def _refused_create(code="lab_lab_limit"):
    return ToolOutcome("LAB ERROR (lab_limit): 4 labs already exist", status=OutcomeStatus.REJECTED,
                       reason_code=code, world_changed=False)


def _leaf_turn_noting(monkeypatch, seen, code="lab_lab_limit", then_ok=False, close=None):
    """A fake `run_leaf_turn` that plays a build whose `lab create` got ``code`` (noted the way the lab tool notes
    it: `labs._note_lab_wait` under the build key `run_leaf_turn` sets)."""
    from ghost_agent.core import coding_loop as cl

    async def _fake(context, **kw):
        seen.append(kw)
        tok = LW.BUILD_KEY.set(str(kw["leaf_id"]).rsplit("-a", 1)[0])
        try:
            L._note_lab_wait(_refused_create(code), "create")
            if then_ok:
                L._note_lab_wait(ToolOutcome.ok("lab_1 created"), "create")
        finally:
            LW.BUILD_KEY.reset(tok)
        if close is not None:
            close()
        return "I could not get a lab."
    monkeypatch.setattr(cl, "run_leaf_turn", _fake)


async def _advance_unattended(c, pid):
    from ghost_agent.core.project_advancer import advance_once
    return await advance_once(c, pid, owner_requested=False, tool_runner=lambda *a, **k: None,
                              coding_executor=AT._executor(idle=True))


async def test_an_unattended_task_that_got_no_lab_goes_back_with_a_hold_not_failed(store, turns_on, monkeypatch):
    from ghost_agent.core.project_advancer import LAB_WAIT_PREFIX
    pid, tid = AT._project(store)
    seen = []
    _leaf_turn_noting(monkeypatch, seen)
    res = await _advance_unattended(AT._ctx(store), pid)
    row = store.get_task(tid)
    # the world it fails in: the turn's end sets FAILED ("ended without closing it"), never retried unattended
    assert str(row["status"]).upper() == "PENDING", row
    assert str(res.summary).startswith(LAB_WAIT_PREFIX) and "[lab_capacity]" in res.summary
    hold = LW.holds_of(store.get_project(pid))[str(tid)]
    assert hold["code"] == "lab_capacity" and LW.rounds_of(store, pid, tid) == 1
    assert len(seen) == 1


async def test_a_later_successful_create_clears_the_wait_and_the_unclosed_task_fails_as_before(store, turns_on,
                                                                                              monkeypatch):
    pid, tid = AT._project(store)
    _leaf_turn_noting(monkeypatch, [], then_ok=True)
    await _advance_unattended(AT._ctx(store), pid)
    assert str(store.get_task(tid)["status"]).upper() == "FAILED"          # it got its lab: not a lab wait
    assert not LW.holds_of(store.get_project(pid))


async def test_a_wait_noted_in_one_attempt_is_not_read_by_the_next(store, turns_on, monkeypatch):
    """The note is taken on every exit: a second attempt that never asked for a lab and ends unclosed is FAILED,
    not held on the first attempt's answer."""
    pid, tid = AT._project(store)
    _leaf_turn_noting(monkeypatch, [], close=lambda: store.update_task(tid, status="DONE",
                                                                       result_summary="did it another way"))
    await _advance_unattended(AT._ctx(store), pid)
    assert str(store.get_task(tid)["status"]).upper() == "DONE"            # its own close stands
    assert LW.take_seen(f"ptask-{str(tid)[:12]}") == ("", 0)               # … and the note was taken
    assert not LW.holds_of(store.get_project(pid))                         # a closed task is not held


async def test_a_task_the_build_closed_failed_itself_is_not_held(store, turns_on, monkeypatch):
    """The stated limit of the wait: only a task left OPEN waits. The build's own FAILED close stands."""
    pid, tid = AT._project(store)
    _leaf_turn_noting(monkeypatch, [], close=lambda: store.update_task(tid, status="FAILED",
                                                                       result_summary="no lab"))
    await _advance_unattended(AT._ctx(store), pid)
    assert str(store.get_task(tid)["status"]).upper() == "FAILED" and not LW.holds_of(store.get_project(pid))


async def test_after_max_rounds_the_task_goes_to_the_owner(store, turns_on, monkeypatch):
    from ghost_agent.core.project_advancer import LAB_GAVE_UP_PREFIX
    pid, tid = AT._project(store)
    _leaf_turn_noting(monkeypatch, [], code="lab_labs_unreachable")
    c = AT._ctx(store)
    for _ in range(LW.MAX_ROUNDS):
        await _advance_unattended(c, pid)
        assert str(store.get_task(tid)["status"]).upper() == "PENDING"
        LW.clear_holds(store, pid, [tid])                                  # the host answered again
    res = await _advance_unattended(c, pid)
    assert str(store.get_task(tid)["status"]).upper() == "NEEDS_USER"
    assert str(res.summary).startswith(LAB_GAVE_UP_PREFIX)
    assert LW.rounds_of(store, pid, tid) == 0                              # the owner's retry gets its waits again


async def test_the_owners_own_run_is_not_held_on_a_lab_wait(store, turns_on, monkeypatch):
    """Only unattended work waits: the owner's run that ends unclosed is reopened with what the turn said."""
    pid, tid = AT._project(store)
    _leaf_turn_noting(monkeypatch, [])
    await AT._advance(AT._ctx(store), pid, owner=True)
    assert not LW.holds_of(store.get_project(pid))


def test_a_refused_create_tells_the_build_to_leave_the_task_open():
    tok = LW.BUILD_KEY.set("ptask-abcdef012345")
    try:
        out = L._lab_wait_steer(_refused_create(), "create")
        assert str(out).endswith(L.LAB_WAIT_STEER) and "do NOT close the task as FAILED" in str(out)
        assert str(out).startswith("LAB ERROR (lab_limit)")                # appended: the head readers still match
        assert out.status is OutcomeStatus.REJECTED and out.reason_code == "lab_lab_limit"   # the outcome survives
        # not a wait code, not a create: unchanged
        other = ToolOutcome("LAB ERROR (bad_request): x", status=OutcomeStatus.REJECTED,
                            reason_code="lab_bad_request", world_changed=False)
        assert L._lab_wait_steer(other, "create") is other
        assert L._lab_wait_steer(_refused_create(), "list") == str(_refused_create())
    finally:
        LW.BUILD_KEY.reset(tok)
    assert L.LAB_WAIT_STEER not in str(L._lab_wait_steer(_refused_create(), "create"))     # outside a build: no


def test_every_wait_code_the_host_sends_is_steered():
    """The steer and the hold read ONE table (`lab_waits.REASON_TO_WAIT`): a code added there is steered."""
    tok = LW.BUILD_KEY.set("ptask-abcdef012345")
    try:
        for code in LW.REASON_TO_WAIT:
            assert L.LAB_WAIT_STEER in str(L._lab_wait_steer(_refused_create(code), "create")), code
    finally:
        LW.BUILD_KEY.reset(tok)


# ------------------------------------------------------------------ L4: the labs host does not answer

async def test_a_silent_labs_host_is_told_once_after_two_sweeps_and_cleared_when_it_answers(ctx, fake, monkeypatch):
    sent = []
    monkeypatch.setattr(R, "_notify_owner", lambda c, msg, ids, auto="kept app down": sent.append((auto, msg)) or True)
    rid = D3._app_row(ctx)
    fake.on("GET", "/v1/labs", L.LabsUnreachable("ConnectTimeout"))
    out = await R.app_down_sweep(ctx)
    assert out["unknown"] == 1 and sent == []                              # one silent sweep: a restart heals it
    out = await R.app_down_sweep(ctx)
    # the world it fails in: `unknown` → `continue` with nothing counted — no notice however long the host is off
    assert len(sent) == 1 and sent[0][0] == "labs host not answering" and "shop" in sent[0][1]
    assert "NOT ANSWERING" in sent[0][1] and out["notified"] is True
    reg = D3._reg(ctx)
    assert reg.get(rid)["state"] == "running"                              # unknown is not down: the row is untouched
    await R.app_down_sweep(ctx)
    await R.app_down_sweep(ctx)
    assert len(sent) == 1                                                  # once per outage
    D3._serving(fake, "up")
    await R.app_down_sweep(ctx)
    m = reg.meta_of(reg.get(rid))
    assert not m.get("unknown_polls") and not m.get("unknown_notified") and not m.get("unknown_since")
    fake.on("GET", "/v1/labs", L.LabsNoAnswer("t"))                        # a NEW outage is told again
    await R.app_down_sweep(ctx)
    await R.app_down_sweep(ctx)
    assert len(sent) == 2


async def test_a_silent_host_notice_that_was_not_written_is_tried_again(ctx, fake, monkeypatch):
    sent, ok = [], {"v": False}
    monkeypatch.setattr(R, "_notify_owner", lambda c, msg, ids, auto="": sent.append(msg) or ok["v"])
    rid = D3._app_row(ctx)
    fake.on("GET", "/v1/labs", L.LabsUnreachable("x"))
    await R.app_down_sweep(ctx)
    await R.app_down_sweep(ctx)
    reg = D3._reg(ctx)
    assert len(sent) == 1 and not reg.meta_of(reg.get(rid)).get("unknown_notified")
    ok["v"] = True
    await R.app_down_sweep(ctx)
    assert len(sent) == 2 and reg.meta_of(reg.get(rid)).get("unknown_notified")


async def test_the_adopt_step_logs_an_outage_once(ctx, fake, monkeypatch, caplog):
    import logging
    R._ADOPT_QUIET.clear()

    async def _boom(*a, **k):
        raise L.LabsUnreachable("off")
    monkeypatch.setattr(L, "_call", _boom)
    reg = D3._reg(ctx)
    with caplog.at_level(logging.WARNING, logger="GhostAgent"):
        for _ in range(3):
            await R._adopt_app_rows(ctx, reg)
    assert len([r for r in caplog.records if "kept-app adopt skipped" in r.getMessage()]) == 1
    R._ADOPT_QUIET.clear()


# ------------------------------------------------------------------ L5: delete destroys production last

async def test_a_delete_that_will_be_refused_leaves_the_kept_lab_and_its_app_alone(env, d2_fake, d2_scope):
    """A lab row made on ANOTHER labs host blocks every delete (it cannot be destroyed from here). The kept lab of
    the project must still be there afterwards. The world it fails in: the kept lab's DELETE (with drop_data) was
    sent before the other-host row was counted, and the delete was then refused."""
    fake, pid = d2_fake, D2._pid(env)
    d2_scope(env.ctx)
    D2._labs(env, fake, pid, [{"lab_id": D2.LAB_K, "lifetime": "kept", "lineage": pid, "app_mounted": True},
                              {"lab_id": D2.LAB_D, "lifetime": "disposable"}])
    fake.on("GET", "/v1/health", (200, {"ok": True, "host_id": "host-now", "features": ["drop_data_guard"]}))
    D2._inv(env.ctx).record_create("lab_0000eeee", owner=f"project:{pid}", origin="owner", template="t", label="",
                                   purpose="", host_id="host-before")
    app = D2._reg(env.ctx).add(name="shop", place=D2.LAB_K, lifetime="app", command="x", port=8080,
                               owner=f"project:{pid}", origin="owner", backend="labs_app", backend_ref=f"{pid}/shop")
    fake.on("GET", f"/v1/labs/{D2.LAB_K}", (200, {"lab_id": D2.LAB_K, "owner": f"project:{pid}", "lifetime": "kept",
                                                  "lineage": pid, "app": {"name": "shop", "lineage": pid,
                                                                          "mounted": True, "state": "up",
                                                                          "member": "web", "port": 8080}}))
    r = await D2._delete(env, pid)
    txt = json.dumps(r)
    assert r.get("deleted") is not True and "NOT deleted" in txt and "lab_0000eeee" in txt
    dels = D2._deletes(fake)
    assert D2.LAB_K not in dels, dels                       # production was not destroyed …
    assert D2.LAB_D in dels                                 # … the disposable lab was
    assert "left running with its data" in txt and D2.LAB_K in txt
    assert not [c for c in fake.calls if c.method == "POST" and "/app/" in c.path]     # … and the app not stopped
    assert D2._reg(env.ctx).get(app)["state"] == "running"
    assert env.store.get_project(pid) is not None


async def test_a_clean_delete_still_destroys_the_kept_lab_after_everything_else(env, d2_fake, d2_scope):
    fake, pid = d2_fake, D2._pid(env)
    d2_scope(env.ctx)
    D2._labs(env, fake, pid, [{"lab_id": D2.LAB_K, "lifetime": "kept", "lineage": pid, "app_mounted": True},
                              {"lab_id": D2.LAB_D, "lifetime": "disposable"}])
    fake.on("GET", "/v1/health", (200, {"ok": True, "host_id": "", "features": ["drop_data_guard"]}))
    r = await D2._delete(env, pid)
    assert r.get("deleted") is True, r
    order = [c.path.rsplit("/", 1)[-1] for c in fake.calls if c.method == "DELETE"]
    assert order == [D2.LAB_D, D2.LAB_K]                    # the kept one last
    assert D2._deletes(fake)[D2.LAB_K][0] == {"include_kept": "1", "drop_data": "1"}


async def test_a_disposable_lab_that_cannot_be_destroyed_keeps_production(env, d2_fake, d2_scope):
    fake, pid = d2_fake, D2._pid(env)
    d2_scope(env.ctx)
    D2._labs(env, fake, pid, [{"lab_id": D2.LAB_K, "lifetime": "kept", "lineage": pid},
                              {"lab_id": D2.LAB_D, "lifetime": "disposable"}])
    fake.on("GET", "/v1/health", (200, {"ok": True, "host_id": "", "features": ["drop_data_guard"]}))
    fake.on("DELETE", f"/v1/labs/{D2.LAB_D}", (409, {"error": "busy"}))
    r = await D2._delete(env, pid)
    assert r.get("deleted") is not True and D2.LAB_K not in D2._deletes(fake)


async def test_an_unreadable_schedule_store_refuses_before_the_kept_lab_goes(env, d2_fake, d2_scope, monkeypatch):
    from ghost_agent.tools import tasks as T
    fake, pid = d2_fake, D2._pid(env)
    d2_scope(env.ctx)
    D2._labs(env, fake, pid, [{"lab_id": D2.LAB_K, "lifetime": "kept", "lineage": pid}])
    fake.on("GET", "/v1/health", (200, {"ok": True, "host_id": "", "features": ["drop_data_guard"]}))

    def _boom(project_id, strict=False):
        raise OSError("task store unreadable")
    monkeypatch.setattr(T, "project_schedules", _boom)
    r = await D2._delete(env, pid)
    assert r.get("deleted") is not True and D2.LAB_K not in D2._deletes(fake)


# ------------------------------------------------------------------ L6: the live record

def test_clear_live_removes_the_record_and_live_line(store):
    from ghost_agent.memory.projects import live_line
    pid = store.create_project("Shop", kind="CODING", goal="g")
    store.record_deploy(pid, lab_id="lab_0000c001", url="https://labs.example:20001/", how="deploy")  # the writer
    assert (store.live_info(pid) or {}).get("lab_id") == "lab_0000c001"       # … stores the lab the check reads
    assert "Live at https://labs.example:20001/" in live_line(store, pid)
    assert store.clear_live(pid, lab_id="lab_0000ffff") is False and live_line(store, pid)   # another lab's: kept
    assert store.clear_live(pid, lab_id="lab_0000c001") is True
    assert live_line(store, pid) == "" and store.live_info(pid) is None
    assert store.clear_live(pid, lab_id="lab_0000c001") is False                     # nothing left to remove
    assert store.clear_live("nosuchproject") is False


async def test_an_app_the_host_no_longer_has_clears_the_projects_live_record(ctx, fake, tmp_path, monkeypatch):
    from ghost_agent.memory.projects import ProjectStore, live_line
    st = ProjectStore(tmp_path / "pm", sandbox_root=tmp_path / "psb")
    pid = st.create_project("Shop", kind="CODING", goal="g")
    st._atomic_metadata_update(pid, lambda m: dict(m, live={"url": "https://labs.example:20001/", "lab_id": D3.LAB,
                                                            "app": "shop", "at": 1.0, "how": "deploy", "through": 0}))
    ctx.project_store = st
    reg = D3._reg(ctx)
    rid = reg.add(name="shop", place=D3.LAB, lifetime="app", command="x", port=8080, owner=f"project:{pid}",
                  origin="owner", backend="labs_app", backend_ref=f"{pid}/shop")
    fake.on("GET", "/v1/labs", L.LabsUnreachable("off"))
    await R._probed(ctx, reg, reg.get(rid), "owner")
    assert live_line(st, pid)                               # no answer is not "gone": the record stays
    monkeypatch.setattr(D3, "PID", pid)                     # the helper's host answers are of THIS project
    monkeypatch.setattr(D3, "OWN", f"project:{pid}")
    for host_state in ("up", "stopped", "crashloop"):       # … and neither is an app that is there but not up
        D3._serving(fake, host_state)
        st2, _n, _d = await R._probed(ctx, reg, reg.get(rid), "owner")
        assert st2 != "lost" and live_line(st, pid), host_state
    fake.on("GET", "/v1/labs", (200, {"labs": []}))         # the host answers: no kept lab of that app is left
    state, _note, _d = await R._probed(ctx, reg, reg.get(rid), "owner")
    # the world it fails in: `metadata.live` has one writer and no clearer — "Live at <url>" for good
    assert state == "lost" and live_line(st, pid) == ""


async def test_the_down_sweep_clears_it_too(ctx, fake, tmp_path, monkeypatch):
    from ghost_agent.memory.projects import ProjectStore, live_line
    monkeypatch.setattr(R, "_notify_owner", lambda *a, **k: True)
    st = ProjectStore(tmp_path / "pm", sandbox_root=tmp_path / "psb")
    pid = st.create_project("Shop", kind="CODING", goal="g")
    st._atomic_metadata_update(pid, lambda m: dict(m, live={"url": "u", "lab_id": D3.LAB, "app": "shop", "at": 1.0}))
    ctx.project_store = st
    D3._reg(ctx).add(name="shop", place=D3.LAB, lifetime="app", command="x", port=8080, owner=f"project:{pid}",
                     origin="owner", backend="labs_app", backend_ref=f"{pid}/shop")
    fake.on("GET", "/v1/labs", (200, {"labs": []}))
    await R.app_down_sweep(ctx)
    assert live_line(st, pid) == ""


# ------------------------------------------------------------------ removed actions, U1

@pytest.mark.parametrize("action", ["rehearse", "switch", "rollback"])
async def test_a_removed_action_says_what_replaced_it_and_sends_nothing(ctx, fake, scope, action):
    scope(ctx)
    out = await L.tool_lab(ctx, action=action, lab_id=D3.LAB, params={"from_lab": D3.LAB2})
    assert str(out).startswith(f"LAB ERROR (removed): `lab {action}` is gone") and "`lab deploy`" in str(out)
    assert out.status is OutcomeStatus.REJECTED and out.reason_code == "lab_removed" and out.world_changed is False
    assert fake.calls == []                                 # the world it fails in: a POST to a route the host lost


def test_the_removed_actions_are_in_no_action_table_and_not_offered():
    gone = set(L.REMOVED_ACTIONS)
    assert gone == {"rehearse", "switch", "rollback"}
    for table in (L.ACTIONS, L.KEPT_ACTIONS, L.PUBLISH_ACTIONS, L.NOT_PUBLISH_ACTIONS, L.LINEAGE_ACTIONS):
        assert not gone & set(table)
    given = json.dumps(L.LAB_TOOL_DEFINITION)               # the object the model is given
    assert "pg-single" in given and "deploy" in given       # (it is the real one)
    for word in ("rehearse", "`switch`", "`rollback`", '"switch"', '"rollback"', "from_lab"):
        assert word not in given, word


async def test_the_relative_put_refusal_names_deploy(ctx, fake, scope):
    scope(ctx)
    fake.on("GET", f"/v1/labs/{D3.LAB}", (200, D3._det(app=D3._app(workdir="/app"))))
    out = await L.tool_lab(ctx, action="put", lab_id=D3.LAB, member="web", path="css/style.css",
                           sandbox_path="style.css")
    s = str(out)
    assert "path must be absolute" in s and "/app/css/style.css" in s
    assert "`lab deploy`" in s and "nothing needs copying into /data" in s
    assert out.status is OutcomeStatus.REJECTED


async def test_another_kept_app_of_the_project_going_keeps_the_live_record(ctx, fake, tmp_path):
    """The record names the LAB it is live on (its writer never names the app): an app run on another lab that
    the host no longer has does not remove it."""
    from ghost_agent.memory.projects import ProjectStore, live_line
    st = ProjectStore(tmp_path / "pm", sandbox_root=tmp_path / "psb")
    pid = st.create_project("Shop", kind="CODING", goal="g")
    st._atomic_metadata_update(pid, lambda m: dict(m, live={"url": "u", "lab_id": D3.LAB, "app": "", "at": 1.0}))
    ctx.project_store = st
    reg = D3._reg(ctx)
    rid = reg.add(name="blog", place=D3.LAB2, lifetime="app", command="x", port=8080, owner=f"project:{pid}",
                  origin="owner", backend="labs_app", backend_ref=f"{pid}/blog")
    fake.on("GET", "/v1/labs", (200, {"labs": []}))
    state, _n, _d = await R._probed(ctx, reg, reg.get(rid), "owner")
    assert state == "lost" and live_line(st, pid)


async def test_a_delete_with_an_app_whose_kept_lab_cannot_be_checked_is_refused(env, d2_fake, d2_scope):
    """Found inside this round's own fix: the runs step no longer stops an `app` run, so an app whose kept lab has
    no inventory row while the labs host does not answer was left by every step — the project was deleted with
    production still on the host and its run row "running". The re-probe after the labs step counts it."""
    fake, pid = d2_fake, D2._pid(env)
    d2_scope(env.ctx)
    app = D2._reg(env.ctx).add(name="shop", place=D2.LAB_K, lifetime="app", command="x", port=8080,
                               owner=f"project:{pid}", origin="owner", backend="labs_app", backend_ref=f"{pid}/shop")
    fake.on("GET", "/v1/labs", L.LabsUnreachable("off"))
    r = await D2._delete(env, pid)
    assert r.get("deleted") is not True and "shop" in json.dumps(r), r
    assert env.store.get_project(pid) is not None and D2._reg(env.ctx).get(app)["state"] == "running"


async def test_a_refused_delete_keeps_the_projects_schedules_when_only_the_app_is_left(env, d2_fake, d2_scope,
                                                                                      monkeypatch):
    """The app re-probe runs BEFORE the schedules step: a schedule is not removed by a delete the still-serving
    app then refuses (a removed schedule does not come back)."""
    from ghost_agent.tools import tasks as T
    fake, pid = d2_fake, D2._pid(env)
    d2_scope(env.ctx)
    D2._reg(env.ctx).add(name="shop", place=D2.LAB_K, lifetime="app", command="x", port=8080,
                         owner=f"project:{pid}", origin="owner", backend="labs_app", backend_ref=f"{pid}/shop")
    fake.on("GET", "/v1/labs", L.LabsUnreachable("off"))
    removed = []
    monkeypatch.setattr(T, "project_schedules", lambda project_id, strict=False: [{"id": "s1", "name": "nightly"}])
    monkeypatch.setattr(T, "remove_project_schedule", lambda sched, sid: removed.append(sid) or True)
    r = await D2._delete(env, pid)
    assert r.get("deleted") is not True and removed == []


@pytest.mark.parametrize("status,code", [(409, "app_exists"), (409, "not_keepable"), (410, "removed")])
def test_the_hosts_new_refusals_are_refusals_not_failures(status, code):
    """The host changed nothing for these: REJECTED with its message and hint. (The world it fails in: any 409 is
    booked FAILED, a failure of the model's own work.)"""
    out = L._service_reply(status, {"error": code, "message": "shop is already kept as lab_0000c001",
                                    "hint": "deploy to that lab"}, None, "lab_0000c002")
    assert out.status is OutcomeStatus.REJECTED and out.reason_code == f"lab_{code}"
    assert f"LAB ERROR ({code}): shop is already kept as lab_0000c001" in str(out) and "HINT: deploy to that lab" in str(out)


async def test_the_steer_reaches_the_build_through_the_real_tool(tmp_path, monkeypatch):
    """Wiring: an autopilot `lab create` the host refuses for room, through `tool_lab`, ends with the steer; the
    owner's own create with the same answer does not."""
    import test_4sx_d4_autopilot_labs as D4
    from ghost_agent.core import request_scope as RS
    from test_4sx_b_lab_tool import FakeLabs
    lf = FakeLabs()
    monkeypatch.setattr(L, "_call", lf)
    monkeypatch.setattr(L, "_time_left_s", lambda: None)
    c = D4._lctx(tmp_path)
    lf.on("POST", "/v1/labs", (409, {"error": "lab_limit", "message": "4 labs"}))
    tok = D4._scoped(c, "leaf")
    k = LW.BUILD_KEY.set("ptask-abcdef012345")
    try:
        out = await L.tool_lab(c, action="create", template="base")
        assert out.reason_code == "lab_lab_limit" and str(out).endswith(L.LAB_WAIT_STEER)
        assert LW.take_seen("ptask-abcdef012345")[0] == "lab_capacity"
    finally:
        LW.BUILD_KEY.reset(k)
        RS.reset(tok)
    tok = D4._scoped(c, "owner")
    try:
        out = await L.tool_lab(c, action="create", template="base")
        assert out.reason_code == "lab_lab_limit" and L.LAB_WAIT_STEER not in str(out)
    finally:
        RS.reset(tok)


async def test_a_delete_whose_app_check_breaks_is_refused(env, d2_fake, d2_scope, monkeypatch):
    fake, pid = d2_fake, D2._pid(env)
    d2_scope(env.ctx)
    D2._reg(env.ctx).add(name="shop", place=D2.LAB_K, lifetime="app", command="x", port=8080,
                         owner=f"project:{pid}", origin="owner", backend="labs_app", backend_ref=f"{pid}/shop")

    async def _boom(*a, **k):
        raise RuntimeError("registry broke")
    monkeypatch.setattr(R, "_probed", _boom)
    r = await D2._delete(env, pid)
    assert r.get("deleted") is not True and "could not be checked" in json.dumps(r)
    assert env.store.get_project(pid) is not None


# ---- found by the review of this round

async def test_a_clean_delete_with_a_live_app_destroys_its_kept_lab_and_succeeds(env, d2_fake, d2_scope):
    """The round's main new path: the app run is NOT stopped first; its kept lab is destroyed last; the re-probe
    then reads "lost" from the host and the delete goes through."""
    fake, pid = d2_fake, D2._pid(env)
    d2_scope(env.ctx)
    D2._labs(env, fake, pid, [{"lab_id": D2.LAB_K, "lifetime": "kept", "lineage": pid, "app_mounted": True}])
    fake.on("GET", "/v1/health", (200, {"ok": True, "host_id": "", "features": ["drop_data_guard"]}))
    app = D2._reg(env.ctx).add(name="shop", place=D2.LAB_K, lifetime="app", command="x", port=8080,
                               owner=f"project:{pid}", origin="owner", backend="labs_app", backend_ref=f"{pid}/shop")
    real = fake.__call__ if hasattr(fake, "__call__") else None
    gone = {"v": False}
    orig = L._call

    async def _stateful(context, method, path, **kw):
        if method == "DELETE" and path.endswith(D2.LAB_K):
            gone["v"] = True
        if gone["v"] and method == "GET" and path == "/v1/labs":
            return 200, {"labs": []}
        return await orig(context, method, path, **kw)
    import pytest as _pt
    mp = _pt.MonkeyPatch()
    mp.setattr(L, "_call", _stateful)
    try:
        r = await D2._delete(env, pid)
    finally:
        mp.undo()
    assert r.get("deleted") is True, r
    assert not [c for c in fake.calls if c.method == "POST" and "/app/" in c.path]
    assert D2.LAB_K in D2._deletes(fake) and D2._reg(env.ctx).get(app)["state"] == "lost"


async def test_the_three_waits_are_consecutive(store, turns_on, monkeypatch):
    pid, tid = AT._project(store)
    c = AT._ctx(store)
    _leaf_turn_noting(monkeypatch, [])
    for _ in range(2):
        await _advance_unattended(c, pid)
        LW.clear_holds(store, pid, [tid])
    assert LW.rounds_of(store, pid, tid) == 2
    _leaf_turn_noting(monkeypatch, [], then_ok=True)        # this attempt got its lab, and ended unclosed
    await _advance_unattended(c, pid)
    assert LW.rounds_of(store, pid, tid) == 0               # the world it fails in: 2 — one more blip asks the owner


async def test_a_cancelled_attempts_note_does_not_hold_the_next(store, turns_on, monkeypatch):
    from ghost_agent.core import coding_loop as cl
    pid, tid = AT._project(store)
    c = AT._ctx(store)

    async def _cancelled(context, **kw):
        tok = LW.BUILD_KEY.set(str(kw["leaf_id"]).rsplit("-a", 1)[0])
        try:
            L._note_lab_wait(_refused_create(), "create")
        finally:
            LW.BUILD_KEY.reset(tok)
        raise asyncio.CancelledError()
    monkeypatch.setattr(cl, "run_leaf_turn", _cancelled)
    with pytest.raises(asyncio.CancelledError):
        await _advance_unattended(c, pid)

    async def _plain(context, **kw):
        return "stopped without closing"                    # never asked for a lab
    monkeypatch.setattr(cl, "run_leaf_turn", _plain)
    if str(store.get_task(tid)["status"]).upper() != "PENDING":
        store.update_task(tid, status="PENDING")
    await _advance_unattended(c, pid)
    assert not LW.holds_of(store.get_project(pid))
    assert str(store.get_task(tid)["status"]).upper() == "FAILED"


def test_a_later_attempt_of_the_task_may_stop_what_an_earlier_one_started():
    row = {"leaf": "", "meta": json.dumps({"started_leaf": "ptask-abcdef012345-a11112222"})}
    started = R._row_started_leaf(row)
    assert started == "ptask-abcdef012345-a11112222"
    assert R._leaf_started("ptask-abcdef012345-a11112222", row)
    assert R._leaf_started("ptask-abcdef012345-a99990000", row)          # the same task, a later attempt
    assert not R._leaf_started("ptask-000000000000-a99990000", row)      # another task: reads it, never stops it
    assert not R._leaf_started("research-a1", row)
    assert not R._leaf_started("ptask-abcdef012345-a1", {"leaf": "", "meta": "{}"})   # the owner's run


async def test_run_stop_on_an_app_that_is_gone_clears_the_live_record(ctx, fake, tmp_path):
    from ghost_agent.memory.projects import ProjectStore, live_line
    st = ProjectStore(tmp_path / "pm", sandbox_root=tmp_path / "psb")
    pid = st.create_project("Shop", kind="CODING", goal="g")
    st.record_deploy(pid, lab_id=D3.LAB, url="https://labs.example:20001/", how="deploy")
    ctx.project_store = st
    reg = D3._reg(ctx)
    rid = reg.add(name="shop", place=D3.LAB, lifetime="app", command="x", port=8080, owner=f"project:{pid}",
                  origin="owner", backend="labs_app", backend_ref=f"{pid}/shop")
    fake.on("GET", "/v1/labs", (200, {"labs": []}))
    out = await R._app_op(ctx, reg, reg.get(rid), "owner", "stop")
    assert "is lost" in str(out) and live_line(st, pid) == ""


# ---- found by the SECOND review (of the fixes above)

A1, A2, OTHER = "ptask-abcdef012345-a11112222", "ptask-abcdef012345-a99990000", "ptask-000000000000-a99990000"


def _leaf(lid):
    return LW.LEAF_ID.set(lid)


async def test_a_later_attempt_stops_its_earlier_attempts_runs_at_all_three_sites(tmp_path, monkeypatch):
    """Behaviour at the guards, both halves of the rule: a SERVER row (tagged `leaf`) and a detached JOB row
    (`started_leaf`). Another task's build is still refused."""
    import test_4sx_d5_review as D5R
    from ghost_agent.memory.run_registry import registry_for
    c = D5R._ctx(tmp_path)
    owner = "conversation:conv1"
    reg = registry_for(c)
    stopped = []

    async def fake_stop(context, reg_, row, origin):
        stopped.append(row["backend_ref"])
        return ToolOutcome("stopped", status=OutcomeStatus.OK)
    monkeypatch.setattr(R, "_stop", fake_stop)
    reg.add(name="web", place="workspace", lifetime="server", command="x", port=8001, owner=owner,
            origin="autopilot", backend="ws_server", backend_ref="web", meta={"leaf": A1})
    reg.add(name="j", place="workspace", lifetime="job", command="sleep 30", port=None, owner=owner,
            origin="autopilot", backend="jobs", backend_ref="job-det0000000", meta={"started_leaf": A1})
    rows = {r["backend_ref"]: r for r in reg.rows(owner, live_only=True)}
    for lid, allowed in ((A2, True), (OTHER, False), (A1, True)):
        tok = _leaf(lid)
        try:
            wall = R._change_wall(rows["web"], "autopilot", "stop")
            assert (wall is None) is allowed, (lid, wall)
            r1 = await R._job_row_op(c, reg, rows["job-det0000000"], "autopilot", "stop", 50)
            r2 = await R._old_job_row_op(c, rows["job-det0000000"], "autopilot", "stop")
            for r in (r1, r2):
                assert (r.status is OutcomeStatus.OK) is allowed, (lid, str(r))
                assert allowed or r.reason_code == "run_not_allowed"
        finally:
            LW.LEAF_ID.reset(tok)
    assert stopped == ["job-det0000000"] * 4


def test_a_run_restarted_by_a_later_attempt_belongs_to_that_attempt():
    """The restarted row carries the RESTARTING attempt's id: its end stops it. (The world it fails in: no tag —
    no leaf end, sweep or boot pass ever stops the server, and every later attempt is refused on it.)"""
    row = {"meta": json.dumps({"leaf": A1})}
    for lid, want in ((A2, A2), (A1, A1), (OTHER, None), ("", None)):
        tok = _leaf(lid)
        try:
            assert R._restart_leaf(row) == want, lid
        finally:
            LW.LEAF_ID.reset(tok)
    tok = _leaf(A2)
    try:
        assert R._restart_leaf({"meta": "{}"}) is None              # the owner's server stays the owner's
        assert R._leaf_started(A2, {"meta": json.dumps({"leaf": A1})})         # the `leaf` half of the rule
    finally:
        LW.LEAF_ID.reset(tok)


async def test_a_deferred_or_timed_out_attempt_does_not_reset_the_waits(store, turns_on, monkeypatch):
    """wait → deferred → wait → timed out → wait → the owner is asked. (The world it fails in: every non-wait
    exit cleared the count, so the task alternated for ever.)"""
    from ghost_agent.core import coding_loop as cl
    from ghost_agent.core.llm import BackgroundDeferred
    pid, tid = AT._project(store)
    c = AT._ctx(store)

    async def _deferred(context, **kw):
        raise BackgroundDeferred("the owner's request took the slot")

    async def _timeout(context, **kw):
        raise asyncio.TimeoutError()
    for i, between in enumerate((_deferred, _timeout, None)):
        _leaf_turn_noting(monkeypatch, [])
        await _advance_unattended(c, pid)
        assert LW.rounds_of(store, pid, tid) == i + 1
        LW.clear_holds(store, pid, [tid])
        if between is not None:
            monkeypatch.setattr(cl, "run_leaf_turn", between)
            await _advance_unattended(c, pid)
            if str(store.get_task(tid)["status"]).upper() != "PENDING":
                store.update_task(tid, status="PENDING")
            assert LW.rounds_of(store, pid, tid) == i + 1, between.__name__
    _leaf_turn_noting(monkeypatch, [])
    await _advance_unattended(c, pid)
    assert str(store.get_task(tid)["status"]).upper() == "NEEDS_USER"


async def test_the_silent_host_line_is_logged_when_the_outage_opens_not_every_sweep(ctx, fake, monkeypatch):
    logged = []
    real = R.pretty_log
    monkeypatch.setattr(R, "pretty_log", lambda title, *a, **k: logged.append(title) or real(title, *a, **k))
    monkeypatch.setattr(R, "_notify_owner", lambda *a, **k: False)          # the notice cannot be written
    D3._app_row(ctx)
    fake.on("GET", "/v1/labs", L.LabsUnreachable("off"))
    for _ in range(5):
        await R.app_down_sweep(ctx)
    assert logged.count("Labs Host Silent") == 1


async def test_the_silent_host_line_does_not_ride_on_the_down_notice(ctx, fake, monkeypatch):
    """One app is DOWN (its notice is written) while another cannot be checked and its notice is not written:
    the silent-host line follows ITS OWN notice."""
    logged, sent = [], []
    real = R.pretty_log
    monkeypatch.setattr(R, "pretty_log", lambda title, *a, **k: logged.append(title) or real(title, *a, **k))
    monkeypatch.setattr(R, "_notify_owner",
                        lambda c, msg, ids, auto="kept app down": sent.append(auto) or auto == "kept app down")
    reg = D3._reg(ctx)
    rid = D3._app_row(ctx)
    reg.set_meta(rid, unknown_polls=5, unknown_since=1.0)                    # an outage opened sweeps ago
    r2 = reg.add(name="blog", place=D3.LAB2, lifetime="app", command="x", port=8080, owner=D3.OWN,
                 origin="owner", backend="labs_app", backend_ref=f"{D3.PID}/blog")
    reg.set_meta(r2, down_polls=1, down_since=1.0)

    async def _probe(context, row, origin):
        return ("unknown", "ReadTimeout", {}) if row["name"] == "shop" else ("crashloop", "exited", {})
    monkeypatch.setattr(R, "_probe", _probe)
    await R.app_down_sweep(ctx)
    assert "kept app down" in sent and "labs host not answering" in sent
    assert "Kept App Down" in logged and "Labs Host Silent" not in logged


async def test_a_delete_says_could_not_be_checked_not_still_there(env, d2_fake, d2_scope):
    fake, pid = d2_fake, D2._pid(env)
    d2_scope(env.ctx)
    D2._reg(env.ctx).add(name="shop", place=D2.LAB_K, lifetime="app", command="x", port=8080,
                         owner=f"project:{pid}", origin="owner", backend="labs_app", backend_ref=f"{pid}/shop")
    fake.on("GET", "/v1/labs", L.LabsUnreachable("off"))
    txt = json.dumps(await D2._delete(env, pid))
    assert "its kept lab could not be checked" in txt and "is still there" not in txt


@pytest.mark.parametrize("status,code", [(410, "gone"), (409, "removed")])
def test_the_410_status_and_the_removed_code_are_each_a_refusal(status, code):
    out = L._service_reply(status, {"error": code, "message": "m"}, None, "lab_0000c002")
    assert out.status is OutcomeStatus.REJECTED


# ---- §4XM-d: findings of the functional run (seen in the logs, not in the replies)

def _gone_msg(lid, reason="deleted"):
    return (404, {"error": "unknown_lab", "message": f"lab {lid} was destroyed at 2026-12-11T19:11:42Z "
                                                     f"(reason: {reason})", "hint": "create a new lab"})


@pytest.fixture
def glab(tmp_path, monkeypatch):
    """(context, FakeLabs, inventory, run(origin, **tool args)) for a caller whose owner key is project:p1."""
    import test_4sx_d4_autopilot_labs as D4
    from ghost_agent.core import request_scope as RS
    from ghost_agent.memory.lab_inventory import inventory_for
    from test_4sx_b_lab_tool import FakeLabs
    lf = FakeLabs()
    monkeypatch.setattr(L, "_call", lf)
    monkeypatch.setattr(L, "_time_left_s", lambda: None)

    def make(pid):
        c = D4._lctx(tmp_path, pid=pid)

        async def run(origin, **kw):
            tok = D4._scoped(c, origin)
            try:
                return await L.tool_lab(c, **kw)
            finally:
                RS.reset(tok)
        return c, inventory_for(c), run
    return SimpleNamespace(lf=lf, make=make)


GL = "lab_0000dead"


def _row(inv, owner="project:p1", origin="probe"):
    inv.record_create(GL, owner=owner, origin=origin, template="python-app", label="", purpose="", host_id="")


def _host_forgot(lf, reason="deleted"):
    lf.on("GET", f"/v1/labs/{GL}", _gone_msg(GL, reason))
    lf.on("DELETE", f"/v1/labs/{GL}", _gone_msg(GL, reason))
    lf.on("POST", f"/v1/labs/{GL}/exec", _gone_msg(GL, reason))


async def test_status_of_a_lab_the_caller_itself_destroyed_is_an_answer(glab):
    """Seen live: create → exec → destroy → `status` to confirm it was gone booked the whole turn "failed"."""
    c, inv, run = glab.make("p1")
    _row(inv)
    glab.lf.on("GET", f"/v1/labs/{GL}", (200, {"lab_id": GL, "owner": "project:p1", "origin": "probe",
                                             "lifetime": "disposable", "state": "ready", "members": []}))
    glab.lf.on("DELETE", f"/v1/labs/{GL}", (200, {"lab_id": GL, "state": "destroyed"}))
    d = await run("probe", action="destroy", lab_id=GL)
    assert d.status is OutcomeStatus.OK and inv.get(GL)["destroyed_by"] == "project:p1"
    _host_forgot(glab.lf)
    out = await run("probe", action="status", lab_id=GL)
    assert out.status is OutcomeStatus.OK and out.world_changed is False and not out.reason_code, str(out)
    assert str(out).startswith(f"{GL} is GONE — it no longer exists: it was destroyed ")
    assert "LAB ERROR" not in str(out) and "Create a new lab" not in str(out) and "HINT" not in str(out)
    again = await run("probe", action="destroy", lab_id=GL)
    assert again.status is OutcomeStatus.OK and "nothing to destroy" in str(again)
    assert len([x for x in glab.lf.calls if x.method == "DELETE"]) == 1     # only the real one was sent
    ex = await run("probe", action="exec", lab_id=GL, member="app", cmd="true")
    assert ex.status is not OutcomeStatus.OK and "LAB ERROR (unknown_lab)" in str(ex)   # any other action: failed


async def test_a_probe_with_no_project_confirming_its_own_destroy_gets_an_answer(glab):
    """The live case itself: a probe with no project and no conversation. Its destroy is recorded under its
    origin ("probe"): that is "its own"."""
    c, inv, run = glab.make(None)
    _row(inv, owner="")
    glab.lf.on("GET", f"/v1/labs/{GL}", (200, {"lab_id": GL, "owner": "", "origin": "probe",
                                             "lifetime": "disposable", "state": "ready", "members": []}))
    glab.lf.on("DELETE", f"/v1/labs/{GL}", (200, {"lab_id": GL, "state": "destroyed"}))
    d = await run("probe", action="destroy", lab_id=GL)
    assert d.status is OutcomeStatus.OK and inv.get(GL)["destroyed_by"] == "probe"
    _host_forgot(glab.lf)
    out = await run("probe", action="status", lab_id=GL)
    assert out.status is OutcomeStatus.OK and str(out).startswith(f"{GL} is GONE"), str(out)


@pytest.mark.parametrize("by,reason", [("expired", "idle_ttl"), ("leaf_end", "deleted"),
                                       ("project:other", "owner_delete"),
                                       ("project teardown p1", "deleted"),
                                       ("the labs host (evicted to make room for the owner's lab)", "evicted")])
async def test_status_of_a_lab_someone_else_took_away_stays_a_failure(glab, by, reason):
    """The caller expected that lab. A destroy of it is still answered: nothing is left to destroy."""
    c, inv, run = glab.make("p1")
    _row(inv)
    inv.record_destroy(GL, by=by)
    _host_forgot(glab.lf, reason)
    out = await run("probe", action="status", lab_id=GL)
    assert out.status is not OutcomeStatus.OK and str(out).startswith("LAB ERROR (unknown_lab)")
    d = await run("probe", action="destroy", lab_id=GL)
    assert d.status is OutcomeStatus.OK and "nothing to destroy" in str(d)
    assert by not in str(d)                                     # the destroy answer names no one


@pytest.mark.parametrize("action", ["status", "destroy"])
async def test_a_lab_with_no_closed_record_stays_an_error(glab, action):
    """No row at all (an id nobody knows), and a row still OPEN (the host reaped the lab unseen: only the host can
    say whether anything is left of it)."""
    c, inv, run = glab.make("p1")
    _host_forgot(glab.lf, "idle_ttl")
    out = await run("probe", action=action, lab_id=GL)
    assert out.status is not OutcomeStatus.OK and str(out).startswith("LAB ERROR (unknown_lab)")
    _row(inv)
    out = await run("probe", action=action, lab_id=GL)
    assert out.status is not OutcomeStatus.OK and str(out).startswith("LAB ERROR (unknown_lab)")
    assert not inv.get(GL)["destroyed_at"]


@pytest.mark.parametrize("action", ["status", "destroy"])
async def test_a_host_changed_close_is_never_gone(glab, action):
    c, inv, run = glab.make("p1")
    _row(inv)
    inv.record_destroy(GL, by="host_changed (closed by the owner)")
    _host_forgot(glab.lf)
    out = await run("probe", action=action, lab_id=GL)
    assert out.status is not OutcomeStatus.OK and "is GONE" not in str(out)


async def test_only_the_hosts_unknown_lab_is_ever_turned_into_gone(glab):
    c, inv, run = glab.make("p1")
    _row(inv)
    inv.record_destroy(GL, by="project:p1")
    other = ToolOutcome("LAB ERROR (starting): x", status=OutcomeStatus.FAILED, reason_code="lab_starting",
                        world_changed=False)
    for action in ("status", "destroy"):
        assert L._gone_is_the_answer(c, other, action, GL, "project:p1") is other


async def test_a_lab_whose_leftovers_were_cleared_is_gone_and_an_open_leftovers_row_is_not(glab):
    """Review: `record_destroy` keeps the old `leftovers` text on the row it closes — the caller's own
    leftovers-clearing destroy was then never "gone". An OPEN row with leftovers is the real thing: an error."""
    c, inv, run = glab.make("p1")
    _row(inv, origin="owner")
    inv.mark_leftovers(GL, "volume:x_data")
    _host_forgot(glab.lf)
    out = await run("owner", action="status", lab_id=GL)
    assert out.status is not OutcomeStatus.OK and "still holds" in str(out)
    inv.record_destroy(GL, by="project:p1")
    assert inv.get(GL)["destroyed_at"]
    out = await run("owner", action="status", lab_id=GL)          # the OWNER's own call, too
    assert out.status is OutcomeStatus.OK and "is GONE — it no longer exists: it was destroyed " in str(out)
    assert str(out).rstrip().endswith("by project:p1.")
    out = await run("owner", action="destroy", lab_id=GL)
    assert out.status is OutcomeStatus.OK and "nothing to destroy" in str(out)


async def test_a_destroy_of_a_lab_the_projects_delete_already_removed_is_not_belongs_to(glab):
    """Seen live: the model sent `lab destroy` beside the project delete. The delete had removed the lab; the
    ownership check answered "belongs to project:… — a probe touches only labs it made" and the successful turn
    was booked "refused". The host has no such lab and this agent's record says destroyed: nothing to protect."""
    c, inv, run = glab.make("p2")                              # the caller's scope is ANOTHER owner now
    _row(inv)                                                  # … of project:p1
    _host_forgot(glab.lf)
    for origin in ("probe", "leaf"):
        out = await run(origin, action="destroy", lab_id=GL)
        assert "belongs to" in str(out) and out.status is OutcomeStatus.REJECTED       # still LIVE in the record
    inv.record_destroy(GL, by="project teardown p1")
    for origin in ("probe", "leaf"):
        out = await run(origin, action="destroy", lab_id=GL)
        assert out.status is OutcomeStatus.OK and "is GONE — nothing to destroy" in str(out), str(out)
        assert "belongs to" not in str(out) and "p1" not in str(out)                    # names no one
        # the wall stands for everything else: another owner's lab is not theirs to ask about or act on
        for kw in ({"action": "status"}, {"action": "exec", "member": "app", "cmd": "true"}):
            out = await run(origin, lab_id=GL, **kw)
            assert "belongs to" in str(out) and out.status is OutcomeStatus.REJECTED, (kw, str(out))


async def test_the_wall_stays_for_an_open_leftovers_row_a_host_changed_close_and_a_probe_on_a_non_probe_lab(glab):
    c, inv, run = glab.make("p2")
    _row(inv)                                                  # project:p1's, still OPEN, leftovers noted
    inv.mark_leftovers(GL, "volume:x_data")
    _host_forgot(glab.lf)
    out = await run("leaf", action="destroy", lab_id=GL)
    assert "belongs to" in str(out) and out.status is OutcomeStatus.REJECTED
    inv.record_destroy(GL, by="host_changed (closed by the owner)")
    out = await run("leaf", action="destroy", lab_id=GL)
    assert "belongs to" in str(out) and out.status is OutcomeStatus.REJECTED
    assert not [x for x in glab.lf.calls if x.method == "DELETE"]


async def test_a_probe_is_still_told_a_closed_lab_was_not_made_by_a_probe(glab):
    """The probe rule runs BEFORE the already-gone pass: a probe learns nothing about a lab no probe made."""
    c, inv, run = glab.make("p2")
    _row(inv, origin="owner")
    inv.record_destroy(GL, by="project teardown p1")
    _host_forgot(glab.lf)
    for action in ("destroy", "status"):
        out = await run("probe", action=action, lab_id=GL)
        assert "was not made by a probe" in str(out) and out.status is OutcomeStatus.REJECTED, str(out)
