"""§4XL fix round (host): rehearse / switch / rollback removed (410 `removed`, one kept lab per app), MySQL and
Patroni labs are not keepable, a lab the owner used is never evicted nor destroyed by autopilot, a non-HTTP answer
is a failed health probe, and a failure in the middle of a restore's clear of /data counts as touched."""
import http.client
import time
from types import SimpleNamespace

import pytest

from ghost_labs.errors import LabError
from ghost_labs.kept import Kept
from ghost_labs.store import dumps

from .fakes import TAR
from .test_4ul_rereview_kept import _bk, _ok, _pg_single, _restore_stubs
from .test_core import add_lab, env  # noqa: F401
from .test_kept_fixes import _stub_keep_steps, app_of, kept, make_kept  # noqa: F401

REMOVED = ("rehearse", "_twin", "_twin_seeds", "switch", "_switch_locked", "rollback", "_move_data", "_mount",
           "_reverse", "recover_moves", "_clear_marks", "_snapshot_ids", "_refuse_if_held", "_lease_or_note",
           "_live_retire", "_other_live_version")
BODY = {"app": {"name": "chess", "member": "m1", "port": 8080}}


# ---------------------------------------------------------------- 1. rehearse / switch / rollback are gone
def test_the_second_version_code_is_gone():
    assert [n for n in REMOVED if hasattr(Kept, n)] == []


def test_removed_routes_answer_410_and_name_the_replacement(env):  # noqa: F811
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ghost_labs.api import create_app
    from .test_api import Svc
    svc = Svc(env)
    svc.kept = SimpleNamespace()            # a kept layer with none of the three methods: nothing may be called
    c = TestClient(create_app(svc, "k" * 64))
    add_lab(env, "lab_1", owner="project:p")
    for origin in ("owner", "probe", "autopilot"):
        h = {"X-Labs-Key": "k" * 64, "X-Labs-Origin": origin}
        for path in ("rehearse", "switch", "rollback"):
            r = c.post(f"/v1/labs/lab_1/{path}", json={"from_lab": "lab_0"}, headers=h)
            b = r.json()
            assert r.status_code == 410 and b["error"] == "removed" and b["action"] == path, (path, b)
            assert path in b["message"] and "deploy to the kept lab updates it in place" in b["hint"]
            assert "keeping the same lab again (PUT app/config)" in b["hint"]
    assert c.post("/v1/labs/lab_1/rehearse", json={}).status_code == 401        # still behind the key
    # the neighbours are not shadowed: an unknown action is a plain 404, restore is still an owner action
    h = {"X-Labs-Key": "k" * 64}
    assert c.post("/v1/labs/lab_1/promote", json={}, headers=h).status_code == 404
    assert c.post("/v1/labs/lab_1/restore", json={}, headers=h).json()["error"] == "owner_only"


def test_health_names_the_no_switch_feature():
    from ghost_labs.service import FEATURES
    assert "no_switch" in FEATURES and {"exec_cancel", "member_ready"} <= set(FEATURES)


@pytest.mark.parametrize("other", [{}, {"mounted": False, "state": "staged"}, {"data": "fresh"}])
def test_a_second_kept_lab_of_the_app_is_refused_before_anything_changes(kept, env, monkeypatch, other):  # noqa: F811
    calls = _stub_keep_steps(kept, monkeypatch)
    make_kept(env, "lab_live", **other)
    add_lab(env, "lab_v2", owner="project:p")
    with pytest.raises(LabError) as e:
        kept.keep("lab_v2", BODY)
    assert e.value.code == "app_exists" and e.value.status == 409
    assert e.value.message == "chess is already kept as lab_live" and e.value.extra["kept_lab"] == "lab_live"
    assert "deploy to that lab" in e.value.hint and "keep that same lab again (PUT app/config)" in e.value.hint
    # the route for the settings fixed at the first keep, and what it costs through the agent's tool
    assert "destroying this kept lab and keeping a new one" in e.value.hint and "REMOVES the app's data" in e.value.hint
    assert "WITHOUT drop_data and keep a new lab" not in e.value.hint
    row = env.store.lab("lab_v2")
    assert row["lifetime"] == "disposable" and not row["app_json"] and int(row["ttl_idle_s"]) > 0
    assert calls == {"lease": [], "recreate": []} and env.store.secrets("p", "chess") == {}


def test_the_refusal_is_repeated_inside_the_lab_lock(kept, env, monkeypatch):  # noqa: F811
    """A keep of the same app that lands while this one waits for the lab lock is seen there."""
    calls = _stub_keep_steps(kept, monkeypatch)
    add_lab(env, "lab_v2", owner="project:p")
    real = env.locked

    def locked(lab_id, *a, **k):
        make_kept(env, "lab_live")          # appears after the first check, before the lock is held
        return real(lab_id, *a, **k)
    monkeypatch.setattr(env, "locked", locked)
    with pytest.raises(LabError) as e:
        kept.keep("lab_v2", BODY)
    assert e.value.code == "app_exists" and env.store.lab("lab_v2")["lifetime"] == "disposable"
    assert calls == {"lease": [], "recreate": []}


def test_another_app_of_the_lineage_is_still_kept(kept, env, monkeypatch):  # noqa: F811
    _stub_keep_steps(kept, monkeypatch)
    make_kept(env, "lab_live")
    add_lab(env, "lab_b", owner="project:p")
    kept.keep("lab_b", {"app": {"name": "checkers", "member": "m1", "port": 8080}})
    assert env.store.lab("lab_b")["lifetime"] == "kept"


def test_keeping_the_same_lab_again_is_still_the_update_path(kept, env, monkeypatch):  # noqa: F811
    _stub_keep_steps(kept, monkeypatch)
    make_kept(env, "lab_live")
    with pytest.raises(LabError) as e:
        kept.keep("lab_live", BODY)
    assert e.value.code == "already_kept" and "PUT /app/config" in e.value.hint


def test_a_keep_over_data_a_destroyed_lab_left_starts_on_it(kept, env, monkeypatch):  # noqa: F811
    """Not a second version: the previous kept lab is gone, its volume, secrets and port lease are not."""
    calls = _stub_keep_steps(kept, monkeypatch)
    make_kept(env, "lab_old")
    env.docker.volumes.create("ghost-data-p-chess-m1", labels={"ghost.labs": "1", "ghost.data.lineage": "p",
                                                               "ghost.data.app": "chess", "ghost.data.member": "m1"})
    env.store.set_secret("p", "chess", "TOKEN", "old-secret-value")
    env.store.x("INSERT INTO ports VALUES (?,?,?,?,?,?)", (20071, "lab_old", "m1", 8080, "p/chess", 0))
    env.destroy("lab_old", include_kept=True)                 # without drop_data: everything above stays
    add_lab(env, "lab_new", owner="project:p")
    kept.keep("lab_new", {**BODY, "secrets": ["TOKEN"]})
    a = app_of(env, "lab_new")
    assert a["mounted"] is True and a["state"] == "stopped"
    assert calls["recreate"] == [("lab_new", "m1", True)] and calls["lease"] == [("lab_new", True)]
    assert env.store.secrets("p", "chess") == {"TOKEN": "old-secret-value"}
    assert "ghost-data-p-chess-m1" in env.docker._volumes


def test_rows_from_before_the_removal_still_load_list_restore_and_rotate(kept, env, monkeypatch, tmp_path):  # noqa: F811
    make_kept(env, "lab_a", state="stopped", switched_from="lab_gone", switch_snapshot="bk_sw0",
              switch_snapshots=["bk_sw0"], moving_to="lab_gone")
    for i, kind in enumerate(("pre_switch", "pre_rehearse")):
        p = tmp_path / f"bk_sw{i}.tar"
        p.write_bytes(TAR)
        env.store.x("INSERT INTO backups VALUES (?,?,?,?,?,?,?)", (f"bk_sw{i}", "p", "chess", "m1", float(i + 1),
                                                                   str(p), kind))
    assert [(b["backup_id"], b["kind"]) for b in kept.backups("lab_a")["backups"]] == [("bk_sw1", "pre_rehearse"),
                                                                                      ("bk_sw0", "pre_switch")]
    assert kept._view(app_of(env, "lab_a"))["name"] == "chess"
    assert [a["lab_id"] for a in kept.apps_health()] == ["lab_a"]
    monkeypatch.setattr(kept, "on_member_start", lambda *a: None)
    kept.start_all("test")                                   # no recovery pass any more, and nothing raises
    assert app_of(env, "lab_a")["mounted"] is True
    # a manual backup (its rotation reads the same table) and a restore of the old pre_switch copy
    n = [0]

    def copy(lab, lin, a, mem, kind):
        n[0] += 1
        q = tmp_path / f"bk_new{n[0]}.tar"
        q.write_bytes(b"n")
        return {"backup_id": f"bk_new{n[0]}", "member": mem, "path": str(q), "bytes": 1}
    monkeypatch.setattr(kept, "_copy_data", copy)
    for k_, v in (("_stop_proc", lambda *a: None), ("_start_app", lambda *a, **k: None),
                  ("wait_up", lambda *a, **k: {"ok": True}), ("_sh", lambda *a, **k: _ok()),
                  ("_must", lambda *a, **k: _ok())):
        monkeypatch.setattr(kept, k_, v)
    assert kept.backup("lab_a")["kind"] == "manual"
    got = []
    monkeypatch.setattr(env, "container", lambda lab, m: SimpleNamespace(
        put_archive=lambda p, f: got.append(f.read()) or True))
    out = kept.restore("lab_a", "bk_sw0")
    assert out["restored"] == "bk_sw0" and got == [TAR]
    assert (tmp_path / "bk_sw0.tar").exists() and (tmp_path / "bk_sw1.tar").exists()


def test_a_state_left_by_the_removed_route_is_reset_at_restart(env):  # noqa: F811
    for lid, st in (("lab_s", "switching"), ("lab_r", "rehearsing")):
        add_lab(env, lid, lifetime="kept", state=st)
        env.docker.containers.run("img", name=env.container_name(lid, "m1"),
                                  labels={"ghost.labs": "1", "ghost.lab.id": lid, "ghost.lab.member": "m1"})
    env.reconcile()
    assert env.store.lab("lab_s")["state"] == "ready" and env.store.lab("lab_r")["state"] == "ready"


# ---------------------------------------------------------------- 2. MySQL / Patroni labs are not keepable
@pytest.mark.parametrize("image", ["ghost-lab/mysql:8", "ghost-lab/patroni:19"])
def test_a_lab_with_a_mysql_or_patroni_member_is_not_kept(kept, env, monkeypatch, image):  # noqa: F811
    calls = _stub_keep_steps(kept, monkeypatch)
    add_lab(env, "lab_db", owner="project:p")
    # a composed lab: the app member is an ordinary box, the database beside it is the one that cannot be kept
    env.store.put_member({"lab_id": "lab_db", "name": "db1", "ip": "10.89.9.11", "image": image, "mem_mb": 512,
                          "cpus": 1.0, "cap_add": "[]", "ports_json": "[]", "isolated": 0})
    with pytest.raises(LabError) as e:
        kept.keep("lab_db", BODY)
    assert e.value.code == "not_keepable" and e.value.status == 409 and e.value.extra["members"] == ["db1"]
    assert "MySQL or Patroni" in e.value.message and "disposable use only" in e.value.message
    assert "pg-single" in e.value.hint
    assert env.store.lab("lab_db")["lifetime"] == "disposable" and calls == {"lease": [], "recreate": []}


def test_a_postgres_lab_is_still_kept(kept, env, monkeypatch):  # noqa: F811
    _stub_keep_steps(kept, monkeypatch)
    add_lab(env, "lab_pg", owner="project:p")
    env.store.x("UPDATE members SET image='ghost-lab/pg:19' WHERE lab_id='lab_pg'")
    kept.keep("lab_pg", {"app": {"name": "db", "member": "m1", "port": 5432}})
    assert env.store.lab("lab_pg")["lifetime"] == "kept"


def test_the_shipped_mysql_and_patroni_templates_are_the_unkeepable_ones(env):  # noqa: F811
    from ghost_labs.kept import UNKEEPABLE_IMAGES
    bad = {n for n, t in env.templates.items() if any(str(m["image"]).startswith(UNKEEPABLE_IMAGES) for m in t["members"])}
    assert bad == {"mysql-single", "patroni-3"}
    for n in bad:
        assert "cannot be kept" in env.templates[n]["description"]


# ---------------------------------------------------------------- 3. a lab the owner used is the owner's (L3)
def test_touch_marks_owner_use_for_the_owner_only(env):  # noqa: F811
    add_lab(env, "lab_a", origin="autopilot", owner_use=0)
    env.touch("lab_a", "autopilot")
    env.touch("lab_a", "probe")
    assert not env.store.lab("lab_a")["last_owner_use_at"]
    env.touch("lab_a", "owner")
    assert env.store.lab("lab_a")["last_owner_use_at"] > 0


def test_eviction_never_takes_a_lab_the_owner_used(env):  # noqa: F811
    m = env
    add_lab(m, "lab_used", mem=1000, origin="autopilot", age=100, owner_use=0)
    add_lab(m, "lab_idle", mem=1000, origin="autopilot", age=10, owner_use=0)
    add_lab(m, "lab_own", mem=400, origin="owner", age=200)
    m.touch("lab_used", "owner")                             # the owner opened the build's lab: theirs from now on
    ev = m._check_capacity(800, "owner")                     # the OLDEST autopilot lab is the used one — not taken
    assert [e["lab_id"] for e in ev] == ["lab_idle"]
    assert m.store.lab("lab_used") and not m.store.lab("lab_idle")


def test_no_eviction_when_only_owner_used_labs_could_make_room(env):  # noqa: F811
    m = env
    add_lab(m, "lab_used1", mem=1000, origin="autopilot", age=100, owner_use=time.time() - 7200)   # long ago counts
    add_lab(m, "lab_used2", mem=1000, origin="autopilot", age=50, owner_use=0)
    m.touch("lab_used2", "owner")
    add_lab(m, "lab_own", mem=400, origin="owner", age=200)
    with pytest.raises(LabError) as e:
        m._check_capacity(800, "owner")
    assert e.value.code == "budget_exceeded" and "evicted" not in e.value.extra
    assert m.store.lab("lab_used1") and m.store.lab("lab_used2")


def test_autopilot_never_destroys_a_lab_the_owner_used_however_long_ago(env):  # noqa: F811
    m = env
    add_lab(m, "lab_used", origin="autopilot", owner_use=time.time() - 10 * m.cfg.owner_grace_s)
    add_lab(m, "lab_auto", origin="autopilot", owner_use=0)
    with pytest.raises(LabError) as e:
        m.destroy("lab_used", origin="autopilot", by="autopilot")
    assert e.value.code == "owner_active" and e.value.status == 409 and m.store.lab("lab_used")
    assert "it is the owner's now" in e.value.message
    assert m.destroy("lab_auto", origin="autopilot", by="autopilot")["destroyed"]      # never used: autopilot's own
    assert m.destroy("lab_used", origin="owner")["destroyed"]                           # the owner may


def test_the_reaper_still_ends_an_owner_used_lab_at_its_ttl(env):  # noqa: F811
    m = env
    add_lab(m, "lab_used", origin="autopilot", idle=20000, owner_use=time.time() - 20000)    # idle TTL 14400 s
    add_lab(m, "lab_fresh", origin="autopilot", owner_use=time.time() - 60)
    assert m.reap_once() == [{"lab_id": "lab_used", "reason": "idle_ttl"}]
    assert m.store.lab("lab_fresh") and not m.store.lab("lab_used")


# ---------------------------------------------------------------- 4. a non-HTTP answer is a failed probe (K6)
@pytest.mark.parametrize("exc", [http.client.BadStatusLine("SSH-2.0-OpenSSH_9.6"), http.client.IncompleteRead(b""),
                                 http.client.RemoteDisconnected("closed"), ConnectionRefusedError("refused"),
                                 UnicodeEncodeError("ascii", "/\u00e9", 1, 2, "ordinal not in range(128)")])
def test_a_probe_answered_in_no_http_is_a_failed_probe(kept, env, monkeypatch, exc):  # noqa: F811
    app = make_kept(env, "lab_a", state="starting")

    class Conn:
        def __init__(self, *a, **k):
            pass

        def request(self, *a, **k):
            pass

        def getresponse(self):
            raise exc

        def close(self):
            pass
    monkeypatch.setattr(http.client, "HTTPConnection", Conn)
    monkeypatch.setattr(kept, "_alive", lambda *a: True)
    res = kept.probe("lab_a", app)
    assert res["ok"] is False and res["alive"] is True
    assert res["error"].startswith(type(exc).__name__) and res["why"]


def test_the_supervisor_tick_survives_a_non_http_service(kept, env, monkeypatch):  # noqa: F811
    """The app's pass in the tick used to be lost to the exception every time (logged, nothing saved): the
    failure was never counted, so no restart, and no daily backup."""
    make_kept(env, "lab_a", state="up", fails=0, last_probe_at=0)
    kept._last_daily = time.time()

    def boom(*a, **k):
        raise http.client.BadStatusLine("\x00\x01")
    monkeypatch.setattr(http.client.HTTPConnection, "request", lambda *a, **k: None)
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", boom)
    monkeypatch.setattr(kept, "_alive", lambda *a: True)
    monkeypatch.setattr(kept, "_member_running", lambda *a: True)
    monkeypatch.setattr(kept, "_restarted_since", lambda *a: False)
    kept.tick()
    a = app_of(env, "lab_a")
    assert a["fails"] == 1 and a["last_probe_at"] > 0


# ---------------------------------------------------------------- 5. a failure inside the clear is TOUCHED (K1)
def _clear_fails_with(kept, env, monkeypatch, tmp_path, failure):  # noqa: F811
    _pg_single(env)
    _bk(env, tmp_path)
    order, sh = [], []
    _restore_stubs(kept, env, monkeypatch, order)
    monkeypatch.setattr(kept, "_sh", lambda lab, m, cmd, *a, **k: sh.append(cmd) or _ok())

    def must(lab, m, cmd, what, *a, allow=(), **k):
        order.append(cmd.split()[0])
        if "find /data" in cmd:
            assert cmd.startswith("pgrep -x postgres") and 3 in allow
            raise failure
        return _ok()
    monkeypatch.setattr(kept, "_must", must)
    with pytest.raises(LabError) as e:
        kept._restore_locked("lab_a", "bk_db")
    return e.value, app_of(env, "lab_a"), order, sh


@pytest.mark.parametrize("failure", [
    LabError("internal", "clear /data failed (exit None): "),           # what _must raises for a timed-out rm
    LabError("internal", "clear /data failed (exit 1): rm: cannot remove '/data/pg/base': Directory not empty"),
    RuntimeError("docker: 500 Server Error"),                           # the exec itself broke
])
def test_a_failed_clear_of_a_postgres_member_is_touched_and_held(kept, env, monkeypatch, tmp_path, failure):  # noqa: F811
    err, a, order, sh = _clear_fails_with(kept, env, monkeypatch, tmp_path, failure)
    assert err.extra["touched"] is True and err.extra["restarted"] is False
    assert err.extra["step"] == "replace /data" and err.extra["pre_restore"] == "bk_pre"
    # held: nothing starts on a /data that may be half gone, and the marker stays for the start script
    assert a["held"] and a["stopped_by_owner"] and a["state"] == "stopped" and a["restore_incomplete"] == ["db"]
    assert a["watch_held"] is True and "bk_db" in a["hold_reason"]
    assert not any(c.startswith("rm -f /data/.ghost") for c in sh)
    assert "pg start" not in order and "start app" not in order and "start watch" not in order
    assert "put" not in order


def test_postgres_back_before_the_clear_is_still_untouched(kept, env, monkeypatch, tmp_path):  # noqa: F811
    """The PG_BACK exit is the one answer that says no file went: handled as before."""
    _pg_single(env)
    _bk(env, tmp_path)
    order, sh = [], []
    _restore_stubs(kept, env, monkeypatch, order)
    monkeypatch.setattr(kept, "_sh", lambda lab, m, cmd, *a, **k: sh.append(cmd) or _ok())
    monkeypatch.setattr(kept, "_must", lambda lab, m, cmd, *a, **k: (
        {"exit_code": 3, "stdout": "", "stderr": ""} if "find /data" in cmd else _ok()))
    with pytest.raises(LabError) as e:
        kept._restore_locked("lab_a", "bk_db")
    a = app_of(env, "lab_a")
    assert e.value.extra["touched"] is False and e.value.extra["step"] == "check postgres is stopped"
    assert any(c.startswith("rm -f /data/.ghost") for c in sh)
    assert not a.get("held") and not a.get("restore_incomplete") and a["state"] == "up"


def test_real_must_raises_on_a_timeout_exit(kept, env, monkeypatch):  # noqa: F811
    """What the clear sees when its command times out: _must raises (the exit code is not 0 and not PG_BACK)."""
    for code in (None, 124, 137):
        monkeypatch.setattr(kept, "_sh", lambda *a, code=code, **k: {"exit_code": code, "stdout": "", "stderr": ""})
        with pytest.raises(LabError):
            kept._must("lab_a", "db", "find /data", "clear /data", 300, allow=(3,))


# ---- review of this round: hints that pointed at each other, a path http.client cannot encode

def test_a_setting_fixed_at_the_first_keep_says_what_changing_it_costs(kept, env):  # noqa: F811
    """The two refusals pointed at each other ("needs a new keep" / "keep that lab again"), then named a route the
    agent's tool does not have (destroy WITHOUT drop_data). Both now say the one route and its cost."""
    make_kept(env, "lab_a")
    with pytest.raises(LabError) as e:
        kept.update_app("lab_a", {"cron": []})
    h = e.value.hint
    assert e.value.code == "bad_request" and "changeable: " in h
    assert "destroying this kept lab and keeping a new one" in h and "REMOVES the app's data and its address" in h
    assert "needs a new keep" not in h and "secrets" not in h          # secrets change in place
    for fixed in ("cron", "backup", "data", "member", "lan", "wait_for", "watch", "service", "agent_api_url"):
        assert fixed in h, fixed


def test_every_setting_the_hint_calls_fixed_is_refused_by_the_update(kept, env):  # noqa: F811
    """The hint is checked against the code: each field it names is one `update_app` refuses, and none of the
    changeable ones is in the list."""
    from ghost_labs import kept as K
    make_kept(env, "lab_a")
    named = K.REST_NEEDS_REKEEP.split("(", 1)[1].split(")", 1)[0].split(", ")
    assert len(named) >= 9 and not set(named) & set(K.APP_UPDATABLE)
    for f in named:
        with pytest.raises(LabError) as e:
            kept.update_app("lab_a", {f: "x"})
        assert e.value.code == "bad_request" and f in e.value.message, f


# ---- §4XM-d: the first daily backup bounced a just-started app

def _spy_daily(kept, monkeypatch):  # noqa: F811
    spawned = []
    monkeypatch.setattr(kept, "_spawn_daily_backup", lambda lab: spawned.append(lab))
    monkeypatch.setattr(kept, "_alive", lambda *a: True)
    kept._last_daily = time.time()
    return spawned


def test_no_daily_backup_right_after_a_start_a_caller_was_answered_about(kept, env, monkeypatch):  # noqa: F811
    """A backup stops the app for the copy. A NEW kept app (never backed up) got its first daily backup at the
    first tick after its first deploy: the page check seconds later was refused."""
    from ghost_labs import kept as K
    make_kept(env, "lab_a", last_backup_at=0, last_probe_at=time.time(), answered_at=time.time() - 5)
    spawned = _spy_daily(kept, monkeypatch)
    kept.tick()
    assert spawned == []                                    # the world it fails in: ["lab_a"], 5 s after the deploy
    a = app_of(env, "lab_a")
    assert not a.get("last_backup_attempt_at")              # not booked as an attempt: it runs once settled
    a["answered_at"] = time.time() - K.BACKUP_SETTLE_S - 5
    env.store.update_lab("lab_a", app_json=dumps(a))
    kept.tick()
    assert spawned == ["lab_a"]


def test_a_supervisor_restart_does_not_put_the_backup_off(kept, env, monkeypatch):  # noqa: F811
    """Review of the first form of this fix (keyed on `started_at`): an app that restarts more often than every
    ten minutes was never backed up again. The start time plays no part."""
    make_kept(env, "lab_a", last_backup_at=0, last_probe_at=time.time(), started_at=time.time() - 5,
              answered_at=time.time() - 7200)
    spawned = _spy_daily(kept, monkeypatch)
    kept.tick()
    assert spawned == ["lab_a"]


def test_an_older_row_with_no_stamp_is_still_backed_up(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a", last_backup_at=0, last_probe_at=time.time())
    spawned = _spy_daily(kept, monkeypatch)
    kept.tick()
    assert spawned == ["lab_a"]


def test_a_backup_thread_that_lost_the_lock_to_a_deploy_does_not_run_after_it(kept, env, monkeypatch):  # noqa: F811
    """Review: the tick spawned the thread, a deploy waiting on the lab lock ran first — the thread then stopped
    the app the deploy had just reported up. Checked again under the lock; not booked as an attempt."""
    make_kept(env, "lab_a", last_backup_at=0, answered_at=time.time() - 2, last_backup_attempt_at=time.time())
    monkeypatch.setattr(kept, "_backup_locked", lambda *a, **k: pytest.fail("a backup right after the deploy"))
    kept._daily_backup("lab_a")
    assert not app_of(env, "lab_a").get("last_backup_attempt_at")
    ran = []
    a = app_of(env, "lab_a")
    a["answered_at"] = time.time() - 3600
    env.store.update_lab("lab_a", app_json=dumps(a))
    monkeypatch.setattr(kept, "_backup_locked", lambda lab, kind, **k: ran.append(kind) or {})
    kept._daily_backup("lab_a")
    assert ran == ["daily"]


def test_keep_and_app_start_stamp_the_start_they_answer_for(kept, env, monkeypatch):  # noqa: F811
    """Review: the settle covered only `deploy`. A service app (pg-single) is started by `keep` and never
    deployed; `app start` releases a held app whose backup is long due."""
    _stub_keep_steps(kept, monkeypatch)
    monkeypatch.setattr(kept, "_has_code", lambda *a: True)
    monkeypatch.setattr(kept, "_start_app", lambda lab, app, count: app.update(state="starting"))
    monkeypatch.setattr(kept, "_isolated_note", lambda *a: None)
    add_lab(env, "lab_v1", owner="project:p")
    t0 = time.time()
    kept.keep("lab_v1", {"app": {"name": "chess", "member": "m1", "port": 8080, "cmd": "run"}, "data": "fresh"})
    assert app_of(env, "lab_v1")["answered_at"] >= t0 and not app_of(env, "lab_v1").get("deployed_at")
    make_kept(env, "lab_a", state="stopped", stopped_by_owner=True)
    monkeypatch.setattr(kept, "wait_up", lambda *a, **k: {"ok": True})
    kept.app_action("lab_a", "start")
    assert app_of(env, "lab_a")["answered_at"] >= t0
    make_kept(env, "lab_b", state="up")
    kept.app_action("lab_b", "stop")
    assert not app_of(env, "lab_b").get("answered_at")


def test_keep_that_starts_nothing_stamps_nothing(kept, env, monkeypatch):  # noqa: F811
    _stub_keep_steps(kept, monkeypatch)                       # _has_code False: installed by the first deploy
    add_lab(env, "lab_v1", owner="project:p")
    kept.keep("lab_v1", {"app": {"name": "chess", "member": "m1", "port": 8080, "cmd": "run"}, "data": "fresh"})
    assert not app_of(env, "lab_v1").get("answered_at")


def test_the_real_deploy_step_stamps_both_times_only_when_it_starts_the_app(kept, env, monkeypatch):  # noqa: F811
    from .test_4ul_kept import _deploy_stubs
    app = make_kept(env, "lab_a", state="up")
    _deploy_stubs(kept, env, monkeypatch)
    monkeypatch.setattr(kept, "_sh", lambda lab, m, cmd, *a, **k:
                        {"exit_code": 0 if "ghost-seeded" not in cmd else 1, "stdout": "ok", "stderr": ""})
    monkeypatch.setattr(kept, "_must", lambda *a, **k: {"exit_code": 0})
    t0 = time.time()
    kept._deploy_into("lab_a", app, b"t", {}, [])
    assert app["deployed_at"] >= t0 and app["answered_at"] >= t0
    held = make_kept(env, "lab_h", state="stopped")
    kept._deploy_into("lab_h", held, b"t", {}, [], start=False)
    assert not held.get("deployed_at") and not held.get("answered_at")       # installed, not started


def _two_deploys(kept, monkeypatch, backup):  # noqa: F811
    def _into(lab_id, app, data, req, seed, start=True, built=None):
        app["deployed_at"] = time.time()
        kept._save(lab_id, app)
        return {"ok": True, "alive": True}
    monkeypatch.setattr(kept, "_backup_locked", backup)
    monkeypatch.setattr(kept, "_deploy_into", _into)
    import base64
    return {"archive_b64": base64.b64encode(TAR).decode()}


def test_a_second_deploy_takes_its_own_restore_point(kept, env, monkeypatch):  # noqa: F811
    """deploy #1 of a new app: nothing to copy. deploy #2, before any daily backup ran: a `pre_deploy` copy, so a
    failed deploy has something to go back to (it used to come from the daily backup seconds after the start).
    (`_deploy_into` is stubbed here: its real stamp is pinned by the test above.)"""
    make_kept(env, "lab_a", last_backup_at=0, state="stopped")
    kinds = []
    body = _two_deploys(kept, monkeypatch, lambda lab, kind, **kw: kinds.append(kind) or {"backup_id": "b1"})
    kept.deploy("lab_a", body)
    assert kinds == []
    kept.deploy("lab_a", body)
    assert kinds == ["pre_deploy"]


def test_a_copy_that_cannot_be_taken_does_not_block_the_deploy_of_a_never_backed_up_app(kept, env, monkeypatch):  # noqa: F811
    """Review: before, such an app deployed with no copy; the new copy must not make every later deploy fail (a
    deploy may be the fix). An app that HAS a good copy is still not deployed without a new one."""
    def boom(lab, kind, **kw):
        raise OSError("disk full")
    make_kept(env, "lab_a", last_backup_at=0, deployed_at=time.time() - 60)
    body = _two_deploys(kept, monkeypatch, boom)
    out = kept.deploy("lab_a", body)
    assert "no pre-deploy backup could be taken" in out["hook_error"] and "disk full" in out["hook_error"]
    make_kept(env, "lab_b", name="b", last_backup_at=time.time() - 100)
    with pytest.raises(OSError):
        kept.deploy("lab_b", body)
