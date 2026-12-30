"""Pins for the kept-layer review r1 fixes (K1–K11 + minors). Docker is faked; the
kept steps that need a real container are monkeypatched to record what they were asked."""
import io
import tarfile
import time
from types import SimpleNamespace

import pytest

from ghost_labs.errors import LabError
from ghost_labs.kept import Kept, _docker_ts, valid_workdir
from ghost_labs.store import dumps, loads

from .fakes import TAR  # noqa: E402
from .test_core import add_lab, env  # noqa: F401


@pytest.fixture
def kept(env, tmp_path):  # noqa: F811
    k = Kept(env)
    k.archive_root = tmp_path / "archives"
    k.backup_root = tmp_path / "backups"
    env.kept = k
    return k


def make_kept(m, lab_id, lineage="p", name="chess", member="m1", mounted=True, state="up", **extra):
    add_lab(m, lab_id, lifetime="kept", owner=f"project:{lineage}")
    app = {"name": name, "lineage": lineage, "member": member, "cmd": "python3 app.py", "port": 8080,
           "health": {"http": "/"}, "workdir": "/app", "data": "shared", "secrets": [], "cron": [], "backup": None,
           "lan": False, "state": state, "mounted": mounted, "restarts": 0, "fails": 0, "crash_times": [],
           "last_probe_at": time.time(), "last_error": None, "started_at": time.time(), "next_restart_at": None,
           "data_seed": [], "lease_key": f"{lineage}/{name}", "switched_from": None, "last_backup_at": time.time(),
           "last_backup_attempt_at": 0, **extra}
    m.docker.containers.run("img", name=m.container_name(lab_id, member), labels={"ghost.labs": "1", "ghost.lab.id": lab_id})
    m.store.update_lab(lab_id, lineage=lineage, app_json=dumps(app),
                       spec_json=dumps({"members": [{"name": member, "image": "ghost-lab/base:1", "mem_mb": 512,
                                                     "cpus": 1.0, "cap_add": []}], "egress": "none", "readiness": None}))
    return app


def app_of(m, lab_id):
    return loads(m.store.lab(lab_id)["app_json"])


# ---------------------------------------------------------------- K8 workdir
@pytest.mark.parametrize("wd", ["/app", "/srv/chess", "/opt/chess", "/home/u/app", "/root/app"])
def test_workdir_ok(wd):
    assert valid_workdir(wd)


@pytest.mark.parametrize("wd", ["/", "app", "/data", "/data/app", "/etc", "/usr/local/app", "/var/www", "/opt",
                                "/opt/venv", "/opt/venv/x", "/root", "/home", "/app/../etc", "/app/./x", "/app/",
                                "/app dir", "/tmp/x", "/run/ghost", "/proc/1"])
def test_workdir_refused(wd):
    assert not valid_workdir(wd)


def test_keep_refuses_bad_workdir(kept, env):  # noqa: F811
    add_lab(env, "lab_w", owner="project:p")
    with pytest.raises(LabError) as e:
        kept.keep("lab_w", {"app": {"name": "a", "member": "m1", "port": 80, "workdir": "/data"}})
    assert e.value.extra["field"] == "app.workdir"


# ---------------------------------------------------------------- K3 second version
def _stub_keep_steps(kept, monkeypatch):
    calls = {"lease": [], "recreate": []}
    monkeypatch.setattr(kept, "_recreate", lambda lab, m, mount: calls["recreate"].append((lab, m, mount)))
    monkeypatch.setattr(kept, "_lease", lambda lab, app, move: calls["lease"].append((lab, move)))
    monkeypatch.setattr(kept, "_has_code", lambda *a: False)
    monkeypatch.setattr(kept, "_install_cron", lambda *a: None)
    return calls


def test_first_version_mounted(kept, env, monkeypatch):  # noqa: F811
    calls = _stub_keep_steps(kept, monkeypatch)
    add_lab(env, "lab_v1", owner="project:p")
    kept.keep("lab_v1", {"app": {"name": "chess", "member": "m1", "port": 8080}, "data": "fresh"})
    assert app_of(env, "lab_v1")["mounted"] is True and calls["lease"] == [("lab_v1", True)]


def test_lease_never_taken_from_a_live_lab(kept, env):  # noqa: F811
    make_kept(env, "lab_live")
    env.store.x("INSERT INTO ports VALUES (?,?,?,?,?,?)", (20001, "lab_live", "m1", 8080, "p/chess", 0))
    app = make_kept(env, "lab_v2", mounted=False, state="staged")
    with pytest.raises(LabError) as e:
        kept._lease("lab_v2", app, move=True)
    assert e.value.code == "busy" and e.value.extra["live_lab"] == "lab_live"
    assert env.store.q("SELECT lab_id FROM ports WHERE port=20001")[0]["lab_id"] == "lab_live"


# ---------------------------------------------------------------- K4 start_all
def test_start_all_continues_after_a_failing_lab(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a", name="a")
    make_kept(env, "lab_b", name="b")
    seen = []

    def boom(lab_id, member):
        seen.append(lab_id)
        if lab_id == "lab_a":
            raise RuntimeError("docker hiccup")
    monkeypatch.setattr(kept, "on_member_start", boom)
    kept.start_all("test")
    assert sorted(seen) == ["lab_a", "lab_b"]


# ---------------------------------------------------------------- on_member_start re-check
def test_on_member_start_rechecks_under_the_lock(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a")
    started = []
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: started.append(1))
    monkeypatch.setattr(kept, "_has_code", lambda *a: True)
    monkeypatch.setattr(kept, "_alive", lambda *a: False)
    real = env.locked

    def locked(lab_id, timeout=30):
        # the state changes while the caller waits for the lock
        a = app_of(env, lab_id)
        a.update(state="staged", mounted=False)
        env.store.update_lab(lab_id, app_json=dumps(a))
        return real(lab_id, timeout)
    monkeypatch.setattr(env, "locked", locked)
    kept.on_member_start("lab_a", "m1")
    assert started == []


# ---------------------------------------------------------------- container restart is not a crash
def test_docker_ts():
    assert _docker_ts("2026-11-04T10:00:00.5Z") == pytest.approx(1793786400.5, abs=1e-3)
    assert _docker_ts("2026-11-04T10:00:00.123456789Z") == pytest.approx(1793786400.123456, abs=1e-3)
    assert _docker_ts("2026-11-04T10:00:00Z") == pytest.approx(1793786400, abs=1e-3)


def test_exited_after_container_restart_restarts_without_counting(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_a", started_at=1000.0)
    c = SimpleNamespace(attrs={"State": {"StartedAt": "2026-01-01T10:00:00Z"}})
    monkeypatch.setattr(env, "container", lambda lab, m: c)
    monkeypatch.setattr(env, "apply_route", lambda *a: None)
    got = []
    monkeypatch.setattr(kept, "_start_app", lambda lab, a, count: got.append(count))
    monkeypatch.setattr(kept, "_record_crash", lambda *a: got.append("crash"))
    kept._exited("lab_a", app, "app exited")
    assert got == [False]
    app["started_at"] = time.time()
    kept._exited("lab_a", app, "app exited")
    assert got == [False, "crash"]


# ---------------------------------------------------------------- K5 archives
def test_archive_prune_keeps_archives_in_use(kept, env):  # noqa: F811
    first = kept._keep_archive("p", "chess", b"v1", {}, [])
    make_kept(env, "lab_old", archive_ts=first, mounted=False, state="staged")
    for i in range(7):                       # same millisecond on purpose: names must still be unique
        kept._keep_archive("p", "chess", f"v{i + 2}".encode(), {}, [])
    ts = {r["ts"] for r in env.store.q("SELECT ts FROM archives WHERE app='chess'")}
    assert first in ts and len(ts) == 6
    assert kept._archive_for("lab_old")[0] == b"v1"


# ---------------------------------------------------------------- K6 backups
class _Stream:
    def __init__(self, chunks, fail_after=None):
        self.chunks, self.fail_after = chunks, fail_after

    def __iter__(self):
        for i, ch in enumerate(self.chunks):
            if self.fail_after is not None and i >= self.fail_after:
                raise OSError("stream broke")
            yield ch


def test_failed_backup_leaves_no_partial_file_or_row(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a", state="stopped")
    c = SimpleNamespace(status="exited", get_archive=lambda p: (_Stream([b"a" * 10, b"b" * 10], fail_after=1), {}))
    monkeypatch.setattr(env, "container", lambda lab, m: c)
    with pytest.raises(OSError):
        kept._backup_locked("lab_a", "manual")
    assert list((kept.backup_root / "p" / "chess").glob("*")) == []
    assert env.store.q("SELECT * FROM backups") == []


def test_daily_backup_retried_after_an_hour_not_every_tick(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a", last_backup_at=0, last_probe_at=time.time())
    monkeypatch.setattr(kept, "_alive", lambda *a: True)
    tries = []

    def fail(lab_id, kind, **kw):
        tries.append(kind)
        raise OSError("disk")
    monkeypatch.setattr(kept, "_backup_locked", fail)
    kept._last_daily = time.time()
    kept.tick()
    kept.join_backups()          # the daily backup runs in its own thread (review 11-05 #16)
    kept.tick()
    kept.join_backups()
    assert tries == ["daily"]
    a = app_of(env, "lab_a")
    a["last_backup_attempt_at"] = time.time() - 3700
    env.store.update_lab("lab_a", app_json=dumps(a))
    kept.tick()
    kept.join_backups()
    assert tries == ["daily", "daily"]


# ---------------------------------------------------------------- K9 final backup covers every member
def test_final_backup_covers_every_member(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a", state="stopped")
    env.store.put_member({"lab_id": "lab_a", "name": "db", "ip": "10.89.9.11", "image": "ghost-lab/pg:19", "mem_mb": 256,
                          "cpus": 1.0, "cap_add": "[]", "ports_json": "[]", "isolated": 0})
    asked = []

    def cont(lab, m):
        asked.append(m)
        return SimpleNamespace(status="exited", get_archive=lambda p: (_Stream([m.encode()]), {}))
    monkeypatch.setattr(env, "container", cont)
    sh = []
    monkeypatch.setattr(kept, "_sh", lambda lab, m, cmd, *a, **k: sh.append((m, cmd)) or
                        {"exit_code": 0, "stdout": "was-running", "stderr": ""})
    out = kept._backup_locked("lab_a", "final", all_members=True, restart=False)
    assert asked == ["m1", "db"] * 2 and [x["member"] for x in out["members"]] == ["m1", "db"]
    assert {r["member"] for r in env.store.q("SELECT member FROM backups WHERE kind='final'")} == {"m1", "db"}
    # the final backup: postgres is stopped for the copy and NOT started again (nothing may write after it)
    assert [m for m, c in sh if "pg_ctl" in c] == ["db"] and not [c for m, c in sh if "10-postgres.sh" in c]
    asked.clear()
    sh.clear()
    # §4UL: every backup covers every member (python-pg's database is in db), postgres started again after
    kept._backup_locked("lab_a", "manual")
    assert asked == ["m1", "db"] * 2                        # looked for (and measured) first, then copied
    sh[:] = [x for x in sh if not x[1].startswith("du ")]
    assert [c for m, c in sh if m == "db"][0].count("pg_ctl") and "10-postgres.sh" in [c for m, c in sh if m == "db"][-1]


def test_drop_data_final_backup_covers_every_member(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a")
    asked = []
    monkeypatch.setattr(kept, "_backup_locked", lambda lab, kind, all_members=False, restart=True, **k:
                        asked.append((kind, all_members, restart)) or {"backup_id": "bk_f", "members": []})
    monkeypatch.setattr(env, "destroy", lambda lab, **k: {"lab_id": lab, "destroyed": True})
    out = kept.destroy_with_data("lab_a", "owner")
    assert asked == [("final", True, False)] and out["final_backup"] == "bk_f"


# ---------------------------------------------------------------- K10 restore
def test_restore_refuses_unmounted(kept, env):  # noqa: F811
    make_kept(env, "lab_a", mounted=False, state="staged")
    with pytest.raises(LabError) as e:
        kept._restore_locked("lab_a", "bk_x")
    assert e.value.code == "not_ready"


def test_restore_failure_snapshots_first_and_marks_stopped(kept, env, monkeypatch, tmp_path):  # noqa: F811
    make_kept(env, "lab_a", state="up")
    bk = tmp_path / "bk.tar"
    bk.write_bytes(TAR)                    # §4UL round 5: a restore checks the backup is a readable tar first
    env.store.x("INSERT INTO backups VALUES (?,?,?,?,?,?,?)", ("bk_1", "p", "chess", "m1", time.time(), str(bk), "manual"))
    monkeypatch.setattr(kept, "_backup_locked", lambda lab, kind, **k: {"backup_id": "bk_pre"})
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: None)
    sent = []
    c = SimpleNamespace(put_archive=lambda path, f: sent.append(f.read()) or False)
    monkeypatch.setattr(env, "container", lambda lab, m: c)
    monkeypatch.setattr(kept, "_must", lambda *a, **k: {"exit_code": 0})
    with pytest.raises(LabError) as e:
        kept._restore_locked("lab_a", "bk_1")
    assert e.value.extra["pre_restore"] == "bk_pre"
    a = app_of(env, "lab_a")
    assert sent == [TAR]
    assert a["state"] == "stopped" and "bk_pre" in a["last_error"] and "failed" in a["last_error"]


# ---------------------------------------------------------------- K11 bounded member read
def _tar_of(name, data):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        ti = tarfile.TarInfo(name)
        ti.size = len(data)
        t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_read_raw_bounds(env, monkeypatch):  # noqa: F811
    add_lab(env, "lab_a")
    raw = _tar_of("x.tgz", b"z" * 100)
    c = SimpleNamespace(status="exited", get_archive=lambda p: ([raw], {"mode": 0o644, "size": 100}))
    monkeypatch.setattr(env, "container", lambda lab, m: c)
    assert env.read_raw("lab_a", "m1", "/x.tgz", 1000, "cap") == b"z" * 100
    with pytest.raises(LabError):
        env.read_raw("lab_a", "m1", "/x.tgz", 50, "cap")
    c2 = SimpleNamespace(status="exited", get_archive=lambda p: ([b"x" * 4096] * 100, {"mode": 0o644, "size": 1}))   # lying size
    monkeypatch.setattr(env, "container", lambda lab, m: c2)
    with pytest.raises(LabError):
        env.read_raw("lab_a", "m1", "/x.tgz", 1000, "cap")
    c3 = SimpleNamespace(status="exited", get_archive=lambda p: ([raw], {"mode": 1 << 31, "size": 0}))
    monkeypatch.setattr(env, "container", lambda lab, m: c3)
    with pytest.raises(LabError):
        env.read_raw("lab_a", "m1", "/dir", 1000, "cap")


def test_deploy_rejects_bad_base64(kept, env):  # noqa: F811
    make_kept(env, "lab_a")
    with pytest.raises(LabError) as e:
        kept.deploy("lab_a", {"archive_b64": "aGVsbG8=!!"})      # lenient decoding would accept this
    assert e.value.extra["field"] == "archive_b64"


# ---------------------------------------------------------------- K7 seeds never replace data
def test_seed_never_removes_existing_data_and_marker_is_read_back(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_a", data_seed=[], state="stopped")
    cmds, puts = [], []
    monkeypatch.setattr(kept, "_sh", lambda lab, m, cmd, *a, **k: {"exit_code": 0, "stdout": "saves\n", "stderr": ""})
    monkeypatch.setattr(kept, "_must", lambda lab, m, cmd, what, *a, **k: cmds.append(cmd) or {"exit_code": 0})
    monkeypatch.setattr(env, "_put_bytes", lambda c, path, data, mode: puts.append(path))
    monkeypatch.setattr(env, "container", lambda lab, m: None)
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: None)
    monkeypatch.setattr(kept, "_install_cron", lambda *a: None)
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: None)
    monkeypatch.setattr(kept, "wait_up", lambda *a, **k: {"ok": True})
    kept._deploy_into("lab_a", app, b"tgz", {}, [])
    seed_cmds = [c for c in cmds if "/data/saves" in c]
    assert seed_cmds and not any("rm -rf /data" in c for c in seed_cmds)
    assert any("[ ! -e /data/saves ]" in c for c in seed_cmds)
    assert app["data_seed"] == ["saves"]                    # known from the marker on /data
    assert "/data/.ghost-seeded" not in puts                 # marker already lists it
    with pytest.raises(LabError) as e:
        kept._deploy_into("lab_a", app, b"tgz", {}, ["other"])
    assert e.value.code == "data_exists"


# ---------------------------------------------------------------- sidecar rule
def test_sidecar_rule_dropped_only_when_unused(kept, env):  # noqa: F811
    add_lab(env, "lab_a")
    add_lab(env, "lab_b")
    url = "http://100.64.0.6:8555"
    env.store.update_lab("lab_a", agent_api_url=url)
    env.store.update_lab("lab_b", agent_api_url=url)
    n0 = len(env.run.calls)
    kept.drop_sidecar_rule("lab_a")
    assert len(env.run.calls) == n0                           # lab_b still uses it
    env.store.update_lab("lab_b", agent_api_url=None)
    kept.drop_sidecar_rule("lab_a")
    assert any(c[:6] == ["iptables", "-w", "5", "-t", "raw", "-C"] for c in env.run.calls[n0:])


# ================================================================ review r2 pins
from ghost_labs.kept import MEMBER_DOWN, check_seeds  # noqa: E402


@pytest.mark.parametrize("bad", [["saves", "saves/slot1"], ["a//b"], ["./a"], ["a/"], ["a/./b"], ["../x"],
                                 [".ghost-seeded"], ["/abs"]])
def test_seed_lists_refused(bad):
    with pytest.raises(LabError):
        check_seeds(bad)


def test_seed_lists_ok():
    assert check_seeds(["b", "a", "a"]) == ["a", "b"]
    assert check_seeds(["saves", "savesx/y"]) == ["saves", "savesx/y"]


def _deploy_stubs(kept, env, monkeypatch, marker=""):
    cmds = []
    monkeypatch.setattr(kept, "_sh", lambda lab, m, cmd, *a, **k: {
        "exit_code": 0 if (marker or "ghost-seeded" not in cmd) else 1,
        "stdout": marker if "ghost-seeded" in cmd else "", "stderr": ""})
    monkeypatch.setattr(kept, "_must", lambda lab, m, cmd, what, *a, **k: cmds.append(cmd) or {"exit_code": 0})
    monkeypatch.setattr(env, "_put_bytes", lambda *a: None)
    monkeypatch.setattr(env, "container", lambda lab, m: None)
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: None)
    monkeypatch.setattr(kept, "_install_cron", lambda *a: None)
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: None)
    monkeypatch.setattr(kept, "wait_up", lambda *a, **k: {"ok": True})
    return cmds


def test_link_refuses_a_parent_outside_the_workdir(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_a", state="stopped")
    cmds = _deploy_stubs(kept, env, monkeypatch)
    kept._deploy_into("lab_a", app, b"t", {}, ["saves"])
    link = [c for c in cmds if "ln -s" in c][0]
    assert "readlink -f" in link and "exit 9" in link and link.index("exit 9") < link.index("rm -rf")
    assert link.index("exit 9") < link.index("mv ")                                  # guard before the seed move


def test_archive_for_returns_seed_list(kept, env, tmp_path):  # noqa: F811
    make_kept(env, "lab_a", archive_ts=5.0)
    p = tmp_path / "a.tgz"
    p.write_bytes(b"x")
    env.store.x("INSERT INTO archives VALUES (?,?,?,?,?,?)", ("p", "chess", 5.0, str(p), "{}", '["saves"]'))
    assert kept._archive_for("lab_a")[2] == ["saves"]


def test_deploy_failure_after_swap_marks_stopped(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_a", state="up")
    _deploy_stubs(kept, env, monkeypatch)

    def must(lab, m, cmd, what, *a, **k):
        if what == "swap":
            raise LabError("internal", "mv failed")
        return {"exit_code": 0}
    monkeypatch.setattr(kept, "_must", must)
    with pytest.raises(LabError):
        kept._deploy_into("lab_a", app, b"t", {}, [])
    a = app_of(env, "lab_a")
    assert a["state"] == "stopped" and "after the swap" in a["last_error"]


def test_destroy_unmounted_version_keeps_volumes_and_takes_no_backup(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_v2", mounted=False, state="staged")
    env.docker.volumes.create("ghost-labdata-p-chess-m1", labels={"ghost.labs": "1"})
    monkeypatch.setattr(kept, "_backup_locked", lambda *a, **k: pytest.fail("no backup of an unmounted version"))
    out = kept.destroy_with_data("lab_v2", "owner")
    assert out["data_volumes_removed"] == [] and "ghost-labdata-p-chess-m1" in env.docker._volumes and out["note"]


def test_destroy_mounted_removes_volumes_inside_one_lock(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a")
    env.docker.volumes.create("ghost-labdata-p-chess-m1", labels={"ghost.labs": "1"})
    monkeypatch.setattr(kept, "_backup_locked", lambda *a, **k: {"backup_id": "bk_f", "members": []})
    out = kept.destroy_with_data("lab_a", "owner")
    assert out["data_volumes_removed"] == ["ghost-labdata-p-chess-m1"] and not env.store.lab("lab_a")


def test_app_name_unique_across_projects(kept, env, monkeypatch):  # noqa: F811
    _stub_keep_steps(kept, monkeypatch)
    make_kept(env, "lab_p1", lineage="p1")
    add_lab(env, "lab_p2", owner="project:p2")
    with pytest.raises(LabError) as e:
        kept.keep("lab_p2", {"app": {"name": "chess", "member": "m1", "port": 8080}})
    assert e.value.extra["field"] == "app.name"


def test_app_lock_serialises(kept):
    import threading as th
    held, release = th.Event(), th.Event()

    def holder():
        with kept._app_locked("chess"):
            held.set()
            release.wait(5)
    t = th.Thread(target=holder)
    t.start()
    held.wait(5)
    with pytest.raises(LabError) as e:
        with kept._app_locked("chess", timeout=0.1):
            pass
    assert e.value.code == "busy"
    with kept._app_locked("other", timeout=0.1):
        pass
    release.set()
    t.join()


def test_keep_and_destroy_take_the_app_lock(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_v1")
    monkeypatch.setattr(kept, "_backup_locked", lambda lab, kind, **k: {"backup_id": "bk_snap",
                                                                        "members": [{"backup_id": "bk_snap"}]})
    names = []
    real = kept._app_locked

    def spy(name, timeout=120.0):
        names.append(name)
        return real(name, timeout)
    monkeypatch.setattr(kept, "_app_locked", spy)
    with pytest.raises(LabError):
        kept.keep("lab_v1", {"app": {"name": "chess2", "member": "m1", "port": 1}})   # already kept
    kept.destroy_with_data("lab_v1", "owner")
    assert names == ["chess2", "chess"]


def test_reconcile_resets_interrupted_switch_state(env):  # noqa: F811
    add_lab(env, "lab_s", lifetime="kept", state="switching")
    env.docker.containers.run("img", name="c", labels={"ghost.labs": "1", "ghost.lab.id": "lab_s", "ghost.lab.member": "m1"})
    env.reconcile()
    assert env.store.lab("lab_s")["state"] == "ready"


def test_restore_snapshots_the_restored_member(kept, env, monkeypatch, tmp_path):  # noqa: F811
    make_kept(env, "lab_a", state="stopped")
    env.store.put_member({"lab_id": "lab_a", "name": "db", "ip": "10.89.9.11", "image": "ghost-lab/pg:19", "mem_mb": 256,
                          "cpus": 1.0, "cap_add": "[]", "ports_json": "[]", "isolated": 0})
    bk = tmp_path / "db.tar"
    bk.write_bytes(TAR)
    env.store.x("INSERT INTO backups VALUES (?,?,?,?,?,?,?)", ("bk_db", "p", "chess", "db", 1.0, str(bk), "final"))
    asked = []
    monkeypatch.setattr(kept, "_backup_locked", lambda lab, kind, **k: asked.append(k.get("only_member")) or {"backup_id": "x"})
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: None)
    monkeypatch.setattr(kept, "_must", lambda *a, **k: {"exit_code": 0})
    monkeypatch.setattr(env, "container", lambda lab, m: SimpleNamespace(put_archive=lambda p, f: True))
    monkeypatch.setattr(kept, "_sh", lambda *a, **k: {"exit_code": 0, "stdout": "", "stderr": ""})
    monkeypatch.setattr(env, "_put_bytes", lambda *a: None)
    kept._restore_locked("lab_a", "bk_db", start=False)
    assert asked == ["db"]


def test_tick_with_member_container_stopped(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a", state="up")
    c = env.docker._containers[env.container_name("lab_a", "m1")]
    c.status = "exited"
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: pytest.fail("no start while the member is down"))
    kept._last_daily = time.time()
    kept.tick()
    a = app_of(env, "lab_a")
    assert a["state"] == "stopped" and a["last_error"] == MEMBER_DOWN
    c.status = "running"
    started = []
    monkeypatch.setattr(kept, "_start_app", lambda lab, app, count: started.append(count))
    monkeypatch.setattr(kept, "_has_code", lambda *a: True)
    monkeypatch.setattr(env, "apply_route", lambda *a: None)
    kept.tick()
    assert started == [False] and app_of(env, "lab_a")["last_error"] is None


def test_destroy_with_caller_holding_the_lock(env):  # noqa: F811
    add_lab(env, "lab_x")
    with env.locked("lab_x"):
        assert env.destroy("lab_x", _have_lock=True)["destroyed"]
    assert not env.store.lab("lab_x")


def test_tick_leaves_containers_missing_alone(kept, env):  # noqa: F811
    make_kept(env, "lab_a", state="stopped", last_error="containers_missing")
    env.docker._containers.pop(env.container_name("lab_a", "m1"))
    kept._last_daily = time.time()
    kept.tick()
    assert app_of(env, "lab_a")["last_error"] == "containers_missing"


def test_backup_without_restart_leaves_app_stopped(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a", state="up")
    monkeypatch.setattr(env, "container", lambda lab, m: SimpleNamespace(status="exited", get_archive=lambda p: (_Stream([b"x"]), {})))
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: None)
    started = []
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: started.append(1))
    kept._backup_locked("lab_a", "final", restart=False)
    assert started == [] and app_of(env, "lab_a")["state"] == "stopped"     # §4UL round 4: the stop is recorded
    a = app_of(env, "lab_a")
    a["state"] = "up"
    kept._save("lab_a", a)
    kept._backup_locked("lab_a", "manual")
    assert started == [1]


# ================================================================ review r3 pins
def test_staged_post_swap_failure_stays_staged(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_a", mounted=False, state="staged")
    _deploy_stubs(kept, env, monkeypatch)

    def must(lab, m, cmd, what, *a, **k):
        if what == "swap":
            raise LabError("internal", "mv failed")
        return {"exit_code": 0}
    monkeypatch.setattr(kept, "_must", must)
    with pytest.raises(LabError):
        kept._deploy_into("lab_a", app, b"t", {}, [])
    assert app_of(env, "lab_a")["state"] == "staged"


def test_restore_without_start_marks_stopped(kept, env, monkeypatch, tmp_path):  # noqa: F811
    make_kept(env, "lab_a", state="up")
    bk = tmp_path / "b.tar"
    bk.write_bytes(TAR)
    env.store.x("INSERT INTO backups VALUES (?,?,?,?,?,?,?)", ("bk_1", "p", "chess", "m1", 1.0, str(bk), "manual"))
    monkeypatch.setattr(kept, "_backup_locked", lambda *a, **k: {"backup_id": "x"})
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: None)
    monkeypatch.setattr(kept, "_must", lambda *a, **k: {"exit_code": 0})
    monkeypatch.setattr(env, "container", lambda lab, m: SimpleNamespace(put_archive=lambda p, f: True))
    kept._restore_locked("lab_a", "bk_1", start=False)
    assert app_of(env, "lab_a")["state"] == "stopped"


def test_final_backup_with_hook_stops_the_app(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_a", state="up", backup={"cmd": "dump", "restore_cmd": None})
    monkeypatch.setattr(env, "container", lambda lab, m: SimpleNamespace(status="exited", get_archive=lambda p: (_Stream([b"x"]), {})))
    monkeypatch.setattr(kept, "_must", lambda *a, **k: {"exit_code": 0})
    stops = []
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: stops.append(1))
    kept._backup_locked("lab_a", "daily")
    assert stops == []
    kept._backup_locked("lab_a", "final", restart=False)
    assert stops == [1]


def test_tick_keeps_a_stopped_apps_diagnosis(kept, env):  # noqa: F811
    make_kept(env, "lab_a", state="stopped", last_error="restore of bk_1 failed (pre-restore snapshot bk_2)")
    env.docker._containers[env.container_name("lab_a", "m1")].status = "exited"
    kept._last_daily = time.time()
    kept.tick()
    assert "bk_2" in app_of(env, "lab_a")["last_error"]


def test_staged_deploy_installs_no_cron(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_a", mounted=False, state="staged", cron=["* * * * * root x"])
    _deploy_stubs(kept, env, monkeypatch)
    cron = []
    monkeypatch.setattr(kept, "_install_cron", lambda *a: cron.append(1))
    kept._deploy_into("lab_a", app, b"t", {}, [])
    assert cron == []


def test_staged_seed_union_checked(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_a", mounted=False, state="staged", data_seed=["saves"])
    _deploy_stubs(kept, env, monkeypatch)
    with pytest.raises(LabError):
        kept._deploy_into("lab_a", app, b"t", {}, ["saves/slot1"])


def test_destroy_with_data_on_adopted_row(kept, env):  # noqa: F811
    add_lab(env, "lab_ad", lifetime="kept", owner="project:p")
    env.store.update_lab("lab_ad", app_json=dumps({"state": "stopped", "last_error": "secrets_lost"}))
    env.docker.volumes.create("ghost-labdata-p-x-m1", labels={"ghost.labs": "1"})
    out = kept.destroy_with_data("lab_ad", "owner")
    assert out["destroyed"] and out["data_volumes_removed"] == [] and "ghost-labdata-p-x-m1" in env.docker._volumes


# ================================================================ review r4 pins
def test_staged_seed_must_equal_the_live_list(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_v1", data_seed=["saves"])
    app = make_kept(env, "lab_v2", mounted=False, state="staged")
    _deploy_stubs(kept, env, monkeypatch)
    with pytest.raises(LabError) as e:
        kept._deploy_into("lab_v2", app, b"t", {}, ["logs"])
    assert e.value.code == "data_exists"
    kept._deploy_into("lab_v2", app, b"t", {}, ["saves"])
    assert app["data_seed"] == ["saves"]


def test_failed_restore_is_held_against_restarts(kept, env, monkeypatch, tmp_path):  # noqa: F811
    make_kept(env, "lab_a", state="up")
    bk = tmp_path / "b.tar"
    bk.write_bytes(TAR)
    env.store.x("INSERT INTO backups VALUES (?,?,?,?,?,?,?)", ("bk_1", "p", "chess", "m1", 1.0, str(bk), "manual"))
    monkeypatch.setattr(kept, "_backup_locked", lambda *a, **k: {"backup_id": "bk_pre"})
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: None)
    monkeypatch.setattr(kept, "_must", lambda *a, **k: {"exit_code": 0})
    monkeypatch.setattr(env, "container", lambda lab, m: SimpleNamespace(put_archive=lambda p, f: False))
    with pytest.raises(LabError):
        kept._restore_locked("lab_a", "bk_1")
    assert not Kept._startable(app_of(env, "lab_a"), "m1")


def test_seed_command_refuses_symlinks_and_missing_paths(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_a", state="stopped")
    cmds = _deploy_stubs(kept, env, monkeypatch)
    kept._deploy_into("lab_a", app, b"t", {}, ["saves"])
    c = [x for x in cmds if "ln -s" in x][0]
    assert "readlink -m" in c and "[ -L /app/saves ]" in c and "exit 8" in c
    assert c.index("exit 9") < c.index("mkdir -p")


# ================================================================ review r5 pins
def test_restore_hold_is_saved_before_data_is_cleared(kept, env, monkeypatch, tmp_path):  # noqa: F811
    make_kept(env, "lab_a", state="up")
    bk = tmp_path / "b.tar"
    bk.write_bytes(TAR)
    env.store.x("INSERT INTO backups VALUES (?,?,?,?,?,?,?)", ("bk_1", "p", "chess", "m1", 1.0, str(bk), "manual"))
    monkeypatch.setattr(kept, "_backup_locked", lambda *a, **k: {"backup_id": "bk_pre"})
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: None)
    seen = []

    def must(lab, m, cmd, what, *a, **k):
        if what == "clear /data":
            seen.append(Kept._startable(app_of(env, "lab_a"), "m1"))
        return {"exit_code": 0}
    monkeypatch.setattr(kept, "_must", must)
    monkeypatch.setattr(env, "container", lambda lab, m: SimpleNamespace(put_archive=lambda p, f: True))
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: None)
    monkeypatch.setattr(kept, "wait_up", lambda *a, **k: {"ok": True})
    kept._restore_locked("lab_a", "bk_1")
    assert seen == [False]
    a = app_of(env, "lab_a")
    assert a["stopped_by_owner"] is False and a["last_error"] is None


def test_ensure_leases_repoints_the_port_to_the_live_version(kept, env, monkeypatch):  # noqa: F811
    make_kept(env, "lab_new")
    make_kept(env, "lab_old", mounted=False, state="staged")
    env.store.x("INSERT INTO ports VALUES (?,?,?,?,?,?)", (20005, "lab_old", "m1", 8080, "p/chess", 0))
    moved = []
    monkeypatch.setattr(kept, "_lease", lambda lab, app, move: moved.append(lab))
    assert kept.ensure_leases() and moved == ["lab_new"]
    env.store.x("UPDATE ports SET lab_id='lab_new' WHERE port=20005")
    moved.clear()
    assert kept.ensure_leases() == [] and moved == []


def test_tick_runs_ensure_leases(kept, monkeypatch):
    calls = []
    monkeypatch.setattr(kept, "ensure_leases", lambda: calls.append(1) or [])
    kept._last_daily = time.time()
    kept.tick()
    assert calls == [1]


def test_missing_seed_refused_before_the_app_stops(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_a", state="up", data_seed=["saves"], build="")     # §4UL: no build step here
    _deploy_stubs(kept, env, monkeypatch)
    monkeypatch.setattr(kept, "_sh", lambda lab, m, cmd, *a, **k: {"exit_code": 1, "stdout": "", "stderr": ""})
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: pytest.fail("the running app must not stop"))
    with pytest.raises(LabError) as e:
        kept._deploy_into("lab_a", app, b"t", {}, [])
    assert e.value.extra["field"] == "data_seed"


# ================================================================ review r6 pins
def test_partial_lease_failure_is_retried(kept, env, monkeypatch):  # noqa: F811
    app = make_kept(env, "lab_new")
    env.store.x("INSERT INTO ports VALUES (?,?,?,?,?,?)", (20006, "lab_new", "m1", 8080, "p/chess", 0))  # row moved

    def half(lab, a, move):
        raise TimeoutError("systemctl hung")
    monkeypatch.setattr(kept, "_lease", half)
    app["lease_pending"] = True                            # a move that failed after the row moved
    env.store.update_lab("lab_new", app_json=dumps(app))
    kept.ensure_leases()                                   # still failing: throttled, reason on the app
    a = app_of(env, "lab_new")
    assert a["lease_retry_at"] > time.time() + 50 and "did not move" in a["last_error"]
    calls = []
    monkeypatch.setattr(kept, "_lease", lambda lab, a, move: calls.append(lab))
    kept.ensure_leases()
    assert calls == []                                     # within the minute
    a["lease_retry_at"] = 0
    env.store.update_lab("lab_new", app_json=dumps(a))
    kept.ensure_leases()
    a = app_of(env, "lab_new")
    assert calls == ["lab_new"] and "lease_pending" not in a and a["last_error"] is None
