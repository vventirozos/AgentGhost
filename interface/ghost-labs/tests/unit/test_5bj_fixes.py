"""The labs service after its review of 2026-12-30: a file never replaces a folder, a keep that stopped halfway can be
finished, a paused job is not lost, and what fails is said. Docker is faked (tests/unit/fakes.py)."""
import base64
import io
import json
import re
import sqlite3
import subprocess
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ghost_labs import cleaning, cli, net  # noqa: E402
from ghost_labs import config as C  # noqa: E402
from ghost_labs import labs as L  # noqa: E402
from ghost_labs.api import create_app, create_apps_page  # noqa: E402
from ghost_labs.errors import LabError  # noqa: E402
from ghost_labs.kept import Kept, data_volume_name  # noqa: E402
from ghost_labs.service import ActionLog, Service  # noqa: E402
from ghost_labs.store import Store, dumps  # noqa: E402

from .fakes import NotFound, runner_ok  # noqa: E402
from .test_api import Svc  # noqa: E402
from .test_core import add_lab, env  # noqa: F401,E402
from .test_kept_fixes import app_of, kept, make_kept  # noqa: F401,E402

H = {"X-Labs-Key": "k" * 64, "X-Labs-Origin": "owner"}
SPEC = {"members": [{"name": "m1", "image": "ghost-lab/base:1", "mem_mb": 512, "cpus": 1.0, "cap_add": [],
                     "ports": [8080]}], "egress": "none", "readiness": None}


def box(m, lab, member="m1"):
    return m.docker.containers.run("img", name=m.container_name(lab, member), labels={
        "ghost.labs": "1", "ghost.lab.id": lab, "ghost.lab.member": member})


def web(m, svc=None):
    return TestClient(create_app(svc or Svc(m), "k" * 64), raise_server_exceptions=False)


@pytest.fixture
def lab(env):  # noqa: F811
    add_lab(env, "lab_1")
    c = box(env, "lab_1")
    c.sent = []

    def put(path, data):
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            c.sent += [(str(Path(path) / x.name), t.extractfile(x).read() if x.isfile() else None) for x in t]
        return True
    c.put_archive = put
    real = c.exec_run

    def run(cmd, **k):
        if list(cmd[:3]) == ["sh", "-c", L.MOVE_SH]:
            at = dict(zip(cmd[4::2], cmd[5::2]))
            assert k["user"] == "0" and all(a.rpartition("/")[0] == b.rpartition("/")[0] != "" or b.count("/") == 1
                                            for a, b in at.items())
            c.sent = [(at.get(p, p), v) for p, v in c.sent]
        return real(cmd, **k)
    c.exec_run = run
    c.fs = {"/app": "d", "/app/sub": "d", "/app/a.txt": "f", "/data": "d", "/data/app.db": "f",
            "/app/app.db": ("link", "/data/app.db"), "/srv/way": ("link", "/app"), "/srv/up": ("link", "../../../etc/x")}
    return c


def put(m, path, lab_id="lab_1", **k):
    return m.put_file(lab_id, {"member": "m1", "path": path, "content_b64": base64.b64encode(b"NEW").decode(), **k}, "owner")


def tree(m, entries, path="/app", lab_id="lab_1"):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:gz") as t:
        for name, v in entries:
            ti = tarfile.TarInfo(name)
            ti.type, ti.size = (tarfile.DIRTYPE, 0) if v is None else (tarfile.REGTYPE, len(v))
            t.addfile(ti, io.BytesIO(v or b""))
    return m.put_tree(lab_id, {"member": "m1", "path": path, "archive_b64": base64.b64encode(b.getvalue()).decode()}, "owner")


# ---------------------------------------------------------------- 1: put
@pytest.mark.parametrize("path", ["/app", "/app/", "/data", "/srv/way", "/srv/way/", "/none/"])
def test_a_put_onto_a_folder_without_a_name_is_refused_and_says_the_path(env, lab, path):  # noqa: F811
    """Fails where a file put onto a folder removes the folder with everything in it and answers OK."""
    with pytest.raises(LabError) as e:
        put(env, path)
    assert e.value.code == "bad_request" and lab.sent == []
    assert f"{path.rstrip('/')}/<file name>" in e.value.hint


@pytest.mark.parametrize("path,at,shown", [
    ("/app", "/app/n.txt", "/app/n.txt"), ("/app/", "/app/n.txt", "/app/n.txt"),
    ("/new/", "/new/n.txt", "/new/n.txt"), ("/srv/way", "/app/n.txt", "/srv/way/n.txt"),
    ("/app/a.txt", "/app/a.txt", "/app/a.txt"), ("/app/other", "/app/other", "/app/other")])
def test_a_put_with_a_name_lands_inside_the_folder(env, lab, path, at, shown):  # noqa: F811
    """Fails where the name sent with the file is ignored, or used for a path that names a file."""
    out = put(env, path, name="n.txt")
    assert lab.sent == [(at, b"NEW")] and out["path"] == shown


def test_a_folder_of_the_file_s_own_name_is_not_replaced(env, lab):  # noqa: F811
    """Fails where the name is added and what stands there is not looked at a second time."""
    with pytest.raises(LabError) as e:
        put(env, "/app", name="sub")
    assert "/app/sub is a folder" in e.value.message and lab.sent == []


@pytest.mark.parametrize("name", ["..", ".", "a/b", "/etc/x", "x" * 256, "a\x00b"])
def test_a_name_is_a_plain_file_name(env, lab, name):  # noqa: F811
    """Fails where the name can lead out of the folder."""
    with pytest.raises(LabError) as e:
        put(env, "/app", name=name)
    assert e.value.extra["field"] == "name" and lab.sent == []


def test_a_put_follows_links_inside_the_member_and_the_link_stays(env, lab):  # noqa: F811
    """Fails where a put over a seeded link (/app/app.db -> /data/app.db) replaces the link: the database on /data
    keeps the old content, and the next deploy brings it back."""
    out = put(env, "/app/app.db")
    assert lab.sent == [("/data/app.db", b"NEW")] and out["path"] == "/app/app.db"
    lab.sent = []
    put(env, "/srv/up")                              # as many ".." as it likes: it ends inside the member
    assert lab.sent == [("/etc/x", b"NEW")]


def test_a_path_that_cannot_be_followed_or_made_is_an_answer(env, lab):  # noqa: F811
    """Fails where a file used as a folder on the way, or links in a circle, is a 500 with a journalctl hint."""
    real = lab.exec_run

    def run(cmd, **k):
        return SimpleNamespace(exit_code=1, output=b"mkdir: File exists") if cmd[0] == "mkdir" else real(cmd, **k)
    lab.exec_run = run
    r = web(env).put("/v1/labs/lab_1/files", headers=H, json={"member": "m1", "path": "/app/a.txt/x", "content_b64": "eA=="})
    assert r.status_code == 400 and "File exists" in r.json()["message"]
    lab.exec_run = lambda cmd, **k: SimpleNamespace(exit_code=1, output=b"")
    with pytest.raises(LabError) as e:
        put(env, "/loop")
    assert "cannot be followed" in e.value.message and lab.sent == []


@pytest.mark.parametrize("entries,path", [([("ok", b"1"), ("sub", b"x")], "/app"), ([("ok", b"1"), ("a.txt", None)], "/app"),
                                          ([("ok", b"1"), ("a.txt/in", b"x")], "/app"), ([("ok", b"1")], "/app/a.txt")])
def test_a_folder_put_with_one_clash_writes_nothing(env, lab, entries, path):  # noqa: F811
    """Fails where one entry of a folder put replaces a folder by a file, or a file by a folder."""
    with pytest.raises(LabError) as e:
        tree(env, entries, path)
    assert "nothing was written" in e.value.message and lab.sent == []


def test_a_folder_put_lands_behind_links_and_leaves_existing_folders(env, lab):  # noqa: F811
    """Fails where a folder put replaces a seeded link, or resets the owner and mode of a folder that is there."""
    tree(env, [("app.db", b"D"), ("sub", None), ("sub/n", b"1"), ("new", None)], "/srv/way")
    assert sorted(lab.sent) == [("/app/new", None), ("/app/sub/n", b"1"), ("/data/app.db", b"D")]


@pytest.mark.parametrize("path,published", [("/app/a.txt", False), ("/app", False), ("/srv/way/x", False),
                                            ("/data/x", None), ("/app/app.db", None), ("/application", None)])
def test_a_put_into_a_kept_app_s_code_says_it_is_not_published(env, kept, lab, path, published):  # noqa: F811
    """Fails where a put into the code folder of a kept app looks like a deploy (the next one throws it away), or
    where its data is called unpublished."""
    make_kept(env, "lab_1")
    env.docker._containers[env.container_name("lab_1", "m1")] = lab
    assert put(env, path, name="n").get("published") is published
    assert tree(env, [("a.txt", b"1")], "/app")["published"] is False
    assert "published" not in tree(env, [("x", b"1")], "/data")
    add_lab(env, "lab_2")
    box(env, "lab_2").fs = {"/app": "d"}
    assert "published" not in put(env, "/app/x", lab_id="lab_2")


@pytest.mark.parametrize("state", ["paused", "exited"])
def test_a_put_to_a_member_that_does_not_run_is_not_ready(env, lab, state):  # noqa: F811
    """Fails where a put to a stopped or paused member is a 500 (an exec there says not_ready)."""
    lab.status = state
    r = web(env).put("/v1/labs/lab_1/files", headers=H, json={"member": "m1", "path": "/x", "content_b64": "eA=="})
    assert r.status_code == 409 and r.json()["error"] == "not_ready" and state in r.json()["message"]


def test_a_get_follows_a_link(env, lab):  # noqa: F811
    """Fails where fetching a seeded file of a kept app answers "not a regular file"."""
    asked = []
    lab.get_archive = lambda p: asked.append(p) or (iter([_one("app.db", b"rows")]), {"mode": 0o644, "size": 4})
    assert base64.b64decode(env.get_file("lab_1", "m1", "/app/app.db", "owner")["content_b64"]) == b"rows"
    assert asked == ["/data/app.db"]


def _one(name, data):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w") as t:
        ti = tarfile.TarInfo(name)
        ti.size = len(data)
        t.addfile(ti, io.BytesIO(data))
    return b.getvalue()


# ---------------------------------------------------------------- 2: a keep that stopped halfway
def to_keep(m, kept, monkeypatch, fail=1, has_code=False):  # noqa: F811
    monkeypatch.setattr(kept, "_verify_name", lambda *a, **k: None)
    monkeypatch.setattr(kept, "_has_code", lambda *a: has_code)
    add_lab(m, "lab_1", owner="project:kos")
    box(m, "lab_1")
    m.store.update_lab("lab_1", spec_json=dumps(SPEC))
    real, left = m.docker.api.create_container, [fail]

    def create(*a, **k):
        if left[0]:
            left[0] -= 1
            raise TimeoutError("docker: read timed out")
        return real(*a, **k)
    m.docker.api.create_container = create
    return lambda: kept.keep("lab_1", {"app": {"name": "chess", "member": "m1", "port": 8080, "cmd": "python3 app.py"}})


def test_a_keep_that_failed_halfway_goes_on_when_it_is_run_again(env, kept, monkeypatch):  # noqa: F811
    """Fails where a Docker error in the middle of a keep leaves a kept lab without a container, and the same keep
    answers already_kept for ever."""
    keep = to_keep(env, kept, monkeypatch)
    with pytest.raises(LabError) as e:
        keep()
    assert "run the same keep again" in e.value.hint
    a = app_of(env, "lab_1")
    assert a["keep_left"] == ["m1"] and "did not finish" in a["last_error"] and a["state"] == "stopped"
    with monkeypatch.context() as mp:                # the supervisor and a service start leave an unfinished one alone
        mp.setattr(kept, "_has_code", lambda *a: True)
        mp.setattr(env, "apply_route", lambda *a: None)
        mp.setattr(kept, "_start_app", lambda *a, **k: pytest.fail("started without its /data"))
        kept.tick()
        kept.start_all("x")
    assert not env.docker._containers and app_of(env, "lab_1")["last_error"] == a["last_error"]
    out = keep()
    a = app_of(env, "lab_1")
    assert "finished" in out["note"] and "keep_left" not in a and a["last_error"] is None and a["url"]
    assert env.container_name("lab_1", "m1") in env.docker._containers
    with pytest.raises(LabError) as e:
        keep()
    assert e.value.code == "already_kept"


def test_an_app_start_builds_a_missing_member_of_an_older_unfinished_keep(env, kept, monkeypatch):  # noqa: F811
    """Fails where a kept lab whose container is gone (left so by the older version, or removed by hand) answers
    every start, deploy and member start with a 500."""
    make_kept(env, "lab_1")
    env.store.update_lab("lab_1", spec_json=dumps(SPEC))
    env.docker._containers.clear()
    env.docker.networks.create(net.lab_network_name("lab_1"))
    kept.tick()
    a = app_of(env, "lab_1")
    assert a["state"] == "stopped" and a["last_error"] == "containers_missing"      # not "up" with nothing there
    with pytest.raises(LabError) as e:
        env.member_action("lab_1", "m1", "start", "owner")
    assert e.value.code == "not_ready" and "start the app" in e.value.hint
    started = []
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: started.append(1))
    monkeypatch.setattr(kept, "_has_code", lambda *a: True)
    monkeypatch.setattr(kept, "wait_up", lambda *a: None)
    app = app_of(env, "lab_1")
    app["archive_ts"] = kept._keep_archive("p", "chess", b"CODE", {}, [])
    kept._save("lab_1", app)
    put_back = []
    monkeypatch.setattr(kept, "_deploy_into", lambda lab, app, data, req, seed, start=True, built=None:
                        put_back.append((data, start)) or {"ok": True})
    kept.app_action("lab_1", "start")
    c = env.docker._containers[env.container_name("lab_1", "m1")]
    assert list(c.create_kwargs["host_config"]["binds"].values()) == [{"bind": "/data", "mode": "rw"}]
    assert put_back == [(b"CODE", False)] and started == [1]
    monkeypatch.setattr(kept, "_verify_name", lambda *a, **k: None)
    kept.ensure_leases()
    assert app_of(env, "lab_1")["url"]                                    # the address the old keep never got


def test_a_member_that_is_there_is_never_built_again(env, kept, monkeypatch):  # noqa: F811
    """Fails where an ordinary start, or a Docker that does not answer, recreates a member that exists."""
    make_kept(env, "lab_1")
    monkeypatch.setattr(kept, "_recreate", lambda *a, **k: pytest.fail("a member that exists was recreated"))
    app = app_of(env, "lab_1")
    env.docker._containers[env.container_name("lab_1", "m1")].status = "exited"
    assert kept._ensure_members("lab_1", app) is False

    def down(*a):
        raise TimeoutError("docker does not answer")
    monkeypatch.setattr(env.docker.containers, "get", down)
    with pytest.raises(TimeoutError):
        kept._ensure_members("lab_1", app)


def test_a_failed_removal_is_said_and_not_hidden(env, kept):  # noqa: F811
    """Fails where a member that Docker could not remove is passed over and the creation then fails on its name."""
    make_kept(env, "lab_1")

    def no(**k):
        raise RuntimeError("driver failed to remove root filesystem")
    env.docker._containers[env.container_name("lab_1", "m1")].remove = no
    with pytest.raises(RuntimeError, match="root filesystem"):
        kept._recreate("lab_1", "m1", mount=True)


def test_an_unfinished_keep_can_be_deleted_and_its_data_stays(env, kept, monkeypatch):  # noqa: F811
    """Fails where deleting a kept lab without containers answers "the final backup failed — nothing was deleted"."""
    keep = to_keep(env, kept, monkeypatch, fail=99)
    with pytest.raises(LabError):
        keep()
    env.docker.volumes.create("ghost-labdata-kos-chess-m1")
    out = kept.destroy_with_data("lab_1", "owner")
    assert out["destroyed"] and "data volumes kept" in dumps(out)
    assert not env.store.lab("lab_1") and "ghost-labdata-kos-chess-m1" in env.docker._volumes


# ---------------------------------------------------------------- the update on the live machine
OLD = Path(__file__).parent / "data" / "store_0991ee3b.sql"


def test_a_store_of_the_version_before_loads_and_nothing_running_is_touched(env, tmp_path, monkeypatch):  # noqa: F811
    """Fails where the update recreates or restarts a kept app, or its forwarder (every open connection of a
    database), or cannot read what the version before wrote (the file is a dump made by that version's own keep)."""
    p = tmp_path / "old.sqlite"
    db = sqlite3.connect(str(p))
    db.executescript(OLD.read_text())
    db.commit()
    db.close()
    calls = []
    base = runner_ok()

    def run(cmd, **k):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "active\n", "") if "is-active" in cmd else base(cmd, **k)
    m = L.Manager(env.cfg, Store(p), env.docker, env.templates, runner=run, ports=type(env.ports)(
        env.cfg, Store(p), run, fwd_dir=tmp_path / "fwd2"))
    (tmp_path / "fwd2").mkdir()
    (tmp_path / "fwd2" / "20000.env").write_text("BIND=127.0.0.1\nPORT=20000\nTARGET=10.89.9.10:8080\n")
    (tmp_path / "fwd2" / "20001.env").write_text("BIND=127.0.0.1\nPORT=20001\nTARGET=10.89.10.10:5432\n")
    k = Kept(m)
    boxes = {}
    for lid in ("lab_web", "lab_db", "lab_try"):
        boxes[lid] = c = box(m, lid)
        c.labels["ghost.lab.lifetime"] = m.store.lab(lid)["lifetime"]
        c.exec_run = lambda cmd, _r=c.exec_run, **kw: (SimpleNamespace(exit_code=0, output=b"yes\n")
                                                       if "kill -0" in cmd[-1] else _r(cmd, **kw))
    before = m.store.q("SELECT app_json FROM labs ORDER BY lab_id")
    for n in ("_recreate", "_start_app", "_stop_proc"):
        monkeypatch.setattr(k, n, lambda *a, _n=n, **kw: pytest.fail(f"{_n} at an update"))
    m.reconcile()
    k.remove_unfinished_files()
    k.start_all("service_start")
    assert m.store.q("SELECT app_json FROM labs ORDER BY lab_id") == before
    assert {n: m.docker._containers[c.name] for n, c in boxes.items()} == boxes
    assert not [c for c in calls if c[:1] == ["systemctl"] and "is-active" not in c]
    assert [(a["app"], a["state"]) for a in k.apps_health()] == [("chess", "up"), ("ledger", "up")]


def test_a_forwarder_that_changed_or_is_down_is_started(env, tmp_path):  # noqa: F811
    """Fails where leaving running forwarders alone also leaves a dead or outdated one."""
    calls, state = [], ["active"]

    def run(cmd, **k):
        calls.append(" ".join(cmd))
        return subprocess.CompletedProcess(cmd, 0, state[0], "")
    env.ports.run = run
    env.ports._forward("20000", "127.0.0.1", 20000, "10.89.9.10:80")
    assert any("restart" in c for c in calls)                    # new
    calls.clear()
    env.ports._forward("20000", "127.0.0.1", 20000, "10.89.9.10:80")
    assert not any("restart" in c for c in calls)
    env.ports._forward("20000", "127.0.0.1", 20000, "10.89.9.11:80")
    assert any("restart" in c for c in calls)                    # another target
    calls.clear()
    state[0] = "failed"
    env.ports._forward("20000", "127.0.0.1", 20000, "10.89.9.11:80")
    assert any("restart" in c for c in calls)                    # down


# ---------------------------------------------------------------- 3, 8, 9: jobs
def job(m, c, **files):
    m.store.x("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)", ("job_1", "lab_1", "m1", "make", time.time() - 90000, None,
                                                            "running", None))


@pytest.mark.parametrize("kill", [False, True])
def test_a_job_on_a_paused_member_is_not_lost(env, lab, kill):  # noqa: F811
    """Fails where pausing a member (an ordinary fault test) ends its jobs as "lost", for good, for the agent."""
    job(env, lab)
    lab.status = "paused"

    def no(*a, **k):
        raise RuntimeError("409 Client Error: container is paused")
    lab.exec_run = no
    with pytest.raises(LabError) as e:
        env.job("lab_1", "job_1", kill=kill, origin="owner")
    assert e.value.code == "not_ready" and "held, not ended" in e.value.message
    assert env.store.q("SELECT state, ended_at FROM jobs") == [{"state": "running", "ended_at": None}]


def test_a_docker_that_does_not_answer_is_not_a_lost_job(env, lab, monkeypatch):  # noqa: F811
    """Fails where one timeout of Docker ends a running job for the agent; and where a job whose member is stopped or
    gone is no longer called lost."""
    job(env, lab)

    def no(*a, **k):
        raise TimeoutError("read timed out")
    lab.exec_run = no
    with pytest.raises(LabError) as e:                      # the member runs, the read failed
        env.job("lab_1", "job_1", reader="owner")
    assert e.value.code == "not_ready"
    with monkeypatch.context() as mp:
        mp.setattr(env.docker.containers, "get", no)
        with pytest.raises(LabError) as e:
            env.job("lab_1", "job_1", reader="owner")
    assert e.value.code == "not_ready"
    lab.status = "exited"
    assert env.job("lab_1", "job_1", reader="owner")["state"] == "lost"
    lab.remove()
    assert env.job("lab_1", "job_1", reader="owner")["state"] == "lost"


def test_a_finished_job_stays_finished_when_its_member_stops(env, lab):  # noqa: F811
    """Fails where a job that ended with 0 is "lost" as soon as its member is stopped."""
    job(env, lab)
    env.store.x("UPDATE jobs SET state='exited', exit_code=0, ended_at=5")
    lab.status = "exited"

    def no(*a, **k):
        raise RuntimeError("container is not running")
    lab.exec_run = no
    r = env.job("lab_1", "job_1", reader="owner")
    assert (r["state"], r["exit_code"]) == ("exited", 0)


def test_the_job_list_says_what_is_so_now(env, lab):  # noqa: F811
    """Fails where a job that ended is listed as running until somebody reads that one job."""
    job(env, lab)
    lab.exec_run = lambda cmd, **k: SimpleNamespace(exit_code=0, output=b"0\n" if ".rc" in cmd[-1] else b"")
    assert [j["state"] for j in web(env).get("/v1/labs/lab_1/jobs", headers=H).json()["jobs"]] == ["exited"]


def test_a_job_in_a_folder_that_does_not_exist_is_refused(env, lab, tmp_path):  # noqa: F811
    """Fails where a background command whose workdir is missing runs in another folder and ends with 0."""
    script = L.job_script(str(tmp_path / "job"), "/no/such/folder")
    assert subprocess.run(["sh", "-c", script], env={"PATH": "/usr/bin:/bin"}, capture_output=True).returncode == L.JOB_NO_WORKDIR
    lab.exec_run = lambda cmd, **k: SimpleNamespace(exit_code=L.JOB_NO_WORKDIR, output=b"")
    with pytest.raises(LabError) as e:
        env.exec("lab_1", {"member": "m1", "cmd": "make", "detach": True, "workdir": "/srv/projct"}, "owner")
    assert e.value.code == "bad_request" and "/srv/projct" in e.value.message
    assert not env.store.q("SELECT * FROM jobs")


def test_an_action_that_failed_unexpectedly_is_in_the_log(env, lab, tmp_path):  # noqa: F811
    """Fails where a delete that died on a Docker timeout leaves no line in actions.log."""
    s = Svc(env)
    s.actions = ActionLog(tmp_path / "a.log")

    def no(**k):
        raise TimeoutError("docker read timed out")
    lab.remove = no
    assert web(env, s).delete("/v1/labs/lab_1", headers=H).status_code == 500
    assert "TimeoutError" in (tmp_path / "a.log").read_text()


@pytest.mark.parametrize("state,extra,starts", [("crashloop", {}, True), ("up", {}, True), ("stopped", {}, False),
                                                ("crashloop", {"held": True}, False)])
def test_a_new_secret_starts_an_app_in_a_crash_loop_or_says_so(env, kept, monkeypatch, state, extra, starts):  # noqa: F811
    """Fails where the missing key is set for an app that crashed for lack of it, and nothing happens, unsaid."""
    make_kept(env, "lab_1", state=state, crash_times=[1, 2], **extra)
    ran = []
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: ran.append(1))
    monkeypatch.setattr(kept, "wait_up", lambda *a: None)
    out = kept.rotate_secrets("lab_1", {"API_KEY": "a-new-value-123"})
    assert bool(ran) is starts and ("was not started" in out.get("note", "")) is not starts
    if starts and state == "crashloop":
        assert app_of(env, "lab_1")["crash_times"] == []


# ---------------------------------------------------------------- 5: iptables
def test_a_busy_iptables_is_not_a_missing_firewall(env):  # noqa: F811
    """Fails where the lock another program holds (legacy iptables: exit 4) reads as "no rules": creates refused as
    unsafe, the rules rebuilt."""
    ok, calls = env.run, []

    def busy(cmd, **k):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 4, "", "Another app is currently holding the xtables lock")
    env.run = busy
    assert "xtables lock" in env.check_firewall()[0] and env.firewall_state == "unknown"
    assert all(c[:3] == ["iptables", "-w", "5"] for c in calls)
    with pytest.raises(LabError) as e:
        env.create({"members": [{"name": "m1", "image": "ghost-lab/base:1", "mem_mb": 64}], "egress": "none",
                    "owner": "project:p"}, "owner")
    assert "could not be checked" in e.value.message and "retry" in e.value.hint
    env.run = runner_ok(fw_present=False)
    assert env.check_firewall() and env.firewall_state == "missing"
    env.run = ok
    assert env.check_firewall() == [] and env.firewall_state == "ok"


# ---------------------------------------------------------------- 6: tailscale does not answer
def slow_serve(m, times):
    real, left = m.ports.run, [times]

    def run(cmd, **k):
        if cmd[:2] == ["tailscale", "serve"] and "--bg" in cmd and left[0]:
            left[0] -= 1
            raise subprocess.TimeoutExpired(cmd, 30)
        return real(cmd, **k)
    m.ports.run = run
    return left


def test_a_start_goes_on_when_one_port_cannot_be_published(env):  # noqa: F811
    """Fails where one tailscale that hangs keeps the whole service from starting; or where the port then stays
    unpublished."""
    add_lab(env, "lab_1")
    box(env, "lab_1")
    env.store.x("INSERT INTO ports VALUES (?,?,?,?,?,?)", (20000, "lab_1", "m1", 8080, "", 0))
    left = slow_serve(env, 2)
    env.reconcile()
    assert env._unpublished_ports == {20000}
    env.publish_again()
    assert env._unpublished_ports == {20000} and left == [0]
    env.publish_again()
    assert env._unpublished_ports == set()
    env._unpublished_ports.add(20009)                           # its lab went away meanwhile
    env.publish_again()
    assert env._unpublished_ports == set()


def test_one_orphan_docker_cannot_remove_does_not_stop_the_start(env, monkeypatch):  # noqa: F811
    """Fails where a leftover container or volume Docker refuses to remove keeps the service from starting."""
    box(env, "lab_gone")
    v = env.docker.volumes.create("old", labels={"ghost.labs": "1", "ghost.lab.id": "lab_gone2"})

    def no(*a, **k):
        raise RuntimeError("device or resource busy")
    monkeypatch.setattr(env, "_teardown", no)
    v.remove = no
    text = " ".join(env.reconcile())
    assert text.count("device or resource busy") == 2


def test_a_keep_whose_address_failed_gets_it_later(env, kept, monkeypatch):  # noqa: F811
    """Fails where a tailscale timeout during a keep leaves the app without an address for good, and unsaid."""
    keep = to_keep(env, kept, monkeypatch, fail=0)
    slow_serve(env, 1)
    out = keep()
    assert "retried every minute" in out["note"] and app_of(env, "lab_1")["lease_pending"]
    a = app_of(env, "lab_1")
    a["lease_retry_at"] = 0
    kept._save("lab_1", a)
    kept.ensure_leases()
    a = app_of(env, "lab_1")
    assert a["url"] and a["last_error"] is None and "lease_pending" not in a


# ---------------------------------------------------------------- 7: addresses
def test_addresses_are_the_ones_of_today(env, kept, monkeypatch):  # noqa: F811
    """Fails where the page, the health and the app keep the host name and home-network address of the day the port
    was leased."""
    make_kept(env, "lab_1", lan=True, host_port=20000, url="https://old.tail1234.ts.net:20000/",
              lan_url="http://192.168.1.50:20000/", name_url="https://chess.tail1234.ts.net/")
    make_kept(env, "lab_2", name="db", lan=True, host_port=20001, published_tcp=True, url=None,
              address="old.tail1234.ts.net:20001", lan_url="192.168.1.50:20001")
    env.cfg.resolved_dns_name = "new.tail9999.ts.net"
    monkeypatch.setattr(C, "lan_ipv4", lambda: "192.168.1.77")
    one, two = kept.apps_health()
    assert (one["url"], one["lan_url"], one["name_url"], one["address"]) == (
        "https://new.tail9999.ts.net:20000/", "http://192.168.1.77:20000/", "https://chess.tail9999.ts.net/", None)
    assert (two["url"], two["address"], two["lan_url"]) == (None, "new.tail9999.ts.net:20001", "192.168.1.77:20001")
    assert env.detail("lab_1")["app"]["url"] == one["url"] == kept._view(app_of(env, "lab_1"))["url"]


# ---------------------------------------------------------------- 10: page, unfinished files
def test_the_page_shows_an_app_without_a_name(env, kept):  # noqa: F811
    """Fails where one adopted lab (its record lost) makes the whole Apps page a 500."""
    add_lab(env, "lab_9", lifetime="kept")
    env.store.update_lab("lab_9", app_json=dumps({"state": "stopped", "last_error": "secrets_lost"}))
    s = Svc(env)
    s.kept = kept
    r = TestClient(create_apps_page(s), raise_server_exceptions=False).get("/")
    assert r.status_code == 200 and "(name lost)" in r.text


def test_a_copy_cut_short_leaves_no_backup_and_is_swept(env, kept, monkeypatch):  # noqa: F811
    """Fails where a service killed in the middle of a backup leaves a half file under a backup's name for ever; or
    where the sweep takes a whole backup that no record names (all of them, after a lost database)."""
    make_kept(env, "lab_1")
    d = kept._backup_dir("p", "chess")
    seen = []

    def stream():
        yield b"x" * 10
        seen.extend(p.name for p in d.iterdir())
        raise SystemExit                                        # the process ends here
    env.docker._containers[env.container_name("lab_1", "m1")].get_archive = lambda p: (stream(), {})
    with pytest.raises(SystemExit):
        kept._copy_data("lab_1", "p", "chess", "m1", "daily")
    assert seen and all(n.endswith(".tar.part") for n in seen)
    (d / "bk_whole.tar").write_bytes(b"x")
    a = kept.archive_root / "p" / "chess"
    a.mkdir(parents=True)
    (a / "1-aa.tgz.built.tar.part").write_bytes(b"x")
    (a / "1-aa.tgz").write_bytes(b"x")
    assert kept.remove_unfinished_files() == 2
    assert [p.name for p in d.iterdir()] == ["bk_whole.tar"] and [p.name for p in a.iterdir()] == ["1-aa.tgz"]


# ---------------------------------------------------------------- room for a backup
def sized(m, kept, monkeypatch, mb, free):  # noqa: F811
    monkeypatch.setattr(m, "disk_free_mb", lambda: free)
    monkeypatch.setattr(kept, "_data_mb", lambda *a: mb)
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: None)
    stopped = []
    monkeypatch.setattr(kept, "_stop_proc", lambda *a: stopped.append(1))
    m.docker._containers[m.container_name("lab_1", "m1")].get_archive = lambda p: (iter([b"t"]), {})
    return stopped


def test_a_backup_the_disk_cannot_hold_does_not_start(env, kept, monkeypatch):  # noqa: F811
    """Fails where a backup stops the app, fills the disk, fails, and does so again every hour."""
    make_kept(env, "lab_1")
    stopped = sized(env, kept, monkeypatch, 900, 800)
    with pytest.raises(LabError) as e:
        kept.backup("lab_1", "daily")
    assert e.value.code == "disk_low" and "900 MB" in e.value.message and "800 MB are free" in e.value.message
    assert stopped == [] and "no room" in app_of(env, "lab_1")["last_error"]
    monkeypatch.setattr(env, "disk_free_mb", lambda: 1500)
    kept.backup("lab_1", "daily")
    assert app_of(env, "lab_1")["last_error"] is None


def test_only_the_daily_backup_leaves_room_to_spare(env, kept, monkeypatch):  # noqa: F811
    """Fails where a nearly full disk refuses the small final copy of a delete: the one act that frees room."""
    make_kept(env, "lab_1")
    sized(env, kept, monkeypatch, 10, 100)
    with pytest.raises(LabError):
        kept.backup("lab_1", "daily")
    assert kept._backup_locked("lab_1", "final", all_members=True, restart=False)["members"]


def test_the_size_counts_every_file_s_header(env, kept, monkeypatch):  # noqa: F811
    """Fails where many tiny files look like nothing, or a size nobody could read counts as a full disk."""
    ans = {"exit_code": 0, "stdout": f"{5 * 1024 * 1024}\n{10240}\n", "stderr": ""}
    monkeypatch.setattr(kept, "_sh", lambda *a, **k: ans)
    assert kept._data_mb("lab_1", "m1") == 5 + 15 + 1
    ans["stdout"] = ""
    assert kept._data_mb("lab_1", "m1") is None


# ---------------------------------------------------------------- a page somebody looks at
TCP = """  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:{a:04X} 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 1
   1: 0100007F:{b:04X} 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 2
   2: 0100007F:D431 0100007F:{b:04X} 06 00000000:00000000 00:00000000 00000000     0        0 3
   3: 0B01A8C0:{c:04X} 0901A8C0:C001 01 00000000:00000000 00:00000000 00000000     0        0 4
   4: 0B01A8C0:C002 08080808:{a:04X} 01 00000000:00000000 00:00000000 00000000     0        0 5
"""


def test_a_page_somebody_looks_at_keeps_its_lab(env, tmp_path):  # noqa: F811
    """Fails where a preview open in the browser is reaped as idle; or where a listening port, or a connection from
    here to the same port of another machine, counts as a visit."""
    p = tmp_path / "tcp"
    lo = env.cfg.port_range()[0]
    p.write_text(TCP.format(a=lo, b=lo + 1, c=lo + 2))
    real = env.ports.visited
    assert real(p) == {lo + 1, lo + 2}
    env.ports.visited = lambda: real(p)
    for i in range(3):
        add_lab(env, f"lab_{i}", idle=20000, owner_use=0, origin="autopilot")
        env.store.x("INSERT INTO ports VALUES (?,?,?,?,?,?)", (lo + i, f"lab_{i}", "m1", 80, "", 0))
    add_lab(env, "lab_old", idle=0, age=90000)
    env.store.x("INSERT INTO ports VALUES (?,?,?,?,?,?)", (lo + 3, "lab_old", "m1", 80, "", 0))
    assert {(r["lab_id"], r["reason"]) for r in env.reap_once()} == {("lab_0", "idle_ttl"), ("lab_old", "max_lifetime")}
    assert env.store.lab("lab_1")["last_owner_use_at"] == 0             # who looked is not known


# ---------------------------------------------------------------- old images and build cache
class Images:
    def __init__(self, **tags):
        self.have, self.removed = tags, []

    def get(self, i):
        if i not in self.have:
            raise NotFound(i)
        return SimpleNamespace(tags=self.have[i], attrs={"Size": 7})

    def remove(self, i, force=None, noprune=None):
        assert force is False and noprune is True
        self.removed.append(i)
        del self.have[i]

    def prune(self, *a, **k):
        pytest.fail("a prune takes what others made")


def test_only_recorded_images_that_nothing_needs_are_removed(env, tmp_path):  # noqa: F811
    """Fails where the clean-up removes an image others made, one a container (even a stopped one) uses, or the one a
    rollback needs."""
    d, rec = env.docker, tmp_path / "built.json"
    d.images = Images(old=[], prev=["ghost-lab/pg:19-prev"], used=[], foreign=[])
    d.containers.run("x", name="someone-elses").attrs["Image"] = "used"
    d.volumes.create("v")
    d._containers["someone-elses"].status = "exited"
    cleaning.note_built(["old", "prev", "used", "gone", ""], [], rec)
    out = cleaning.clean_own(d, rec)
    assert d.images.removed == ["old"] == out["images_removed"] and out["bytes_reclaimed"] == 7
    assert json.loads(rec.read_text())["images"] == ["prev", "used"]
    assert "v" in d._volumes and "someone-elses" in d._containers


def test_without_a_record_nothing_is_ours(env, tmp_path):  # noqa: F811
    """Fails where an unreadable record, or an image from before the record, leads to a removal."""
    env.docker.images = Images(old=[])
    (tmp_path / "built.json").write_text("{broken")
    assert cleaning.clean_own(env.docker, tmp_path / "built.json")["images_removed"] == []
    assert cleaning.clean_own(env.docker, tmp_path / "none.json")["images_removed"] == []


class CacheAPI:
    def __init__(self, entries, extra=()):
        self.entries, self.asked, self.extra = entries, [], list(extra)

    def _url(self, p):
        return p

    def _get(self, url, params=None):
        assert url == "/system/df" and params == {"type": "build-cache"}
        return {"BuildCache": self.entries}

    def _post(self, url, params=None):
        ids = json.loads(params["filters"])["id"]
        self.asked += ids
        return {"CachesDeleted": ids + self.extra, "SpaceReclaimed": 3}

    def _result(self, r, json=False):
        return r


def _entry(i, days, **k):
    return {"ID": i, "InUse": False, "LastUsedAt": time.strftime("%Y-%m-%dT%H:%M:%S.123456789Z",
                                                                 time.gmtime(time.time() - days * 86400)), **k}


def test_only_recorded_old_build_cache_is_removed(env, tmp_path):  # noqa: F811
    """Fails where the clean-up of the build cache takes entries of others, ones in use, or ones used this month."""
    rec = tmp_path / "built.json"
    env.docker.api = api = CacheAPI([_entry("mine", 40), _entry("fresh", 3), _entry("busy", 40, InUse=True),
                                     _entry("theirs", 400), {"ID": "odd", "LastUsedAt": None}])
    cleaning.note_built([], ["mine", "fresh", "busy", "odd", "gone"], rec)
    out = cleaning.clean_own(env.docker, rec)
    assert api.asked == ["mine"] and out["build_cache_removed"] == 1
    assert json.loads(rec.read_text())["cache"] == ["fresh", "busy", "odd"]


def test_a_docker_that_prunes_more_than_asked_is_not_asked_again(env, tmp_path):  # noqa: F811
    """Fails where a Docker that does not keep to the id it is given is asked for the next one all the same."""
    rec = tmp_path / "built.json"
    env.docker.api = api = CacheAPI([_entry("a", 40), _entry("b", 40)], extra=["theirs"])
    cleaning.note_built([], ["a", "b"], rec)
    assert "given up" in cleaning.clean_own(env.docker, rec)["error"]
    assert api.asked == ["a"] and json.loads(rec.read_text())["cache"] == []


def test_a_rebuild_keeps_one_version_back_and_records_the_one_before(env, tmp_path, monkeypatch):  # noqa: F811
    """Fails where a rebuild leaves the replaced image without a tag (no way back), or where the image two builds
    back is never handed to the clean-up; and where a build that changed nothing loses the previous one. The Docker here
    is one with the containerd image store: an image nobody names is gone at once, and every build has a new id."""
    tags, new, is_, n = {"ghost-lab/base:1": "i1"}, ["two"], {"i1": "one"}, [1]
    (tmp_path / "images" / "base").mkdir(parents=True)
    (tmp_path / "images" / "base" / "Dockerfile").write_text("FROM x\n")

    def run(cmd, **k):
        out = ""
        have = lambda ref: tags.get(ref) or (ref if ref in tags.values() else "")      # noqa: E731
        if cmd[1:3] == ["image", "inspect"]:
            i = have(cmd[-1])
            return subprocess.CompletedProcess(cmd, 0 if i else 1, (is_.get(i, "") if "RootFS" in cmd[4] else i) + "\n", "")
        if cmd[1] == "build":
            if not new[0]:
                return subprocess.CompletedProcess(cmd, 1, "", "no space left")
            n[0] += 1
            tags[cmd[3]] = f"i{n[0]}"
            is_[f"i{n[0]}"] = new[0]
        if cmd[1] == "tag":
            if not have(cmd[2]):
                return subprocess.CompletedProcess(cmd, 1, "", "No such image")
            tags[cmd[3]] = have(cmd[2])
        if cmd[1:3] == ["image", "rm"]:
            tags.pop(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, out, "")
    monkeypatch.setattr(cli.subprocess, "run", run)
    noted = []
    monkeypatch.setattr(cleaning, "note_built", lambda images, cache: noted.append([i for i in images if i]))
    cache = [{"a"}]
    monkeypatch.setattr(cli, "_cache_ids", lambda: set(cache[0]))
    todo = [("base", "ghost-lab/base:1")]
    monkeypatch.setattr(cli, "IMAGES", todo)
    monkeypatch.setattr(cli.C, "OPT_DIR", tmp_path)
    monkeypatch.setenv("GHOST_LABS_OPT_DIR", str(tmp_path))
    assert cli.build_images() == 0
    assert tags == {"ghost-lab/base:1": "i2", "ghost-lab/base:1-prev": "i1"} and noted == [[]]
    assert cli.build_images() == 0                              # nothing changed
    assert tags == {"ghost-lab/base:1": "i3", "ghost-lab/base:1-prev": "i1"} and noted[-1] == []
    new[0] = ""
    assert cli.build_images() == 1                              # a build that fails
    assert tags == {"ghost-lab/base:1": "i3", "ghost-lab/base:1-prev": "i1"} and noted[-1] == []
    new[0] = "three"
    assert cli.build_images() == 0
    assert tags == {"ghost-lab/base:1": "i4", "ghost-lab/base:1-prev": "i3"} and noted[-1] == ["i1"]


def test_an_old_config_key_does_not_keep_the_service_from_starting(tmp_path):
    """Fails where a config file that sets a key removed since then is refused as unknown."""
    p = tmp_path / "config.yaml"
    p.write_text("owner_grace_s: 1800\nmax_labs: 3\n")
    assert C.load(p).max_labs == 3
    p.write_text("no_such_key: 1\n")
    with pytest.raises(Exception, match="no_such_key"):
        C.load(p)


def test_the_health_answer_names_the_folder_put_and_a_firewall_it_could_not_read(env, tmp_path):  # noqa: F811
    """Fails where the agent cannot tell a host that puts a file into a folder from one that deletes the folder."""
    s = Service(env.cfg, env.docker, L.Path(__file__).resolve().parents[2] / "templates", tmp_path,
                runner=runner_ok(), start_threads=False)
    assert "put_into_folder" in s.health()["features"]
    s.mgr.run = lambda cmd, **k: subprocess.CompletedProcess(cmd, 4, "", "lock")
    assert s.health()["firewall"] == "unknown"
    with pytest.raises(RuntimeError, match="not checked"):
        s.start()


# ================================================================ after the second reader
def lossy(c, times, when=lambda cmd: True, keep=0):
    """Docker's answer exit 0 with the output lost (all, or all but ``keep`` bytes), ``times`` times."""
    real, left = c.exec_run, [times]

    def run(cmd, **k):
        r = real(cmd, **k)
        if left[0] and r.output and when(cmd):
            left[0] -= 1
            return SimpleNamespace(exit_code=r.exit_code, output=r.output[:keep])
        return r
    c.exec_run = run


@pytest.mark.parametrize("keep", [0, 3])
@pytest.mark.parametrize("which", ["readlink", "sh"])
def test_a_lost_answer_is_asked_again_and_the_put_succeeds(env, lab, which, keep):  # noqa: F811
    """Fails where Docker says exit 0 and loses the output (about 1 in 100 on a busy host), and an ordinary put is
    told that its path cannot be followed."""
    lossy(lab, 2, lambda cmd: cmd[0] == which, keep if which == "readlink" else 0)
    put(env, "/app/n.txt")
    assert lab.sent == [("/app/n.txt", b"NEW")]


def test_a_put_that_docker_does_not_answer_is_not_called_a_bad_path(env, lab):  # noqa: F811
    """Fails where three lost answers read as a wrong path (the agent then looks for another one)."""
    lossy(lab, 99)
    with pytest.raises(LabError) as e:
        put(env, "/app/n.txt")
    assert e.value.code == "not_ready" and "nothing was written" in e.value.hint and lab.sent == []


@pytest.mark.parametrize("how", [put, lambda m, p: tree(m, [("n.txt", b"NEW")], "/app")])
def test_nothing_fails_a_put_that_has_been_written(env, kept, how):  # noqa: F811
    """Fails where the question whether the file is in the app's code folder is asked after the write, and a lost
    answer then makes an error of a put that is on the disk."""
    make_kept(env, "lab_1")
    c = env.docker._containers[env.container_name("lab_1", "m1")]
    c.fs = {"/app": "d"}
    real, sent = c.exec_run, []

    def send(path, data):
        sent.append(1)
        return True

    def run(cmd, **k):
        if sent and list(cmd[:3]) != ["sh", "-c", L.MOVE_SH]:
            raise RuntimeError("docker is busy")
        return real(cmd, **k)
    c.put_archive, c.exec_run = send, run
    assert how(env, "/app/n.txt")["published"] is False and sent == [1]


def test_a_file_is_written_beside_its_place_and_then_moved(env, lab):  # noqa: F811
    """Fails where a put that is cut off leaves half a file and the old one gone: the archive may only ever hold
    another name, and the move is one step (same folder, same volume)."""
    got, real = [], lab.put_archive
    lab.put_archive = lambda p, d: got.extend(tarfile.open(fileobj=io.BytesIO(d)).getmembers()) or real(p, d)
    put(env, "/app/app.db", mode="0640")
    assert re.fullmatch(r"data/\.ghost-put-[0-9a-f]{12}-0", got[0].name) and got[0].mode == 0o640 and got[0].uid == 0
    assert lab.sent == [("/data/app.db", b"NEW")]
    got.clear()
    tree(env, [("a.txt", b"1"), ("app.db", b"2")])
    assert [Path("/", x.name).parent for x in got] == [Path("/app"), Path("/data")] and len({x.name for x in got}) == 2
    assert all(L.PUT_TMP in x.name for x in got)


@pytest.mark.parametrize("where", ["send", "move"])
@pytest.mark.parametrize("how", [put, lambda m, p: tree(m, [("n.txt", b"NEW"), ("m.txt", b"M")], "/app")])
def test_a_put_that_fails_says_so_and_leaves_no_half_file(env, lab, where, how):  # noqa: F811
    """Fails where the file under its temporary name stays in the member's folder after a full disk or a cut."""
    real, seen, removed = lab.exec_run, [], []

    def send(path, data):
        seen.extend("/" + x.name for x in tarfile.open(fileobj=io.BytesIO(data)))
        if where == "send":
            raise RuntimeError("no space left on device")
        return True

    def run(cmd, **k):
        if list(cmd[:3]) == ["sh", "-c", L.MOVE_SH]:
            return SimpleNamespace(exit_code=1, output=b"mv: Device or resource busy")
        if cmd[0] == "rm":
            assert k["user"] == "0"
            removed.extend(cmd[3:])
        return real(cmd, **k)
    lab.put_archive, lab.exec_run = send, run
    with pytest.raises((LabError, RuntimeError)) as e:
        how(env, "/app/n.txt")
    assert seen and removed == seen
    assert where == "send" or (e.value.code == "bad_request" and "resource busy" in e.value.message)


def test_a_job_docker_says_nothing_about_goes_on(env, lab):  # noqa: F811
    """Fails where an empty answer to "does it run?" ends a running job as lost, for good."""
    job(env, lab)
    real = lab.exec_run

    def run(cmd, **k):
        if ".rc" in cmd[-1]:
            return SimpleNamespace(exit_code=1, output=b"")
        return SimpleNamespace(exit_code=0, output=b"yes\n") if "kill -0" in cmd[-1] else real(cmd, **k)
    lab.exec_run = run
    lossy(lab, 2, lambda cmd: "kill -0" in cmd[-1])
    assert env.job("lab_1", "job_1", reader="owner")["state"] == "running"
    lossy(lab, 99, lambda cmd: "kill -0" in cmd[-1])
    with pytest.raises(LabError) as e:
        env.job("lab_1", "job_1", reader="owner")
    assert e.value.code == "not_ready"
    assert env.store.q("SELECT state FROM jobs") == [{"state": "running"}]


def test_a_job_that_ends_between_two_looks_has_its_exit_code(env, lab):  # noqa: F811
    """Fails where a job that ended after its exit code was looked for, and before its process was, is lost."""
    job(env, lab)
    ended = []

    def run(cmd, **k):
        if "kill -0" in cmd[-1]:
            ended.append(1)
            return SimpleNamespace(exit_code=0, output=b"no\n")
        if ".rc" in cmd[-1]:
            return SimpleNamespace(exit_code=0 if ended else 1, output=b"0\n" if ended else b"")
        return SimpleNamespace(exit_code=0, output=b"")
    lab.exec_run = run
    r = env.job("lab_1", "job_1", reader="owner")
    assert (r["state"], r["exit_code"]) == ("exited", 0)


def test_a_log_whose_end_was_lost_is_read_again_and_an_empty_one_is_empty(env, lab):  # noqa: F811
    """Fails where a lost answer reads as "the job printed nothing", or where the mark that shows a whole answer is
    in the log the agent reads."""
    job(env, lab)
    text, asked = [b"line\n"], []

    def run(cmd, **k):
        if "tail -c" in cmd[-1]:
            asked.append(1)
            whole = subprocess.run(["sh", "-c", "printf %s \"$T\"" + cmd[-1][cmd[-1].index(" ; printf"):]],
                                   env={"T": text[0].decode(), "PATH": "/usr/bin:/bin"}, capture_output=True).stdout
            return SimpleNamespace(exit_code=0, output=whole if len(asked) > 1 else whole[:4])
        return SimpleNamespace(exit_code=0, output=b"0\n")
    lab.exec_run = run
    assert env.job("lab_1", "job_1", reader="owner")["output_tail"] == "line\n" and len(asked) == 2
    text[0] = b""
    assert env.job("lab_1", "job_1", reader="owner")["output_tail"] == "" and len(asked) == 3


def test_a_restarting_member_holds_its_job(env, lab):  # noqa: F811
    """Fails where only a paused member counts as held, and a member restart ends the job as lost."""
    job(env, lab)
    lab.status = "restarting"
    with pytest.raises(LabError) as e:
        env.job("lab_1", "job_1", reader="owner")
    assert e.value.code == "not_ready" and e.value.extra["state"] == "restarting"


def test_a_lost_answer_is_not_a_crash_of_the_app(env, kept):  # noqa: F811
    """Fails where Docker loses the "yes" of a running app, and the supervisor counts a crash and restarts it."""
    app = make_kept(env, "lab_1")
    c = env.docker._containers[env.container_name("lab_1", "m1")]
    c.exec_run = lambda cmd, **k: SimpleNamespace(exit_code=0, output=b"yes\n")
    lossy(c, 2)
    assert kept._alive("lab_1", app) is True
    c.exec_run = lambda cmd, **k: SimpleNamespace(exit_code=1, output=b"")
    assert kept._alive("lab_1", app) is False


def test_a_command_s_shell_stays_for_a_moment_and_passes_the_exit_code_on(env, lab, tmp_path):  # noqa: F811
    """Fails where the exec ends in the same moment as the command (Docker then loses the end of the output), or
    where waiting changes the command's exit code."""
    (tmp_path / "setsid").write_text("#!/bin/sh\nshift 3\necho out\nexit 7\n")
    (tmp_path / "sleep").write_text(f"#!/bin/sh\necho $1 > {tmp_path}/slept\n")
    (tmp_path / "mkdir").write_text("#!/bin/sh\n")
    for n in ("setsid", "sleep", "mkdir"):
        (tmp_path / n).chmod(0o755)
    seen = []

    def create(cid, argv, **k):
        seen.append(argv)
        raise RuntimeError("stop")
    env.docker.api.exec_create = create
    with pytest.raises(RuntimeError):
        env._exec("lab_1", "m1", "x", 30)
    r = subprocess.run(seen[0], env={"PATH": f"{tmp_path}:/usr/bin:/bin"}, capture_output=True, text=True)
    assert (r.returncode, r.stdout) == (7, "out\n") and float((tmp_path / "slept").read_text()) > 0


# ---------------------------------------------------------------- a rebuild that stops halfway
TWO = {**SPEC, "members": [*SPEC["members"], {**SPEC["members"][0], "name": "db", "image": "img"}]}


def two(m, **extra):
    make_kept(m, "lab_1", port=0, **extra)
    m.store.update_lab("lab_1", spec_json=dumps(TWO))
    row = m.store.q("SELECT * FROM members WHERE lab_id='lab_1'")[0]
    row.update(name="db")
    m.store.x(f"INSERT INTO members ({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))
    box(m, "lab_1", "db")


def gone(m, *members):
    for n in members:
        m.docker._containers[m.container_name("lab_1", n)].remove()


def test_a_member_made_but_not_started_is_built_again(env, kept, monkeypatch):  # noqa: F811
    """Fails where the start of a rebuilt database times out: its container exists, so every later restart of the
    app says OK beside a database that never ran."""
    two(env)
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: None)
    monkeypatch.setattr(kept, "_stop_proc", lambda *a, **k: None)
    monkeypatch.setattr(kept, "wait_up", lambda *a: {"ok": True})
    monkeypatch.setattr(kept, "_has_code", lambda *a: True)
    gone(env, "db")
    app_box = env.docker._containers[env.container_name("lab_1", "m1")]
    real, left = env.docker.api.start, [2]

    def start(cid, *a, **k):
        if left[0]:
            left[0] -= 1
            raise TimeoutError("start timed out")
        return real(cid, *a, **k)
    env.docker.api.start = start
    for _ in range(2):
        with pytest.raises(LabError) as e:
            kept.app_action("lab_1", "restart")
        assert "goes on where it stopped" in e.value.hint and "start timed out" in e.value.message
        a = app_of(env, "lab_1")
        assert a["rebuild_left"] == ["db"] and "did not finish" in a["last_error"]
        assert a["state"] == "up" and kept._startable(a, "m1")            # the app itself is whole
    made = env.docker._containers.get(env.container_name("lab_1", "db"))
    kept.app_action("lab_1", "restart")
    a = app_of(env, "lab_1")
    assert "rebuild_left" not in a and "rebuild_code" not in a and a["last_error"] is None
    assert env.docker._containers[env.container_name("lab_1", "db")] is not made
    assert env.docker._containers[env.container_name("lab_1", "m1")] is app_box


def test_a_rebuild_the_service_did_not_survive_keeps_what_was_built(env, kept, monkeypatch):  # noqa: F811
    """Fails where the members already built are written down at the end only: the service is killed in between, and
    the next start throws a running database away."""
    two(env)
    gone(env, "m1", "db")
    built, die = [], [True]

    def make(lab_id, m, mount):
        if m == "m1" and die[0]:
            raise SystemExit("killed")
        built.append(m)
    monkeypatch.setattr(kept, "_recreate", make)
    with pytest.raises(SystemExit):
        kept._ensure_members("lab_1", app_of(env, "lab_1"))
    a = app_of(env, "lab_1")
    assert built == ["db"] and a["rebuild_left"] == ["m1"] and a["rebuild_code"] is True


def rebuilt_app(m, kept, monkeypatch, fail):
    """An app whose member is gone; ``fail`` times its code cannot be put back. Returns what was started/deployed."""
    two(m)
    did, left = [], [fail]

    def deploy(lab_id, app, data, req, seed, start=True, built=None):
        did.append((data, start, built))
        if left[0]:
            left[0] -= 1
            raise LabError("internal", "pip install failed (exit 1)")
        return {"ok": True}
    monkeypatch.setattr(kept, "_deploy_into", deploy)
    monkeypatch.setattr(kept, "_archive_for", lambda lab_id: (b"v1", {"pip": ["flask"]}, [], "BUILT"))
    monkeypatch.setattr("ghost_labs.kept._built_of", lambda prev: prev[3])
    monkeypatch.setattr(kept, "_install_cron", lambda *a: None)
    monkeypatch.setattr(kept, "_has_code", lambda *a: True)
    monkeypatch.setattr(kept, "_start_app", lambda *a, **k: did.append("start"))
    monkeypatch.setattr(kept, "_stop_proc", lambda *a, **k: None)
    monkeypatch.setattr(kept, "wait_up", lambda *a: {"ok": True})
    monkeypatch.setattr(m, "apply_route", lambda *a: None)
    gone(m, "m1")
    return did


def test_code_that_could_not_be_put_back_is_put_back_at_the_next_start(env, kept, monkeypatch):  # noqa: F811
    """Fails where the packages of a rebuilt app cannot be installed once: /app stays empty for good, although the
    app's archive is there, and the next start says OK. And where the saved build is not used."""
    did = rebuilt_app(env, kept, monkeypatch, 1)
    with pytest.raises(LabError) as e:
        kept.app_action("lab_1", "start")
    assert "pip install failed" in e.value.message
    a = app_of(env, "lab_1")
    assert a["rebuild_left"] == [] and a["rebuild_code"] is True and a["state"] == "stopped"
    kept.on_member_start("lab_1", "m1")                    # the new container's start event: no code yet
    monkeypatch.setattr(kept, "_spawn_daily_backup", lambda *a: pytest.fail("a backup of an unfinished app"))
    env.store.update_lab("lab_1", app_json=dumps({**a, "last_backup_at": 1}))
    kept.tick()
    made = env.docker._containers[env.container_name("lab_1", "m1")]
    assert did == [(b"v1", False, "BUILT")]
    kept.app_action("lab_1", "start")
    a = app_of(env, "lab_1")
    assert did == [(b"v1", False, "BUILT")] * 2 + ["start"] and "rebuild_code" not in a and a["last_error"] is None
    assert env.docker._containers[env.container_name("lab_1", "m1")] is made        # what was built stays


def test_a_deploy_goes_on_without_the_old_code(env, kept, monkeypatch):  # noqa: F811
    """Fails where an app whose old packages cannot be installed any more can not be deployed either; and where the
    old code comes back over the new one later."""
    did = rebuilt_app(env, kept, monkeypatch, 1)
    monkeypatch.setattr(kept, "_backup_locked", lambda *a, **k: {"backup_id": "b"})
    monkeypatch.setattr(kept, "_keep_archive", lambda *a, **k: 5)
    kept.deploy("lab_1", {"archive_b64": base64.b64encode(b"v2").decode()})
    a = app_of(env, "lab_1")
    assert [d[0] for d in did] == [b"v1", b"v2"] and "rebuild_code" not in a and "rebuild_left" not in a


def test_a_rebuild_asks_for_the_address_the_app_does_not_have(env, kept, monkeypatch):  # noqa: F811
    """Fails where an app that never got its address (its keep stopped before that) is rebuilt and stays without."""
    rebuilt_app(env, kept, monkeypatch, 0)
    env.store.update_lab("lab_1", app_json=dumps({**app_of(env, "lab_1"), "port": 8080}))
    kept.app_action("lab_1", "start")
    assert app_of(env, "lab_1")["lease_pending"] is True


def test_a_delete_does_not_copy_a_member_that_never_ran(env, kept, monkeypatch):  # noqa: F811
    """Fails where a delete takes a member that was made but never started for one it can back up: "nothing was
    deleted", at every try."""
    two(env, rebuild_left=["db"])
    monkeypatch.setattr(env.docker.api, "start", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("slow")))
    assert kept._copyable("lab_1", app_of(env, "lab_1")) is False
    assert kept.destroy_with_data("lab_1", "owner")["destroyed"]


# ---------------------------------------------------------------- keeps
def test_a_keep_of_several_members_builds_each_once(env, kept, monkeypatch):  # noqa: F811
    """Fails where the list of members still to build is walked while members are taken off it (every second one is
    passed over), or is not saved after each (a finished member is thrown away and built again)."""
    add_lab(env, "lab_1", lifetime="kept", owner="project:kos")
    env.store.update_lab("lab_1", app_json=dumps({"name": "chess", "port": 0, "keep_left": ["a", "b", "c", "d"]}))
    built, stop = [], ["c"]

    def make(lab_id, m, mount):
        if m in stop:
            raise TimeoutError("docker is slow")
        built.append(m)
    monkeypatch.setattr(kept, "_recreate", make)
    monkeypatch.setattr(kept, "_install_cron", lambda *a: None)
    monkeypatch.setattr(kept, "_lease", lambda *a, **k: None)
    saved, real = [], kept._save
    monkeypatch.setattr(kept, "_save", lambda lab_id, app: saved.append(list(app.get("keep_left") or [])) or real(lab_id, app))
    with pytest.raises(LabError):
        kept._finish_keep("lab_1", app_of(env, "lab_1"))
    assert built == ["a", "b"] and saved[:2] == [["b", "c", "d"], ["c", "d"]]
    stop.clear()
    kept._finish_keep("lab_1", app_of(env, "lab_1"))
    assert built == ["a", "b", "c", "d"] and "keep_left" not in app_of(env, "lab_1")


def test_deleting_an_unfinished_keep_does_not_finish_it_first(env, kept, monkeypatch):  # noqa: F811
    """Fails where the delete builds the members the keep did not get to, to copy data nothing ever wrote."""
    make_kept(env, "lab_1", keep_left=["m1"])                      # its container is there: the old, disposable one
    for n in ("_recreate", "_backup_locked"):
        monkeypatch.setattr(kept, n, lambda *a, _n=n, **k: pytest.fail(_n))
    assert kept.destroy_with_data("lab_1", "owner")["final_backup"] is None


@pytest.mark.parametrize("mode", ["fresh", "shared"])
def test_the_note_of_a_delete_says_what_a_new_keep_really_does(env, kept, monkeypatch, mode):  # noqa: F811
    """Fails where the owner of a lab kept with data: fresh is promised that a new keep starts on its data."""
    make_kept(env, "lab_1", keep_left=["m1"], data=mode)
    v = data_volume_name("p", "chess", "m1", "lab_1" if mode == "fresh" else "")
    env.docker.volumes.create(v)
    note = kept.destroy_with_data("lab_1", "owner")["note"]
    assert v in env.docker._volumes
    assert (v in note and "does not use" in note) if mode == "fresh" else "starts on that data" in note


def test_the_secrets_are_there_before_the_lab_is_kept(env, kept, monkeypatch):  # noqa: F811
    """Fails where the service ends between the flip to kept and the secrets: the app has none, and the repeated
    keep does not store them either."""
    to_keep(env, kept, monkeypatch, fail=0)
    body = {"app": {"name": "chess", "member": "m1", "port": 8080, "cmd": "python3 app.py"},
            "secrets": ["TOK", "MADE"], "secret_values": {"TOK": "abc123def"}}
    real = env.store.update_lab

    def flip(lab_id, **k):
        if k.get("lifetime") == "kept":
            have = env.store.secrets("kos", "chess")
            assert have["TOK"] == "abc123def" and have["MADE"]
            real(lab_id, **k)
            raise SystemExit("killed")
        return real(lab_id, **k)
    monkeypatch.setattr(env.store, "update_lab", flip)
    with pytest.raises(SystemExit):
        kept.keep("lab_1", body)
    monkeypatch.setattr(env.store, "update_lab", real)
    made = env.store.secrets("kos", "chess")
    assert "finished" in kept.keep("lab_1", body)["note"] and env.store.secrets("kos", "chess") == made


def test_a_refused_keep_stores_no_secret(env, kept, monkeypatch):  # noqa: F811
    """Fails where a keep that has no room has already replaced the secrets of the app's name."""
    to_keep(env, kept, monkeypatch, fail=0)

    def full(need):
        raise LabError("busy", "no room")
    monkeypatch.setattr(env, "check_kept_capacity", full)
    with pytest.raises(LabError):
        kept.keep("lab_1", {"app": {"name": "chess", "member": "m1", "port": 8080}, "secrets": ["TOK"],
                            "secret_values": {"TOK": "abc123def"}})
    assert env.store.secrets("kos", "chess") == {}


@pytest.mark.parametrize("how", ["hangs", "fails"])
def test_a_forwarder_that_did_not_restart_is_restarted_next_time(env, how):  # noqa: F811
    """Fails where the new target is on disk although the forwarder still runs with the old one: every later publish
    finds its settings in place and leaves it alone, for good."""
    bad, calls = [True], []

    def run(cmd, **k):
        calls.append(cmd)
        if cmd[1] == "restart" and bad[0]:
            if how == "hangs":
                raise subprocess.TimeoutExpired(cmd, 30)
            return subprocess.CompletedProcess(cmd, 1, "", "start request repeated too quickly")
        return subprocess.CompletedProcess(cmd, 0, "active", "")
    env.ports.run = run
    with pytest.raises(subprocess.TimeoutExpired if how == "hangs" else RuntimeError):      # no LabError: that one is not tried again
        env.ports._forward("20000", "127.0.0.1", 20000, "10.89.9.11:80")
    bad[0] = False
    calls.clear()
    env.ports._forward("20000", "127.0.0.1", 20000, "10.89.9.11:80")
    assert any(c[1] == "restart" for c in calls)
    calls.clear()
    env.ports._forward("20000", "127.0.0.1", 20000, "10.89.9.11:80")
    assert not any(c[1] == "restart" for c in calls)


def test_a_port_whose_forwarder_failed_is_published_by_the_next_round(env):  # noqa: F811
    """Fails where a restart that answers "failed" counts as published: the port stayed dead until the service restarted."""
    add_lab(env, "lab_1")
    box(env, "lab_1")
    env.store.x("INSERT INTO ports VALUES (?,?,?,?,?,?)", (20000, "lab_1", "m1", 8080, "", 0))
    real, bad = env.ports.run, [True]
    env.ports.run = lambda cmd, **k: subprocess.CompletedProcess(cmd, 1, "", "no") if cmd[1] == "restart" and bad[0] else real(cmd, **k)
    env.reconcile()
    assert env._unpublished_ports == {20000}
    bad[0] = False
    env.publish_again()
    assert env._unpublished_ports == set()


def test_an_image_kept_for_the_way_back_is_not_offered(env):  # noqa: F811
    """Fails where a lab can be made from the image of before a build (`-prev`, or `-held` while the build runs)."""
    env.docker.images = SimpleNamespace(list=lambda: [SimpleNamespace(tags=[t]) for t in (
        "ghost-lab/pg:19", "ghost-lab/pg:19-prev", "ghost-lab/pg:19-held")])
    assert env.catalog_images() == {"ghost-lab/pg:19"}
