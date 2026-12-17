"""§4XW (12-17): `lab keep` answers when the app accepts work, and a kept database's port is not an https link.

Live: a `psql` sent the moment `keep` returned found no socket (the members are recreated; it was there 1.7 s later),
and `lab status` showed the PostgreSQL port as https://…:20000/."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

from ghost_agent.tools import labs as L
from ghost_agent.tools.outcome import OutcomeStatus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_4sx_b_lab_tool import LAB, _ctx, _detail  # noqa: E402
from test_4xq_fixes import fake, scope  # noqa: E402,F401

REAL_MONOTONIC, REAL_SLEEP = time.monotonic, asyncio.sleep          # before the fake clock below
GET, EXEC = ("GET", f"/v1/labs/{LAB}"), ("POST", f"/v1/labs/{LAB}/exec")


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """The wait's sleeps move a fake clock."""
    now = [1000.0]

    async def _sleep(s, *_a):
        now[0] += s
    monkeypatch.setattr("asyncio.sleep", _sleep)
    monkeypatch.setattr(L.time, "monotonic", lambda: now[0])
    return now


def _kept(state, ready_cmd="pg_isready -q", **app):
    a = {"name": "db", "member": "pg1", "port": 5432, "state": state, "address": "labs.example:20000", "url": None, **app}
    m = {"name": "pg1", "status": "running", "ip": "10.77.0.2", "image": "ghost-lab/pg:19", "ready": True,
         "ready_cmd": ready_cmd, "ports": [{"container": 5432, "host": 20000, "url": "https://labs.example:20000/"}]}
    return _detail(owner="project:p1", lifetime="kept", members=[m], app=a)


def _paths(fake, key):
    return [c for c in fake.calls if (c.method, c.path) == key]


async def _keep(tmp_path, fake, scope, after, *gets, execs=((200, {"exit_code": 0}),)):
    c = _ctx(tmp_path)
    c.current_project_id = "p1"
    scope(c)
    fake.on(*GET, (200, _detail(owner="project:p1")), *gets)
    fake.on("GET", "/v1/templates", (200, {"templates": [{"name": "pg-single", "app": {
        "member": "pg1", "port": 5432, "cmd": "watch"}}]}))
    fake.on("POST", f"/v1/labs/{LAB}/keep", after if isinstance(after, Exception) else (200, after))
    fake.on(*EXEC, *execs)
    return await L.tool_lab(c, action="keep", lab_id=LAB, params={"app": {"name": "db"}})


async def test_keep_waits_for_up_and_then_for_the_members_own_check(tmp_path, fake, scope):
    r = await _keep(tmp_path, fake, scope, {**_kept("starting"), "note": "from the keep"},
                    (200, _kept("starting")), (200, _kept("up")),
                    execs=((200, {"exit_code": 2}), (409, {"error": "busy"}), (200, {"exit_code": 0})))
    assert r.status is OutcomeStatus.OK, str(r)
    assert "app db up" in r and "Still coming up" not in r and "Note: from the keep" in r
    ex = _paths(fake, EXEC)
    assert len(ex) == 3 and ex[0].json["member"] == "pg1" and ex[0].json["cmd"] == "pg_isready -q"


async def test_keep_says_so_when_the_wait_ends_first(tmp_path, fake, scope, clock):
    t0 = clock[0]
    r = await _keep(tmp_path, fake, scope, _kept("starting"), (200, _kept("starting")))
    assert r.status is OutcomeStatus.OK and "now KEPT" in r and "Still coming up" in r and "app db" in r.split("Still coming up: ")[1]
    assert L.KEEP_WAIT_MAX_S - 2 <= clock[0] - t0 <= L.KEEP_WAIT_MAX_S and not _paths(fake, EXEC)


async def test_an_open_port_whose_check_never_passes_is_still_coming_up(tmp_path, fake, scope):
    r = await _keep(tmp_path, fake, scope, _kept("starting"), (200, _kept("up")), execs=((200, {"exit_code": 2}),))
    assert "Still coming up: member pg1 (ready when `pg_isready -q` exits 0 there)" in r


async def test_the_wait_leaves_the_turn_its_reserve_slow_calls_included(monkeypatch, clock):
    monkeypatch.setattr(L, "_time_left_s", lambda: L.TURN_RESERVE_S + 5)
    asked = []

    async def _slow(_c, method, path, *, origin, json_body=None, params=None, timeout=30.0):
        asked.append(timeout)
        clock[0] += timeout                       # a host that uses all the time it is given
        raise L.LabsNoAnswer("t")
    monkeypatch.setattr(L, "_call", _slow)
    det, waiting, gone = await L._wait_kept(None, "owner", LAB, _kept("starting"))
    assert waiting == ["app db"] and not gone and asked and clock[0] <= 1005
    clock[0], asked[:] = 1000.0, []
    await L._wait_kept(None, "owner", LAB, _kept("up"))
    assert asked and clock[0] <= 1005             # a slow readiness command too
    monkeypatch.setattr(L, "_time_left_s", lambda: 10)
    clock[0], asked[:] = 1000.0, []
    det, waiting, gone = await L._wait_kept(None, "owner", LAB, _kept("starting"))
    assert waiting and not asked and clock[0] == 1000


@pytest.mark.parametrize("state", ["stopped", "staged", "crashloop", "restarting", ""])
async def test_an_app_that_is_not_coming_up_is_not_waited_for(fake, state):
    d = _kept(state)
    assert await L._wait_kept(None, "owner", LAB, d) == (d, [], False) and not fake.calls


async def test_a_host_that_never_answers_ends_the_wait_on_time(monkeypatch):
    """Real clock: httpx's timeout is per phase, so each call is bounded in total here — and that timeout is no crash."""
    monkeypatch.setattr(L.time, "monotonic", REAL_MONOTONIC)
    monkeypatch.setattr("asyncio.sleep", REAL_SLEEP)
    monkeypatch.setattr(L, "_time_left_s", lambda: None)
    monkeypatch.setattr(L, "KEEP_WAIT_MAX_S", 1.5)

    async def _never(*_a, **_k):
        await asyncio.Event().wait()
    monkeypatch.setattr(L, "_call", _never)
    t0 = REAL_MONOTONIC()
    det, waiting, gone = await asyncio.wait_for(L._wait_kept(None, "owner", LAB, _kept("starting")), 10)
    assert waiting == ["app db"] and not gone and REAL_MONOTONIC() - t0 < 4


def _python_pg(state):
    d = _kept(state, ready_cmd="", name="web", member="app", port=8080, address=None, url="https://labs.example:20001/")
    d["template"] = "python-pg"
    d["members"] = [{"name": "app", "ports": []}, {"name": "db", "ready": True, "ready_cmd": "pg_isready -q", "ports": []}]
    return d


async def test_the_database_beside_an_app_with_no_code_yet_is_waited_for(fake, scope, tmp_path):
    """python-pg: the app is `stopped` until its first deploy, its db was recreated like every member."""
    fake.on(*GET, (200, _python_pg("stopped")))
    fake.on(*EXEC, (200, {"exit_code": 2}), (200, {"exit_code": 0}))
    det, waiting, gone = await L._wait_kept(None, "owner", LAB, _python_pg("stopped"))
    assert not waiting and [c.json["member"] for c in _paths(fake, EXEC)] == ["db", "db"]
    assert not any(c.json.get("detach") for c in _paths(fake, EXEC))
    fake.on(*EXEC, (200, {"exit_code": 2}))
    r = await _keep(tmp_path, fake, scope, _python_pg("stopped"), (200, _python_pg("stopped")),
                    execs=((200, {"exit_code": 2}),))
    assert "Still coming up: member db (" in r and "app web stopped" in r


async def test_a_lab_destroyed_during_the_wait_is_not_kept(tmp_path, fake, scope, clock):
    r = await _keep(tmp_path, fake, scope, _kept("starting"), (404, {"error": "unknown_lab"}))
    assert r.status is OutcomeStatus.FAILED and "disappeared" in r and "now KEPT" not in r and clock[0] <= 1002


@pytest.mark.parametrize("state,said", [("stopped", True), ("up", False)])
async def test_a_keep_whose_answer_was_lost_says_it_may_still_be_at_work(tmp_path, fake, scope, state, said):
    r = await _keep(tmp_path, fake, scope, L.LabsNoAnswer("t"), (200, _kept(state)))
    assert r.status is OutcomeStatus.OK and "now KEPT" in r and ("may still be at work" in r) is said


async def test_the_lab_is_recorded_as_kept_before_the_wait(tmp_path, fake, scope, monkeypatch):
    seen = []

    async def _rec(*_a):
        seen.append("recorded")
        return ""

    async def _wait(_c, _o, _l, det):
        seen.append("wait")
        return det, [], False
    monkeypatch.setattr(L, "_record_app_run", _rec)
    monkeypatch.setattr(L, "_no_expiry", lambda *_a: seen.append("no expiry"))
    monkeypatch.setattr(L, "pretty_log", lambda title, *_a, **_k: seen.append(title))
    monkeypatch.setattr(L, "_wait_kept", _wait)
    await _keep(tmp_path, fake, scope, _kept("starting"))
    assert seen == ["recorded", "no expiry", "Lab Kept", "wait"]


async def test_an_app_that_crashes_while_starting_is_shown_as_it_is(tmp_path, fake, scope):
    r = await _keep(tmp_path, fake, scope, _kept("starting"), (200, _kept("restarting", last_error="app exited")))
    assert "app db restarting" in r and "app exited" in r and "Still coming up" not in r and not _paths(fake, EXEC)


async def test_a_member_with_no_check_is_ready_when_up_and_a_silent_host_is_asked_again(fake):
    fake.on(*GET, L.LabsNoAnswer("t"), L.LabsUnreachable("u"), (500, {"error": "x"}),
            (200, _kept("up", ready_cmd="")))
    det, waiting, gone = await L._wait_kept(None, "owner", LAB, _kept("starting"))
    assert not waiting and not gone and det["app"]["state"] == "up" and len(_paths(fake, GET)) == 4 and not _paths(fake, EXEC)


def test_a_kept_databases_port_is_its_tcp_address():
    out = L._render_lab(_kept("up"))
    assert "5432→TCP labs.example:20000" in out and "https://" not in out


@pytest.mark.parametrize("change", [
    {"address": None, "url": "https://labs.example:20000/"},       # a web app
    {"address": "labs.example:20000", "url": "https://x/"},        # a url wins, as in _app_view
    {"member": "app"}, {"port": 8080}, {"address": "labs.example:20009"},       # another member's or another port
])
def test_every_other_port_keeps_its_url(change):
    assert "5432→https://labs.example:20000/" in L._render_lab(_kept("up", **change))


def test_a_lab_with_no_kept_app_shows_the_hosts_url_as_sent():
    assert "5432→tcp://labs.example:20001" in L._render_lab(_detail())
