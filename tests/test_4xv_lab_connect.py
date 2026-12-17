"""§4XV (12-17, req 6d582401): `lab create` of a database says how to log in.

The model went straight to `create`, ran `psql -U postgres -h localhost` and got "no password supplied": no
answer said that only the socket needs no password. The create and status answers now carry it, for the shipped templates only."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

from ghost_agent.tools import labs as L
from ghost_agent.tools.execute import _no_db_server_note
from ghost_agent.tools.outcome import OutcomeStatus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_4sx_b_lab_tool import LAB, _ctx, _detail  # noqa: E402
from test_4xq_fixes import fake, scope  # noqa: E402,F401

LABS = Path(__file__).resolve().parents[1] / "interface" / "ghost-labs"


def _spec(name):
    return yaml.safe_load((LABS / "templates" / f"{name}.yaml").read_text())


async def _create(tmp_path, fake, scope, monkeypatch, det):
    async def _no_sleep(*_a, **_k):
        return None
    c = _ctx(tmp_path)
    scope(c)
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    fake.on("POST", "/v1/labs", (201, det))
    fake.on("GET", "/v1/health", (200, {"host_id": "host-abc"}))
    fake.on("GET", f"/v1/labs/{LAB}", (200, det))
    return await L.tool_lab(c, action="create", template="pg-single")


@pytest.mark.parametrize("template", sorted(L.LAB_CONNECT))
async def test_create_and_status_say_how_to_log_in(tmp_path, fake, scope, monkeypatch, template):
    r = await _create(tmp_path, fake, scope, monkeypatch, _detail(template=template))
    assert r.status is OutcomeStatus.OK
    assert r.count("  connect: ") == 1 and L.LAB_CONNECT[template] in r
    c = _ctx(tmp_path)
    s = await L.tool_lab(c, action="status", lab_id=LAB)
    assert s.status is OutcomeStatus.OK and s.count("  connect: ") == 1 and L.LAB_CONNECT[template] in s


@pytest.mark.parametrize("template", ["blank-dev", "custom", "", None])
async def test_a_lab_with_no_shipped_database_gets_no_line(tmp_path, fake, scope, monkeypatch, template):
    r = await _create(tmp_path, fake, scope, monkeypatch, _detail(template=template))
    assert r.status is OutcomeStatus.OK and "connect: " not in r


def test_every_shipped_database_template_has_a_login():
    db = {p.stem for p in (LABS / "templates").glob("*.yaml")
          if any(i in str(m.get("image")) for m in _spec(p.stem)["members"] for i in ("/pg:", "/patroni:", "/mysql:"))}
    assert db == set(L.LAB_CONNECT)


@pytest.mark.parametrize("template,image", [("pg-single", "/pg:"), ("python-pg", "/pg:"), ("patroni-3", "/patroni:")])
def test_the_postgres_login_is_what_the_files_set_up(template, image):
    spec, how = _spec(template), L.LAB_CONNECT[template]
    members = [m for m in spec["members"] if image in m["image"]]
    assert members
    for m in members:
        assert m["name"] in how.split("plain `psql`")[0]
        assert {**(spec.get("env") or {}), **(m.get("env") or {})}["PGUSER"] == "postgres"     # a bare psql
    # the socket first, then TCP with the login: the order and the whole wording are the advice
    assert "plain `psql` (no -h: the local socket, superuser postgres, no password)" in how
    assert "user postgres, password lab (as created)" in how.split("over TCP")[1]
    assert "psql -h" not in how
    if image == "/pg:":
        assert "over TCP (-h, localhost too): " in how
        sh = (LABS / "images/pg/10-postgres.sh").read_text()
        assert "echo lab > /tmp/pwfile" in sh and "--auth-local=trust --auth-host=scram-sha-256" in sh
    else:
        sh = (LABS / "images/patroni/10-patroni.sh").read_text()
        assert "superuser: {username: postgres, password: lab}" in sh and "local all all trust" in sh
        assert "`patronictl -c /etc/patroni.yml list`" in how
        assert spec["readiness"]["cmd"].startswith("patronictl -c /etc/patroni.yml list")


def test_python_pg_names_the_variable_the_app_member_has():
    app = next(m for m in _spec("python-pg")["members"] if m["name"] == "app")
    assert "DATABASE_URL" in app["env"] and "app member has DATABASE_URL set" in L.LAB_CONNECT["python-pg"]


@pytest.mark.parametrize("state,said", [("creating", "Still starting"), ("unready", "The lab is unready")])
async def test_a_lab_not_ready_says_it_too(tmp_path, fake, scope, monkeypatch, state, said):
    monkeypatch.setattr(L, "CREATE_WAIT_MAX_S", 0)
    r = await _create(tmp_path, fake, scope, monkeypatch, _detail(state=state))
    assert r.status is not OutcomeStatus.OK and said in r and L.LAB_CONNECT["pg-single"] in r


async def test_list_stays_short(tmp_path, fake, scope):
    c = _ctx(tmp_path)
    scope(c)
    fake.on("GET", "/v1/labs", (200, {"labs": [_detail()]}))
    fake.on("GET", "/v1/health", (200, {"host_id": "host-abc"}))
    r = await L.tool_lab(c, action="list")
    assert LAB in r and "connect: " not in r


TCP = ("e.g. psql -h labs.example -p 20001; for a kept pg-single: "
       "`PGPASSWORD=lab psql -h labs.example -p 20001 -U postgres`, the password as created")


def test_a_kept_databases_tcp_example_is_a_whole_command():
    v = L._app_view({"name": "db", "state": "up", "address": "labs.example:20001"})
    assert f"TCP labs.example:20001 (not a web URL: {TCP})" in v


async def test_the_run_address_gives_the_same_command(monkeypatch):
    from ghost_agent.tools import runs as R

    async def _probed(*_a):
        return "up", "", {"address": "labs.example:20001"}
    monkeypatch.setattr(R, "_probed", _probed)
    r = await R._app_url(None, None, {"name": "db"}, "owner")
    assert TCP in r


def test_pg_single_is_the_only_shipped_template_that_publishes_postgres():
    assert [p.stem for p in (LABS / "templates").glob("*.yaml")
            if (_spec(p.stem).get("app") or {}).get("port") == 5432] == ["pg-single"]


def test_the_whole_advice():
    """Word for word: each of these was wrong in a mutant that a substring let through."""
    sock = "plain `psql` (no -h: the local socket, superuser postgres, no password); "
    assert L.LAB_CONNECT == {
        "pg-single": f"`lab exec` member pg1, {sock}over TCP (-h, localhost too): user postgres, password lab "
                     "(as created)",
        "python-pg": f"`lab exec` member db, {sock}the app member has DATABASE_URL set; over TCP (-h, localhost "
                     "too): user postgres, password lab (as created)",
        "patroni-3": f"`lab exec` member pg1, pg2 or pg3, {sock}over TCP: user postgres, password lab (as created); "
                     "only the leader takes writes (`patronictl -c /etc/patroni.yml list`)",
        "mysql-single": "`lab exec` member db1, `mysql -h127.0.0.1 -uroot -plab`",
    }


def test_the_mysql_login_is_the_templates_own_check():
    spec, how = _spec("mysql-single"), L.LAB_CONNECT["mysql-single"]
    assert "mysql -h127.0.0.1 -uroot -plab" in how and "mysql -h127.0.0.1 -uroot -plab" in spec["readiness"]["cmd"]
    assert spec["members"][0]["name"] in how


def test_the_sandbox_note_names_no_version_and_the_socket():
    note = _no_db_server_note('psql: error: connection to server on socket "/var/run/postgresql/.s.PGSQL.5432" '
                              'failed: No such file or directory', None)
    assert "plain `psql` with no -h" in note and "PostgreSQL 18" not in note
