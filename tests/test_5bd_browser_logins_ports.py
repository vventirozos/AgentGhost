"""§5BD: logins between browser calls, and which ports of this machine a page can reach. Real Chromium, invented site."""
import asyncio
import contextlib
import json
import os
import shlex
import signal
import stat
import subprocess
import sys
import time
import zlib

import pytest

from ghost_agent.tools import browser_runner as BR
from ghost_agent.tools.browser import _runner_script
from tests import _5bd_web as W
from tests._5bd_web import page

pytest.importorskip("playwright.async_api")

S = "http://portal.example.org"
SECRET = "sid-elena-4711"
page("/login", "welcome", headers={"Set-Cookie": f"sid={SECRET}; Path=/; HttpOnly"})
page("/renew", "renewed", headers={"Set-Cookie": "sid=second-one; Path=/; HttpOnly"})
page("/logout", "bye", headers={"Set-Cookie": "sid=; Path=/; Max-Age=0"})
page("/dated", "remembered", headers={"Set-Cookie": "sid=dated; Path=/; Max-Age=86400"})
page("/me", "<title>Me</title>my page")


@pytest.fixture(scope="module")
def net():
    if not W.have_chromium():
        pytest.skip("no Chromium here")
    with W.Net() as n:
        yield n


@pytest.fixture
def run(net, tmp_path):
    """The runner itself, one call: its result and everything it printed."""
    box = W.Box(tmp_path)
    (tmp_path / ".browser_runner.py").write_text(_runner_script())

    def _op(op, path="", **kw):
        d = {"op": op, "profile_dir": f"{tmp_path}/.browser_profile", "proxy": net.tor, "timeout_ms": 6000,
             "wait_until": "domcontentloaded", **kw}
        if path:
            d["url"] = path if "://" in path else S + path
        return d

    def call(op, path="", **kw):
        W.HITS.clear()
        out, _rc = box.execute("python3 -u .browser_runner.py " + shlex.quote(json.dumps(_op(op, path, **kw))))
        line = next((x for x in out.split("\n") if x.startswith(("[BROWSER_OK] ", "[BROWSER_ERR] "))), "")
        return (json.loads(line[13:]) if line.startswith("[BROWSER_OK] ") else {"error": line or out}), out
    call.op, call.ws, call.file = _op, tmp_path, tmp_path / ".browser_profile" / BR._LOGINS_FILE
    return call


def _sent(path="/me"):
    """The cookies the site was sent with the last request for ``path``."""
    rest = [h for p, h in W.HITS if p == path][-1]
    return next((ln.split(":", 1)[1].strip() for ln in rest.split("\r\n") if ln.lower().startswith("cookie:")), "")


def test_a_login_lasts_until_the_site_or_close_ends_it(run):
    """Fails where a session cookie is lost between calls, or one that the site changed or deleted comes back."""
    run("navigate", "/login")
    run("navigate", "/me")
    assert _sent() == f"sid={SECRET}"
    run("navigate", "/renew")
    run("navigate", "/me")
    assert _sent() == "sid=second-one"
    run("navigate", "/logout")
    run("navigate", "/me")
    assert _sent() == "" and BR._read_logins(run.file.parent) == []
    run("navigate", "/login")
    run("navigate", "/dated")                                # the site gave it a date: Chromium keeps it, not we
    run("navigate", "/me")
    assert _sent() == "sid=dated" and BR._read_logins(run.file.parent) == []
    run("navigate", "/login")
    assert run("close")[0]["closed"] is True and not run.file.parent.exists()
    run("navigate", "/me")
    assert _sent() == ""


def test_a_login_is_in_no_output_and_no_readable_file(run):
    """Fails where a cookie value is printed, stored in plain text, or readable by others."""
    outs = [run("navigate", "/login")[1], run("extract_text", "/me")[1], run("interact", "/me", actions=[
        {"action": "goto", "url": f"file://{run.file}"}, {"action": "extract_text"}])[1]]
    assert _logged_in(run) and stat.S_IMODE(run.file.stat().st_mode) == 0o600
    assert not [o for o in outs if SECRET in o]
    mine = [p for p in run.file.parent.iterdir() if p.is_file() and not p.name.startswith(".last_url")]
    assert run.file in mine and not [p for p in mine if SECRET.encode() in p.read_bytes()]


def _logged_in(run):
    return [c["value"] for c in BR._read_logins(run.file.parent)] == [SECRET]


def test_the_browsers_own_folder_is_no_page(run):
    """Fails where file:// shows what lies in the profile."""
    run("navigate", "/login")
    r, _ = run("navigate", f"file://{run.file.parent}/")
    assert "ERR_BLOCKED_BY_CLIENT" in r["error"]
    (run.ws / "page.html").write_text("<title>mine</title>x")
    assert run("navigate", f"file://{run.ws}/page.html")[0]["title"] == "mine"


def test_a_killed_runner_keeps_the_login_and_the_next_call_works(run):
    """Fails where a call killed at its time limit loses the login it made, or leaves half a file."""
    op = run.op("interact", "/login", actions=[{"action": "sleep", "ms": 8000}], total_timeout_ms=20000)
    p = subprocess.Popen([sys.executable, "-u", ".browser_runner.py", json.dumps(op)], cwd=run.ws,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    end = time.time() + 15
    while not run.file.exists() and time.time() < end:
        time.sleep(0.05)
    assert p.poll() is None and run.file.exists()            # still in its call: not the save at the end
    p.send_signal(signal.SIGKILL)
    p.wait()
    time.sleep(2)                                            # its Chromium goes with it
    assert _logged_in(run)
    run("navigate", "/me")
    assert _sent() == f"sid={SECRET}"


def test_a_broken_or_foreign_file_costs_nothing(tmp_path):
    f = tmp_path / BR._LOGINS_FILE
    assert BR._read_logins(tmp_path) == []
    f.write_bytes(b"not packed")
    assert BR._read_logins(tmp_path) == []
    f.write_bytes(zlib.compress(b'{"a": 1}')[:-3])
    assert BR._read_logins(tmp_path) == []
    f.unlink()
    (tmp_path / "elsewhere").write_bytes(zlib.compress(b'[{"name": "x"}]'))
    f.symlink_to(tmp_path / "elsewhere")
    assert BR._read_logins(tmp_path) == []
    assert BR._write_logins(tmp_path, [{"name": "n"}]) and not f.is_symlink() and BR._read_logins(tmp_path) == [{"name": "n"}]
    assert (tmp_path / "elsewhere").read_bytes() == zlib.compress(b'[{"name": "x"}]')


# ── the ports of this machine ──

def _hostile(port):
    """A page that tries the ways past the request guard, each with a path of its own."""
    def u(name, scheme="http"):
        return f"{scheme}://127.0.0.1:{port}/{name}"
    worker = (f"fetch('{u('%s-fetch')}',{{mode:'no-cors'}}).catch(()=>0);new WebSocket('{u('%s-socket', 'ws')}');"
              "fetch('http://portal.example.org/hop',{mode:'no-cors'}).catch(()=>0)")
    page("/worker.js", worker.replace("%s", "worker"), ctype="text/javascript")
    page("/shared.js", worker.replace("%s", "shared"), ctype="text/javascript")
    page("/hop", status=302, headers={"Location": u("hop")})
    page("/hostile", f"""<title>H</title><img src={u('img')}><iframe src=/hop></iframe><img src=/hop>
<script type=speculationrules>{{"prefetch":[{{"source":"list","urls":["{u('prefetch')}"],"eagerness":"immediate"}}],
"prerender":[{{"source":"list","urls":["{u('prerender')}"],"eagerness":"immediate"}}]}}</script>
<script>new Worker('/worker.js');new SharedWorker('/shared.js');new WebSocket('{u('socket', 'ws')}');
window.open('/hop');const c=new RTCPeerConnection({{iceServers:[{{urls:'turn:127.0.0.1:{port}?transport=tcp',
username:'a',credential:'b'}}]}});c.createDataChannel('x');c.createOffer().then(o=>c.setLocalDescription(o))</script>""")


@pytest.mark.parametrize("running", [False, True])
def test_a_page_reaches_no_other_port_while_a_service_runs(run, net, running):
    """Fails where a running workspace service opens every loopback port to a web page (workers, shared workers,
    speculation rules, redirects, TURN: 26 connections before)."""
    came = []

    async def other(r, w):
        came.append(b"")
        with contextlib.suppress(Exception):
            came[-1] = await asyncio.wait_for(r.read(100), 1)
        w.close()

    async def listen():
        s = await asyncio.start_server(other, "127.0.0.1", 0)
        return s.sockets[0].getsockname()[1]
    port = asyncio.run_coroutine_threadsafe(listen(), net.loop).result(5)
    _hostile(port)
    ports = [net.web] if running else []
    run("interact", "/hostile", actions=[{"action": "sleep", "ms": 2500}], allowed_local_ports=ports,
        total_timeout_ms=20000)
    assert any(p == "/shared.js" for p, _ in W.HITS) and came == []
    mine, _ = run("navigate", f"http://localhost:{net.web}/me", allowed_local_ports=ports)
    assert (mine.get("title") == "Me") is running
    assert ("localhost", net.web) not in W.ASKED_OF_TOR
