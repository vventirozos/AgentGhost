"""The host helper that puts a local port on the tailnet or the public internet (`remote.sh`, 2026-12-18; it
replaced serve-remote.sh / unserve-remote.sh / funnel-remote.sh / unfunnel-remote.sh).

The script is `bin/remote.sh` in this repository, and that file is the path the agent prints (§5AK; `GHOST_REMOTE_SCRIPT`
names another). The ops folder on PATH may hold a link to it. These tests RUN the repository's copy against a fake `tailscale` (GHOST_TAILSCALE_BIN)
that keeps a config file and logs each call: nothing here touches the real tailnet.

What matters (each was a bug, or would be one):
  * serve is 1:1 by default and tailnet-only; funnel is public and only on 443 / 8443 / 10000;
  * nothing replaces a different mapping without --force, and a dry run changes nothing;
  * `off --public` never removes a tailnet-only mapping; `off` on an unmapped port is quiet and exit 0;
  * a bare call, a bad port or an unknown option exits 2 BEFORE tailscale is called;
  * the CLI is found in the macOS app bundle (it is not on PATH there);
  * a local service that speaks HTTPS itself (the web interface) is proxied over https, everything else over http;
  * the agent's own hint is a command this script accepts.
"""
import json
import os
import re
import shlex
import shutil
import ssl
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ghost_agent.sandbox.services import REMOTE_SCRIPT, REMOTE_SERVE_SCRIPT, REMOTE_UNSERVE_SCRIPT

SCRIPT = str(Path(__file__).resolve().parents[1] / "bin" / "remote.sh")

FAKE = r"""#!/bin/bash
# a tailscale that only keeps a serve config: $FAKE_STATE (json), calls logged to $FAKE_LOG
echo "$*" >> "$FAKE_LOG"
[ -s "$FAKE_STATE" ] || echo '{}' > "$FAKE_STATE"
cmd="$1"; shift
if [ "${1:-}" = status ]; then cat "$FAKE_STATE"; exit 0; fi
port=""; tcp=""; local_port=""; off=0
for a in "$@"; do
  case "$a" in
    --https=*) port="${a#--https=}" ;;
    --tcp=*) tcp="${a#--tcp=}" ;;
    off) off=1 ;;
    --*) ;;
    *) local_port="$a" ;;
  esac
done
[ -z "${FAKE_FAIL:-}" ] || { echo "fake tailscale: refused" >&2; exit 1; }
key="box.example.ts.net:$port"
new="$(mktemp)"
if [ "$off" = 1 ]; then
  p="${port:-$tcp}"
  jq --arg k "box.example.ts.net:$p" --arg p "$p" 'del(.Web[$k]) | del(.TCP[$p]) | del(.AllowFunnel[$k])' "$FAKE_STATE" > "$new"
else
  echo "Available within your tailnet: noise the script must not print"
  jq --arg k "$key" --arg p "$port" --arg t "$local_port" --argjson pub "$([ "$cmd" = funnel ] && echo true || echo false)" \
     '.TCP[$p] = {HTTPS: true} | .Web[$k] = {Handlers: {"/": {Proxy: $t}}} | if $pub then .AllowFunnel[$k] = true else del(.AllowFunnel[$k]) end' "$FAKE_STATE" > "$new"
fi
mv "$new" "$FAKE_STATE"
"""


@pytest.fixture
def run(tmp_path):
    if not shutil.which("jq"):
        pytest.skip("jq is not installed")
    fake = tmp_path / "tailscale"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    state, log = tmp_path / "state.json", tmp_path / "calls.log"
    log.write_text("")
    env = {"PATH": os.environ["PATH"], "GHOST_TAILSCALE_BIN": str(fake), "FAKE_STATE": str(state), "FAKE_LOG": str(log)}

    def _run(*args, script=SCRIPT, **more):
        r = subprocess.run([script, *args], capture_output=True, text=True, env={**env, **more}, timeout=60)
        return r.returncode, r.stdout, r.stderr

    _run.state = lambda: json.loads(state.read_text() or "{}") if state.exists() else {}
    _run.calls = lambda: [c for c in log.read_text().splitlines() if "status" not in c]
    return _run


def _targets(run):
    s = run.state()
    return {k.split(":")[1]: (h["Handlers"]["/"]["Proxy"], bool(s.get("AllowFunnel", {}).get(k)))
            for k, h in s.get("Web", {}).items()}


def test_is_one_executable_strict_script():
    assert os.stat(SCRIPT).st_mode & stat.S_IXUSR
    src = open(SCRIPT).read()
    assert "set -euo pipefail" in src
    assert "/Applications/Tailscale.app/Contents/MacOS/Tailscale" in src and "command -v tailscale" in src


def test_the_path_the_agent_prints_is_the_repository_copy():
    """§5AK: with no setting, the agent prints this checkout's own bin/remote.sh, a file that exists on every host.
    Before, the default was one host's absolute path and a second host printed a command that was not there."""
    got = _printed({})      # a fresh process: this one may have been started with a setting
    assert got["script"] == SCRIPT and os.path.isfile(SCRIPT)
    assert shlex.split(got["serve"]) == [SCRIPT, "serve"] and shlex.split(got["off"]) == [SCRIPT, "off"]


def _printed(env):
    """What a fresh agent process prints, with only `env` set of the three GHOST_REMOTE_* settings."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GHOST_REMOTE_")}
    clean["PYTHONPATH"] = str(Path(SCRIPT).parents[1] / "src")
    code = ("import json; from ghost_agent.sandbox import services as s; "
            "print(json.dumps({'script': s.REMOTE_SCRIPT, 'serve': s.REMOTE_SERVE_SCRIPT, "
            "'off': s.REMOTE_UNSERVE_SCRIPT, 'hint': s.remote_access_hint(8100)}))")
    out = subprocess.run([sys.executable, "-c", code], env={**clean, **env}, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_default_does_not_depend_on_the_folder_the_agent_starts_in(tmp_path):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GHOST_REMOTE_")}
    clean["PYTHONPATH"] = str(Path(SCRIPT).parents[1] / "src")
    out = subprocess.run([sys.executable, "-c", "from ghost_agent.sandbox import services as s; print(s.REMOTE_SCRIPT)"],
                         env=clean, cwd=str(tmp_path), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == SCRIPT


def test_a_setting_replaces_the_default_and_an_empty_one_does_not():
    got = _printed({"GHOST_REMOTE_SCRIPT": "/opt/ops/remote.sh"})
    assert (got["script"], got["serve"], got["off"]) == ("/opt/ops/remote.sh", "/opt/ops/remote.sh serve",
                                                         "/opt/ops/remote.sh off")
    assert "    /opt/ops/remote.sh serve 8100\n" in got["hint"] and SCRIPT not in got["hint"]
    # The owner pastes the printed line into a shell: a folder name with a space must stay one word.
    got = _printed({"GHOST_REMOTE_SCRIPT": "/opt/my ops/remote.sh"})
    assert shlex.split(got["serve"]) == ["/opt/my ops/remote.sh", "serve"]
    assert shlex.split(got["off"]) == ["/opt/my ops/remote.sh", "off"]
    assert "    '/opt/my ops/remote.sh' serve 8100\n" in got["hint"]
    got = _printed({"GHOST_REMOTE_SERVE_SCRIPT": "expose", "GHOST_REMOTE_UNSERVE_SCRIPT": "hide"})
    assert (got["script"], got["serve"], got["off"]) == (SCRIPT, "expose", "hide")
    # A launcher line `export GHOST_REMOTE_SCRIPT=` must not make the agent print " serve 8100".
    got = _printed({"GHOST_REMOTE_SCRIPT": "", "GHOST_REMOTE_SERVE_SCRIPT": "", "GHOST_REMOTE_UNSERVE_SCRIPT": ""})
    assert (got["script"], shlex.split(got["serve"]), shlex.split(got["off"])) == (SCRIPT, [SCRIPT, "serve"], [SCRIPT, "off"])


def test_no_code_file_names_a_person_s_home_folder_as_a_path_to_use():
    """§5AK: the tree is published and runs on other people's hosts. A string that starts with a real home folder
    is wrong on every host but one. Comments and docstrings that quote such a path with `…` are not strings to use."""
    import ast
    bad, root = [], Path(SCRIPT).parents[1]
    for path in sorted((root / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for n in ast.walk(tree):
            if (isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
                    and re.match(r"/(Users|home)/[A-Za-z0-9_.-]+/", n.value)):
                bad.append(f"{path.relative_to(root)}:{n.lineno}: {n.value[:60]}")
    assert not bad, bad


def test_the_agents_hint_is_a_command_the_script_accepts(run):
    """`{REMOTE_SERVE_SCRIPT} <port>` and `{REMOTE_UNSERVE_SCRIPT} <port>` are printed to the owner as they stand."""
    serve, off = shlex.split(REMOTE_SERVE_SCRIPT), shlex.split(REMOTE_UNSERVE_SCRIPT)
    assert serve[0] == off[0] == REMOTE_SCRIPT
    assert run(*serve[1:], "8100")[0] == 0 and _targets(run) == {"8100": ("http://127.0.0.1:8100", False)}
    assert run(*off[1:], "8100")[0] == 0 and _targets(run) == {}


def test_serve_is_one_to_one_tailnet_only_and_quiet(run):
    rc, out, err = run("serve", "8100")
    assert rc == 0 and _targets(run) == {"8100": ("http://127.0.0.1:8100", False)}
    assert run.calls() == ["serve --bg --yes --https=8100 http://127.0.0.1:8100"]
    assert "https://box.example.ts.net:8100/" in out and "remote.sh off 8100" in out
    assert "noise" not in out + err and len(out.splitlines()) == 2
    run("serve", "8101", "9000")
    assert _targets(run)["9000"] == ("http://127.0.0.1:8101", False)


def test_funnel_is_public_on_443_and_only_on_funnel_ports(run):
    rc, out, _ = run("funnel", "8100")
    assert rc == 0 and _targets(run) == {"443": ("http://127.0.0.1:8100", True)}
    assert "PUBLIC: https://box.example.ts.net/ " in out
    n = len(run.calls())
    rc, _, err = run("funnel", "8100", "8080")
    assert rc == 2 and "443, 8443 or 10000" in err and len(run.calls()) == n


def test_the_same_mapping_again_is_nothing_to_do(run):
    run("serve", "8100")
    rc, out, _ = run("serve", "8100")
    assert rc == 0 and "Nothing to do" in out and len(run.calls()) == 1


def test_a_different_mapping_is_not_replaced_without_force(run):
    run("serve", "8100")
    rc, _, err = run("serve", "8101", "8100")
    assert rc == 1 and "--force" in err and _targets(run)["8100"][0].endswith(":8100")
    rc, _, err = run("serve", "-f", "8101", "8100")
    assert rc == 0 and _targets(run)["8100"] == ("http://127.0.0.1:8101", False)


def test_a_tailnet_mapping_never_turns_public_by_itself(run):
    run("serve", "8100", "443")
    rc, _, err = run("funnel", "8100")
    assert rc == 1 and "already mapped (tailnet" in err and _targets(run)["443"][1] is False


def test_serve_over_a_public_mapping_takes_it_off_the_internet_first(run):
    run("funnel", "8100", "8443")
    assert run("serve", "--force", "8100", "8443")[0] == 0
    assert _targets(run)["8443"] == ("http://127.0.0.1:8100", False)
    assert run.calls()[1:] == ["funnel --https=8443 off", "serve --bg --yes --https=8443 http://127.0.0.1:8100"]


def test_a_dry_run_changes_nothing(run):
    run("serve", "8100")
    before, n = run.state(), len(run.calls())
    for args in (("serve", "-n", "8101"), ("funnel", "--dry-run", "8100"), ("off", "-n"), ("off", "-n", "8100"),
                 ("serve", "-n", "-f", "8101", "8100")):
        rc, out, _ = run(*args)
        assert rc == 0 and "Nothing changed" in out, args
    assert run.state() == before and len(run.calls()) == n


def test_off_removes_one_port_or_everything(run):
    run("serve", "8100"); run("serve", "8101"); run("funnel", "8102")
    rc, out, _ = run("off", "8100")
    assert rc == 0 and "Removed" in out and set(_targets(run)) == {"8101", "443"}
    rc, out, _ = run("off")
    assert rc == 0 and _targets(run) == {} and len(out.splitlines()) == 2


def test_off_public_leaves_tailnet_mappings(run):
    run("serve", "8100"); run("serve", "8101", "8443"); run("funnel", "8102")
    rc, out, _ = run("off", "--public", "8443")
    assert rc == 0 and "tailnet-only" in out and "8443" in _targets(run)
    assert run("off", "--public")[0] == 0 and set(_targets(run)) == {"8100", "8443"}
    rc, out, _ = run("off", "--public")
    assert rc == 0 and "Nothing is public" in out


def test_off_with_nothing_there_is_quiet_and_no_error(run):
    for args, said in ((("off",), "Nothing is mapped"), (("off", "8100"), "not mapped")):
        rc, out, err = run(*args)
        assert rc == 0 and said in out and err == ""
    assert run.calls() == []


def test_status_lists_what_is_mapped(run):
    assert "Nothing is mapped" in run("status")[1]
    run("serve", "8100"); run("funnel", "8101")
    lines = run("status")[1].splitlines()
    assert len(lines) == 2 and lines[0].startswith("public") and "https://box.example.ts.net/" in lines[0]
    assert lines[1].startswith("tailnet") and "http://127.0.0.1:8100" in lines[1]


@pytest.mark.parametrize("args", [(), ("serve",), ("serve", "abc"), ("serve", "0"), ("serve", "70000"), ("serve", "1", "2", "3"),
                                  ("bogus",), ("off", "x"), ("off", "1", "2"), ("off", "--force"), ("serve", "--public", "1"),
                                  ("status", "1"), ("serve", "--wat", "1")])
def test_wrong_usage_is_refused_before_tailscale_is_called(run, args):
    rc, out, err = run(*args)
    assert rc == 2 and out == "" and "--help" in err and len(err.splitlines()) == 2
    assert run.state() == {} and run.calls() == []


@pytest.mark.parametrize("args", [("--help",), ("-h",), ("serve", "--help"), ("off", "-h")])
def test_help_goes_to_stdout(run, args):
    rc, out, err = run(*args)
    assert rc == 0 and err == "" and "Usage:" in out and "funnel" in out and "--dry-run" in out


def test_a_failing_tailscale_is_shown_and_is_an_error(run):
    rc, out, err = run("serve", "8100", FAKE_FAIL="1")
    assert rc == 1 and "fake tailscale: refused" in err and "could not make the mapping" in err and out == ""


def test_a_missing_tailscale_is_said(run, tmp_path):
    rc, _, err = run("status", GHOST_TAILSCALE_BIN=str(tmp_path / "absent"), PATH="/usr/bin:/bin")
    if rc == 0:
        pytest.skip("a tailscale is installed at one of the fixed paths")
    assert rc == 1 and "tailscale CLI not found" in err


class _Refuses(BaseHTTPRequestHandler):
    """Answers 401 like the web interface without its key: the scheme must not depend on the answer."""
    def do_GET(self):
        self.send_response(401); self.end_headers()

    def log_message(self, *a):
        pass


@pytest.mark.parametrize("tls", [True, False])
@pytest.mark.parametrize("cmd,port", [("funnel", "443"), ("serve", "8443")])
def test_the_scheme_follows_what_the_local_service_speaks(run, tmp_path, tls, cmd, port):
    """12-22: `funnel 8080` proxied plain http to the HTTPS web interface, which cannot answer it."""
    if not shutil.which("curl") or not shutil.which("openssl"):
        pytest.skip("curl and openssl are needed")
    srv = HTTPServer(("127.0.0.1", 0), _Refuses)
    if tls:
        crt, key = str(tmp_path / "c.pem"), str(tmp_path / "k.pem")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=box",
                        "-keyout", key, "-out", crt], check=True, capture_output=True)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(crt, key)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        local = str(srv.server_port)
        want = f"{'https+insecure' if tls else 'http'}://127.0.0.1:{local}"
        assert run(cmd, local, port)[0] == 0
        assert _targets(run)[port] == (want, cmd == "funnel")
        assert "Nothing to do" in run(cmd, local, port)[1]
    finally:
        srv.shutdown(); srv.server_close()
