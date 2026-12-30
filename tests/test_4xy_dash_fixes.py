"""§4XY — the dashboard review of 12-18: what it found, each as the scenario that went wrong.

Page tests run the real page in Chromium against the made-up agent of test_interface_dash_sessions; the 3D scene is a stub there."""
import asyncio
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("GHOST_API_KEY", "test-ghost-key")
_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src"), str(_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import interface.server as server  # noqa: E402
from interface import webpush_notify  # noqa: E402
import test_interface_dash as D  # noqa: E402
import test_interface_dash_sessions as H  # noqa: E402
from test_interface_dash_sessions import browser, page, _open, _run_steps, _frame, _live_stream  # noqa: E402,F401
from ghost_agent.core.step_preview import previews  # noqa: E402

STATIC = _ROOT / "interface" / "static"


# ───────────────────────── the web server ─────────────────────────

def test_a_dashboard_file_is_never_cached_as_immutable():
    """One forgotten `?v=` bump pinned old code for a year; the classic page's files keep their rule."""
    c = D._client()
    for name in ("ui.js?v=14", "stage.js?v=1", "boot.js?v=3", "live.js"):
        r = c.get("/static/dash/" + name)
        assert r.status_code == 200 and "immutable" not in r.headers["cache-control"], name
        assert "must-revalidate" in r.headers["cache-control"] and r.headers.get("etag"), name
    assert "immutable" in c.get("/static/app.js?v=1").headers["cache-control"]
    assert "immutable" not in c.get("/static/DASH/ui.js?v=14").headers.get("cache-control", "")     # macOS serves this spelling too
    etag = c.get("/static/dash/ui.js?v=14").headers.get("etag")
    again = c.get("/static/dash/ui.js?v=14", headers={"If-None-Match": etag})
    assert again.status_code == 304 and "must-revalidate" in again.headers["cache-control"]
    assert "immutable" not in c.get("/static/app.js").headers["cache-control"]


@D.needs_node
def test_the_service_worker_leaves_the_dashboards_files_to_the_server():
    from helpers import eval_js, extract_js_function
    sw = (STATIC / "sw.js").read_text()
    fn = extract_js_function(sw, "routeFor")
    assert eval_js(fn, "['/', '/static/app.js', '/static/dash/ui.js', '/static/dash/boot.js', '/dash'].map(routeFor)") == ["shell", "static", None, None, "shell"]


@D.needs_node
def test_a_notification_goes_to_a_window_that_shows_its_page():
    from helpers import eval_js, extract_js_function
    fn = extract_js_function((STATIC / "sw.js").read_text(), "pickClient")
    two = "[{id:1, focused:true, url:'https://h/?x=1'}, {id:2, visibilityState:'hidden', url:'https://h/dash'}]"
    assert eval_js(fn, f"pickClient({two}, '/dash').id") == 2
    assert eval_js(fn, f"pickClient({two}, '/').id") == 1
    assert eval_js(fn, f"pickClient({two}).id") == 1                       # no page named: as before
    assert eval_js(fn, "pickClient([{id:1, url:'https://h/'}], '/dash').id") == 1   # none shows it: the window that is open
    only = extract_js_function((STATIC / "sw.js").read_text(), "onlyDash")
    assert eval_js(only, "onlyDash([{url:'https://h/dash?key=k'}, {url:'https://h/dash'}])") is True
    assert eval_js(only, "onlyDash([{url:'https://h/dash'}, {url:'https://h/'}])") is False     # a classic page is open: it decides itself


def test_the_app_installed_from_the_dashboard_opens_the_dashboard():
    c, key = D._client(), server.GHOST_API_KEY
    assert c.get("/manifest.webmanifest", params={"key": key, "page": "dash"}).json()["start_url"].startswith("/dash?key=")
    assert c.get("/manifest.webmanifest", params={"key": key}).json()["start_url"].startswith("/?key=")
    icons = c.get("/manifest.webmanifest", params={"key": key, "page": "dash"}).json()["icons"]
    assert {i["sizes"] for i in icons} >= {"180x180", "512x512"} and not any("?" in i["src"] for i in icons)      # §5AM: an iPhone skips those
    assert all(c.get(i["src"]).headers["content-type"] == "image/png" for i in icons)
    assert c.get("/manifest.webmanifest", params={"key": key, "page": "//evil.example"}).json()["start_url"].startswith("/?key=")
    assert "&page=dash" in c.get("/dash", params={"key": key}).text
    assert "&page=dash" not in c.get("/", params={"key": key}).text


def test_a_device_opens_the_page_that_subscribed_it_last(monkeypatch, tmp_path):
    sent, store = [], {}
    monkeypatch.setattr(webpush_notify, "_load_subs", lambda: dict(store))
    monkeypatch.setattr(webpush_notify, "_load_subs_or_empty", lambda: dict(store))
    monkeypatch.setattr(webpush_notify, "_save_subs", lambda s: (store.clear(), store.update(s)))
    monkeypatch.setattr(webpush_notify, "_push_endpoint_allowed", lambda e: True)
    keys = {"p256dh": "k", "auth": "a"}
    assert webpush_notify.add_subscription({"endpoint": "https://push/dash", "keys": keys}, page="dash")
    assert webpush_notify.add_subscription({"endpoint": "https://push/classic", "keys": keys})
    assert webpush_notify.add_subscription({"endpoint": "https://push/odd", "keys": keys}, page="https://evil.example/")
    assert [s.get("page") for s in store.values()] == ["/dash", None, None]
    monkeypatch.setattr(webpush_notify, "vapid_config", lambda: {"sub": "mailto:x@y"})
    monkeypatch.setattr(webpush_notify, "_vapid_key_object", lambda: object())
    import pywebpush
    monkeypatch.setattr(pywebpush, "webpush", lambda **k: sent.append((k["subscription_info"], json.loads(k["data"])["url"])))
    assert webpush_notify.broadcast("Ghost", "Reply ready", url="/", tag="t") == 3
    assert [u for _, u in sent] == ["/dash", "/", "/"]
    assert all(set(info) == {"endpoint", "keys"} for info, _ in sent)      # the push service is sent nothing new
    sent.clear()
    assert webpush_notify.broadcast("Ghost", "Lab ready", url="/dash?x=1", tag="t") == 3
    assert [u for _, u in sent] == ["/dash?x=1"] * 3                        # a url the caller named is every device's
    # one browser, both pages: a post that names no page keeps the one stored; a named one replaces it (r2)
    dash = {"endpoint": "https://push/dash", "keys": keys}
    assert webpush_notify.add_subscription(dict(dash)) and store["https://push/dash"]["page"] == "/dash"
    assert webpush_notify.add_subscription(dict(dash), page="nonsense") and store["https://push/dash"]["page"] == "/dash"
    assert webpush_notify.add_subscription(dict(dash), page="classic") and "page" not in store["https://push/dash"]
    # the address a push goes to is the one that was checked, never one inside the row
    store["https://push/dash"]["endpoint"] = "https://evil.example/steal"
    sent.clear()
    webpush_notify.broadcast("Ghost", "x", url="/", tag="t")
    assert "https://evil.example/steal" not in [info["endpoint"] for info, _ in sent]


def test_the_agents_own_sentence_reaches_the_page():
    class _E(Exception):
        response = SimpleNamespace(status_code=404, text='{"detail":"File not found"}')
    r = server._upstream_failure("Download proxy error", _E("x"))
    assert r.status_code == 404 and json.loads(r.body) == {"error": "Download proxy error: File not found"}
    assert server._upstream_sentence('{"error":{"message":"down","type":"UpstreamError"}}') == "down"
    assert server._upstream_sentence("plain words") == "plain words"
    assert server._upstream_sentence('[{"loc":["query","offset"]}]') == '[{"loc":["query","offset"]}]'
    # r2: a long error was cut before it was parsed and went out as JSON; a validation error is a list
    class _Long(Exception):
        response = SimpleNamespace(status_code=413, text=json.dumps({"detail": "The file is too large. " + "x" * 900}))
    said = json.loads(server._upstream_failure("Upload proxy error", _Long("x")).body)["error"]
    assert said.startswith("Upload proxy error: The file is too large. x") and "{" not in said and len(said) < 430
    assert server._upstream_sentence(json.dumps({"detail": [{"type": "missing", "loc": ["body", "file"], "msg": "Field required"}]})) == "file: Field required"
    assert server._upstream_sentence('{"detail": {"error": "x is bad"}}') == "x is bad"
    assert server._upstream_sentence('{"ok": false, "message": "no room"}') == "no room"
    assert server._upstream_sentence('{"detail": 5}') == '{"detail": 5}'
    assert server._upstream_sentence("[" * 5000) == "[" * 5000               # too deep to parse: as it is, no error


def test_the_upload_proxy_forwards_only_the_one_word(monkeypatch):
    seen = []

    class _Client:
        async def post(self, url, **k):
            seen.append(k.get("params"))
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": "success", "filename": "a.txt"})
    monkeypatch.setattr(server, "_get_http_client", lambda: _Client())
    c, key = D._client(), {"X-Ghost-Key": server.GHOST_API_KEY}
    for q in ("?on_conflict=rename&session_id=s1", "?on_conflict=Rename", "?on_conflict=replace&session_id=s1", ""):
        assert c.post("/api/upload" + q, files={"file": ("a.txt", b"x")}, headers=key).status_code == 200
    assert seen == [{"session_id": "s1", "on_conflict": "rename"}, {"on_conflict": "rename"}, {"session_id": "s1"}, None]


@D.needs_node
def test_a_click_on_an_alert_is_handed_its_page():
    """The handler itself, not only `pickClient`: it must pass the alert's page on."""
    body = """
const fs = await import('node:fs');
const src = fs.readFileSync(process.env.SW, 'utf8').replace("'__GHOST_SW_BUILD__'", "'t'").replace('__GHOST_SW_PRECACHE__', '[]');
const on = {}, said = [];
const win = (id, url) => ({id, url, focused: false, visibilityState: 'hidden', focus: async () => said.push('focus ' + id), postMessage: m => said.push('post ' + id + ' ' + m.url)});
const self_ = {addEventListener: (n, f) => { on[n] = f; }, location: {origin: 'https://h'}, registration: {}, skipWaiting: () => said.push('skip'),
  clients: {matchAll: async () => globalThis.__wins, openWindow: async u => said.push('open ' + u), claim: async () => {}}};
new Function('self', 'caches', src)(self_, {});
const click = async (url) => { let p; on.notificationclick({notification: {close() {}, data: {url, tag: 't'}}, waitUntil: x => { p = x; }}); await p; };
globalThis.__wins = [win(1, 'https://h/'), win(2, 'https://h/dash')]; await click('/dash');
globalThis.__wins = []; await click('/dash');
globalThis.__wins = [win(3, 'https://h/dash')]; let p; on.message({data: {type: 'DASH_START'}, waitUntil: x => { p = x; }}); await p;
globalThis.__wins = [win(3, 'https://h/dash'), win(4, 'https://h/')]; on.message({data: {type: 'DASH_START'}, waitUntil: x => { p = x; }}); await p;
console.log(JSON.stringify(said));"""
    import os
    import subprocess
    r = subprocess.run([D._node, "--input-type=module", "-e", body], capture_output=True, text=True, timeout=30, env={**os.environ, "SW": str(STATIC / "sw.js")})
    assert r.returncode == 0, r.stderr[:2000]
    out = json.loads(r.stdout)
    assert out == ["focus 2", "post 2 /dash", "open /dash", "skip"]


# ───────────────────────── the agent ─────────────────────────

def _run(coro):
    """In a thread of its own: Playwright's sync API leaves a running loop in this one."""
    import threading
    box = {}

    def go():
        try:
            box["out"] = asyncio.run(coro)
        except BaseException as e:  # noqa: BLE001
            box["err"] = e
    t = threading.Thread(target=go)
    t.start()
    t.join(30)
    if "err" in box:
        raise box["err"]
    return box["out"]


def _fake_request(agent, query=None):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(agent=agent)), query_params=query or {}, headers={})


def _zip():
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("new.txt", "new")
        z.writestr("session.json", json.dumps({"chat_history": []}))
    return b.getvalue()


class _Upload:
    def __init__(self, data, filename="ws.zip"):
        self._d, self.filename, self.content_type = [data], filename, "application/zip"

    async def read(self, n=-1):
        return self._d.pop() if self._d else b""


def test_a_workspace_is_not_loaded_under_a_request_that_is_working(tmp_path):
    """Tab B's load wiped the sandbox tab A's request was building in, and answered success."""
    from ghost_agent.api import routes as R
    from ghost_agent.core.turns import get_turn_registry
    box = tmp_path / "box"
    box.mkdir()
    (box / "work.py").write_text("half a build")
    agent = SimpleNamespace(context=SimpleNamespace(sandbox_dir=box))
    get_turn_registry(agent).register("req-1", preview="build it", session_id="s1")
    r = _run(R.load_workspace(_fake_request(agent), file=_Upload(_zip())))
    assert r.status_code == 409 and "1 request is running" in json.loads(r.body)["error"]
    assert (box / "work.py").read_text() == "half a build" and not (box / "new.txt").exists()
    assert R._turns_in_flight(SimpleNamespace()) == 0                       # nothing running: the load goes ahead
    assert R._turns_in_flight(agent) == 1


def test_an_upload_asked_to_keep_what_is_there_takes_the_next_free_name(tmp_path):
    from ghost_agent.api.routes import _free_upload_name
    assert _free_upload_name(tmp_path, "report.pdf") == "report.pdf"
    (tmp_path / "report.pdf").write_text("the agent's")
    assert _free_upload_name(tmp_path, "report.pdf") == "report-2.pdf"
    (tmp_path / "report-2.pdf").symlink_to(tmp_path / "nowhere")            # a dangling link holds its name too
    assert _free_upload_name(tmp_path, "report.pdf") == "report-3.pdf"
    (tmp_path / "notes").write_text("x")
    assert _free_upload_name(tmp_path, "notes") == "notes-2"


def _ex(cmd, out, code=0):
    return {"tool": "execute", "args": {"command": cmd}, "result": f"EXIT CODE: {code}\nSTDOUT/STDERR:\n{out}", "how": "ok"}


def _shown(call):
    return json.dumps(previews([call]), ensure_ascii=False)


HIDDEN = "Hidden: it looks like settings or credentials"


@pytest.mark.parametrize("cmd, out, secret", [
    ("cat settings.py", "SECRET_KEY = 'django-insecure-abc123xyz'", "django-insecure"),
    ("cat settings.py", 'DB_PASS = "hunter2xx"', "hunter2xx"),
    ("cat app.yml", "api_key: sk-abcdef123456", "sk-abcdef"),
    ("sudo cat /etc/shadow", "root:$6$abcdefgh$ZxcvbnmAsdfghjklQwertyuiop123456:19000:0:", "Zxcvbnm"),
    ("curl -v https://x.example", "> Cookie: session=deadbeefcafebabe1234", "deadbeef"),
    ("curl -v https://x.example", "> Authorization: Bearer abcdefghijkl", "abcdefghijkl"),
    ("kubectl config view --raw", "    client-key-data: LS0tLS1CRUdJTiBSU0EgUFJJVkFURSBLRVk=", "LS0tLS1"),
    # r2: the shapes three rounds of masking let through
    ("cat rclone.conf", "[remote]\ntype = sftp\npass = Zq7vKx9LmP2w", "Zq7vKx9L"),
    ("env", "HOME=/root\nLANG=C\nDB_URL_X=abc123def456\nTERM=xterm", "abc123def"),      # no name says secret: an env dump is hidden whole
    ("cat c.yml", "name: app\napi_key:\n  Zq7vKx9LmP2w", "Zq7vKx9L"),                    # the value stands on the next line
    ("cat values.yaml", "db-pass: Zq7vKx9LmP2w=", "Zq7vKx9L"),
    ("cat .x", "DB_PASSWORD=xK9,mQ2vLp8;Rt5Wz", "mQ2vLp8"),
    ("cat .x", "PASSWORD=xK9mQ 2vLp8Rt5Wz", "2vLp8Rt5Wz"),
    ("cat c.yml", "a: 1\npassword: |\n  Zq7vKx9LmP2w\nb: 2\nc: 3\nd: 4\ne: 5\nf: 6", "Zq7vKx9L"),
    ("cat c.json", '{"auth": {"user": "elena", "value": "Zq7vKx9L"}}', "Zq7vKx9L"),
    ("cat c.json", '{"tokens": ["Zq7vKx9LmP2w"]}', "Zq7vKx9L"),
    ("cat c.xml", "<password>Zq7vKx9L</password>", "Zq7vKx9L"),
    ("curl -sI https://x.example", "X-Session-Id: abcdef123456", "abcdef1234"),
    ("aws s3 presign s3://b/k", "https://s3.example/x?X-Amz-Signature=abcdef123456", "abcdef1234"),
    ("psql -c 'select * from pg_authid'", "SCRAM-SHA-256$4096:abcDEF123==", "abcDEF"),
    ("cat htpasswd.txt.bak", "elena:{SHA}W6ph5Mm5Pz8GgiULbPgzG37mj9g=", "W6ph5Mm5"),
    ("gcloud auth print-access-token", "ya29.a0AfH6SMBx1234567890abcdefghij", "a0AfH6SMB"),
    ("python show.py", "User(name='elena', pass='Zq7vKx9L')", "Zq7vKx9L"),
])
def test_output_that_reads_as_settings_or_credentials_is_not_shown(cmd, out, secret):
    """Not masked value by value any more: the output's rows are one line that says it is hidden."""
    rows = previews([_ex(cmd, out)])[0]["rows"]
    assert secret not in json.dumps(rows) and rows[1:] == [["out", HIDDEN]] and rows[0][0] == "cmd"


@pytest.mark.parametrize("cmd, secret, shown", [
    ("mysql -u root -pS3cretPw -e 'select 1'", "S3cretPw", "$ mysql -u root -p[redacted] -e 'select 1'"),
    ("sshpass -p 'hunter2xx' ssh a@b ls", "hunter2xx", None),
    ("echo 'hunter2xx' | sudo -S ls", "hunter2xx", None),
    ("curl -u bob:hunter2xx https://h.example/x", "hunter2xx", None),
    ("curl --user=bob:hunter2xx https://h.example/x", "hunter2xx", None),
    ("psql postgres://bob:hunter2xx@db.example/app", "hunter2xx", None),
    ("tool --password hunter2xx run", "hunter2xx", None),
    ("docker login -u me -p hunter2hunter2 reg", "hunter2", None),
    ("redis-cli -a hunter2hunter2 ping", "hunter2", None),
    ("htpasswd -b f user hunter2hunter2", "hunter2", None),
    ("openssl rsa -passin pass:Zq7vKx9L -in k", "Zq7vKx9L", None),
    ("zip -P Zq7vKx9L a.zip f", "Zq7vKx9L", None),
    ("7z a -pZq7vKx9L a.7z f", "Zq7vKx9L", None),
    ("ldapsearch -w Zq7vKx9L -b dc=x", "Zq7vKx9L", None),
    ("PGPASSWORD=abcdefgh psql -h db", "abcdefgh", None),
    ("curl -d 'user=elena&pass=Zq7vKx9L' https://x.example", "Zq7vKx9L", "$ curl …"),      # arguments that read as a credential: the first word only
])
def test_a_password_on_a_command_line_is_not_shown_and_the_output_still_is(cmd, secret, shown):
    rows = previews([_ex(cmd, "ok")])[0]["rows"]
    assert secret not in json.dumps(rows) and rows[0][0] == "cmd" and rows[1:] == [["out", "ok"]]
    assert shown is None or rows[0][1] == shown


def test_what_is_not_a_secret_is_still_shown():
    """The cost of hiding is a tile that says nothing: these are every false match the reviews found."""
    for out in (
        "max_tokens = 4096\npassed = 12 tests\nPASS: tests/test_long_name.py\ncommit 3f2a9c1d4e5b6a7f8091a2b3c4d5e6f708192a3b\nauthor = 'bob'",
        'max_tokens=128000 temperature=0.7\n{"key": "theme", "value": "dark"}\n"token_type": "bearer"\nx-request-token-count: 15\ntest_pass_count=12345678',
        'bypass_cache=true1234\nsecret_name = "prod/db"\ntoken_url = "https://x.example/t"\nAUTH_USER_MODEL = "accounts.User"\nauth_method = "scram-sha-256"',
        'password_encryption = scram-sha-256\ncredential_helper = osxkeychain\napi_key_header = "X-API-Key"\nSECRET = settings.SECRET\ntoken_count = count(tokens)',
        "tests/test_auth.py::test_token_refresh PASSED\nself.token = token\nPrimary key: id\nsession: 3 of 5\nprompt tokens: 5123, total tokens: 128000",
        "Author: Jane Doe\nmonkey: 5 bananas\nuse_auth: true\nif password == confirm:\n    return check(password)",
    ):
        rows = previews([_ex("pytest -q", out)])[0]["rows"]
        assert [r[1] for r in rows[1:]] == out.split("\n"), rows
    for cmd in ("python train.py --pass 3", "git log --author=bob", "curl -s https://api.example.org/v1/items | jq .", "ls -la", "mkdir -p a/b"):
        assert previews([_ex(cmd, "ok")])[0]["rows"][0] == ["cmd", "$ " + cmd]


def test_a_huge_or_hostile_argument_does_not_hold_the_event_loop():
    previews([_ex("true", "x")])                                            # the redactor's import is not measured
    t = time.perf_counter()
    out = previews([_ex("x " * 2_500_000, "the output")])
    assert time.perf_counter() - t < 0.25
    assert "the output" not in json.dumps(out)                              # too long to search for a secret's name: not shown
    t = time.perf_counter()
    previews([{"tool": "file_system.edit", "args": {"operation": "edit", "path": "a_secret-" * 160, "old_string": "x.token." * 180,
                                                     "new_string": "pass_" * 300}, "result": "ok", "how": "ok"}])
    assert time.perf_counter() - t < 0.5
    assert previews(5) == [] and previews(None) == []                       # "never raises", also for what is no list


@pytest.mark.parametrize("call, want", [
    # the results are the tools' own (tools/runs.py, tools/labs.py, a collected sandbox job), with their arguments
    ({"tool": "run.logs", "args": {"action": "logs", "name": "web"}, "result": "[run web logs]\na\nb\nc\nd\ne\nf\nServing on 8080"},
     [["cmd", "logs web"], ["out", "c"], ["out", "d"], ["out", "e"], ["out", "f"], ["out", "Serving on 8080"]]),
    ({"tool": "run.collect", "args": {"action": "collect", "name": "bench-1"},
      "result": "[run bench-1 exited exit=0]\nEXIT CODE: 0\n" + "\n".join(f"step {i}" for i in range(80))},
     [["cmd", "collect bench-1"]] + [["out", f"step {i}"] for i in range(75, 80)]),
    ({"tool": "jobs.status", "args": {"action": "status", "job_id": "job-1a2b3c4d"},
      "result": "job-1a2b3c4d: running, 40 s\n(a sandbox command that outran its execute budget; do NOT re-run it)\nUse run(action='collect', name='job-1a2b3c4d') when it ends."},
     [["cmd", "status job-1a2b3c4d"], ["out", "job-1a2b3c4d: running, 40 s"]]),
    ({"tool": "lab.exec", "args": {"action": "exec", "lab_id": "lab_0a1b2c3d", "cmd": "psql -c 'select 1'"},
      "result": "[lab_0a1b2c3d/app exit=0 0.1s]\nEXIT CODE: 0\nSTDOUT:\n?column?\n1"},
     [["cmd", "exec psql -c 'select 1'"], ["out", "?column?"], ["out", "1"]]),
    ({"tool": "lab.exec", "args": {"action": "exec", "lab_id": "lab_0a1b2c3d", "cmd": "cat .env"}, "result": "[lab_0a1b2c3d/app exit=0 0.1s]\nEXIT CODE: 0\nSTDOUT:\nKEY=1"},
     [["cmd", "exec cat .env"], ["out", HIDDEN]]),
    # r2 MAJOR: a collected job's command is only in the result's own first line, never in the arguments
    ({"tool": "jobs.collect", "args": {"action": "collect", "job_id": "job-1a2b3c4d"},
      "result": "--- job-1a2b3c4d: cat ~/.pgpass ---\nEXIT CODE: 0\nSTDOUT/STDERR:\ndb.example:5432:app:elena:Zq7vKx9LmP2wRt5Y\n"},
     [["cmd", "collect job-1a2b3c4d"], ["out", HIDDEN]]),
    ({"tool": "report_pdf", "args": {}, "result": "SUCCESS: PDF report generated (3 page(s), 12.0 KB). x\n\n[📄 Q4 numbers (PDF)](/api/download/report_q4.pdf)"},
     [["Q4 numbers", "PDF, 3 pages"]]),
    ({"tool": "file_system.replace", "args": {"operation": "replace", "path": "a.py", "content": "x = 1", "replace_with": "x = 2"}, "result": "ok"},
     [["cmd", "a.py"], ["del", "x = 1"], ["add", "x = 2"]]),
])
def test_program_output_reports_and_the_older_replace_have_a_preview(call, want):
    assert previews([{**call, "how": "ok"}])[0]["rows"] == want


def test_a_program_that_failed_keeps_what_it_printed():
    """It showed `EXIT CODE: 1` as the reason and nothing the program said (r2)."""
    lab = {"tool": "lab.exec", "args": {"action": "exec", "lab_id": "lab_0a1b2c3d", "cmd": "python app.py"}, "how": "failed",
           "result": "[lab_0a1b2c3d/app exit=1 0.4s]\nEXIT CODE: 1\nSTDERR:\nTraceback (most recent call last):\nModuleNotFoundError: No module named 'flask'"}
    assert previews([lab])[0]["rows"] == [["cmd", "exec python app.py"], ["err", "Traceback (most recent call last):"],
                                          ["err", "ModuleNotFoundError: No module named 'flask'"], ["err", "exit code 1"]]
    refused = {"tool": "lab.exec", "args": {"action": "exec", "cmd": "python app.py"}, "how": "failed", "result": "Error: no lab is open"}
    assert previews([refused])[0]["rows"] == [["cmd", "$ python app.py"], ["err", "Error: no lab is open"]]
    web = {"tool": "execute", "args": {"command": "curl -s https://api.example.org/v1/items | jq ."}, "how": "failed", "result": "Error: refused, network is off"}
    assert previews([web])[0]["rows"] == [["cmd", "$ curl -s https://api.example.org/v1/items | jq ."], ["err", "Error: refused, network is off"]]


def test_a_picture_whose_name_has_spaces_and_a_command_refused_before_it_ran():
    assert previews([{"tool": "image_generation", "args": {}, "result": "![generated image](/api/download/my pic (1).png)", "how": "ok"}]) == [
        {"tool": "image_generation", "kind": "picture", "path": "/api/download/my pic (1).png"}]
    for bad in ("/api/download/../x.png", "/api/download/a.png)](javascript:alert(1)) .png", "/api/download/..\\..\\x.png", "/api/download/shot 1.png?x=1#y.png"):
        assert previews([{"tool": "image_generation", "args": {}, "result": f"![generated image]({bad})", "how": "ok"}]) == [], bad
    assert previews([{"tool": "execute", "args": {"command": "rm -rf /"}, "result": "Error: refused, destructive", "how": "failed"}])[0]["rows"] == [
        ["cmd", "$ rm -rf /"], ["err", "Error: refused, destructive"]]


def test_the_stop_inside_a_call_works_and_is_taken_back():
    """`_late()` never fired in any probe and nothing tested it or its reset (r2)."""
    from ghost_agent.core import step_preview as sp
    sp._until = time.perf_counter() - 10
    try:
        assert sp._late() and sp._redact("ls") == "" and sp._sensitive("ls") and sp._lines("a\nb", "out", 2) == [["out", HIDDEN]]
    finally:
        sp._until = 0.0
    assert previews([_ex("ls", "a")])[0]["rows"] == [["cmd", "$ ls"], ["out", "a"]] and sp._until == 0.0

    def boom(args, res):
        raise RuntimeError("x")
    old = sp._READERS["execute"]
    sp._READERS["execute"] = boom
    try:
        assert previews([_ex("ls", "a")]) == [] and sp._until == 0.0
    finally:
        sp._READERS["execute"] = old


def test_the_tools_still_write_what_the_new_readers_read():
    """The report reader parses text written for the model: the pieces of that sentence, as the tool's code holds them."""
    import ast
    tree = ast.parse((_ROOT / "src" / "ghost_agent" / "tools" / "report_pdf.py").read_text(encoding="utf-8"))
    said = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    for piece in ("SUCCESS: PDF report generated (", " page(s), ", "[📄 ", " (PDF)](/api/download/"):
        assert any(piece in t for t in said), f"report_pdf.py no longer writes {piece!r}: fix _report in core/step_preview.py"


@D.needs_node
def test_the_page_names_itself_when_it_subscribes_and_asks_for_a_new_name_when_it_uploads():
    out = D._js("""
const seen=[]; globalThis.fetch=async(u,o)=>{ seen.push([String(u),typeof o.body==='string'?JSON.parse(o.body):null]); return new Response(JSON.stringify({filename:'a-2.txt'}),{status:200}); };
await api.subscribe({endpoint:'e'}); const name=await api.upload(new Blob(['x']),'a.txt','s1');
console.log(JSON.stringify({seen,name}));""")
    assert out["seen"][0] == ["/api/push/subscribe", {"subscription": {"endpoint": "e"}, "page": "dash"}]
    assert out["seen"][1][0] == "/api/upload?on_conflict=rename&session_id=s1" and out["name"] == "a-2.txt"


# ───────────────────────── live.js under node ─────────────────────────

@D.needs_node
def test_every_registered_tool_has_a_cube():
    """The older test walks the narrator's verbs; a tool with no verb would pass it and light Code Sandbox."""
    import ast
    tree = ast.parse((_ROOT / "src" / "ghost_agent" / "tools" / "registry.py").read_text(encoding="utf-8"))
    names = {k.value for d in ast.walk(tree) if isinstance(d, ast.Dict) for k, v in zip(d.keys, d.values)
             if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Lambda)}
    assert len(names) >= 20, names
    cube = D._js("console.log(JSON.stringify(CUBE))")
    assert names - set(cube) == set(), "a registered tool with no cube: give it one in live.js CUBE"


@D.needs_node
def test_a_tasks_steps_merge_under_their_task_and_replay_changes_nothing():
    out = D._js("""
const frames=[{seq:2,tools:{manage_projects:1},label:'Working on the project',running:true},
 {seq:2,tasks:{done:0,of:2,items:[{id:'t1',title:'Write the parser',state:'now'},{id:'t2',title:'Test it',state:'next'},{title:'no id'}]}},
 {seq:3,in:2,task:'t1',tools:{execute:1},label:'Running a command',running:true},
 {seq:3,in:2,task:'t1',tools:{execute:1},summary:'Ran a command',results:[{tool:'execute',kind:'code',rows:[['cmd','$ ls']]},null,'x']},
 {seq:2,tasks:{done:1,of:2,items:[{id:'t2',title:'Test it',state:'now'}]}},
 {seq:4,in:2,task:'t2',tools:{execute:1},summary:'Ran the tests',failed:1},
 {seq:2,tools:{manage_projects:1},summary:'Worked on the project'}];
const s=[]; for(const f of frames) mergeStep(s,f); const first=JSON.stringify(s);
for(const f of frames) mergeStep(s,f);                                   // read again from the start after a lost connection
const early=[]; mergeStep(early,{seq:9,in:8,task:'t1',tools:{execute:1},summary:'x'}); const e9=early[0], before=taskTitle(early,e9);
mergeStep(early,{seq:8,tools:{manage_projects:1},label:'p'}); mergeStep(early,{seq:8,tasks:{done:0,of:1,items:[{id:'t1',title:'Late list',state:'now'}]}});
console.log(JSON.stringify({same:first===JSON.stringify(s),seqs:s.map(x=>x.seq),titles:s.map(x=>taskTitle(s,x)),list:s[0].tasks,names:s[0].names,
 results:s[1].results.length,failed:s[2].failed,done:s.map(x=>x.done),before,after:taskTitle(early,e9)}));""")
    assert out["same"] is True and out["seqs"] == [2, 3, 4]
    assert out["titles"] == ["", "Write the parser", "Test it"]              # an earlier task keeps its name when the list moves on
    assert out["list"] == {"done": 1, "of": 2, "items": [{"id": "t2", "title": "Test it", "state": "now"}]}
    assert out["names"] == {"t1": "Write the parser", "t2": "Test it"}
    assert out["results"] == 1 and out["failed"] == 1 and out["done"] == [True, True, True]
    assert out["before"] == "" and out["after"] == "Late list"


# ───────────────────────── the page ─────────────────────────

def _text(page, text):
    page.evaluate("t => window.__push('data: ' + JSON.stringify({choices: [{delta: {content: t}}]}) + '\\n\\n')", text)


def _hide(page, hidden):
    page.evaluate("""h => { if (h) Object.defineProperty(document, 'hidden', {value: true, configurable: true}); else delete document.hidden;
        document.dispatchEvent(new Event('visibilitychange')); }""", hidden)


def test_a_step_that_ended_while_the_tab_was_hidden_does_not_leave_its_tile_running(page):
    push = _run_steps(page)
    push(seq=1, tools={"execute": 1}, label="One", running=True)
    page.wait_for_function("window.__boxes['Code Sandbox']?.on")
    _hide(page, True)
    push(seq=1, tools={"execute": 1}, summary="Ran a command", none="off")
    page.wait_for_timeout(200)
    _hide(page, False)
    page.wait_for_function("window.__boxes['Code Sandbox'].on === false")     # before: "Working, 143 s" until the reply


def test_a_hidden_tab_draws_a_long_reply_at_the_pace_of_a_visible_one(page):
    """It drew the whole reply again for every chunk: 3,000 chunks, 2,999 renders, 21 s of work."""
    _live_stream(page)
    page.fill("#ask", "Go")
    page.keyboard.press("Enter")
    page.wait_for_function("!!window.__push")
    _hide(page, True)
    n = page.evaluate("""async () => { let n = 0; const frame = t => 'data: ' + JSON.stringify({choices: [{delta: {content: t}}]}) + '\\n\\n';
      window.__push(frame('first ')); await new Promise(r => setTimeout(r, 80));
      new MutationObserver(() => n++).observe(document.querySelector('.msg.bot .say'), {childList: true});
      for (let i = 0; i < 1500; i++) { window.__push(frame('word' + i + ' ')); if (i % 25 === 0) await new Promise(r => setTimeout(r, 5)); }
      window.__push(frame('the end')); await new Promise(r => setTimeout(r, 1300)); return n; }""")
    assert n < 60, n
    assert page.text_content(".msg.bot .say").strip().endswith("the end")            # and nothing waits for the tab to come back


def test_a_request_a_closed_tab_left_is_not_replayed_into_a_cleared_conversation(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, service_workers="block")
    agent = H.Agent()

    def route(r):
        if r.request.url.endswith("/api/chat/task/t9/state"):
            return r.fulfill(body=json.dumps({"exists": True, "done": True}), content_type="application/json")
        return agent.route(r)
    first = ctx.new_page()
    first.route("**/*", route)
    first.goto("http://localhost/dash")
    first.wait_for_function("window.__ready")
    # a tab closed mid-request left its mark in the shared storage; the conversation was cleared since
    first.evaluate("localStorage.setItem('ghost_dash_session','gone1'); localStorage.setItem('ghost_dash_inflight', JSON.stringify({task:'t9', sid:'gone1', text:'Old question', at:1}))")
    new = ctx.new_page()
    new.route("**/*", route)
    new.goto("http://localhost/dash")
    new.wait_for_function("window.__ready")
    new.wait_for_function("localStorage.getItem('ghost_dash_inflight') === null")
    assert new.text_content("#log") == ""
    ctx.close()


def test_the_page_starts_on_a_plain_http_address(browser):
    """No crypto.randomUUID there: nothing started and the page blamed WebGL."""
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, service_workers="block")
    pg, errors = ctx.new_page(), []
    pg.agent = H.Agent()
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.route("**/*", pg.agent.route)
    pg.goto("http://ghost.test/dash")
    pg.wait_for_function("window.__ready")
    assert pg.evaluate("isSecureContext") is False
    pg.fill("#ask", "Hello")
    pg.keyboard.press("Enter")
    pg.wait_for_function("document.querySelector('#go').title === 'Stop'")
    sid = pg.agent.chats[0]["session_id"]
    assert len(sid) == 36 and sid[14] == "4" and errors == [] and pg.is_hidden("#nogl")
    ctx.close()


def test_the_chat_works_when_the_3d_scene_cannot_start(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, service_workers="block")
    pg = ctx.new_page()
    pg.agent = H.Agent()

    def route(r):
        if "/static/dash/stage.js" in r.request.url:
            return r.fulfill(body="throw new Error('Error creating WebGL context');", content_type="text/javascript")
        return pg.agent.route(r)
    pg.route("**/*", route)
    pg.goto("http://localhost/dash")
    pg.wait_for_function("window.__ready")
    assert "could not start (Error creating WebGL context), so the page runs without it" in pg.text_content("#nogl")
    pg.fill("#ask", "Still there?")
    pg.keyboard.press("Enter")
    pg.wait_for_function("document.querySelector('#go').title === 'Stop'")
    pg.agent.held.fulfill(content_type="text/event-stream", headers={"X-Task-ID": "t1"}, body=(
        _frame(seq=1, tools={"web_search": 1}, label="Searching", running=True) + _frame(seq=1, tools={"web_search": 1}, summary="Searched the web")
        + "data: " + json.dumps({"choices": [{"delta": {"content": "Yes."}}]}) + "\n\ndata: [DONE]\n\n"))
    pg.wait_for_function("document.querySelector('#log').textContent.includes('Yes.')")
    ctx.close()


def test_a_long_conversation_sends_what_the_server_takes(page):
    """The page sent its whole history; past 500 messages every request was refused until a reload."""
    page.agent.sessions["old"] = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(620)]
    _open(page)
    page.click("#slist .open:has-text('Kos')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('m619')")
    page.fill("#ask", "One more")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    sent = page.agent.chats[0]["messages"]
    # the cut starts at a question: an answer with nothing before it is no start of a conversation
    # §5AU (B-2): and it moves 100 messages at a time, not with every message
    assert len(sent) == 321 and sent[-1]["content"] == "One more" and sent[0] == {"role": "user", "content": "m300"}


def _with_task(page, state):
    """The made-up server knows the live request `t1`: its state, and its stream read again."""
    def route(r):
        url = r.request.url
        if url.endswith("/api/chat/task/t1/state"):
            return r.fulfill(body=json.dumps(state), content_type="application/json")
        if "/api/chat/resume/t1" in url:
            return r.fulfill(body="data: " + json.dumps({"choices": [{"delta": {"content": "The long answer."}}]}) + "\n\ndata: [DONE]\n\n", content_type="text/event-stream")
        return page.agent.route(r)
    page.unroute("**/*")
    page.route("**/*", route)


def test_a_running_request_holds_the_page_in_its_conversation(page):
    """Leaving a running conversation was tried in §4XY and removed after its second review (operator, 12-18)."""
    _with_task(page, {"exists": True, "done": False})
    _live_stream(page)
    page.fill("#ask", "A long job")
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    page.wait_for_function("!!sessionStorage.getItem('ghost_dash_inflight')")   # it has its id, and still holds
    assert page.is_disabled("#new")
    _open(page)
    assert page.locator("#slist .open:disabled").count() == 2
    assert "when the current request is finished" in page.text_content("#snote")


def test_a_reply_the_web_server_forgot_is_read_from_the_stored_conversation(page):
    """The web server restarted mid-reply: the page said "The agent no longer has this request" over a stored reply."""
    _with_task(page, {"exists": False})
    _live_stream(page)
    page.fill("#ask", "What is the plan?")
    page.keyboard.press("Enter")
    page.wait_for_function("window.__push && document.querySelector('#go').title === 'Stop'")
    sid = page.evaluate("sessionStorage.getItem('ghost_dash_session')")
    _text(page, "The plan is")
    page.agent.sessions[sid] = [{"role": "user", "content": "What is the plan?"}, {"role": "assistant", "content": "The plan is to ship on Friday."}]
    page.evaluate("window.__end()")                                           # the line drops with no [DONE]
    page.wait_for_function("document.querySelector('#log').textContent.includes('ship on Friday')")
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    assert "no longer has" not in page.text_content("#log") and "cut off" not in page.text_content("#log")
    assert page.locator(".again").count() == 0


def test_one_session_is_found_and_deleted_with_two_clicks(page):
    for i in range(8):
        page.agent.sessions[f"s{i}"] = [{"role": "user", "content": f"Topic {i}"}]
    _open(page)
    assert page.is_visible("#sfind") and page.locator("#slist .open").count() == 10
    page.fill("#sfind", "KOS")
    assert page.locator("#slist .open").count() == 1
    page.fill("#sfind", "zzz")
    assert "No session has that in its title" in page.text_content("#snote")
    page.fill("#sfind", "kos")
    page.locator("#slist li .del").click()
    assert page.agent.deleted == [] and page.text_content("#slist li .del") == "Delete?"
    page.locator("#slist li .del").click()
    page.wait_for_function("document.querySelectorAll('#slist li').length === 0")
    assert page.agent.deleted == ["old"] and "old" not in page.agent.sessions
    page.fill("#sfind", "")
    assert page.locator("#slist .open").count() == 9


def test_deleting_the_open_session_empties_the_page_and_a_failed_delete_says_so(page):
    _open(page)
    page.click("#slist .open:has-text('Haiku')")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    was = page.evaluate("sessionStorage.getItem('ghost_dash_session')")
    _open(page)
    page.agent.stuck = {"new"}
    row = page.locator("#slist li", has_text="Haiku")
    row.locator(".del").click()
    row.locator(".del").click()
    page.wait_for_function("document.querySelector('#snote').textContent.includes('could not be deleted')")
    assert "Snow" in page.text_content("#log")
    page.agent.stuck = set()
    row.locator(".del").click()
    row.locator(".del").click()
    page.wait_for_function("document.querySelector('#log').textContent === ''")
    assert page.evaluate("sessionStorage.getItem('ghost_dash_session')") != was and page.agent.deleted == ["new", "new"]


def test_the_page_says_which_model_answers_and_when_the_agent_is_away(page):
    page.agent.health = {"model_profile": {"name": "heretic", "server_model": "heretic-v3.gguf"}, "foreground_requests": 0, "uptime_s": 7200}
    page.reload()
    page.wait_for_function("window.__ready")
    page.wait_for_function("document.querySelector('#state').textContent === 'heretic-v3'")
    assert page.get_attribute("#state", "class") == "ok" and "Up 2 h" in page.get_attribute("#state", "title")
    down = {"on": True}

    def route(r):
        if r.request.url.endswith("/api/health") and down["on"]:
            return r.fulfill(status=502, body=json.dumps({"error": "All connection attempts failed"}), content_type="application/json")
        return page.agent.route(r)
    page.unroute("**/*")
    page.route("**/*", route)
    _hide(page, False)                                                         # coming back to the page asks at once
    page.wait_for_timeout(300)
    assert page.text_content("#state") == "heretic-v3"                        # one missed answer is not "offline"
    page.wait_for_function("document.querySelector('#state').textContent === 'Agent offline'", timeout=12000)
    assert page.get_attribute("#state", "class") == "off" and "does not answer" in page.text_content("#note")
    down["on"] = False
    page.wait_for_function("document.querySelector('#state').textContent === 'heretic-v3'", timeout=12000)


def test_the_one_command_is_named_when_a_slash_is_typed(page):
    page.fill("#ask", "/cl")
    page.wait_for_function("document.querySelector('#note').textContent.includes('/clear empties this conversation')")
    page.fill("#ask", "hello")
    page.wait_for_function("document.querySelector('#note').textContent === ''")


def test_an_upload_keeps_a_file_that_is_already_there(page):
    urls = []
    page.on("request", lambda r: urls.append(r.url) if "/api/upload" in r.url else None)
    page.set_input_files("#pick", {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"hi"})
    page.fill("#ask", "Read it")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#go').title === 'Stop'")
    assert len(urls) == 1 and "on_conflict=rename" in urls[0] and "session_id=" in urls[0]


# ───────────────────────── after the independent review (r1): what the tests above did not hold ─────────────────────────

def test_the_upload_route_itself_keeps_the_file_only_when_asked(tmp_path, monkeypatch):
    from ghost_agent.api import routes as R
    from ghost_agent.tools import file_system as FS
    box = tmp_path / "box"
    box.mkdir()
    (box / "report.txt").write_text("the agent's")
    agent = SimpleNamespace(context=SimpleNamespace(sandbox_dir=box, project_store=None))
    monkeypatch.setattr(FS, "project_scoped_sandbox", lambda ctx, explicit_project_id=None: (box, None))
    out = _run(R.upload_file(_fake_request(agent, {"on_conflict": "rename"}), file=_Upload(b"mine", "report.txt")))
    assert out["filename"] == "report-2.txt" and (box / "report.txt").read_text() == "the agent's" and (box / "report-2.txt").read_text() == "mine"
    out = _run(R.upload_file(_fake_request(agent, {"on_conflict": "overwrite"}), file=_Upload(b"mine", "report.txt")))
    assert out["filename"] == "report.txt" and (box / "report.txt").read_text() == "mine"      # any other word: replace, as before


def test_the_subscribe_route_passes_the_page_on(monkeypatch):
    got = []
    monkeypatch.setattr(webpush_notify, "add_subscription", lambda sub, page=None: got.append(page) or True)
    monkeypatch.setattr(webpush_notify, "subscription_count", lambda: 1)
    c, key = D._client(), {"X-Ghost-Key": server.GHOST_API_KEY}
    sub = {"endpoint": "https://push/x", "keys": {"p256dh": "k", "auth": "a"}}
    assert c.post("/api/push/subscribe", json={"subscription": sub, "page": "dash"}, headers=key).status_code == 200
    assert c.post("/api/push/subscribe", json={"subscription": sub}, headers=key).status_code == 200
    # the classic page names none: the page that posted is read from where the request came from
    assert c.post("/api/push/subscribe", json={"subscription": sub}, headers={**key, "Referer": "https://h/?key=k"}).status_code == 200
    assert c.post("/api/push/subscribe", json={"subscription": sub}, headers={**key, "Referer": "https://h/dash"}).status_code == 200
    assert c.post("/api/push/subscribe", json={"subscription": sub, "page": 7}, headers={**key, "Referer": "https://h/other"}).status_code == 200
    assert got == ["dash", None, "classic", "dash", None]


def test_no_pattern_of_the_dashboard_is_slow_on_its_own_alphabet():
    """One header pattern took 190 ms on a 1,500-character line of `x-key-`: each pattern is timed alone on text built from what it reads."""
    from ghost_agent.core import step_preview as sp
    units = ["a-", "x-key-", "a_secret-", "x.token.", "pass_", "A", "a:", "token: ", "--pass ", "mysql -p", "$6$a", "docker login ", "key-data: ",
             "x-", "://a:", "-u a:", "echo a ", '"pass": "', "'a' ", "= ", "redis-cli ", "htpasswd -b ", "htpasswd -" + "b" * 1490, "7z -p", "zip -P ",
             "A=1\n", "password: |\n", "auth", "bearer ", "{SHA}", "?sig="]
    worst = 0.0
    for u in units:
        text = (u * 2000)[: sp.CHUNK_CHARS]
        for pat, to in sp._EXTRA:
            t = time.perf_counter()
            pat.sub(to, text)
            worst = max(worst, time.perf_counter() - t)
    assert worst < 0.02, worst
    for u in units:                                     # and the question asked of a whole output
        t = time.perf_counter()
        sp._sensitive((u * 20000)[: 2 * sp.READ_CHARS])
        assert time.perf_counter() - t < 0.03, u


def test_a_failure_the_owner_saw_is_acknowledged_and_one_they_did_not_see_is_not(page):
    acks = []
    page.on("request", lambda r: acks.append(r.url) if "/api/chat/ack/" in r.url else None)
    for hidden in (False, True):
        page.fill("#ask", "Go")
        page.keyboard.press("Enter")
        page.wait_for_function("document.querySelector('#go').title === 'Stop'")
        if hidden:
            _hide(page, True)
        page.agent.held.fulfill(content_type="text/event-stream", headers={"X-Task-ID": "t1"},
                                body="data: " + json.dumps({"error": {"message": "the model is down"}}) + "\n\ndata: [DONE]\n\n")
        page.wait_for_function("document.querySelector('#go').title !== 'Stop'")
        page.wait_for_timeout(200)
        assert len(acks) == 1, (hidden, acks)                                 # seen on the screen: no alert later; not seen: the alert comes
        _hide(page, False)


def test_escape_throws_a_recording_away(page):
    page.evaluate("""() => { const t = {stop() {}};
      navigator.mediaDevices.getUserMedia = async () => ({getTracks: () => [t]});
      window.MediaRecorder = class { constructor() { this.mimeType = 'audio/webm'; window.__rec = this; } static isTypeSupported() { return true; }
        start() {} stop() { this.ondataavailable({data: new Blob(['x'])}); this.onstop(); } };
      const A = AudioContext.prototype; A.createMediaStreamSource = () => ({connect() {}, disconnect() {}}); }""")
    heard = []
    page.on("request", lambda r: heard.append(r.url) if "/api/stt" in r.url else None)
    page.hover("#mic")
    page.mouse.down()                                                    # held down: one recording (a click opens a conversation)
    page.wait_for_function("document.querySelector('#mic').getAttribute('aria-pressed') === 'true'")
    assert "Esc to discard" in page.text_content("#note")
    page.keyboard.press("Escape")
    page.wait_for_function("document.querySelector('#note').textContent.includes('discarded')")
    assert heard == [] and page.agent.chats == [] and page.get_attribute("#mic", "aria-pressed") == "false"


# ───────────────────────── after the second review (r2): the agent's routes ─────────────────────────

def test_a_request_that_starts_while_the_archive_is_read_stops_the_load(tmp_path, monkeypatch):
    """The refusal was asked once, before the upload was read: a request that began during the read lost its files."""
    from ghost_agent.api import routes as R
    from ghost_agent.core.turns import get_turn_registry
    box = tmp_path / "box"
    box.mkdir()
    (box / "work.py").write_text("half a build")
    agent = SimpleNamespace(context=SimpleNamespace(sandbox_dir=box))

    class _Slow(_Upload):
        async def read(self, n=-1):
            if self._d:
                get_turn_registry(agent).register("req-late", preview="build it", session_id="s1")
            return await super().read(n)

    async def go():
        agent.agent_semaphore = asyncio.Semaphore(1)
        return await R.load_workspace(_fake_request(agent), file=_Slow(_zip())), agent.agent_semaphore.locked()
    r, held = _run(go())
    assert r.status_code == 409 and "1 request is running" in json.loads(r.body)["error"] and not held
    assert (box / "work.py").read_text() == "half a build" and not (box / "new.txt").exists()


def test_a_load_holds_the_turn_lock_until_the_files_are_back(tmp_path, monkeypatch):
    from ghost_agent.api import routes as R
    box = tmp_path / "box"
    box.mkdir()
    (box / "old.txt").write_text("old")
    agent = SimpleNamespace(context=SimpleNamespace(sandbox_dir=box))
    seen = []

    def wipe(root, item):
        seen.append(agent.agent_semaphore.locked())
        raise RuntimeError("the wipe broke")                           # the lock is given back after a load that broke, too
    monkeypatch.setattr(R, "_wipe_item", wipe)

    async def go():
        agent.agent_semaphore = sem = asyncio.Semaphore(1)
        try:
            await R.load_workspace(_fake_request(agent), file=_Upload(_zip()))
        except Exception:  # noqa: BLE001
            pass
        free = not sem.locked()
        await sem.acquire()                                            # background work holds it: no turn is registered
        busy = await R.load_workspace(_fake_request(agent), file=_Upload(_zip()))
        return free, busy
    free, busy = _run(go())
    assert seen == [True] and free
    assert busy.status_code == 409 and "working in the background" in json.loads(busy.body)["error"]
    assert (box / "old.txt").read_text() == "old"


def test_two_uploads_of_one_name_at_once_are_both_kept(tmp_path, monkeypatch):
    from ghost_agent.api import routes as R
    from ghost_agent.tools import file_system as FS
    box = tmp_path / "box"
    box.mkdir()
    (box / "report.txt").write_text("the agent's")
    agent = SimpleNamespace(context=SimpleNamespace(sandbox_dir=box, project_store=None))
    monkeypatch.setattr(FS, "project_scoped_sandbox", lambda ctx, explicit_project_id=None: (box, None))

    class _Slow(_Upload):
        async def read(self, n=-1):
            await asyncio.sleep(0.05)                                  # both are being read when the first one is named
            return await super().read(n)

    async def go():
        R._UPLOAD_NAME_LOCK = asyncio.Lock()
        return await asyncio.gather(*(R.upload_file(_fake_request(agent, {"on_conflict": "rename"}), file=_Slow(body, "report.txt"))
                                      for body in (b"one", b"two")))
    names = sorted(o["filename"] for o in _run(go()))
    assert names == ["report-2.txt", "report-3.txt"]
    assert {(box / n).read_text() for n in names} == {"one", "two"} and (box / "report.txt").read_text() == "the agent's"


def test_an_upload_with_no_free_name_is_refused_and_an_archive_keeps_its_ending(tmp_path):
    from fastapi import HTTPException
    from ghost_agent.api.routes import _free_upload_name
    (tmp_path / "a.tar.gz").write_text("x")
    assert _free_upload_name(tmp_path, "a.tar.gz") == "a-2.tar.gz"
    (tmp_path / ".env").write_text("x")
    assert _free_upload_name(tmp_path, ".env") == ".env-2"
    for n in range(1, 1000):
        (tmp_path / ("full.txt" if n == 1 else f"full-{n}.txt")).write_text("x")
    with pytest.raises(HTTPException) as e:                             # it gave the name back, and the upload replaced the file
        _free_upload_name(tmp_path, "full.txt")
    assert e.value.status_code == 409 and (tmp_path / "full.txt").read_text() == "x"


def test_a_members_upload_keeps_its_own_naming_whatever_is_asked(tmp_path, monkeypatch):
    from ghost_agent.api import routes as R
    from ghost_agent.tools import file_system as FS
    box = tmp_path / "box"
    box.mkdir()
    (box / "report.txt").write_text("the owner's")
    noted = []
    agent = SimpleNamespace(context=SimpleNamespace(sandbox_dir=box, project_store=None), _note_member_files=lambda names, member=None: noted.append(names))
    monkeypatch.setattr(FS, "project_scoped_sandbox", lambda ctx, explicit_project_id=None: (box, None))
    monkeypatch.setattr(R, "parse_requester_role", lambda v: "member")
    monkeypatch.setattr(R, "_member_id_of", lambda request: "m1")
    out = _run(R.upload_file(_fake_request(agent, {"on_conflict": "rename"}), file=_Upload(b"mine", "report.txt")))
    assert out["filename"].startswith("mu_") and out["filename"].endswith("_report.txt") and noted == [{out["filename"]}]
    assert (box / "report.txt").read_text() == "the owner's"
