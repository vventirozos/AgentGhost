"""§5BK — the labs as the agent and the owner use them (PROJECT_JOURNAL.md §5BK).

A small stateful labs host stands behind the real `lab` / `run` tools: it keeps the files of the app, serves the version
that was last DEPLOYED, and can be told to fail. Names and addresses are invented."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.core import request_scope as RS
from ghost_agent.memory.lab_inventory import inventory_for
from ghost_agent.memory.run_registry import registry_for
from ghost_agent.tools import labs as L
from ghost_agent.tools import runs as R
from ghost_agent.tools.outcome import OutcomeStatus as S

ROOT = Path(__file__).resolve().parents[1]
PID, LAB = "c0000000a1b2", "lab_0000c001"
URL = f"/v1/labs/{LAB}"


class Host:
    """One lab. ``files`` = what lies on the member, ``live`` = what the running app loaded at its last start."""

    def __init__(self):
        self.calls, self.files, self.live = [], {}, {}
        self.lab = {"lab_id": LAB, "owner": f"project:{PID}", "origin": "owner", "lifetime": "kept", "lineage": PID,
                    "template": "python-app", "state": "ready",
                    "members": [{"name": "app", "status": "running", "ports": [{"container": 8080, "url": "https://l.example:1/"}]}],
                    "app": {"name": "shop", "lineage": PID, "member": "app", "workdir": "/app", "port": 8080, "state": "up",
                            "cmd": "python3 app.py", "mounted": True, "url": "https://labs.example:20001/", "secrets": []}}
        self.override, self.crash, self.build, self.features = {}, False, None, ["put_into_folder"]

    def sent(self, tail, method=None):
        return [c for c in self.calls if c.path.endswith(tail) and method in (None, c.method)]

    async def __call__(self, context, method, path, *, origin, json_body=None, params=None, timeout=30.0):
        self.calls.append(SimpleNamespace(method=method, path=path, json=json_body, origin=origin, params=params))
        ans = self.override.get((method, path))
        if isinstance(ans, Exception):
            raise ans
        if ans is not None:
            return ans
        if path == "/v1/health":
            return 200, {"host_id": "h1", "features": self.features}
        if path == "/v1/labs" and method == "GET":
            return 200, {"labs": [self.lab] if (params or {}).get("owner") in (None, self.lab["owner"]) else []}
        if path == URL and method == "GET":
            return 200, json.loads(json.dumps(self.lab))
        if path == f"{URL}/files" and method == "PUT":
            p = json_body["path"] + (json_body["name"] if json_body["path"].endswith("/") else "")
            self.files[p] = base64.b64decode(json_body["content_b64"])
            return 200, {"path": p, "bytes": len(self.files[p]), **({"published": False} if p.startswith("/app/") else {})}
        if path in (f"{URL}/deploy", f"{URL}/tree"):
            with tarfile.open(fileobj=io.BytesIO(base64.b64decode(json_body["archive_b64"]))) as t:
                new = {f"/app/{m.name}": t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
            if path.endswith("/tree"):
                self.files.update(new)
                return 200, {"entries": len(new), "bytes": 1}
            if self.crash:
                return 200, {"app": self.lab["app"], "rolled_back": "the app process is not running", "probe": {"ok": True}}
            self.files = {k: v for k, v in self.files.items() if not k.startswith("/app/")} | new | (self.build or {})
            self.live = dict(self.files)
            return 200, {"app": self.lab["app"], "probe": {"ok": True}}
        if path == f"{URL}/exec":
            m = re.search(r"sha256sum < (\S+);", json_body["cmd"])
            if m:
                f = self.files.get(m.group(1).strip("'"))
                return 200, {"exit_code": 0, "stdout": (hashlib.sha256(f).hexdigest() + "  -\n") if f is not None else "missing\n"}
            return 200, {"exit_code": 0, "stdout": "", "stderr": "", "duration_s": 0.1}
        return 404, {"error": "unknown", "message": f"{method} {path}"}


@pytest.fixture
def host(monkeypatch):
    h = Host()
    monkeypatch.setattr(L, "_call", h)
    monkeypatch.setattr(L, "_time_left_s", lambda: None)
    monkeypatch.setattr(L, "_KEPT_LAB_SEEN", {})
    monkeypatch.setattr(L, "_SHIPPED", {}, raising=False)
    return h


class Store:
    """The projects this agent has."""
    def get_project(self, pid):
        return {"id": pid, "title": "Shop", "metadata": {}, "status": "ACTIVE"} if pid == PID else None


@pytest.fixture
def make(tmp_path):
    toks = []

    def _ctx(pid=PID, conv="conv1", origin="owner"):
        (tmp_path / "k").write_text("k" * 64)
        for d in ("sandbox", "memory"):
            (tmp_path / d).mkdir(exist_ok=True)
        c = SimpleNamespace(args=SimpleNamespace(labs_host="127.0.0.1:8700", labs_key_file=str(tmp_path / "k")),
                            sandbox_dir=tmp_path / "sandbox", memory_dir=tmp_path / "memory", tor_proxy=None,
                            current_project_id=pid, conversation_key=conv, sandbox_manager=None, project_store=Store())
        toks.append(RS.install(RS.RequestScope(conversation_key=conv, project_id=pid, origin=origin, context=c)))
        return c
    yield _ctx
    for t in reversed(toks):
        RS.reset(t)


@pytest.fixture
def ctx(make):
    c = make()
    site = c.sandbox_dir / "projects" / PID / "site"
    site.mkdir(parents=True)
    (site / "app.py").write_text("v1")
    (site / "part.py").write_text("p1")
    c.site = site
    return c


async def _lab(c, **kw):
    return await L.tool_lab(c, **{"lab_id": LAB, **kw})


async def _put(c, src, path, **kw):
    return await _lab(c, action="put", member="app", sandbox_path=src, path=path, **kw)


async def _deployed(c, host, **params):
    out = await _lab(c, action="deploy", params={"folder": "site", **params})
    assert out.status is S.OK, str(out)
    host.calls.clear()


# ------------------------------------------------------------------ a change to a kept app is a deploy

async def test_a_put_into_a_kept_apps_code_is_a_deploy_of_its_folder(ctx, host):
    """Fails where the changed file is only written beside the running process, and the answer (or the record) says
    live: the app then goes on serving the old version, and the next deploy removes the file."""
    await _deployed(ctx, host)
    (ctx.site / "app.py").write_text("v2")
    out = await _put(ctx, "site/app.py", "/app/app.py")
    assert out.status is S.OK, str(out)
    assert host.live["/app/app.py"] == b"v2" and host.live["/app/part.py"] == b"p1"
    assert not host.sent("/files") and len(host.sent("/deploy")) == 1
    assert "shipped the whole folder" in out


async def test_two_changes_in_a_row_are_one_deploy_when_the_first_shipped_both(ctx, host):
    """Fails where the second put of a batch restarts the app again for a change that is already live."""
    await _deployed(ctx, host)
    (ctx.site / "app.py").write_text("v2")
    (ctx.site / "part.py").write_text("p2")
    await _put(ctx, "site/app.py", "/app/app.py")
    second = await _put(ctx, "site/part.py", "/app/part.py")
    assert host.live["/app/part.py"] == b"p2" and len(host.sent("/deploy")) == 1
    assert second.status is S.OK and "ALREADY LIVE" in second and second.world_changed is False


@pytest.mark.parametrize("why", ["changed", "not_there", "down"])
async def test_already_live_is_said_only_when_it_is(ctx, host, why):
    """Fails where the second put says "already live" although the folder changed after the first, the file on the app
    is another one, or the app is not up."""
    await _deployed(ctx, host)
    if why == "changed":
        (ctx.site / "part.py").write_text("p3")
    elif why == "not_there":
        host.files["/app/app.py"] = b"edited on the machine"
    else:
        host.lab["app"]["state"] = "crashloop"
    out = await _put(ctx, "site/app.py", "/app/app.py")
    assert "ALREADY LIVE" not in out and len(host.sent("/deploy")) == 1


async def test_a_new_file_from_elsewhere_is_copied_into_the_folder_first(ctx, host):
    """Fails where the deploy ships a folder without the change, or the change is lost at the next deploy because the
    folder never got it."""
    await _deployed(ctx, host)
    (ctx.site.parent / "extra.py").write_text("new")
    out = await _put(ctx, "extra.py", "/app/lib/extra.py")
    assert out.status is S.OK and host.live["/app/lib/extra.py"] == b"new"
    assert (ctx.site / "lib" / "extra.py").read_text() == "new" and "was copied to" in out


async def test_another_version_in_the_folder_is_never_overwritten(ctx, host):
    """Fails where a put of a stray copy replaces the owner's file in the project, or ships the old one and says OK."""
    await _deployed(ctx, host)
    (ctx.site.parent / "app.py").write_text("stray")
    out = await _put(ctx, "app.py", "/app/app.py")
    assert out.status is S.REJECTED and out.reason_code == "lab_not_published" and out.world_changed is False
    assert (ctx.site / "app.py").read_text() == "v1" and not host.sent("/deploy") and not host.sent("/files")
    assert "NOTHING was sent" in out and '`lab deploy lab_id=lab_0000c001 params={"folder": "site"}`' in out


@pytest.mark.parametrize("src,path,folder", [("site/app.py", "/app/app.py", "site"), ("site", "/app", "site"),
                                             ("site/lib/x.py", "/app/lib/x.py", "site"), ("loose.py", "/app/lib/y.py", ".")])
async def test_with_no_deploy_on_record_the_one_call_is_named(ctx, host, src, path, folder):
    """Fails where the folder of the app is guessed and shipped (a scratch folder would replace the whole app), or the
    model is not told the call that publishes."""
    (ctx.site / "lib").mkdir()
    (ctx.site / "lib" / "x.py").write_text("x")
    (ctx.site.parent / "loose.py").write_text("x")
    out = await _put(ctx, src, path)
    assert out.reason_code == "lab_not_published" and not host.sent("/deploy")
    assert f'params={{"folder": "{folder}"}}`' in out, str(out)


async def test_a_failed_deploy_of_a_put_says_the_change_is_not_live(ctx, host):
    """Fails where the version did not come up and the answer still reads as done."""
    await _deployed(ctx, host)
    host.crash = True
    (ctx.site / "app.py").write_text("broken")
    out = await _put(ctx, "site/app.py", "/app/app.py")
    assert out.status is S.FAILED and str(out).startswith("LAB ERROR (rolled_back)") and "NOT live" in out
    assert host.live["/app/app.py"] == b"v1" and "previous version serves again" in out
    # and the next put does not take the failed archive for the live one
    host.crash = False
    out = await _put(ctx, "site/app.py", "/app/app.py")
    assert out.status is S.OK and host.live["/app/app.py"] == b"broken"


async def test_after_a_deploy_with_no_answer_nothing_counts_as_live(ctx, host):
    """Fails where a deploy whose end is unknown leaves the older one on record: with the folder put back, a put then
    answers "already live" while another version may serve."""
    await _deployed(ctx, host)
    (ctx.site / "part.py").write_text("p2")
    host.override[("POST", f"{URL}/deploy")] = L.LabsNoAnswer("timeout")
    assert (await _put(ctx, "site/part.py", "/app/part.py")).status is not S.OK
    host.override.clear()
    (ctx.site / "part.py").write_text("p1")
    out = await _put(ctx, "site/app.py", "/app/app.py")
    assert "ALREADY LIVE" not in out and out.status is S.OK


async def test_a_file_the_build_writes_again_is_not_called_live(ctx, host):
    """Fails where the build replaced the sent file and the answer is OK."""
    await _deployed(ctx, host)
    (ctx.site / "bundle.js").write_text("mine")
    host.build = {"/app/bundle.js": b"built"}
    out = await _put(ctx, "site/bundle.js", "/app/bundle.js")
    assert out.status is S.PARTIAL and "is not the file you sent" in out


@pytest.mark.parametrize("name,want", [(".env", "a deploy never ships .env"), ("prod.env", "params.secrets"),
                                       (".htaccess", "`!.htaccess` in .deployignore")])
async def test_a_file_no_deploy_ships_is_sent_nowhere_and_told_where_it_belongs(ctx, host, name, want):
    """Fails where the app is redeployed without the file and the answer is OK."""
    await _deployed(ctx, host)
    (ctx.site / name).write_text("X=1")
    out = await _put(ctx, f"site/{name}", f"/app/{name}")
    assert out.reason_code == "lab_not_published" and want in out and f"/data/{name}" in out and not host.sent("/deploy")


async def test_the_subfolder_and_the_options_of_the_last_deploy_are_repeated(ctx, host):
    """Fails where a put into a site shipped from dist/ ships the sources, or drops its dotfiles option."""
    (ctx.site / "dist").mkdir()
    (ctx.site / "dist" / "index.html").write_text("one")
    (ctx.site / "dist" / ".nojekyll").write_text("")
    await _deployed(ctx, host, subdir="dist", dotfiles=True, build="none")
    (ctx.site / "dist" / "index.html").write_text("two")
    out = await _put(ctx, "site/dist/index.html", "/app/index.html")
    assert out.status is S.OK, str(out)
    assert set(host.live) == {"/app/index.html", "/app/.nojekyll"} and host.live["/app/index.html"] == b"two"
    assert host.sent("/deploy")[0].json["requirements"]["build"] == "none"


async def test_a_folder_put_ships_the_same_folder_and_no_other(ctx, host):
    """Fails where `lab put` of another folder into /app replaces the app by it, or merges it into the sources."""
    await _deployed(ctx, host)
    other = ctx.site.parent / "build"
    other.mkdir()
    (other / "app.py").write_text("built")
    out = await _put(ctx, "build", "/app")
    assert out.reason_code == "lab_not_published" and '{"folder": "build"}' in out and not host.sent("/deploy")
    (ctx.site / "part.py").write_text("p2")
    assert (await _put(ctx, "site", "/app")).status is S.OK and host.live["/app/part.py"] == b"p2"


async def test_from_another_project_nothing_is_sent(ctx, host, make):
    """Fails where a put from another project's turn ships a folder that is not the app's."""
    await _deployed(ctx, host)
    c = make(pid="d0000000a1b2")
    (c.sandbox_dir / "projects" / "d0000000a1b2").mkdir(parents=True)
    (c.sandbox_dir / "projects" / "d0000000a1b2" / "app.py").write_text("other")
    out = await _put(c, "app.py", "/app/app.py")
    assert out.reason_code == "lab_not_published" and "Switch to its project" in out and not host.sent("/deploy")


@pytest.mark.parametrize("path,member", [("/data/x.py", "app"), ("/etc/x.py", "app"), ("/app/x.py", "db")])
async def test_a_put_that_is_not_the_apps_code_stays_a_put(ctx, host, path, member):
    """Fails where a file for the data volume, or for another member, redeploys the app."""
    await _deployed(ctx, host)
    out = await _lab(ctx, action="put", member=member, sandbox_path="site/app.py", path=path)
    assert out.status is S.OK and host.sent("/files") and not host.sent("/deploy")


async def test_a_kept_database_takes_a_file_as_before(ctx, host):
    """Fails where `lab put schema.sql` to a kept PostgreSQL is refused for want of a deploy it can never have."""
    host.lab.update(template="pg-single")
    out = await _put(ctx, "site/app.py", "/app/schema.sql")
    assert out.status is S.OK and host.sent("/files")


async def test_the_hosts_published_false_is_passed_on_and_its_path_is_reported(ctx, host, monkeypatch):
    """Fails where the host says the file went into an app's code (through a link, say) and the answer is a plain OK, or
    where the model is told the path it asked for and not the path the file has."""
    monkeypatch.setattr(L, "_is_app_code", lambda *a: False)
    out = await _put(ctx, "site/app.py", "/app/sub/")
    assert "→ /app/sub/app.py" in out and "NOT PUBLISHED" in out
    assert host.sent("/files")[0].json["name"] == "app.py"
    out = await _put(ctx, "site/app.py", "/srv/x.py")
    assert "NOT PUBLISHED" not in out


async def test_an_older_host_never_gets_a_folder_as_the_path_of_a_file(ctx, host):
    """Fails where a host without `put_into_folder` gets `path=/srv/` and deletes the folder."""
    host.features = []
    out = await _put(ctx, "site/app.py", "/srv/")
    assert out.status is S.REJECTED and "path=/srv/app.py" in out and not host.sent("/files")
    assert (await _put(ctx, "site/app.py", "/srv/app.py")).status is S.OK


@pytest.mark.parametrize("ans", [L.LabsNoAnswer("timeout"), (500, {"error": "internal", "message": "x"})])
async def test_nothing_is_sent_when_the_host_cannot_say_what_the_lab_is(ctx, host, ans):
    """Fails where a file goes into a production app's code because the lookup did not answer."""
    host.override[("GET", URL)] = ans
    out = await _put(ctx, "site/app.py", "/app/app.py")
    assert out.status is not S.OK and not host.sent("/files") and not host.sent("/deploy")


async def test_a_lab_that_is_gone_takes_its_deploy_folder_with_it(ctx, host):
    """Fails where a record of a destroyed lab stays."""
    await _deployed(ctx, host)
    inv = inventory_for(ctx)
    assert inv.deploy_spec(LAB) == {"folder": f"projects/{PID}/site", "params": {}}
    inv.record_destroy(LAB, by="x")
    assert inv.deploy_spec(LAB) is None


# ------------------------------------------------------------------ which folder the app runs

def _v2(ctx):
    d = ctx.site.parent / "v2"
    d.mkdir()
    (d / "app.py").write_text("V2")
    (d / "part.py").write_text("P2")
    return d


@pytest.mark.parametrize("end", ["lost", "internal"])
async def test_after_a_deploy_from_a_new_folder_with_an_unknown_end_no_old_version_is_shipped(ctx, host, end):
    """Fails where the older folder stays on record when the deploy of another one got no clear answer: the next put then
    replaces the new version by the old one and answers OK."""
    await _deployed(ctx, host)
    d = _v2(ctx)
    host.override[("POST", f"{URL}/deploy")] = (L.LabsNoAnswer("timeout") if end == "lost" else
                                                (500, {"error": "internal", "message": "seed and link x failed"}))
    assert (await _lab(ctx, action="deploy", params={"folder": "v2"})).status is not S.OK
    host.override.clear()
    host.calls.clear()
    (d / "new.py").write_text("1")
    out = await _put(ctx, "v2/new.py", "/app/new.py")
    assert out.reason_code == "lab_not_published" and '{"folder": "v2"}' in out and not host.sent("/deploy")


@pytest.mark.parametrize("answer", [
    {"held": "installed but not started: the app is held", "hold_reason": "restore failed", "probe": {"ok": None}},
    {"probe": {"ok": False, "alive": False, "why": "exited"}}])
async def test_a_new_folder_that_was_installed_is_the_one_on_record(ctx, host, answer):
    """Fails where a deploy to a held (or crashed) app leaves the older folder on record: started later, the app runs the
    new one, and the next put brings the old one back."""
    await _deployed(ctx, host)
    d = _v2(ctx)
    host.override[("POST", f"{URL}/deploy")] = (200, {"app": {**host.lab["app"], "state": "stopped"}, **answer})
    await _lab(ctx, action="deploy", params={"folder": "v2"})
    host.override.clear()
    (d / "new.py").write_text("1")
    out = await _put(ctx, "v2/new.py", "/app/new.py")
    assert out.status is S.OK and host.live["/app/app.py"] == b"V2" and host.live["/app/new.py"] == b"1"


@pytest.mark.parametrize("why", ["rolled_back", "refused", "unreachable"])
async def test_a_deploy_that_changed_nothing_leaves_the_folder_on_record(ctx, host, why):
    """Fails where a new version that was refused, never sent or rolled back takes the record away (or stays on it)."""
    await _deployed(ctx, host)
    _v2(ctx)
    host.crash = why == "rolled_back"
    if not host.crash:
        host.override[("POST", f"{URL}/deploy")] = (L.LabsUnreachable("refused") if why == "unreachable" else
                                                    (422, {"error": "build_failed", "message": "exit 1"}))
    assert (await _lab(ctx, action="deploy", params={"folder": "v2"})).status is not S.OK
    host.override.clear()
    host.crash = False
    (ctx.site / "part.py").write_text("p2")
    out = await _put(ctx, "site/part.py", "/app/part.py")
    assert out.status is S.OK and host.live == {"/app/app.py": b"v1", "/app/part.py": b"p2"}


async def test_a_rollback_that_failed_too_leaves_no_folder_on_record(ctx, host):
    """Fails where the older folder counts as the app's code although it could not be put back."""
    await _deployed(ctx, host)
    _v2(ctx)
    host.override[("POST", f"{URL}/deploy")] = (200, {"app": host.lab["app"], "rolled_back": "exited",
                                                      "rollback_error": "put the previous version back failed"})
    await _lab(ctx, action="deploy", params={"folder": "v2"})
    assert inventory_for(ctx).deploy_spec(LAB) is None


@pytest.mark.parametrize("params", [{"subdir": "dist"}, {"app": {"subdir": "dist"}}])
async def test_the_subfolder_really_shipped_is_the_one_repeated(ctx, host, params):
    """Fails where a deploy with params.app.subdir is remembered without it: the next put publishes the sources."""
    (ctx.site / "dist").mkdir()
    (ctx.site / "dist" / "index.html").write_text("one")
    await _deployed(ctx, host, **params)
    (ctx.site / "dist" / "index.html").write_text("two")
    assert (await _put(ctx, "site/dist/index.html", "/app/index.html")).status is S.OK
    assert host.live == {"/app/index.html": b"two"}


async def test_a_put_with_a_lost_answer_does_not_say_what_it_does_not_know(ctx, host):
    """Fails where "NOT live" is said of a change that may well be live, or no way to find out is named."""
    await _deployed(ctx, host)
    (ctx.site / "app.py").write_text("v2")
    host.override[("POST", f"{URL}/deploy")] = L.LabsNoAnswer("timeout")
    out = await _put(ctx, "site/app.py", "/app/app.py")
    assert out.status is S.UNRESOLVED and "NOT live" not in out and "NOT KNOWN" in out
    assert "sha256sum /app/app.py" in out and hashlib.sha256(b"v2").hexdigest()[:12] in out
    host.override.clear()                                       # the same folder again: still on record
    assert (await _put(ctx, "site/app.py", "/app/app.py")).status is S.OK and host.live["/app/app.py"] == b"v2"


@pytest.mark.parametrize("src,path,lands", [
    ("site/items.json", "/app/items.json", "/data/items.json"), ("site/items.json", "/app/", "/data/items.json"),
    ("site/items.json", "/app", "/data/items.json"), ("site/app.py", "/app/up/a.py", "/data/up/a.py")])
async def test_a_file_the_app_keeps_on_data_is_put_there(ctx, host, src, path, lands):
    """Fails where a put to a seeded file runs a deploy, which never touches it, and then names that deploy as the way."""
    host.lab["app"]["data_seed"] = ["items.json", "up"]
    (ctx.site / "items.json").write_text("new")
    await _deployed(ctx, host)
    out = await _put(ctx, src, path)
    assert out.status is S.OK and lands in host.files and lands in out and not host.sent("/deploy")
    assert (await _put(ctx, "site/app.py", "/app/upper.py")).status is S.OK and host.sent("/deploy")     # not `up`


async def test_a_file_too_big_for_a_put_is_shipped_by_the_named_deploy(ctx, host, monkeypatch):
    """Fails where a big file for the app's code gets "max 8 MB" and not the call that ships it."""
    await _deployed(ctx, host)
    monkeypatch.setattr(L, "PUT_MAX_BYTES", 10)
    (ctx.site / "big.bin").write_bytes(b"x" * 11)
    (ctx.site.parent / "big2.bin").write_bytes(b"x" * 11)
    out = await _put(ctx, "site/big.bin", "/app/big.bin")
    assert out.reason_code == "lab_not_published" and 'params={"folder": "site"}` ships it' in out
    out = await _put(ctx, "big2.bin", "/app/big2.bin")
    assert "Copy it to" in out and "site/big2.bin" in out
    out = await _put(ctx, "site/big.bin", "/srv/big.bin")
    assert out.status is S.REJECTED and "over 10 bytes" in out and not host.sent("/files") and not host.sent("/deploy")


async def test_a_link_in_the_deploy_folder_is_not_written_through(ctx, host):
    """Fails where the changed file replaces, or is compared through, a link that a deploy never ships."""
    await _deployed(ctx, host)
    (ctx.site.parent / "real.py").write_text("x")
    (ctx.site / "conf.py").symlink_to(ctx.site.parent / "real.py")
    out = await _put(ctx, "real.py", "/app/conf.py")
    assert out.reason_code == "lab_not_published" and "is a link" in out and not host.sent("/deploy")
    assert (ctx.site / "conf.py").is_symlink()


async def test_a_deploy_folder_that_is_gone_is_said(ctx, host):
    """Fails where the folder of the last deploy no longer exists and is made anew with one file in it, and shipped."""
    await _deployed(ctx, host)
    shutil.move(ctx.site, ctx.site.parent / "moved")
    out = await _put(ctx, "moved/app.py", "/app/app.py")
    assert out.reason_code == "lab_not_published" and "is gone" in out
    assert not ctx.site.exists() and not host.sent("/deploy")


async def test_with_no_time_for_a_deploy_the_project_stays_as_it_is(ctx, host, monkeypatch):
    """Fails where the file is copied into the project and the deploy is then refused for want of time."""
    await _deployed(ctx, host)
    (ctx.site.parent / "extra.py").write_text("new")
    monkeypatch.setattr(L, "_long_timeout", lambda *a: None)
    out = await _put(ctx, "extra.py", "/app/extra.py")
    assert out.reason_code == "lab_no_time" and not (ctx.site / "extra.py").exists()


# ------------------------------------------------------------------ deploy

async def test_deploy_sends_nothing_when_the_apps_subfolder_is_not_known(ctx, host):
    """Fails where one slow answer makes the deploy ship the source folder of a site kept with subdir dist/."""
    host.override[("GET", URL)] = L.LabsNoAnswer("timeout")
    out = await _lab(ctx, action="deploy", params={"folder": "site"})
    assert out.status is S.UNRESOLVED and "nothing was sent" in out and not host.sent("/deploy")


@pytest.mark.parametrize("kw", [{"folder": "site"}, {"sandbox_path": "site"}, {"params": {"folder": "site"}},
                                {"params": '{"folder": "site"}'}])
async def test_a_folder_beside_params_is_the_folder_deployed(ctx, host, kw):
    """Fails where `lab deploy folder="site"` ships the whole project."""
    (ctx.site.parent / "private.txt").write_text("notes")
    out = await _lab(ctx, action="deploy", **kw)
    assert out.status is S.OK and set(host.live) == {"/app/app.py", "/app/part.py"}
    assert "IGNORED" not in out


@pytest.mark.parametrize("kw", [{"path": "site"}, {"workdir": "site"}, {"path": "/workspace/site"}, {"params": {"path": "site"}}])
async def test_a_project_folder_given_as_a_path_is_the_folder_deployed(ctx, host, kw):
    """Fails where `lab deploy path="site"` ships the whole project without a word."""
    (ctx.site.parent / "private.txt").write_text("notes")
    out = await _lab(ctx, action="deploy", **kw)
    assert out.status is S.OK and set(host.live) == {"/app/app.py", "/app/part.py"} and "IGNORED" not in out


@pytest.mark.parametrize("kw,named", [({"path": "/app"}, "'path'"), ({"workdir": "nowhere"}, "'workdir'"),
                                      ({"path": "other", "params": {"folder": "site"}}, "'path'"),
                                      ({"sandbox_path": "other", "params": {"folder": "site"}}, "'sandbox_path'")])
async def test_a_path_that_is_not_the_folder_is_named(ctx, host, kw, named):
    """Fails where a path on the machine is taken for a folder of the project, or a second folder is dropped silently."""
    for d in ("app", "other"):
        (ctx.site.parent / d).mkdir()
    out = await _lab(ctx, action="deploy", **kw)
    assert out.status is S.OK and "IGNORED" in out and named in out
    assert ("/app/app.py" in host.live) == ("params" in kw)


def test_a_value_in_its_place_wins_over_a_misplaced_one():
    """Fails where an argument beside params (or beside params.app) replaces the one given where it belongs."""
    p, note = L.settle_params("deploy", {"folder": "a"}, {}, {"folder": "b"})
    assert p["folder"] == "a" and "'folder'" in note
    p, _ = L.settle_params("keep", {"app": {"name": "a", "cmd": "in"}, "cmd": "beside"}, {"cmd": "top", "member": "m"}, {})
    assert p["app"] == {"name": "a", "cmd": "in", "member": "m"}


async def test_an_input_no_one_reads_is_named(ctx, host):
    """Fails where an argument is dropped without a word — and where the tool's own keys are called ignored."""
    out = await _lab(ctx, action="deploy", params={"folder": "site", "restart": True}, region="x", _trace="t")
    assert "IGNORED" in out and "'params.restart'" in out and "'region'" in out and "_trace" not in out
    out = await _lab(ctx, action="status")
    assert "IGNORED" not in out


async def test_secret_files_stay_and_odd_files_are_named(ctx, host):
    """Fails where prod.env or config/secrets.yml is served by a site, or a database dump goes out unmentioned."""
    (ctx.site / "config").mkdir()
    for n in ("prod.env", "config/secrets.yml", "backup.sql", "environment.py"):
        (ctx.site / n).write_text("x")
    out = await _lab(ctx, action="deploy", params={"folder": "site"})
    assert set(host.live) == {"/app/app.py", "/app/part.py", "/app/backup.sql", "/app/environment.py"}
    assert "Shipped too: 'backup.sql'" in out and "'prod.env'" in out and "'environment.py'" not in out


async def test_a_temporary_sites_redeploy_removes_what_left_the_folder(ctx, host):
    """Fails where a page taken out of the folder stays online, or the removal runs before the new files are there."""
    host.lab.update(lifetime="disposable", template="static-site", app=None,
                    members=[{"name": "site", "ports": [{"container": 8080, "url": "https://l.example:1/"}]}])
    host.override[("POST", f"{URL}/exec")] = (200, {"exit_code": 0, "stdout": "./old.html\n"})
    out = await _lab(ctx, action="deploy", params={"folder": "site"})
    assert "Removed from the site (not in the folder any more): 'old.html'" in out
    paths = [c.path for c in host.calls if c.method != "GET"]
    assert paths == [f"{URL}/tree", f"{URL}/exec"]
    assert sorted(host.sent("/exec")[0].json["stdin"].split()) == ["./app.py", "./part.py"]
    host.override[("POST", f"{URL}/exec")] = (200, {"exit_code": 1, "stdout": ""})
    assert "may still be served" in await _lab(ctx, action="deploy", params={"folder": "site"})


async def test_the_removal_command_removes_exactly_the_old_files(ctx, host, tmp_path, monkeypatch):
    """Fails where the command removes a new file, misses an old one with a space in its name, or empties the site when it
    gets no list."""
    site = tmp_path / "www"
    (site / "old dir").mkdir(parents=True)
    for n in ("index.html", "old dir/b c.txt", "néw.html"):
        (site / n).write_text("x")
    if subprocess.run(["sh", "-c", "printf a | comm -z -23 - /dev/null"], capture_output=True).returncode != 0:
        (tmp_path / "bin").mkdir()                               # no GNU comm (the Mac): the same difference, by hand
        comm = tmp_path / "bin" / "comm"
        comm.write_text(f"#!{sys.executable}\nimport sys\nold = open(sys.argv[-1], 'rb').read().split(b'\\0')\n"
                        "new = sys.stdin.buffer.read().split(b'\\0')\n"
                        "sys.stdout.buffer.write(b''.join(x + b'\\0' for x in new if x and x not in old))\n")
        comm.chmod(0o755)
        monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    monkeypatch.setattr(L, "STATIC_SITE_ROOT", str(site))
    await L._drop_old_files(ctx, "owner", LAB, "site", ["index.html", "néw.html"])
    body = host.sent("/exec")[0].json
    r = subprocess.run(["bash", "-c", body["cmd"]], input=body["stdin"], text=True, capture_output=True)
    assert r.returncode == 0 and r.stdout == "./old dir/b c.txt\n"
    assert sorted(p.name for p in site.rglob("*")) == ["index.html", "néw.html"]
    assert subprocess.run(["bash", "-c", body["cmd"]], input="", text=True).returncode != 0
    assert (site / "index.html").exists()


async def test_nothing_is_removed_when_the_sent_list_is_unknown(ctx, host):
    """Fails where an unreadable list empties the site."""
    assert await L._drop_old_files(ctx, "owner", LAB, "site", []) == "" and not host.calls


# ------------------------------------------------------------------ keep

@pytest.fixture
def fresh(host):
    """The lab before its keep."""
    app = host.lab.pop("app")
    host.lab["lifetime"] = "disposable"

    def keep(**kw):
        host.override[("POST", f"{URL}/keep")] = (200, {**host.lab, "lifetime": "kept", "app": {**app, **kw}})
    keep()
    return keep


@pytest.mark.parametrize("kw", [
    dict(params={"app": {"name": "shop", "member": "app", "port": 8080, "cmd": "python3 app.py"}, "lan": "true"}),
    dict(name="shop", member="app", port=8080, cmd="python3 app.py", lan=True),
    dict(params={"name": "shop", "member": "app", "port": 8080, "cmd": "python3 app.py", "app": {"lan": True}})])
async def test_keep_reads_its_inputs_where_the_model_puts_them(ctx, host, fresh, kw):
    """Fails where lan is dropped, or a keep with its fields beside params.app is refused for a missing name."""
    fresh(lan_url="http://192.168.1.50:20001/")
    out = await _lab(ctx, action="keep", **kw)
    assert out.status is S.OK, str(out)
    body = host.sent("/keep")[0].json
    assert body["app"] == {"name": "shop", "member": "app", "port": 8080, "cmd": "python3 app.py"} and body["lan"] is True
    assert "http://192.168.1.50:20001/" in out and "IGNORED" not in out


@pytest.mark.parametrize("kw", [{"port": 0}, {"port": "0"}, {"params": {"app": {"name": "shop", "port": 0}}}])
async def test_port_zero_is_no_port(ctx, host, fresh, kw):
    """Fails where a keep with port 0 (how a model leaves it out) is refused or sent as a port."""
    host.lab["template"] = "node-app"
    host.override[("GET", "/v1/templates")] = (200, {"templates": [{"name": "node-app", "app": {"member": "app", "port": 8080, "cmd": "npm start"}}]})
    out = await _lab(ctx, action="keep", **{"params": {"app": {"name": "shop"}}, **kw})
    assert out.status is S.OK and host.sent("/keep")[0].json["app"] == {"name": "shop"}


async def test_keep_says_no_to_lan_as_a_word(ctx, host, fresh):
    """Fails where lan="false" reaches the host as a text, which it reads as yes."""
    await _lab(ctx, action="keep", params={"app": {"name": "shop", "member": "app", "port": 8080, "cmd": "x"}, "lan": "false"})
    assert host.sent("/keep")[0].json["lan"] is False


async def test_keep_names_the_dropped_setting_and_how_a_secret_gets_its_value(ctx, host, fresh):
    """Fails where params.app.env disappears in silence, or the owner is not told how to set the real key."""
    fresh(secrets=["API_KEY"])
    out = await _lab(ctx, action="keep", params={"secrets": ["API_KEY"], "app": {
        "name": "shop", "member": "app", "port": 8080, "cmd": "x", "env": {"MODE": "demo"}}})
    assert "'params.app.env'" in out and "MODE=demo python3 app.py" in out
    assert "`lab secret shop API_KEY`" in out


async def test_a_repeated_keep_names_what_it_did_not_change(ctx, host):
    """Fails where a new schedule gets "already KEPT with this config" — and where an unchanged value is called refused."""
    host.lab["app"].update(cron=["0 3 * * * a b"], data="shared", backup={"cmd": "dump", "restore_cmd": None}, lan=False,
                           secrets=["API_KEY"])
    same = dict(app={"name": "shop", "member": "app"}, cron=["0 3 * * * a b"], data="shared", backup="dump", lan=False,
                secrets=["API_KEY"])
    out = await _lab(ctx, action="keep", params=same)
    assert out.status is S.OK and "NOT changed" not in out and "NOT added" not in out
    out = await _lab(ctx, action="keep", params={**same, "cron": ["0 4 * * * a b"], "lan": True, "secrets": ["API_KEY", "NEW"],
                                                 "app": {"name": "shop", "member": "db"}})
    assert "NOT changed: cron, lan, app.member" in out and "`lab secret shop NEW`" in out


def test_the_next_step_of_a_new_lab_is_true_for_every_template():
    """Fails where a new lab is told a keep the host refuses: a template that cannot be kept, or one that needs a cmd."""
    pytest.importorskip("yaml")
    labs = ROOT / "interface/ghost-labs"
    # (the service's own loader, in a process of its own: its package stays out of this one)
    r = subprocess.run([sys.executable, "-c", "import json,sys,pathlib; from ghost_labs.templates import load_dir; "
                        "print(json.dumps({k: t.get('app') or {} for k, t in load_dir(pathlib.Path(sys.argv[1])).items()}))",
                        str(labs / "templates")], cwd=labs, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    from_files = json.loads(r.stdout)
    assert set(from_files) == set(L.LAB_TEMPLATES)
    for name, app in from_files.items():
        hint = L._keep_hint(name)
        if name in L.NOT_KEEPABLE:
            assert not app and "cannot be kept" in hint and "`lab keep`" not in hint, name
        elif name in L.KEEP_NEEDS_CMD:
            assert app.get("port") and not app.get("cmd") and "{name, cmd}" in hint, name
        elif name in L.KEEP_NAME_ONLY:
            assert app.get("port") and app.get("cmd") and "{name}" in hint, name
        elif name != "static-site":                                 # (it has a sentence of its own)
            assert not app and "{name, member, port, cmd}" in hint, name


# ------------------------------------------------------------------ reading and running

async def test_http_shows_the_start_of_a_page(ctx, host):
    """Fails where a long page comes back without its title and heading."""
    page = "<title>My Shop</title><h1>Welcome</h1>" + "<p>row</p>" * 1500 + "THE END"
    host.override[("POST", f"{URL}/http")] = (200, {"status": 200, "member": "app", "port": 8080, "path": "/", "body_head": page})
    out = await _lab(ctx, action="http")
    assert "My Shop" in out and "Welcome" in out and "THE END" not in out and "page cut" in out and "log file" not in out


@pytest.mark.parametrize("n,ok", [(3000, True), (13900, True), (40000, False)])
async def test_a_recipe_is_whole_or_not_shown(ctx, host, n, ok):
    """Fails where the recipe the model is told to save has lost its beginning."""
    recipe = {"template": "python-app", "params": {"note": "n" * n}}
    host.override[("GET", f"{URL}/spec")] = (200, recipe)
    out = await _lab(ctx, action="spec")
    if ok:
        assert json.loads(str(out).split("\n", 1)[1]) == recipe
    else:
        assert out.status is S.FAILED and "nnn" not in out


@pytest.mark.parametrize("v,sent,said", [("10m", 600, ""), ("90s", 90, ""), (45, 45, ""), ("30.0", 30, ""), (None, 120, ""),
                                         (1800, 900, "timeout cut to 900 s"), ("2h", 900, "timeout cut to 900 s")])
async def test_a_time_limit_is_what_was_asked_or_it_is_said(ctx, host, v, sent, said):
    """Fails where "10m" becomes 120 seconds, or 1800 becomes 900, in silence."""
    out = await _lab(ctx, action="exec", member="app", cmd="make", timeout_s=v)
    assert host.sent("/exec")[0].json["timeout_s"] == sent
    assert said in out and ("cut" in out) == bool(said)


@pytest.mark.parametrize("kw", [dict(action="exec", cmd="ls", timeout_s="soon"), dict(action="exec", cmd="ls", timeout_s=0),
                                dict(action="exec", cmd="ls", timeout_s=True), dict(action="http", port="web"),
                                dict(action="screenshot", port=99999, sandbox_path="a.png"), dict(action="logs", tail="all")])
async def test_a_number_that_is_none_is_refused_not_replaced(ctx, host, kw):
    """Fails where an unreadable number silently becomes the default (port "web" asked port 80)."""
    out = await _lab(ctx, member="app", **kw)
    assert out.status is S.REJECTED and "must be" in out and not [c for c in host.calls if c.method == "POST"]


async def test_a_server_is_pointed_to_the_run_tool(ctx, host):
    """Fails where a server started with `exec` is killed at the deadline, or left with `&` and dead, and the model is not
    told the call that works."""
    want = f"run start name=web where={LAB}/app lifetime=server port=8080"
    host.override[("POST", f"{URL}/exec")] = (200, {"timed_out": True, "killed": True, "duration_s": 1, "stdout": ""})
    assert want in await _lab(ctx, action="exec", member="app", cmd="python3 app.py")
    host.override[("POST", f"{URL}/exec")] = (200, {"cancelled": True, "killed": True, "duration_s": 1, "stdout": ""})
    assert want not in await _lab(ctx, action="exec", member="app", cmd="python3 app.py")
    host.override.clear()
    assert want in await _lab(ctx, action="exec", member="app", cmd="python3 app.py &")
    assert want not in await _lab(ctx, action="exec", member="app", cmd="true && true")
    d = L.LAB_TOOL_DEFINITION["function"]["description"]
    assert "the `run` tool, where=<lab_id>/<member>" in d and len(d) <= 2165


# ------------------------------------------------------------------ the owner's apps from anywhere

@pytest.fixture
def app_run(ctx, host):
    ref = f"{PID}/shop"
    return registry_for(ctx).add(name="shop", place=LAB, lifetime="app", command="python3 app.py", port=8080,
                                 owner=f"project:{PID}", origin="owner", backend="labs_app", backend_ref=ref)


async def test_a_new_conversation_is_told_of_the_running_app(ctx, host, make, app_run):
    """Fails where "is my app up?" in a new conversation gets "No runs here" and "Labs …: 0" while the shop is up."""
    c = make(pid=None, conv="conv2")
    for out in (await L.tool_lab(c, action="list"), await R.tool_run(c, action="status")):
        line = str(out).splitlines()[-1]
        assert "shop (project 'Shop'): running, https://labs.example:20001/" in line, str(out)
    one = await R.tool_run(c, action="status", name="shop")
    assert one.status is S.OK and "running" in one and "https://labs.example:20001/" in one
    assert "https://labs.example:20001/" in await R.tool_run(c, action="url", name="shop")
    # changing it from here stays as it was
    assert (await R.tool_run(c, action="stop", name="shop")).reason_code == "run_unknown"
    assert not [x for x in host.calls if x.method == "POST"]


async def test_the_line_is_for_the_owner_and_only_where_it_helps(ctx, host, make, app_run, monkeypatch):
    """Fails where a member or a probe learns of the owner's apps, a test app or another agent's app is shown, or the
    app's own project gets the line too."""
    reg = registry_for(ctx)
    for origin in ("member", "probe"):
        c = make(pid=None, conv="conv3", origin=origin)
        assert "shop" not in await R.tool_run(c, action="status")
        assert "running" not in await R.tool_run(c, action="status", name="shop")
    from ghost_agent.utils import logging as GL
    c = make(pid=None, conv="conv3", origin="autopilot")
    tok = GL.requester_role_context.set("member")               # a member's own unattended work
    try:
        assert "shop" not in await R.tool_run(c, action="status")
        assert "shop" not in await L.tool_lab(c, action="status", lab_id=LAB)
    finally:
        GL.requester_role_context.reset(tok)
    assert "in other projects" not in await R.tool_run(make(), action="status")
    reg.set_state(app_run, "lost", "gone")
    reg.add(name="alien", place=LAB, lifetime="app", command="x", port=1, owner="project:ffff00000000", origin="owner",
            backend="labs_app", backend_ref="f/alien")
    reg.add(name="probeapp", place=LAB, lifetime="app", command="x", port=1, owner=f"project:{PID}", origin="probe",
            backend="labs_app", backend_ref=f"{PID}/probeapp")
    assert "in other projects" not in await R.tool_run(make(pid=None, conv="conv4"), action="status")


async def test_an_unattended_build_learns_nothing_of_other_projects(ctx, host, make, app_run):
    """Fails where the output of a project's build step can carry the names and addresses of the owner's other apps."""
    from ghost_agent.core.lab_waits import BUILD_KEY
    c = make(pid="d0000000a1b2", conv="", origin="autopilot")
    tok = BUILD_KEY.set("build1")
    try:
        assert "shop" not in await R.tool_run(c, action="status")
        assert "https://labs.example" not in await R.tool_run(c, action="status", name="shop")
    finally:
        BUILD_KEY.reset(tok)


async def test_two_apps_of_one_name_are_never_guessed(ctx, host, make, app_run, monkeypatch):
    """Fails where one of two apps called `shop` answers for the other."""
    other = "e0000000a1b2"
    monkeypatch.setattr(Store, "get_project", lambda s, p: {"id": p, "title": "Shop", "metadata": {}, "status": "ACTIVE"}
                        if p in (PID, other) else None)
    registry_for(ctx).add(name="shop", place="lab_0000c0ff", lifetime="app", command="x", port=1, owner=f"project:{other}",
                          origin="owner", backend="labs_app", backend_ref=f"{other}/shop")
    c = make(pid=None, conv="conv5")
    assert (await R.tool_run(c, action="url", name="shop")).reason_code == "run_unknown"
    assert "https://labs.example" not in await R.tool_run(c, action="status", name="shop")


@pytest.mark.parametrize("pid,conv", [(None, ""), (None, "sched"), ("d0000000a1b2", "")])
async def test_unattended_work_reads_the_state_of_an_app_and_changes_nothing(ctx, host, make, app_run, pid, conv):
    """Fails where "every morning, is my shop up?" cannot read the state — or gets more than the state."""
    c = make(pid=pid, conv=conv, origin="autopilot")
    st = await L.tool_lab(c, action="status", lab_id=LAB)
    assert st.status is S.OK and "app shop up" in st
    one = await R.tool_run(c, action="status", name="shop")
    assert one.status is S.OK and "running" in one and "run_" not in one and "python3" not in one
    assert "shop (project 'Shop'): running" in await R.tool_run(c, action="status")
    host.calls.clear()
    host.override[("GET", f"{URL}/logs")] = (200, {"member": "app", "logs": "a line", "log": "a line"})
    host.override[("POST", f"{URL}/http")] = (200, {"status": 200, "body_head": "x"})
    for kw in (dict(action="logs", member="app"), dict(action="http", member="app"), dict(action="exec", member="app", cmd="ls"),
               dict(action="app", op="restart"), dict(action="destroy"), dict(action="deploy", params={"folder": "."})):
        assert (await L.tool_lab(c, lab_id=LAB, **kw)).status is S.REJECTED, kw
    assert (await R.tool_run(c, action="restart", name="shop")).reason_code in ("run_unknown", "run_no_owner")
    assert {x.method for x in host.calls} <= {"GET"}


async def test_unattended_work_reads_no_temporary_or_foreign_lab(ctx, host, make, app_run):
    """Fails where the state of any lab opens, not only that of the owner's kept apps."""
    c = make(pid=None, conv="sched", origin="autopilot")
    host.lab["lifetime"] = "disposable"
    assert (await L.tool_lab(c, action="status", lab_id=LAB)).status is S.REJECTED
    host.lab.update(lifetime="kept", owner="project:labcli")
    assert (await L.tool_lab(c, action="status", lab_id=LAB)).status is S.REJECTED


async def test_a_job_on_a_paused_machine_is_not_lost(ctx, host):
    """Fails where a paused machine makes the job's row "lost" (it then never comes back)."""
    reg = registry_for(ctx)
    reg.add(name="bench", place=f"{LAB}/app", lifetime="job", command="x", port=None, owner=f"project:{PID}", origin="owner",
            backend="labs_job", backend_ref=f"{LAB}/job_1")
    host.override[("GET", f"{URL}/jobs/job_1")] = (409, {"error": "not_ready", "state": "paused"})
    out = await R.tool_run(ctx, action="status", name="bench")
    assert "NOT lost" in out and "unpause" in out
    host.override[("GET", f"{URL}/jobs/job_1")] = (200, {"state": "running"})
    assert "running" in await R.tool_run(ctx, action="status", name="bench")


async def test_a_put_to_a_paused_machine_says_so_plainly(ctx, host):
    """Fails where the model gets a bare code and not the call that wakes the machine."""
    host.override[("PUT", f"{URL}/files")] = (409, {"error": "not_ready", "message": "member app is paused", "state": "paused"})
    out = await _put(ctx, "site/app.py", "/srv/app.py")
    assert out.status is S.FAILED and "is paused: nothing was done" in out and "op=unpause" in out


async def test_a_deploy_folder_swapped_for_a_link_out_of_the_workspace_is_not_followed(ctx, host, tmp_path):
    """Fails where dist/ has become a link to a folder outside the workspace: the change is written there, or that folder is
    shipped, or the answer does not say why nothing was sent."""
    (ctx.site / "dist").mkdir()
    (ctx.site / "dist" / "index.html").write_text("one")
    await _deployed(ctx, host, subdir="dist", build="none")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "index.html").write_text("not ours")
    shutil.rmtree(ctx.site / "dist")
    (ctx.site / "dist").symlink_to(outside)
    (ctx.site.parent / "new.html").write_text("two")
    out = await _put(ctx, "new.html", "/app/new.html")
    assert out.reason_code == "lab_not_published" and "a link that leads out of the workspace" in out, str(out)
    assert not host.sent("/deploy") and sorted(p.name for p in outside.iterdir()) == ["index.html"]
