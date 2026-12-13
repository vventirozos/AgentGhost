"""req 6043a546: a deploy took three calls — the model invented params.files after reading the change log's
"LIVE (put: a.js, b.js)", then got `needs lab_id`, then `needs params.folder`, one at a time. Pinned here:
the lab_id error names the project's live lab and, for a deploy, every other missing piece in the same message;
a file list is called out (and ignored with a note when the folder is there); the change-log line names the
action and the lab so a pushed file list does not read as deploy options."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from ghost_agent.memory import projects as MP
from ghost_agent.tools import labs as L
from ghost_agent.tools.outcome import OutcomeStatus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_4sx_d3_kept import LAB, PID, _app, _lab, ctx, fake, scope  # noqa: E402,F401


class _LiveStore:
    def __init__(self, lab_id):
        self.lab_id = lab_id

    def get_project(self, pid):
        return {"id": pid, "metadata": {}}

    def live_info(self, pid):
        return {"lab_id": self.lab_id, "url": "https://lab.example/"} if pid == PID and self.lab_id else None


async def test_missing_lab_id_names_the_project_s_live_lab_and_every_deploy_problem(ctx, fake, scope):
    scope(ctx)
    ctx.project_store = _LiveStore(LAB)
    out = await _lab(ctx, action="deploy", params={"files": ["js/apps/tetris.js"]})
    s = str(out)
    assert out.status is OutcomeStatus.REJECTED and fake.calls == []
    assert f"this project is live on {LAB}" in s
    # §4XO (step 3): inside a project a missing params.folder is the project's own folder — not a problem
    assert "deploy needs params.folder" not in s
    assert "params.files is not a deploy option" in s and "whole folder" in s


async def test_missing_lab_id_without_a_live_lab_points_at_lab_list(ctx, fake, scope):
    scope(ctx)
    for store in (None, _LiveStore(""), _LiveStore("not-a-lab-id"), object()):   # object(): no live_info at all
        ctx.project_store = store
        s = str(await _lab(ctx, action="deploy", params={"folder": "."}))
        assert "`lab list` shows yours" in s and "live on" not in s
        assert "Also:" not in s                                 # folder given, no file list: nothing else to say


async def test_missing_lab_id_on_other_actions_adds_no_deploy_text(ctx, fake, scope):
    scope(ctx)
    ctx.project_store = _LiveStore(LAB)
    s = str(await _lab(ctx, action="status"))
    assert f"live on {LAB}" in s and "params.folder" not in s


async def test_deploy_without_folder_says_both_problems_at_once(ctx, fake, scope):
    """Outside a project: no folder to default to — both problems at once."""
    scope(ctx)
    ctx.current_project_id = None
    s = str(await _lab(ctx, action="deploy", lab_id=LAB, params={"files": ["a.js"]}))
    assert "deploy needs params.folder" in s and "params.files is not a deploy option" in s
    assert fake.calls == []


async def test_a_projects_deploy_without_folder_ships_the_project_folder(ctx, fake, scope):
    """§4XO (step 3, voxel deploy): `deploy` with only lab_id was refused with "the project's own folder is '.'";
    and `subdir: "."` was refused as a hidden folder — both mean the project's whole folder."""
    scope(ctx)
    d = ctx.sandbox_dir / "projects" / PID
    d.mkdir(parents=True, exist_ok=True)
    (d / "index.html").write_text("<h1>hi</h1>")
    fake.on("POST", f"/v1/labs/{LAB}/deploy", (200, {"lab_id": LAB, "app": _app(), "probe": {"ok": True}}))
    out = await _lab(ctx, action="deploy", lab_id=LAB)
    assert out.status is OutcomeStatus.OK, str(out)
    out = await _lab(ctx, action="deploy", lab_id=LAB, params={"folder": f"/workspace/projects/{PID}", "subdir": "."})
    assert out.status is OutcomeStatus.OK, str(out)
    bad = await _lab(ctx, action="deploy", lab_id=LAB, params={"folder": ".", "subdir": ".git"})
    assert "subdir must be a folder inside" in str(bad)


async def test_deploy_with_folder_and_a_file_list_ships_the_folder_and_says_so(ctx, fake, scope):
    scope(ctx)
    d = ctx.sandbox_dir / "projects" / PID / "site"
    d.mkdir(parents=True)
    (d / "index.html").write_text("<h1>hi</h1>")
    fake.on("POST", f"/v1/labs/{LAB}/deploy", (200, {"lab_id": LAB, "app": _app(), "probe": {"ok": True}}))
    out = await _lab(ctx, action="deploy", lab_id=LAB,
                     params={"folder": f"/workspace/projects/{PID}/site", "files": ["index.html"]})
    assert out.status is OutcomeStatus.OK, str(out)
    assert "params.files is not a deploy option and was ignored" in str(out)
    plain = await _lab(ctx, action="deploy", lab_id=LAB, params={"folder": f"/workspace/projects/{PID}/site"})
    assert "not a deploy option" not in str(plain)


def test_problem_list_is_empty_for_a_good_deploy(ctx):
    assert L._deploy_param_problems(ctx, {"folder": "."}) == []
    ctx.current_project_id = None
    (only,) = L._deploy_param_problems(ctx, {})
    assert "params.folder" in only and "own folder" not in only        # no project: no "." hint


def test_change_line_names_the_action_and_the_lab():
    ts = time.time()
    put = {"kind": "deploy", "ts": ts, "changed": ["index.html", "js/apps/minesweeper.js"],
           "url": "https://lab.example/", "meta": {"how": "put", "lab_id": "lab_81576232"}}
    line = MP.change_line(put)
    assert "LIVE via `lab put` to lab_81576232 (files: index.html, js/apps/minesweeper.js)" in line
    assert "(put:" not in line
    whole = {"kind": "deploy", "ts": ts, "changed": [], "meta": {"how": "deploy", "whole": True}}
    assert "LIVE via `lab deploy` (the whole folder)" in MP.change_line(whole)   # no lab recorded: none named


# ---------------------------------------------------------------- review round 1
async def test_a_destructive_action_never_names_the_live_lab(ctx, fake, scope):
    scope(ctx)
    ctx.project_store = _LiveStore(LAB)
    for action in ("destroy", "extend", "exec", "keep", "restore"):
        s = str(await _lab(ctx, action=action))
        assert LAB not in s and "`lab list` shows yours" in s, action
    for action in L.REMOVED_ACTIONS:             # §4XL: switch / rollback / rehearse — gone, and name no lab either
        assert LAB not in str(await _lab(ctx, action=action)), action
    assert "KEPT production lab" in str(await _lab(ctx, action="logs"))


async def test_bad_params_json_is_reported_instead_of_a_missing_folder(ctx, fake, scope):
    scope(ctx)
    s = str(await _lab(ctx, action="deploy", params='{"folder": ".",'))
    assert "params must be a JSON object" in s and "needs params.folder" not in s


async def test_a_destroyed_live_lab_is_not_named(ctx, fake, scope, monkeypatch):
    import ghost_agent.memory.lab_inventory as LI

    class _Inv:
        def get(self, lid):
            return {"lab_id": lid, "destroyed_at": 1.0}
    monkeypatch.setattr(LI, "inventory_for", lambda c: _Inv())
    scope(ctx)
    ctx.project_store = _LiveStore(LAB)
    s = str(await _lab(ctx, action="deploy", params={"folder": "."}))
    assert LAB not in s and "`lab list` shows yours" in s


def test_a_joined_how_reads_as_two_real_commands():
    e = {"kind": "deploy", "ts": time.time(), "changed": [], "meta": {"how": "put+deploy", "whole": True,
                                                                         "lab_id": "lab_81576232"}}
    line = MP.change_line(e)
    assert "LIVE via `lab put` and `lab deploy` to lab_81576232 (the whole folder)" in line
    assert "put+deploy" not in line


# ---------------------------------------------------------------- req c9ea6238: member + put-path hints
from test_4sx_d3_kept import _det  # noqa: E402


async def test_missing_member_names_this_lab_s_members_and_the_app_member(ctx, fake, scope):
    scope(ctx)
    fake.on("GET", f"/v1/labs/{LAB}", (200, _det(app=_app(), members=[{"name": "web"}, {"name": "db"}])))
    # §4UU-4: http/screenshot/logs now default the member (the kept app's) — exec still needs one named
    s = str(await _lab(ctx, action="exec", lab_id=LAB, cmd="ls"))
    assert f"{LAB}'s members: web, db" in s and "(the kept app runs on `web`)" in s and "like `db`" not in s


async def test_missing_member_without_an_answer_keeps_the_generic_hint(ctx, fake, scope):
    scope(ctx)
    fake.on("GET", f"/v1/labs/{LAB}", (500, {"error": "x"}))
    s = str(await _lab(ctx, action="exec", lab_id=LAB, cmd="ls"))
    assert "a member name like `db` (`lab status` lists them)" in s


async def test_a_probe_gets_no_lab_lookup_for_the_hint(ctx, fake, scope):
    scope(ctx, origin="probe")
    s = str(await _lab(ctx, action="exec", lab_id=LAB, cmd="ls"))
    assert "like `db`" in s and not [c for c in fake.calls if c.method == "GET"]


async def test_a_relative_put_path_names_the_kept_app_s_folder(ctx, fake, scope):
    scope(ctx)
    (ctx.sandbox_dir / "projects" / PID / "js").mkdir(parents=True)
    (ctx.sandbox_dir / "projects" / PID / "js" / "m.js").write_text("x")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _det(app=_app())))
    out = await _lab(ctx, action="put", lab_id=LAB, member="web", path="./js/m.js", sandbox_path="js/m.js")
    assert out.status is OutcomeStatus.REJECTED
    assert "the kept app serves from /app on `web`, so js/m.js is /app/js/m.js" in str(out)
    assert not [c for c in fake.calls if c.method == "PUT"]


async def test_a_relative_path_on_another_member_goes_to_the_host_as_before(ctx, fake, scope):
    scope(ctx)
    (ctx.sandbox_dir / "projects" / PID).mkdir(parents=True)
    (ctx.sandbox_dir / "projects" / PID / "m.js").write_text("x")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _det(app=_app())))
    fake.on("PUT", f"/v1/labs/{LAB}/files", (400, {"error": "bad_request", "message": "path must be absolute"}))
    s = str(await _lab(ctx, action="put", lab_id=LAB, member="db", path="m.js", sandbox_path="m.js"))
    assert "path must be absolute" in s and "serves from" not in s


async def test_the_path_hint_guesses_only_plain_paths_and_drops_the_subdir(ctx, fake, scope):
    scope(ctx)
    (ctx.sandbox_dir / "projects" / PID / "dist").mkdir(parents=True)
    (ctx.sandbox_dir / "projects" / PID / "dist" / "x.js").write_text("x")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _det(app=_app(subdir="dist"))))

    async def put(p):
        return str(await _lab(ctx, action="put", lab_id=LAB, member="web", path=p, sandbox_path="dist/x.js"))
    assert "so js/x.js is /app/js/x.js" in await put("dist/js/x.js")
    for odd in ("~/x", "../x", "C:\\app\\x", "."):
        s = await put(odd)
        assert "serves from /app on `web`." in s and ", so" not in s, odd


# ── §4XO (req e0d3c676): a deploy whose health check passed on a page that is not the one shipped ──────────

def _site(ctx):
    d = ctx.sandbox_dir / "projects" / PID / "site"
    d.mkdir(parents=True)
    (d / "index.html").write_text("<!DOCTYPE html><html><head><title>MC</title></head><body></body></html>")
    return f"/workspace/projects/{PID}/site"


async def test_a_static_site_serving_another_page_fails_the_deploy(ctx, fake, scope):
    scope(ctx)
    folder = _site(ctx)
    fake.on("POST", f"/v1/labs/{LAB}/deploy", (200, {"lab_id": LAB, "app": _app(), "probe": {"ok": True}}))
    fake.on("POST", f"/v1/labs/{LAB}/http", (200, {"status": 200, "body_head": "<h1>static site: deploy a folder</h1>"}))
    fake.on("GET", f"/v1/labs/{LAB}", (200, {"lab_id": LAB, "template": "static-site", "app": _app()}))
    out = await _lab(ctx, action="deploy", lab_id=LAB, params={"folder": folder})
    assert out.status is OutcomeStatus.FAILED and "LAB ERROR (serves_other)" in str(out), str(out)
    assert "static site: deploy a folder" in str(out) and "`lab destroy lab_id=" in str(out)
    assert "params.app {\"name\": \"shop\"} only" in str(out)


async def test_another_apps_own_page_is_not_judged(ctx, fake, scope):
    """r7 m6: an app may render or build its own page at / — only a static site is compared."""
    scope(ctx)
    folder = _site(ctx)
    fake.on("POST", f"/v1/labs/{LAB}/deploy", (200, {"lab_id": LAB, "app": _app(), "probe": {"ok": True}}))
    fake.on("POST", f"/v1/labs/{LAB}/http", (200, {"status": 200, "body_head": "<div id=root>rendered</div>"}))
    fake.on("GET", f"/v1/labs/{LAB}", (200, {"lab_id": LAB, "template": "python-app", "app": _app()}))
    out = await _lab(ctx, action="deploy", lab_id=LAB, params={"folder": folder})
    assert out.status is OutcomeStatus.OK and "serves_other" not in str(out), str(out)
    assert not [c for c in fake.calls if c.path.endswith("/http")]


async def test_the_page_shipped_is_a_plain_ok(ctx, fake, scope):
    scope(ctx)
    folder = _site(ctx)
    fake.on("POST", f"/v1/labs/{LAB}/deploy", (200, {"lab_id": LAB, "app": _app(), "probe": {"ok": True}}))
    fake.on("POST", f"/v1/labs/{LAB}/http",
            (200, {"status": 200, "body_head": "<!DOCTYPE html>\n<html><head><title>MC</title></head>"}))
    fake.on("GET", f"/v1/labs/{LAB}", (200, {"lab_id": LAB, "template": "static-site", "app": _app()}))
    out = await _lab(ctx, action="deploy", lab_id=LAB, params={"folder": folder})
    assert out.status is OutcomeStatus.OK and "serves_other" not in str(out), str(out)
    assert [c for c in fake.calls if c.path.endswith("/http")]                       # it was compared


_TPL_CMD = "trap 'nginx -s quit; exit 0' TERM; pgrep -x nginx >/dev/null || nginx; while sleep 5; do pgrep -x nginx >/dev/null || nginx; done"


def _static_det(app):
    return {"lab_id": LAB, "owner": f"project:{PID}", "template": "static-site", "lifetime": "kept", "app": app,
            "origin": "owner", "state": "ready"}


async def test_a_name_only_keep_of_a_static_site_kept_with_its_own_server_says_replace_it(ctx, fake, scope):
    """§4XO lab_d0ff41eb: kept with `python3 -m http.server` in /srv/site. The host refuses moving a workdir onto
    /app (it always exists), so the keep names the replacement — and sends nothing."""
    scope(ctx)
    bad = _app(name="minecraft-clone", member="site", cmd="python3 -m http.server 8080 --bind 0.0.0.0",
               workdir="/srv/site", health={"http": "/index.html"})
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(bad)))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "minecraft-clone"}})
    s = str(out)
    assert out.status is OutcomeStatus.FAILED and not [c for c in fake.calls if c.method == "PUT"]
    assert "goes to /srv/site, which nothing serves" in s and "cannot take nginx's port 8080" in s
    assert f"`lab destroy lab_id={LAB}`" in s and "params.app {\"name\": \"minecraft-clone\"} only" in s


async def test_a_sound_static_site_with_its_own_health_is_not_broken(ctx, fake, scope):
    """r7 m4: a correctly kept static site with a custom health path is not reset or restarted."""
    scope(ctx)
    good = _app(name="mc", member="site", cmd=_TPL_CMD, workdir="/app", health={"http": "/index.html"})
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(good)))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "mc"}})
    assert "already KEPT with this config" in str(out)


async def test_a_failed_static_deploy_is_not_noted_live(ctx, fake, scope, monkeypatch):
    """r7 m5: the push is noted only after the served-page check."""
    scope(ctx)
    noted = []

    async def note(*a, **k):
        noted.append(a)
    monkeypatch.setattr(L, "_note_project_push", note)
    folder = _site(ctx)
    fake.on("POST", f"/v1/labs/{LAB}/deploy", (200, {"lab_id": LAB, "app": _app(), "probe": {"ok": True}}))
    fake.on("POST", f"/v1/labs/{LAB}/http", (200, {"status": 200, "body_head": "<h1>static site: deploy a folder</h1>"}))
    fake.on("GET", f"/v1/labs/{LAB}", (200, {"lab_id": LAB, "template": "static-site", "app": _app()}))
    out = await _lab(ctx, action="deploy", lab_id=LAB, params={"folder": folder})
    assert out.status is OutcomeStatus.FAILED and noted == []
    fake.on("POST", f"/v1/labs/{LAB}/http", (200, {"status": 200, "body_head": "<!DOCTYPE html><html><head><title>MC"}))
    out = await _lab(ctx, action="deploy", lab_id=LAB, params={"folder": folder})
    assert out.status is OutcomeStatus.OK and len(noted) == 1


async def test_a_name_only_keep_of_a_sound_static_site_changes_nothing(ctx, fake, scope):
    scope(ctx)
    good = _app(name="mc", member="site", cmd=_TPL_CMD, workdir="/app", health={"http": "/"})
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(good)))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "mc"}})
    assert "already KEPT with this config" in str(out) and not [c for c in fake.calls if c.method == "PUT"]


async def test_a_repeated_keep_with_its_own_server_is_refused(ctx, fake, scope):
    scope(ctx)
    good = _app(name="mc", member="site", cmd=_TPL_CMD, workdir="/app", health={"http": "/"})
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(good)))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "mc", "workdir": "/srv/site"}})
    assert "a static-site lab serves itself" in str(out) and not [c for c in fake.calls if c.method == "PUT"]


async def test_r8_a_static_site_with_only_a_wrong_cmd_is_repaired_in_place(ctx, fake, scope):
    scope(ctx)
    bad = _app(name="mc", member="site", cmd="python3 -m http.server 8080", workdir="/app", health={"http": "/"})
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(bad)))
    fake.on("GET", "/v1/templates", (200, {"templates": [{"name": "static-site", "app": {
        "member": "site", "port": 8080, "cmd": _TPL_CMD, "health": {"http": "/"}}}]}))
    fake.on("PUT", f"/v1/labs/{LAB}/app/config", (200, {"app": _app(name="mc"), "probe": {"ok": True},
                                                       "changed": ["cmd"]}))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "mc"}})
    put = [c for c in fake.calls if c.method == "PUT"]
    assert len(put) == 1 and put[0].json == {"cmd": _TPL_CMD}, str(out)


async def test_r8_any_keep_on_a_lab_kept_in_another_folder_says_replace(ctx, fake, scope):
    scope(ctx)
    bad = _app(name="mc", member="site", cmd="python3 -m http.server 8080", workdir="/srv/site")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(bad)))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "mc", "subdir": "dist"}})
    s = str(out)
    assert out.status is OutcomeStatus.FAILED and not [c for c in fake.calls if c.method == "PUT"]
    assert s.index("`lab create template=static-site`") < s.index(f"`lab destroy lab_id={LAB}`")
    assert "drops its /data" in s and "the owner's word" not in s


async def test_r9_the_in_place_fix_puts_port_and_health_back(ctx, fake, scope):
    scope(ctx)
    bad = _app(name="mc", member="site", cmd="python3 -m http.server 8000", workdir="/app", port=8000,
               health={"http": "/health"})
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(bad)))
    fake.on("GET", "/v1/templates", (200, {"templates": [{"name": "static-site", "app": {
        "member": "site", "port": 8080, "cmd": _TPL_CMD, "health": {"http": "/"}}}]}))
    fake.on("PUT", f"/v1/labs/{LAB}/app/config", (200, {"app": _app(name="mc"), "probe": {"ok": True}}))
    await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "mc"}})
    put = [c for c in fake.calls if c.method == "PUT"]
    assert put and put[0].json == {"cmd": _TPL_CMD, "port": 8080, "health": {"http": "/"}}


async def test_r9_no_template_list_is_try_again_not_replace(ctx, fake, scope):
    scope(ctx)
    bad = _app(name="mc", member="site", cmd="python3 -m http.server 8080", workdir="/app")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(bad)))
    fake.on("GET", "/v1/templates", L.LabsNoAnswer("timeout"))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "mc"}})
    assert out.status is OutcomeStatus.UNRESOLVED and "lab destroy" not in str(out)
    assert not [c for c in fake.calls if c.method == "PUT"]


async def test_r9_a_deploy_on_a_cmd_only_lab_says_keep_again(ctx, fake, scope):
    scope(ctx)
    folder = _site(ctx)
    bad = _app(name="mc", member="site", cmd="python3 -m http.server 8080", workdir="/app")
    fake.on("POST", f"/v1/labs/{LAB}/deploy", (200, {"lab_id": LAB, "app": _app(member="site"), "probe": {"ok": True}}))
    fake.on("POST", f"/v1/labs/{LAB}/http", (200, {"status": 200, "body_head": "<h1>static site: deploy a folder</h1>"}))
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(bad)))
    out = await _lab(ctx, action="deploy", lab_id=LAB, params={"folder": folder})
    s = str(out)
    assert out.status is OutcomeStatus.FAILED and "Keep it again with params.app" in s and "lab destroy" not in s


async def test_r10_no_usable_template_is_replace_not_try_again(ctx, fake, scope):
    scope(ctx)
    bad = _app(name="mc", member="site", cmd="python3 -m http.server 8080", workdir="/app")
    fake.on("GET", f"/v1/labs/{LAB}", (200, _static_det(bad)))
    fake.on("GET", "/v1/templates", (200, {"templates": [{"name": "web", "app": {}}]}))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "mc"}})
    assert out.status is OutcomeStatus.FAILED and "lab destroy" in str(out)
    fake.on("GET", "/v1/templates", (500, {"error": "x"}))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {"name": "mc"}})
    assert out.status is OutcomeStatus.UNRESOLVED and "lab destroy" not in str(out)


async def test_battery_k1_a_first_keep_with_its_own_server_is_refused(ctx, fake, scope):
    scope(ctx)
    det = {"lab_id": LAB, "owner": f"project:{PID}", "template": "static-site", "lifetime": "disposable",
           "origin": "owner", "state": "ready"}
    fake.on("GET", f"/v1/labs/{LAB}", (200, det))
    out = await _lab(ctx, action="keep", lab_id=LAB, params={"app": {
        "name": "mc", "member": "site", "port": 8080, "cmd": "python3 -m http.server 8080", "workdir": "/srv/site"}})
    assert "a static-site lab serves itself" in str(out)
    assert not [c for c in fake.calls if c.method in ("POST", "PUT")]


def test_battery_k12_k15_broken_reads_only_static_sites_and_the_port():
    assert L._static_site_broken("python-app", {"workdir": "/srv", "cmd": "python3 app.py"}) == ""
    assert "its port is 8000" in L._static_site_broken("static-site", {"workdir": "/app", "cmd": _TPL_CMD,
                                                                       "member": "site", "port": 8000})
    assert L._static_site_broken("static-site", {"workdir": "/app", "cmd": _TPL_CMD, "member": "site",
                                                 "port": 8080}) == ""
