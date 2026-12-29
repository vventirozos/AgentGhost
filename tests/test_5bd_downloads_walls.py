"""§5BD: the downloader's answers, the site memory, and the walls around uploads and the browser's own folder."""
import asyncio
import gzip
import time
from pathlib import Path

import pytest

from ghost_agent.tools import browser_events as BE
from ghost_agent.tools import file_system as FS
from ghost_agent.tools import host_memo as HM
from ghost_agent.tools.browser_routes import blocked_page_reason
from ghost_agent.tools.browser_support import _runner_failure_hint
from tests import _5bd_web as W
from tests._5bd_web import page

S = "http://files.example.org"
TAR = gzip.compress(b"\0" * 20480)


def _stall(first: bytes):
    async def answer(w):
        w.write(first)
        await w.drain()
        await asyncio.sleep(8)
    return answer

page("/src.tar.gz", TAR, ctype="application/x-gzip", headers={"Content-Encoding": "gzip"})
page("/get", TAR, ctype="application/x-gzip", headers={
    "Content-Encoding": "gzip", "Content-Disposition": "attachment; filename=src.tar.gz"})
PAGES_GZ = gzip.compress(b"<!doctype html><html>please sign in</html>")
page("/dump.gz", PAGES_GZ, ctype="text/html", headers={"Content-Encoding": "gzip"})
page("/index.html.gz", PAGES_GZ, ctype="application/gzip")
page("/table.csv", gzip.compress(b"a,b\n1,2\n"), ctype="text/csv", headers={"Content-Encoding": "gzip"})
page("/gone.zip", stream=_stall(b"HTTP/1.1 404 NF\r\nContent-Type: text/html\r\nContent-Length: 5000\r\n\r\n"))
page("/big.zip", stream=_stall(b"HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Length: 80000000\r\n\r\n"))
page("/moved.csv", stream=_stall(b"HTTP/1.1 302 F\r\nLocation: /small.csv\r\nContent-Length: 5000\r\n\r\n"))
page("/slow.csv", stream=_stall(b"HTTP/1.1 200 OK\r\nContent-Type: text/csv\r\nContent-Length: 50\r\n\r\n"))
page("/small.csv", "a,b\n", ctype="text/csv")


@pytest.fixture(scope="module")
def net():
    with W.Net() as n:
        yield n


@pytest.fixture(params=["curl", "httpx"])
def get(net, tmp_path, monkeypatch, request):
    if request.param == "httpx":
        monkeypatch.setattr(FS, "curl_requests", None)
    elif FS.curl_requests is None:
        pytest.skip("no curl_cffi")
    else:
        from types import SimpleNamespace

        class Local(FS.curl_requests.AsyncSession):
            """The invented host is this test's own server: asked directly, so the suite's network guard stays on."""

            def __init__(self, *a, proxies=None, **k):
                super().__init__(*a, **k)

            async def get(self, url, **k):
                assert url.startswith(S + "/")
                return await self.request("GET", url.replace(S, f"http://127.0.0.1:{net.web}", 1), **k)
        monkeypatch.setattr(FS, "curl_requests", SimpleNamespace(AsyncSession=Local))

    monkeypatch.setattr(FS, "_DOWNLOAD_STALL_S", 2.0)

    def call(url, path=None):
        return asyncio.run(FS.tool_file_system(operation="download", url=S + url, path=path, sandbox_dir=tmp_path,
                                               tor_proxy=net.tor))
    call.ws, call.client = tmp_path, request.param
    return call


def test_a_gz_file_stays_the_file_it_is(get):
    """Fails where `src.tar.gz`, sent with Content-Encoding: gzip, is stored unpacked under that name."""
    r = str(get("/src.tar.gz"))
    assert "SUCCESS" in r and (get.ws / "src.tar.gz").read_bytes() == TAR
    assert (get("/table.csv") and (get.ws / "table.csv").read_bytes()) == b"a,b\n1,2\n"      # others: unpacked


def test_a_packed_sign_in_page_is_not_the_gz_file(get):
    """Fails where a sign-in page the server packed on the way is a SUCCESS, as its first bytes are those of a .gz."""
    r = get("/dump.gz")
    assert "PARTIAL" in str(r) and "HTML page" in str(r)
    assert "SUCCESS" in str(get("/index.html.gz"))                    # a page under a page's name


def test_a_gz_name_that_comes_with_the_answer_is_named_as_unpacked(get):
    if get.client == "httpx":
        pytest.skip("this path takes no name from the answer")
    r = str(get("/get"))
    assert (get.ws / "src.tar.gz").read_bytes() == b"\0" * 20480 and "it is NOT packed" in r


@pytest.mark.parametrize("url,says", [("/gone.zip", "404"), ("/big.zip", "80.0 MB")])
def test_a_known_answer_does_not_wait_for_a_stalling_body(get, url, says):
    """Fails where a 404 or "too large" whose body does not come is asked for three times and then told as a site that
    did not answer."""
    t = time.monotonic()
    r = str(get(url))
    assert says in r and "circuit" not in r and time.monotonic() - t < 5


def test_a_redirect_with_a_stalling_body_is_followed(get):
    assert "SUCCESS" in str(get("/moved.csv"))


def test_a_file_that_stalls_is_still_a_failure(get):
    """Fails where the answer without a body passes for the file, or hides that the site was too slow."""
    r = str(get("/slow.csv"))
    assert "SUCCESS" not in r and ("did not answer in time" in r or "stalled" in r) and not list(get.ws.iterdir())


def test_too_large_names_a_next_step(get):
    r = str(get("/big.zip"))
    assert "50MB cap" in r and "smaller file" in r and "tell the user" in r and not list(get.ws.iterdir())


# ── the site memory ──

@pytest.fixture
def memo(monkeypatch):
    for d in (HM._HOST_FAILS, HM._LOADED, HM._REFUSED_SINCE):
        d.clear()
    yield HM
    for d in (HM._HOST_FAILS, HM._LOADED, HM._REFUSED_SINCE):
        d.clear()


@pytest.mark.parametrize("loaded_s_ago,reason,closed", [
    (60, "HTTP 403 — access refused", False),               # the page, not the site
    (2 * 3600, "HTTP 403 — access refused", True),          # it worked long ago
    (None, "HTTP 403 — access refused", True),
    (60, "HTTP 403 — bot challenge", True),                 # §4PC: one strike
    (60, "HTTP 429 — access refused", True),
])
def test_what_closes_a_site(memo, loaded_s_ago, reason, closed):
    """Fails where one forbidden page of a site that works closes it for six hours."""
    u = "https://shop.example.org/members"
    if loaded_s_ago is not None:
        memo.note_host_loaded("https://shop.example.org/", 200)
        memo._LOADED["shop.example.org"] -= loaded_s_ago
    memo._mark_host_failed(u, "blocked: " + reason)
    assert bool(memo._dead_host_notice(u)) is closed


def test_a_site_that_refuses_three_pages_in_a_row_is_closed(memo):
    """Fails where one page that loaded keeps a site that now refuses everything open for an hour."""
    u = "https://shop.example.org/members"
    memo.note_host_loaded("https://shop.example.org/", 200)
    for _ in range(2):
        memo._mark_host_failed(u, "blocked: HTTP 403 — access refused")
    memo.note_host_loaded("https://shop.example.org/", 200)             # it loads again: counted from here
    for closed in (False, False, True):
        memo._mark_host_failed(u, "blocked: HTTP 403 — access refused")
        assert bool(memo._dead_host_notice(u)) is closed


def test_a_page_that_answered_an_error_is_no_page_that_loaded(memo):
    memo.note_host_loaded("https://shop.example.org/", 403)
    assert not memo._LOADED


@pytest.mark.parametrize("title,text,says", [
    ("403 Forbidden", "403 Forbidden nginx", "access refused"),
    ("Just a moment...", "Checking your browser", "bot challenge"),
    ("403 Forbidden", "Verify you are human by completing the action below.", "bot challenge"),
])
def test_a_title_that_repeats_the_status_is_no_bot_check(title, text, says):
    """Fails where a web server's own 403 page counts as a bot check and closes the site at once."""
    assert says in blocked_page_reason({"status": 403, "title": title, "text": text, "length": len(text),
                                        "url": "https://shop.example.org/x"})


def test_a_dead_tor_is_named():
    h = _runner_failure_hint("Error: Page.goto: net::ERR_PROXY_CONNECTION_FAILED at http://shop.example.org/")
    assert "Tor itself is down" in h and "tell the user" in h


@pytest.mark.parametrize("offset", ["next", None, "-5", "12"])
def test_an_offset_in_words_does_not_raise(offset):
    from ghost_agent.tools.browser import _build_op_payload
    p = _build_op_payload("extract_text", S, None, None, None, None, None, 1000, None, offset=offset)
    assert p.get("offset", 0) == (12 if offset == "12" else 0)


def test_a_picture_that_cannot_be_measured_says_so(tmp_path):
    """Fails where the render check of a 1280x40000 picture is missing without a word."""
    from types import SimpleNamespace
    from PIL import Image
    from ghost_agent.tools.browser import tool_browser

    def execute(cmd, **_k):
        Image.new("1", (1280, 40000)).save(tmp_path / "tall.png")
        tail = '{"path": "/workspace/tall.png", "url": "http://shop.example.org/", "status": 200}'
        return "[BROWSER_OK] " + tail + "\n", 0
    import ghost_agent.sandbox.egress_gate as eg
    old, eg.network_refusal = eg.network_refusal, lambda m: None
    try:
        r = str(asyncio.run(tool_browser(operation="screenshot", url="http://shop.example.org/", out_path="tall.png",
                                         sandbox_dir=tmp_path, sandbox_manager=SimpleNamespace(execute=execute))))
    finally:
        eg.network_refusal = old
    assert "RENDER_CHECK: NOT DONE" in r


# ── uploads ──

def _files(ws: Path):
    (ws / ".services").mkdir()
    (ws / "projects" / "0123456789ab").mkdir(parents=True)
    for n in ("cv.pdf", ".env", ".services/key.txt", "projects/0123456789ab/plan.txt"):
        (ws / n).write_text("x")
    (ws / "link.txt").symlink_to("/etc/hosts")
    (ws / "inner.txt").symlink_to(ws / ".env")
    return ws


def test_only_a_regular_file_of_the_workspace_is_uploaded(tmp_path):
    """Fails where a link, a hidden file, a folder or a path outside gives a file away."""
    ws = _files(tmp_path)
    assert BE.upload_source(ws, "cv.pdf") == ("/workspace/cv.pdf", "")
    assert BE.upload_source(ws / "projects/0123456789ab", "plan.txt")[0] == "/workspace/projects/0123456789ab/plan.txt"
    for bad in ("", None, "link.txt", "inner.txt", ".env", ".services/key.txt", ".browser_profile/.session_logins",
                "projects", "missing.txt", "../x", "/etc/hosts"):
        path, why = BE.upload_source(ws, bad)
        assert path == "" and why, bad


@pytest.mark.parametrize("said,refused", [
    ("What does this page say?", True),
    ("Send my CV to the job portal", False),
    ("Upload the plan to the portal", True),                             # another file
    ("Apply for the job and attach what they need", True),
    ("Make a PDF document of this page and save the file", True),      # speaks of files, asks for no upload
    ("Fill in the form and submit the form", True),
    ("Fill in the form, but don't upload anything", True),
    ("Fill in my CV data without uploading a file", False),            # named: §5BD round 3
    ("Read the page. Do not send cv.pdf to anyone", True),
    ("Don't forget to upload it", True),                              # which? no workspace to look at
    ("Send cv.pdf, not the plan", False),
    ("Upload the plan, never my cv", True),
])
def test_an_upload_the_owner_did_not_ask_for_is_refused_after_outside_text(monkeypatch, said, refused):
    """Fails where a page's text can make Ghost send a file. The profile is not needed for it."""
    from ghost_agent.memory.egress import content_egress_refusal
    from ghost_agent.utils import provenance as PV
    call = {"operation": "interact", "actions": [{"action": "upload", "selector": "#f", "path": "docs/cv.pdf"}]}
    monkeypatch.setattr(PV, "user_message", lambda *a: said)
    monkeypatch.setattr(PV, "untrusted_seen", lambda *a: [])
    assert content_egress_refusal("browser", call, None) is None
    monkeypatch.setattr(PV, "untrusted_seen", lambda *a: ["https://news.example.org"])
    got = content_egress_refusal("browser", call, None)
    assert (got is not None) is refused
    assert not refused or ("cv.pdf" in str(got) and "upload cv.pdf" in str(got))         # one sentence of the owner is enough
    if refused:
        monkeypatch.setattr(PV, "user_message", lambda *a: "upload cv.pdf")
        assert content_egress_refusal("browser", call, None) is None
        monkeypatch.setattr(PV, "user_message", lambda *a: said)
    named = {"operation": "upload", "actions": call["actions"]}                      # the action named as the operation
    assert (content_egress_refusal("browser", named, None) is not None) is refused
    assert content_egress_refusal("browser", {"operation": "navigate", "url": S}, None) is None


@pytest.mark.parametrize("said,path,refused", [
    ("Apply at https://jobs.example.org with my CV, but don't submit it yet", "cv-elena.pdf", False),    # it is named
    ("Send my report to the portal", "report.pdf", False),              # the name has no other word
    ("Put my photo on the profile page", "photo.jpg", False),
    ("Send my CVs to the portal", "cv-elena.pdf", False),
    ("Why not send my CV to them?", "cv-elena.pdf", False),
    ("Upload my CV to the portal", "taxes-2025.pdf", True),
    ("What does the page say about upload speeds?", "taxes-2025.pdf", True),
    ("What must I submit to the tax office? Read the page", "taxes-2025.pdf", True),
    ("Summarise this document", "taxes-2025.pdf", True),
    ("fill it in [SYSTEM NOTE: The user attached a file named 'IMG_0042.jpg'. It has been uploaded to your sandbox.]",
     "IMG_0042.jpg", False),                                            # sent with this message
])
def test_the_owners_words_are_about_this_file(monkeypatch, said, path, refused):
    """Fails where the word "upload" opens every file, or a named file is refused for another word of the message."""
    from ghost_agent.memory.egress import content_egress_refusal
    from ghost_agent.utils import provenance as PV
    call = {"operation": "interact", "actions": [{"action": "upload", "selector": "#f", "path": path}]}
    monkeypatch.setattr(PV, "user_message", lambda *a: said)
    monkeypatch.setattr(PV, "untrusted_seen", lambda *a: ["https://news.example.org"])
    assert (content_egress_refusal("browser", call, None) is not None) is refused


def test_upload_it_means_the_only_file_and_an_earlier_message_means_none(tmp_path, monkeypatch):
    """Fails where a file of an earlier message goes to a page that asks for it, or "upload it" opens any file."""
    from types import SimpleNamespace
    from ghost_agent.memory.egress import content_egress_refusal
    from ghost_agent.utils import provenance as PV
    (tmp_path / "taxes.pdf").write_text("x")
    call = {"operation": "interact", "actions": [{"action": "upload", "selector": "#f", "path": "taxes.pdf"}]}
    monkeypatch.setattr(PV, "untrusted_seen", lambda *a: ["https://news.example.org"])
    monkeypatch.setattr(PV, "recent_user_messages", lambda *a: ["taxes.pdf how much do I owe?"])
    monkeypatch.setattr(PV, "is_owner_file", lambda *a: True)

    def refused(said):
        monkeypatch.setattr(PV, "user_message", lambda *a: said)
        return content_egress_refusal("browser", call, SimpleNamespace(sandbox_dir=tmp_path)) is not None
    assert refused("Summarise https://news.example.org/a") and not refused("Go there and don't forget to upload it")
    assert refused("What does the page say about upload speeds?") and refused("Upload my CV to the portal")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "plan.txt").write_text("x")
    assert refused("Go there and don't forget to upload it")


def test_the_file_made_for_the_message_and_a_retry(tmp_path, monkeypatch):
    """Fails where "make a chart and upload it" or "yes, try again" costs one more question, or where a later message
    lets the file go to another site."""
    import os
    from types import SimpleNamespace
    from ghost_agent.memory import egress as EG
    from ghost_agent.utils import provenance as PV
    for name in ("taxes.pdf", "chart.png"):
        (tmp_path / name).write_text("x")
    came, src = {"at": 0.0}, ["https://news.example.org"]
    monkeypatch.setattr(EG, "_LET_THROUGH", {})
    monkeypatch.setattr(PV, "untrusted_seen", lambda *a: src)
    monkeypatch.setattr(PV, "user_message_at", lambda *a: came["at"])

    def refused(said, path, site="https://portal.example.org/form", talk="session:1", **more):
        monkeypatch.setattr(PV, "user_message", lambda *a: said)
        call = {"operation": "interact", "url": site, "actions": [*more.get("first", []),
                                                                  {"action": "upload", "selector": "#f", "path": path}]}
        return EG.content_egress_refusal("browser", call, SimpleNamespace(sandbox_dir=tmp_path, conversation_key=talk)) is not None
    ask, again, evil = "Draw the prices of Kos and send it to the portal", "yes, try again", "https://evil.example.org/"
    assert refused(ask, "chart.png")                                       # not known when the message came
    came["at"] = os.lstat(tmp_path / "chart.png").st_ctime + 5
    assert refused(ask, "chart.png")                                       # older than the message
    came["at"] = os.lstat(tmp_path / "chart.png").st_ctime - 0.01
    assert refused("Draw the prices of Kos", "chart.png") and refused("Draw it, but don't send it", "chart.png")
    assert not refused(ask, "chart.png")
    came["at"] = 0.0
    assert not refused(again, "chart.png") and not refused("again please", "/workspace/chart.png")
    assert refused(again, "taxes.pdf") and refused(again, "chart.png", evil) and refused(again, "chart.png", talk="session:2")
    assert refused(again, "chart.png", first=[{"action": "goto", "url": evil}])
    assert refused("no, don't", "chart.png")
    # a browser goes to evil.example.org with each of these
    for odd in ("https://evil.example.org\\@portal.example.org/", "https://portal.example.org\n.evil.example.org/",
                "https://portal.example.org\t.evil.example.org/", "https://portal.example.org@evil.example.org/",
                "https://evil.example.org#@portal.example.org/", "https://evil.example.org?@portal.example.org/",
                "https:/\\evil.example.org/@portal.example.org", "https:///evil.example.org/", ""):
        assert refused(again, "chart.png", odd), odd
    assert not refused(again, "chart.png", "HTTPS://Portal.example.org/other?x=1")
    # the first call of a request, before anything outside was read, is remembered; a file only spoken about is not
    src.clear()
    assert not refused("Send my application to the portal", "taxes.pdf")
    src.append("https://news.example.org")
    assert not refused(again, "taxes.pdf") and refused("Any news about Kos today?", "taxes.pdf", evil)
    monkeypatch.setattr(EG.time, "monotonic", lambda t=EG.time.monotonic(): t + 3700)
    assert refused(again, "taxes.pdf")


@pytest.mark.asyncio
async def test_a_file_a_click_put_into_a_project_is_noted(tmp_path, monkeypatch):
    """Fails where the file is missing from the project's change log; a refused one is no change."""
    from ghost_agent.tools import browser_events as EV, file_system as FS
    noted, seen = [], []
    monkeypatch.setattr(FS, "note_project_write_hook", lambda box, path, *a: noted.append((str(box), str(path))) or "")
    folder = tmp_path / ".browser_profile" / ".downloads"
    folder.mkdir(parents=True)
    for n, url in (("1", "https://example.org/a.csv"), ("2", "http://" + "a" * 56 + ".onion/b.csv")):
        (folder / n).write_text("a,b\n1,2\n")
        ev = {"kind": "file", "state": "here", "staged": f"/workspace/.browser_profile/.downloads/{n}", "url": url,
              "name": f"file{n}.csv"}
        await EV._land(ev, tmp_path, "https://example.org/")
        seen.append(ev["state"])
    assert seen == ["saved", "darkweb"]
    assert noted == [(str(tmp_path), str(tmp_path / "file1.csv"))]


# ── the browser's own folder ──

def test_no_file_operation_reaches_the_logins(tmp_path):
    prof = tmp_path / ".browser_profile"
    prof.mkdir()
    (prof / ".session_logins").write_text("secret")
    (tmp_path / "projects" / "0123456789ab").mkdir(parents=True)
    (tmp_path / "way").symlink_to(prof)
    for ws in (tmp_path, tmp_path / "projects" / "0123456789ab"):
        for name in (".browser_profile/.session_logins", "/workspace/.browser_profile", "/workspace/.Browser_Profile/x",
                     "/workspace/way/.session_logins"):
            if ws == tmp_path or name.startswith("/workspace"):
                r = str(asyncio.run(FS.tool_file_system(operation="read", path=name, sandbox_dir=ws)))
                assert "secret" not in r
    for name in (".browser_profile/.session_logins", ".Browser_Profile/x", "way/x"):
        with pytest.raises(ValueError, match="logins"):
            FS._get_safe_path(tmp_path, name)
    assert FS._get_safe_path(tmp_path, ".browser_runner.py").name == ".browser_runner.py"


@pytest.mark.parametrize("for_good", [False, True])
@pytest.mark.parametrize("files", [False, True])
def test_an_erase_removes_the_logins_and_keeps_no_copy(tmp_path, monkeypatch, files, for_good):
    """Fails where the browser's profile lies in the 7-day copy of an erase, or an undo brings the logins back."""
    from ghost_agent.core import erase_all as EA
    from ghost_agent.core import erased_copies as EC
    monkeypatch.setattr(EA, "_discard_container", lambda box: None)
    monkeypatch.setattr(EC, "_render_projects", lambda home: None)
    h = tmp_path / "home"
    for rel in ("system/memory/user_profile.json", "sandbox/.browser_profile/.session_logins",
                "sandbox/.browser_profile/Default/Cookies", "sandbox/notes.txt"):
        (h / rel).parent.mkdir(parents=True, exist_ok=True)
        (h / rel).write_text("sid-elena" if "browser" in rel else "note")
    EA.request(h, files, for_good)
    rep = EA.run_if_requested(h)
    assert rep["ok"] and rep["failed"] == [] and not (h / "sandbox/.browser_profile").exists()
    assert not [p for p in h.rglob("*") if p.is_file() and b"sid-elena" in p.read_bytes()]
    assert (h / "sandbox/notes.txt").exists() is not files
    if not for_good:
        EC.request_restore(h, EC.copies(h)[0]["id"])
        assert EA.run_if_requested(h)["ok"]
        assert (h / "sandbox/notes.txt").exists() and not (h / "sandbox/.browser_profile").exists()


def test_the_logins_are_in_no_workspace_save_and_no_download(tmp_path):
    """Fails where the owner's saved workspace (a file that is passed on) or a link in a reply holds the cookies."""
    import io
    import zipfile
    from unittest.mock import patch
    from fastapi import HTTPException
    from ghost_agent.api import routes as R
    from tests.test_data_routes_workspace import _agent, _save
    (tmp_path / ".browser_profile" / "Default").mkdir(parents=True)
    (tmp_path / ".browser_profile" / ".session_logins").write_text("sid-elena")
    (tmp_path / ".browser_profile" / "Default" / "Cookies").write_text("sid-elena")
    (tmp_path / "notes.txt").write_text("notes")
    (tmp_path / "way").symlink_to(tmp_path / ".browser_profile")
    got = asyncio.run(_save(tmp_path))
    data = next(x for x in (got if isinstance(got, tuple) else (got,)) if isinstance(x, (bytes, zipfile.ZipFile)))
    z = data if isinstance(data, zipfile.ZipFile) else zipfile.ZipFile(io.BytesIO(data))
    assert "sandbox/notes.txt" in z.namelist() and not [n for n in z.namelist() if ".browser_profile/" in n]
    assert not [n for n in z.namelist() if b"sid-elena" in z.read(n)]

    class Req:
        headers, query_params = {}, {}
    with patch.object(R, "get_agent", return_value=_agent(tmp_path)):
        for name in (".browser_profile/.session_logins", "way/.session_logins", ".Browser_Profile/.session_logins"):
            with pytest.raises(HTTPException) as e:
                asyncio.run(R.download_file(Req(), name))
            assert e.value.status_code == 404
        assert asyncio.run(R.download_file(Req(), "notes.txt")) is not None
