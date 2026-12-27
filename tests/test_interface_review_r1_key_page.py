"""Review r1, findings 1, 5 and 6a at the server, and the page's key module under node.

World where finding 1 fails: a request that shows only the page cookie gets the document with the master key
written into it. A browser sends that cookie to every port of the host, so a service on another port that
received it asks for `/` and reads the key.

Now: the document carries the key only for a request that itself proves the key. The page keeps it in
`localStorage` (static/key.js). The Chromium half is tests/test_interface_review_r1_key_storage.py.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from tests.test_interface_review_f1_f7 import (  # noqa: F401  (fixtures and the harness)
    _Req, _api_routes, _auth, _iface, _isolated, agent, server,
)

KEY = server.GHOST_API_KEY
TOKEN = server._page_cookie_token()
KEY_JS = Path(server.static_dir) / "key.js"


def _with_cookie(value):
    c = TestClient(server.app)
    c.cookies.set(server._PAGE_COOKIE, value)
    return c


def _inline_key(html):
    m = re.search(r"window\.GHOST_API_KEY=(\"(?:[^\"\\]|\\.)*\");", html)
    return json.loads(m.group(1)) if m else None


def _has_key(response):
    return KEY in response.text or any(KEY in v for v in response.headers.values())


def test_the_key_under_test_is_not_a_substring_of_the_page():
    """The walks below look for the key as text: it must not occur in a page by accident."""
    for page in ("index.html", "dash/index.html"):
        assert KEY not in (Path(server.static_dir) / page).read_text()
    assert len(KEY) >= 8 and KEY not in TOKEN


def _open_routes():
    """Every GET route outside /api that takes no path parameter, from the app itself."""
    return sorted(r.path for r in server.app.routes
                  if isinstance(r, APIRoute) and "GET" in r.methods and not r.path.startswith("/api/") and "{" not in r.path)


def test_the_walk_sees_the_pages():
    assert {"/", "/dash", "/manifest.webmanifest", "/sw.js"} <= set(_open_routes())


@pytest.mark.parametrize("page", ["/", "/dash"])
def test_the_cookie_alone_gets_the_page_without_the_key(page):
    r = _with_cookie(TOKEN).get(page)
    assert r.status_code == 200 and not _has_key(r)
    assert _inline_key(r.text) == ""                         # written, and empty: the page then reads its own storage
    assert "manifest.webmanifest" not in r.text              # the link carries the key: the page adds it itself
    assert len(r.text) > 2000 and "</html>" in r.text        # the same page otherwise


def test_what_the_cookie_alone_can_fetch_holds_the_key_nowhere(agent):
    """What a service on another port can do with the cookie a browser sent it: every route and every static
    file of the two pages, asked for with the cookie and with the token as the key."""
    c = _with_cookie(TOKEN)
    asked = []
    for path in _open_routes() + [p for m, p, _r in _api_routes() if m == "GET"]:
        for headers in ({}, {"X-Ghost-Key": TOKEN}):
            r = c.get(path, headers=headers)
            asked.append((path, r.status_code))
            assert not _has_key(r), path
    statics = [f"/static/{p.relative_to(server.static_dir)}" for p in Path(server.static_dir).rglob("*")
               if p.suffix in (".js", ".html", ".css", ".json", ".webmanifest")]
    assert len(statics) > 20
    for path in statics:
        assert not _has_key(c.get(path)), path
    opened = sorted({p for p, status in asked if status == 200})
    assert opened == ["/", "/api/push/vapid", "/apple-touch-icon-precomposed.png", "/apple-touch-icon.png", "/dash",
                      "/favicon.ico", "/sw.js"]
    assert agent.seen == []                                  # and nothing reached the agent


@pytest.mark.parametrize("page", ["/", "/dash"])
@pytest.mark.parametrize("proof", ["url", "header", "old cookie", "url beside the token"])
def test_a_request_that_proves_the_key_gets_it_and_the_token_cookie(page, proof):
    if proof == "url":
        r = TestClient(server.app).get(page, params={"key": KEY})
    elif proof == "header":
        r = _with_cookie(TOKEN).get(page, headers={"X-Ghost-Key": KEY})
    elif proof == "old cookie":
        r = _with_cookie(KEY).get(page)                      # from before the derived token: replaced below
    else:
        r = _with_cookie(TOKEN).get(page, params={"key": KEY})
    assert r.status_code == 200 and _inline_key(r.text) == KEY
    link = re.search(r'<link rel="manifest" href="([^"]+)">', r.text).group(1)
    assert link == f"/manifest.webmanifest?key={KEY}" + ("&page=dash" if page == "/dash" else "")
    cookie = r.headers["set-cookie"]
    assert f"{server._PAGE_COOKIE}={TOKEN};" in cookie and KEY not in cookie


@pytest.mark.parametrize("page", ["/", "/dash"])
def test_a_wrong_proof_is_refused_and_a_wrong_header_beside_the_token_proves_nothing(page):
    assert _with_cookie(TOKEN).get(page, params={"key": "wrong"}).status_code == 401
    assert TestClient(server.app).get(page, headers={"X-Ghost-Key": "wrong"}).status_code == 401
    assert TestClient(server.app).get(page, headers={"X-Ghost-Key": TOKEN}).status_code == 401
    r = _with_cookie(TOKEN).get(page, headers={"X-Ghost-Key": "wrong"})
    assert r.status_code == 200 and _inline_key(r.text) == "" and not _has_key(r)


def test_the_old_raw_key_cookie_does_not_open_the_vapid_route_until_a_page_load_replaced_it():
    assert _with_cookie(KEY).get("/api/push/vapid").status_code == 401
    page = _with_cookie(KEY).get("/")                        # the page load sets the token …
    new = re.search(re.escape(server._PAGE_COOKIE) + r"=([^;]+)", page.headers["set-cookie"]).group(1)
    assert page.status_code == 200 and new == TOKEN
    assert _with_cookie(new).get("/api/push/vapid").status_code == 200       # … which the route takes


# ── static/key.js, executed ──────────────────────────────────────────────────────────────────────

_WIN = """
const mem = new Map(STORED);
const links = [];
const made = [];
const win = {
  location: { origin: 'https://eve.example.ts.net', pathname: PATH },
  localStorage: BROKEN ? { getItem() { throw new Error('denied'); }, setItem() { throw new Error('denied'); } }
    : { getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => { mem.set(k, String(v)); } },
  document: { querySelector: (q) => (q === 'link[rel="manifest"]' ? links[0] || null : null),
              getElementById: (id) => made.find((e) => e.id === id) || null,
              createElement: (tag) => ({ tag, style: {}, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; } }),
              head: { appendChild: (e) => links.push(e) }, body: { appendChild: (e) => made.push(e) } },
};
if (INLINE !== undefined) win.GHOST_API_KEY = INLINE;
"""


def _key_js(inline, stored=None, path="/", broken=False, expr="null"):
    node = shutil.which("node")
    assert node, "node is needed to execute interface/static/key.js"
    undefined = inline is None
    src = (f"import * as K from {json.dumps(KEY_JS.as_uri())};\n"
           + _WIN.replace("STORED", json.dumps([["ghost_api_key", stored]] if stored is not None else []))
                 .replace("PATH", json.dumps(path)).replace("BROKEN", json.dumps(broken))
                 .replace("INLINE", "undefined" if undefined else json.dumps(inline))
           + "const missingFirst = K.keyMissing(win);\nconst key = K.apiKey(win);\n"
           + f"const extra = {expr};\n"
           + "console.log(JSON.stringify({ key, missing: K.keyMissing(win), missingFirst, again: K.apiKey(win), global: win.GHOST_API_KEY ?? null,"
             " stored: BROKEN_ ? null : (mem.get('ghost_api_key') ?? null), links: links.map((l) => [l.rel, l.href]), extra }));\n"
             .replace("BROKEN_", json.dumps(broken)))
    out = subprocess.run([node, "--input-type=module", "-e", src], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_the_key_the_server_wrote_is_the_key_and_is_stored():
    got = _key_js("k-elena")
    assert got["key"] == got["again"] == got["global"] == got["stored"] == "k-elena" and got["missing"] is False
    assert _key_js("k-new", stored="k-old")["stored"] == "k-new"            # a rotated key replaces the stored one


def test_an_empty_key_from_the_server_is_filled_from_storage():
    got = _key_js("", stored="k-elena")
    assert got["key"] == got["again"] == "k-elena" and got["missing"] is False and got["missingFirst"] is False
    assert got["global"] == "k-elena"                # the name the fetch wrapper and the dashboard's `call` read


def test_no_key_anywhere_is_missing_and_stays_empty():
    got = _key_js("")
    assert got == {**got, "key": "", "again": "", "global": "", "stored": None, "missing": True, "missingFirst": True}
    assert _key_js("", broken=True)["missing"] is True                       # storage that throws is no storage
    assert _key_js("k-elena", broken=True)["key"] == "k-elena"               # … and the written key still works


def test_the_bare_static_file_is_not_a_page_that_lost_its_key():
    """No server wrote anything into it (`GHOST_API_KEY` is not there at all): it runs as it did."""
    got = _key_js(None)
    assert got["key"] == "" and got["missing"] is False and got["global"] is None


@pytest.mark.parametrize("path, tail", [("/", ""), ("/dash", "&page=dash")])
def test_the_manifest_link_is_added_from_the_stored_key_once(path, tail):
    got = _key_js("", stored="k elena/+", path=path, expr="[K.ensureManifest(win) !== null, K.ensureManifest(win) !== null]")
    assert got["links"] == [["manifest", "/manifest.webmanifest?key=k%20elena%2F%2B" + tail]] and got["extra"] == [True, False]
    assert _key_js("", path=path, expr="K.ensureManifest(win)")["links"] == []          # no key: no link


def test_the_message_says_how_to_open_the_page():
    got = _key_js("", path="/dash", expr="[K.showKeyNeeded(win), K.showKeyNeeded(win)].map((e) => [e.id, e.attrs.role, e.textContent]).concat([made.length])")
    box = got["extra"][0]
    assert box[:2] == ["key-needed", "alert"] and box[2].endswith("https://eve.example.ts.net/dash?key=<your key>")
    assert got["extra"][2] == 1                       # shown twice, one element


# ── finding 5: the size of a download, under a name the gzip layer leaves alone ──────────────────

async def test_a_download_states_its_size_where_a_compressed_answer_keeps_it(agent):
    body = b'{"x":' + b"1" * 5000 + b"}"

    def answers(req):
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})
    agent.on(answers)
    async with _iface() as c:
        async with c.stream("GET", "/api/download/trip.chart.json", headers={"Accept-Encoding": "gzip"}) as packed:
            wire = b"".join([part async for part in packed.aiter_raw()])
        plain = await c.get("/api/download/trip.chart.json", headers={"Accept-Encoding": "identity"})
    assert packed.headers["content-encoding"] == "gzip" and len(wire) < 500
    assert "content-length" not in packed.headers                           # what the page used to read
    assert packed.headers["x-ghost-file-size"] == plain.headers["x-ghost-file-size"] == str(len(body))


async def test_a_download_the_agent_sent_encoded_states_no_size(agent):
    import gzip
    packed = gzip.compress(b"a,b\n" + b"1,2\n" * 2000)

    def answers(req):
        return httpx.Response(200, content=packed, headers={"content-type": "text/csv", "content-encoding": "gzip",
                                                            "content-length": str(len(packed))})
    agent.on(answers)
    async with _iface() as c:
        r = await c.get("/api/download/table.csv", headers={"Accept-Encoding": "identity"})
    assert r.status_code == 200 and "x-ghost-file-size" not in r.headers


def test_the_dashboard_reads_the_size_from_the_new_header_first():
    """The size check of dash/ui.js, executed: the function is taken from the file and run under node."""
    from tests.helpers import eval_js
    src = (Path(server.static_dir) / "dash" / "ui.js").read_text()
    m = re.search(r"const fileSize=.*?;\n", src)
    js = m.group(0) + "const H = (o) => ({ headers: { get: (k) => (k in o ? o[k] : null) } });\n"
    assert eval_js(js, "[fileSize(H({'x-ghost-file-size': '6000000'})), fileSize(H({'content-length': '41'})),"
                       " fileSize(H({'x-ghost-file-size': '7', 'content-length': '41'})), fileSize(H({}))]") == [6000000, 41, 7, 0]


# ── finding 6a: a name that is not ASCII ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", ["Ελένα", "Hélène", "Μάρκος Παπαδόπουλος", "李娜", "Elena"])
async def test_a_members_name_in_any_script_reaches_the_agent_as_it_was_sent(agent, name):
    raw = name.encode("utf-8")
    async with _iface({"X-Ghost-Key": KEY, "X-Ghost-Requester": "member", "X-Ghost-Member": raw}) as c:
        r = await c.get("/api/sessions")
    assert r.status_code == 200
    assert dict(agent.to_agent()[0].headers.raw)[b"X-Ghost-Member"] == raw


@pytest.mark.parametrize("value", ["El\x00ena", "El\x1fena", "Elena\x7f", "El\tena", "El\rena", "El\nena", "E" * 129,
                                   "Ε" * 65])
def test_a_control_character_or_an_over_long_mark_is_still_refused(value):
    as_starlette_reads_it = value.encode("utf-8").decode("latin-1")
    with pytest.raises(Exception) as e:
        server._agent_headers(_Req({}, {"X-Ghost-Member": as_starlette_reads_it}))
    assert getattr(e.value, "status_code", None) == 400


# ── review round 2: the static copy of a page ────────────────────────────────────────────────────

def test_the_bare_static_file_does_not_take_the_stored_key():
    """`/static/index.html` is served to anyone and no server wrote a key field into it. With the key
    a keyed visit had stored it ran as a full owner page, inside any page that framed it."""
    got = _key_js(None, stored="k-elena", expr="K.ensureManifest(win)")
    assert got["key"] == got["again"] == "" and got["global"] is None and got["links"] == []
    assert got["stored"] == "k-elena"                                      # read by nobody, changed by nobody


@pytest.mark.parametrize("path", ["/static/index.html", "/static/dash/index.html"])
def test_the_static_copy_of_a_page_is_not_to_be_framed(path):
    from starlette.testclient import TestClient
    r = TestClient(server.app).get(path)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert r.headers.get("x-frame-options") == "DENY" and r.headers.get("referrer-policy") == "no-referrer"
    js = TestClient(server.app).get("/static/key.js")
    assert js.status_code == 200 and "x-frame-options" not in js.headers
