"""§5AO — the page side of the client review: the service worker keeps no keyed document, an image
with a non-web source is no link, and a Stop that finds the request finished says nothing alarming."""
import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("GHOST_API_KEY", "test-ghost-key")
_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src"), str(_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import interface.server as server  # noqa: E402
from tests.helpers import eval_js  # noqa: E402

KEY = "TEST-KEY-NOT-REAL"
# what the web server answers for "/": the key sits in an inline script
DOC = f'<html><head><script>window.GHOST_API_KEY="{KEY}";</script></head><body>Ghost</body></html>'

# A worker scope with a Cache Storage that can list and delete, as a browser's can.
_SCOPE = """
const handlers = {}, stores = new Map(), fetched = [];
const keyOf = (r) => typeof r === 'string' ? new URL(r, 'https://ghost.test').href : r.url;
globalThis.caches = {
    open: async (name) => {
        if (!stores.has(name)) stores.set(name, new Map());
        const m = stores.get(name);
        return {
            add: async (req) => { const r = await fetch(req); m.set(keyOf(req), r); },
            put: async (req, res) => { m.set(keyOf(req), res); },
            match: async (req) => m.get(keyOf(req)),
            keys: async () => [...m.keys()].map((u) => new Request(u)),
            delete: async (req) => m.delete(keyOf(req)),
        };
    },
    keys: async () => [...stores.keys()],
    delete: async (n) => stores.delete(n),
};
globalThis.self = {
    addEventListener: (ev, fn) => { handlers[ev] = fn; },
    location: { origin: 'https://ghost.test' },
    skipWaiting: () => {},
    clients: { claim: async () => {}, matchAll: async () => [], openWindow: async () => {} },
    registration: {},
};
const DOC = %s;
// a page load, as the browser hands it to the worker (node's Request refuses the mode)
const nav = (url) => ({ url, method: 'GET', mode: 'navigate' });
globalThis.fetch = async (req) => {
    const u = new URL(typeof req === 'string' ? req : req.url);
    fetched.push(u.pathname);
    if (globalThis.__offline) throw new TypeError('Failed to fetch');
    return u.pathname === '/' ? new Response(DOC, { status: 200, headers: { 'Content-Type': 'text/html' } })
        : new Response('asset ' + u.pathname, { status: 200 });
};
const run = async (name, extra) => { const waits = []; let answer;
    handlers[name](Object.assign({ waitUntil: (p) => waits.push(p), respondWith: (p) => { answer = p; } }, extra));
    await Promise.all(waits); const r = await answer; await new Promise((ok) => setTimeout(ok, 10)); return r; };
// every stored body, by cache and address
const stored = async () => { const out = {}; for (const [n, m] of stores) for (const [u, r] of m) out[n + ' ' + new URL(u).pathname + new URL(u).search] = await r.clone().text(); return out; };
new Function(%s).call(globalThis);
"""


def _worker():
    """The worker as the web server serves it: the real list, which names "/"."""
    return _SCOPE % (json.dumps(DOC), json.dumps(server._render_sw()))


def test_the_keyed_document_is_never_stored():
    """Fails where install and every load of "/" wrote the document, key and all, to Cache Storage."""
    out = eval_js(_worker() + """
await run('install', {});
const afterInstall = await stored();
const r = await run('fetch', { request: nav('https://ghost.test/?key=k') });
const page = await r.text();
await run('fetch', { request: new Request('https://ghost.test/') });
const s = await stored();
""", "({ afterInstall: Object.values(afterInstall), paths: Object.keys(s).map((k) => k.split(' ')[1]), bodies: Object.values(s), page })")
    assert out["page"] == DOC, "the page itself must still arrive"
    assert len(out["paths"]) >= 9, "the static files are still stored"
    assert all(p.startswith("/static/") for p in out["paths"]), out["paths"]
    assert not any(KEY in b for b in out["afterInstall"] + out["bodies"])


def test_a_navigation_is_never_stored_even_for_a_static_address():
    out = eval_js(_worker() + """
await run('fetch', { request: nav('https://ghost.test/static/app.js?v=1') });
const navKept = Object.keys(await stored()).length;
await run('fetch', { request: new Request('https://ghost.test/static/app.js?v=1') });
const asked = fetched.length;
const again = await run('fetch', { request: new Request('https://ghost.test/static/app.js?v=1') });
""", "({ nav: navKept, kept: Object.keys(await stored()).length, asked, after: fetched.length, body: await again.text() })")
    assert out["nav"] == 0 and out["kept"] == 1
    assert out["after"] == out["asked"] and out["body"] == "asset /static/app.js", "a stored file is served without the network"


def test_offline_the_page_is_a_note_without_the_key():
    """Fails where the stored document was served offline with no check of who asks."""
    out = eval_js(_worker() + """
await run('install', {});
await run('fetch', { request: nav('https://ghost.test/') });
globalThis.__offline = true;
const r = await run('fetch', { request: nav('https://ghost.test/?key=k') });
""", "({ status: r.status, type: r.headers.get('Content-Type'), keep: r.headers.get('Cache-Control'), text: await r.text() })")
    assert out["status"] == 503 and out["type"].startswith("text/html") and out["keep"] == "no-store"
    assert "cannot be reached" in out["text"].lower() or "unreachable" in out["text"].lower()
    assert KEY not in out["text"] and "GHOST_API_KEY" not in out["text"] and "<script" not in out["text"]
    assert '<a href=""' in out["text"], "the retry link asks for the same address again"


def test_a_document_an_earlier_worker_stored_is_removed_on_activate():
    out = eval_js(_worker() + """
await run('install', {});
const name = [...stores.keys()][0];
const c = await caches.open(name);
await c.put(new Request('https://ghost.test/'), new Response(DOC));
await c.put(new Request('https://ghost.test/?key=k'), new Response(DOC));
stores.set('ghost-shell-old', new Map([['https://ghost.test/', new Response(DOC)]]));
const before = Object.keys(await stored()).length;
await run('activate', {});
const s = await stored();
""", "({ before, paths: Object.keys(s).map((k) => k.split(' ')[1]), names: [...stores.keys()], bodies: Object.values(s) })")
    assert out["before"] - len(out["paths"]) == 3
    assert len(out["names"]) == 1 and len(out["paths"]) >= 9
    assert all(p.startswith("/static/") for p in out["paths"]) and not any(KEY in b for b in out["bodies"])


# ── an image whose source is not a web address ──────────────────────────────

_SOURCES = [
    ("data:text/html,<script>alert(1)</script>", False),
    ("data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==", False),
    ("blob:https://eva.example.ts.net:8443/1f0e", False),
    ("file:///etc/hosts", False),
    ("ftp://files.example/a.png", False),
    ("javascript:alert(1)", False),
    ("https://pictures.example/a.png", True),
    ("http://pictures.example/a.png", True),
    ("//pictures.example/a.png", True),
]


@pytest.mark.parametrize("copy", ["app.js", "dash/shared.js"])
def test_only_a_web_address_becomes_a_link(copy):
    """Fails where `<img src="data:text/html,…">` came out as a link that opens the document in a new tab."""
    M = pytest.importorskip("tests.test_4ml_interfaces")
    from tests.helpers import extract_js_function
    fn = extract_js_function((M.STATIC / copy).read_text(encoding="utf-8"), "_neutraliseRemoteImages")
    html = "".join(f'<p><img src="{s.replace(chr(34), "&quot;")}" alt="chart {i}"></p>' for i, (s, _) in enumerate(_SOURCES))
    # the function under its own name, so app.js's copy on the page is not the one that runs
    script = ("(() => { const f = (" + fn.replace("function _neutraliseRemoteImages", "function") + ");"
              " const d = document.createElement('div'); d.innerHTML = f(" + json.dumps(html) + ");"
              " return [...d.querySelectorAll('p')].map((p) => ({ text: p.textContent, imgs: p.querySelectorAll('img').length,"
              " href: p.querySelector('a') ? p.querySelector('a').getAttribute('href') : null })); })()")
    res, got = asyncio.run(M._run_page(script))
    assert len(res) == len(_SOURCES) and not got
    for i, ((src, link), r) in enumerate(zip(_SOURCES, res)):
        assert r["imgs"] == 0 and f"chart {i}" in r["text"] and "not loaded" in r["text"], (src, r)
        assert r["href"] == (src if link else None), (src, r)


def test_own_images_and_inline_pictures_stay_images():
    M = pytest.importorskip("tests.test_4ml_interfaces")
    html = '<img src="/api/download/a.png" alt="a"><img src="data:image/png;base64,iVBORw0KGgo=" alt="b">'
    script = ("(() => { const d = document.createElement('div'); d.innerHTML = _neutraliseRemoteImages(" + json.dumps(html) + ");"
              " return { imgs: d.querySelectorAll('img').length, links: d.querySelectorAll('a').length }; })()")
    res, _ = asyncio.run(M._run_page(script))
    assert res == {"imgs": 2, "links": 0}


# ── the dashboard's Stop ────────────────────────────────────────────────────

def _stop(status, body):
    import test_interface_dash as D
    if D._node is None:
        pytest.skip("node is not installed")
    return D._js("""
const asked = [];
globalThis.fetch = async (u, o) => { asked.push([String(u), o.method]); return new Response(%s, { status: %d, headers: { 'Content-Type': 'application/json' } }); };
let out; try { out = { said: await api.stop('t 1') }; } catch (e) { out = { error: String(e.message) }; }
console.log(JSON.stringify({ ...out, asked }));""" % (json.dumps(json.dumps(body)), status))


@pytest.mark.parametrize("body", [{"detail": "not_found_or_done"}, {"detail": "not found"}, {}])
def test_a_stop_for_a_finished_request_is_not_a_failure(body):
    """Fails where the 404 was thrown, and the page said the stop did not reach the agent."""
    out = _stop(404, body)
    assert out.get("said") == {"finished": True}, out
    assert out["asked"] == [["/api/chat/cancel/t%201", "POST"]]


def test_a_stop_that_fails_still_fails_and_one_that_works_is_passed_on():
    assert "error" in _stop(502, {"detail": "agent unreachable"})
    assert "error" in _stop(401, {"detail": "no key"})
    assert _stop(200, {"agent": {"cancelled": True}}) == {"said": {"agent": {"cancelled": True}}, "asked": [["/api/chat/cancel/t%201", "POST"]]}


def _dash():
    pytest.importorskip("playwright.sync_api")
    import test_interface_dash_sessions as H
    return H


@pytest.fixture(scope="module")
def browser():
    H = _dash()
    yield from H.browser.__wrapped__()


@pytest.fixture
def page(browser):
    yield from _dash().page.__wrapped__(browser)


@pytest.mark.parametrize("status,alarm", [(404, False), (502, True)])
def test_the_page_says_nothing_alarming_when_stop_finds_the_request_finished(page, status, alarm):
    """The whole page: Stop lands just after the web server let the request go."""
    H = _dash()
    page.agent.slow_stop = [None]
    H._live_stream(page)
    H._ask(page)
    page.wait_for_function("!!window.__push")
    page.click("#go")
    page.wait_for_timeout(600)
    assert len(page.agent.slow_stop) == 2
    page.agent.slow_stop[1].fulfill(status=status, body=json.dumps({"detail": "not found"}), content_type="application/json")
    page.wait_for_function("document.querySelector('#go').title === 'Send'")
    said = page.inner_text("body")
    assert ("Stop did not reach the agent" in said) is alarm, said[-400:]
