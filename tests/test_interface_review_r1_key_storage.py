"""Review r1, finding 1, in Chromium: both pages against the real web server on a port of its own.

The server writes the key into a page only for a request that proves it (the key link). A reload shows only
the page cookie and gets the page without the key: the page then works from the key it stored in
`localStorage` on the keyed visit. A browser that holds the cookie and no stored key (which is what a
service on another port can make of the cookie) gets a message and sends no API call.

World where these fail: the page still expects the key in the document, so a reload leaves it with no key
(every call 401); or the server still writes it for the cookie.
"""
import socket
import threading
import time
from urllib.parse import urlsplit

import httpx
import pytest
import uvicorn

from tests.browser_page import chromium  # noqa: F401  (the browser, or a skip)
from tests.test_interface_review_f1_f7 import server
from interface import webpush_notify

KEY = server.GHOST_API_KEY
TOKEN = server._page_cookie_token()


def _agent(req):
    p = req.url.path
    if p == "/api/sessions":
        return httpx.Response(200, json={"enabled": True, "sessions": []})
    if p == "/api/turns":
        return httpx.Response(200, json={"turns": []})
    if p == "/api/notifications/pending":
        return httpx.Response(200, json={"enabled": True, "records": [], "watermark": 0})
    if p == "/api/health":
        return httpx.Response(200, json={"status": "ok"})
    return httpx.Response(200, json={})


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The web server on an ephemeral 127.0.0.1 port: no background jobs, the agent an in-process double,
    and no file of the real installation read or written."""
    tmp = tmp_path_factory.mktemp("r1-key")
    mp = pytest.MonkeyPatch()
    mp.setattr(webpush_notify, "_SUBS_FILE", tmp / "push_subs.json")
    mp.setattr(webpush_notify, "_VAPID_FILE", tmp / "vapid.json")
    mp.setattr(webpush_notify, "_vapid_cache", None)
    mp.setattr(webpush_notify, "_vapid_signer", None)
    client = httpx.AsyncClient(transport=httpx.MockTransport(_agent), timeout=server._chat_timeout())
    mp.setattr(server, "_get_http_client", lambda: client)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(200):
        if srv.started:
            break
        time.sleep(0.05)
    assert srv.started
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    th.join(10)
    mp.undo()


class _Watch:
    """Every request and socket of a browser context, as the browser sent them."""

    def __init__(self, ctx):
        self.requests, self.sockets = [], []
        ctx.on("request", self.requests.append)
        ctx.on("page", lambda pg: pg.on("websocket", lambda ws: self.sockets.append(ws.url)))

    def api(self):
        return [r for r in self.requests if urlsplit(r.url).path.startswith("/api/")]

    def clear(self):
        del self.requests[:], self.sockets[:]


def _wait(page, what, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if what():
            return True
        page.wait_for_timeout(100)
    return bool(what())


_UP = dict.fromkeys(("/", "/dash"), "window.__ready === true")


@pytest.mark.parametrize("path", ["/", "/dash"])
def test_a_page_opened_with_the_key_link_still_works_after_a_reload_without_it(chromium, site, path):  # noqa: F811
    ctx = chromium.new_context()
    watch = _Watch(ctx)
    page = ctx.new_page()
    try:
        # 1. the key link: the server writes the key, the page stores it
        first = page.goto(f"{site}{path}?key={KEY}")
        assert first.status == 200 and f"window.GHOST_API_KEY=\"{KEY}\"" in first.text()
        page.wait_for_function(_UP[path], timeout=30_000)
        assert _wait(page, lambda: len(watch.api()) >= 1)
        assert page.evaluate("localStorage.getItem('ghost_api_key')") == KEY
        assert "key=" not in page.url
        assert {r.headers.get("x-ghost-key") for r in watch.api()} == {KEY}

        # 2. a reload: the browser shows the cookie only, and the page it gets holds no key
        watch.clear()
        again = page.goto(f"{site}{path}")
        assert again.status == 200 and KEY not in again.text() and 'window.GHOST_API_KEY=""' in again.text()
        assert [(c["value"], c["httpOnly"]) for c in ctx.cookies() if c["name"] == server._PAGE_COOKIE] == [(TOKEN, True)]
        page.wait_for_function(_UP[path], timeout=30_000)
        assert _wait(page, lambda: len(watch.api()) >= 1)
        page.wait_for_timeout(500)
        calls = watch.api()
        assert calls and {r.headers.get("x-ghost-key") for r in calls} == {KEY}       # every call carries the key
        assert page.evaluate("document.getElementById('key-needed')") is None
        assert page.evaluate("window.GHOST_API_KEY") == KEY
        manifest = page.evaluate("document.querySelector('link[rel=\"manifest\"]').getAttribute('href')")
        assert manifest == f"/manifest.webmanifest?key={KEY}"
        # the worker stored no document: neither page is in Cache Storage
        kept = page.evaluate("""async () => { const out = []; for (const name of await caches.keys()) {
            for (const req of await (await caches.open(name)).keys()) out.push(new URL(req.url).pathname); } return out; }""")
        assert "/" not in kept and "/dash" not in kept
    finally:
        ctx.close()


@pytest.mark.parametrize("path", ["/", "/dash"])
def test_a_browser_with_the_cookie_and_no_stored_key_is_told_and_calls_nothing(chromium, site, path):  # noqa: F811
    ctx = chromium.new_context()
    ctx.add_cookies([{"name": server._PAGE_COOKIE, "value": TOKEN, "url": site}])
    watch = _Watch(ctx)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        got = page.goto(f"{site}{path}")
        assert got.status == 200 and KEY not in got.text()
        page.wait_for_selector("#key-needed", state="visible", timeout=30_000)
        said = page.inner_text("#key-needed")
        assert said.endswith(f"{site}{path}?key=<your key>") and KEY not in said
        page.wait_for_timeout(2500)                          # past the page's first polls
        assert [urlsplit(r.url).path for r in watch.api()] == []
        assert watch.sockets == []
        assert not any("x-ghost-key" in r.headers for r in watch.requests)
        assert page.evaluate("localStorage.getItem('ghost_api_key')") is None
        assert page.evaluate("document.getElementById('nogl').hidden") is True
        assert errors == []

        # the key link heals it, for this visit and the next
        watch.clear()
        page.goto(f"{site}{path}?key={KEY}")
        page.wait_for_function(_UP[path], timeout=30_000)
        page.goto(f"{site}{path}")
        page.wait_for_function(_UP[path], timeout=30_000)
        assert _wait(page, lambda: len(watch.api()) >= 1)
        assert page.evaluate("document.getElementById('key-needed')") is None
        assert {r.headers.get("x-ghost-key") for r in watch.api()} == {KEY}
    finally:
        ctx.close()


def test_every_control_of_the_running_page_has_a_name(chromium, site):  # noqa: F811
    """A button that holds only an icon says nothing to a screen reader; four get their name from the scripts."""
    ctx = chromium.new_context()
    page = ctx.new_page()
    try:
        page.goto(f"{site}/dash?key={KEY}")
        page.wait_for_function(_UP["/dash"], timeout=30_000)
        seen, nameless = page.evaluate("""() => {
          const all = [...document.querySelectorAll('button, select, textarea, input:not([type=file])')];
          const named = e => (e.getAttribute('aria-label') || e.title || e.textContent || (e.labels && [...e.labels].map(l => l.textContent).join('')) || '').trim();
          return [all.length, all.filter(e => e.tagName === 'BUTTON' ? !named(e) : !(e.getAttribute('aria-label') || e.title || e.labels?.length)).map(e => e.id || e.outerHTML)];
        }""")
        assert seen >= 20 and nameless == []
    finally:
        ctx.close()
