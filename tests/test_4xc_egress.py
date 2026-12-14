"""§4XC (reader B): host-side egress — ONE "may this host go direct?" classifier,
an async backstop the uvloop event loop cannot bypass, and the small leaks
(NO_PROXY, `SOCKS5://`, yt-dlp → ffmpeg, urllib system proxies, argparse
abbreviations, an IPv6 Tor endpoint, the tailnet in the SSRF test).

Every behavioural test here names the world in which it fails: the pre-§4XC
helpers (`compute_tor_proxy`, `url_needs_tor` each kept their own rule).
"""
from __future__ import annotations

import ast
import asyncio
import http.server
import logging
import os
import pathlib
import socket
import socketserver
import sys
import threading

import httpx
import pytest

from ghost_agent.utils import egress_guard as g

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "ghost_agent"
TOR = "socks5://127.0.0.1:9050"


# --------------------------------------------------------------------------
# 1. the classifier's decision table
# --------------------------------------------------------------------------
# host → may it go DIRECT?
DECISIONS = {
    "127.0.0.1": True, "10.1.2.3": True, "172.16.0.9": True, "192.168.1.1": True,
    "100.64.0.5": True, "100.127.255.1": True,            # the tailnet (CGNAT)
    "169.254.169.254": True, "fe80::1": True,             # link-local: local for EGRESS
    "::1": True, "[::1]": True, "fd7a:115c:a1e0::5": True, "::ffff:10.0.0.1": True,
    "0.0.0.0": True, "224.0.0.251": True, "239.255.255.250": True, "ff02::fb": True,
    "localhost": True, "LOCALHOST": True,
    "nova": True, "ghost-node": True,                     # bare names = LAN infrastructure
    # public — through Tor
    "8.8.8.8": False, "2606:4700::1111": False, "192.0.2.1": False,
    "134744072": False, "0x08080808": False, "010.8.8.8": False, "127.1": False,
    "2002:808:808::1": False, "2002:a00:1::1": False,     # 6to4, even of a private v4
    "2001::1": False,                                     # Teredo
    "64:ff9b::808:808": False, "64:ff9b:1::1": False,     # NAT64 (well-known + local-use)
    "::ffff:8.8.8.8": False,
    "nova.lan": False, "printer.local": False, "x.internal": False, "box.home": False,
    "h.tailnet-example.ts.net": False, "example.com": False,
    "http": False, "https": False, "": False,
    # §4XC r1: an ABSOLUTE single label is a TLD apex at the public root
    "to.": False, "ai.": False, "nova.": False, "nova..": False, "localhost.": False,
    # §4XC r1: the OS resolver does not do RFC 6761 for *.localhost
    "app.localhost": False, "localhost.attacker.example": False,
    # §4XC r1: only 0.0.0.0 of 0/8; only link-/site-scoped multicast
    "0.8.8.8": False, "0.0.0.1": False, "224.0.1.1": False, "232.1.1.1": False,
    "233.252.0.1": False, "ff0e::1": False, "ff05::2": False,
}


@pytest.mark.parametrize("host,direct", sorted(DECISIONS.items()))
def test_classifier_decision_table(host, direct, monkeypatch):
    monkeypatch.delenv("GHOST_LAN_HOSTS", raising=False)
    assert g.host_is_local(host) is direct


def test_operator_lan_hosts_opt_a_dotted_name_in(monkeypatch):
    monkeypatch.setenv("GHOST_LAN_HOSTS", "nova.lan, gpu.home.example")
    assert g.host_is_local("nova.lan") and g.host_is_local("GPU.home.example")
    assert not g.host_is_local("other.lan")
    # §4XC r2: the ABSOLUTE spelling of a listed name is a lookup at the public root — never listed
    assert not g.host_is_local("nova.lan.") and not g.host_is_local("GPU.home.example.")
    # never for a credential
    assert not g.host_is_local("nova.lan", credential=True)


def test_credential_policy_is_narrower():
    for h in ("169.254.169.254", "fe80::1", "224.0.0.251", "239.255.255.250", "ff02::fb", "0.0.0.0", "::"):
        assert g.host_is_local(h) and not g.host_is_local(h, credential=True), h
    for h in ("100.64.0.5", "10.0.0.1", "::1", "fd7a::5", "localhost"):
        assert g.host_is_local(h, credential=True), h
    # a secret goes only to the plain spelling (labs §4UD r2/r3)
    assert g.host_is_local("::ffff:10.0.0.1") and not g.host_is_local("::ffff:10.0.0.1", credential=True)
    assert not g.host_is_local("nova.") and not g.host_is_local("nova.", credential=True)   # §4XC r1: absolute


# --------------------------------------------------------------------------
# 2. R5 — every routing surface tells ONE story for ONE input
# --------------------------------------------------------------------------
URLS = [
    "http://127.0.0.1:8088", "http://100.64.0.2:8098/v1/x", "http://nova:8088", "http://[::1]:9/",
    "http://134744072/", "http://0x08080808/", "http://[2002:808:808::1]/", "http://[2001::1]/",
    "http://[64:ff9b:1::1]/", "http://[::ffff:8.8.8.8]/", "https://example.com/hook",
    "http://nova.lan:8000/", "http://printer.local/", "http://localhost.attacker.example/",
    "http://169.254.169.254/latest", "http://[fe80::1]/",
]


@pytest.fixture
def guard_on(monkeypatch):
    monkeypatch.setattr(g, "_INSTALLED", True)
    monkeypatch.delenv("GHOST_LAN_HOSTS", raising=False)
    monkeypatch.delenv("TOR_PROXY", raising=False)


@pytest.mark.parametrize("url", URLS)
def test_one_story_across_routing_surfaces(url, guard_on):
    from ghost_agent.core.llm import compute_tor_proxy
    from ghost_agent.utils.notify import url_needs_tor
    host = g.url_host(url)
    direct = g.host_is_local(host)
    assert (compute_tor_proxy(url, TOR) is None) is direct
    assert (not url_needs_tor(url)) is direct
    assert (g.resolve_egress_proxy(None, url) is None) is direct
    assert g.is_allowed_host(host) is direct


@pytest.mark.parametrize("url", URLS)
def test_labs_key_only_goes_where_the_classifier_says_local(url):
    from ghost_agent.tools.labs import key_refusal
    if key_refusal(url) == "":
        assert g.host_is_local(g.url_host(url), credential=True)


def test_old_helpers_sent_public_addresses_direct_now_through_tor(guard_on):
    """The pre-§4XC compute_tor_proxy / url_needs_tor answered None / False
    (DIRECT) for each of these; the system resolver maps the first two to
    8.8.8.8."""
    from ghost_agent.core.llm import compute_tor_proxy
    from ghost_agent.utils.notify import url_needs_tor
    for url in ("http://134744072/", "http://0x08080808/", "http://[2002:808:808::1]/",
                "http://[2001::1]/", "http://[64:ff9b:1::1]/"):
        assert compute_tor_proxy(url, TOR) == "socks5h://127.0.0.1:9050", url
        assert url_needs_tor(url) is True, url


def test_lan_looking_dotted_name_is_named_once(guard_on, caplog):
    from ghost_agent.core.llm import compute_tor_proxy
    g._HINTED.clear()
    with caplog.at_level(logging.WARNING, logger="GhostAgent"):
        assert compute_tor_proxy("http://gpu.lan:8088", TOR)
        assert compute_tor_proxy("http://gpu.lan:8088/x", TOR)
    hits = [r for r in caplog.records if "gpu.lan" in r.getMessage()]
    assert len(hits) == 1 and "GHOST_LAN_HOSTS" in hits[0].getMessage()
    assert g.lan_name_hint("example.com") == "" and g.lan_name_hint("nova") == ""


# --------------------------------------------------------------------------
# 3. the async backstop (uvloop never reaches the socket patch)
# --------------------------------------------------------------------------
class _Recorder:
    def __init__(self, routes):
        self.routes, self.seen = routes, []

    def __call__(self, request):
        self.seen.append(str(request.url))
        status, headers = self.routes.get(str(request.url), (200, {}))
        return httpx.Response(status, headers=headers, text="ok")


def _run(coro, loop_factory=None):
    loop = (loop_factory or asyncio.new_event_loop)()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _loops():
    out = [asyncio.new_event_loop]
    try:
        import uvloop
        out.append(uvloop.new_event_loop)
    except ImportError:  # pragma: no cover
        pass
    return out


@pytest.mark.parametrize("loop_factory", _loops())
def test_async_client_refuses_a_direct_public_request(loop_factory, guard_on):
    rec = _Recorder({})

    async def go():
        async with g.async_client(transport=httpx.MockTransport(rec)) as c:
            await c.get("http://8.8.8.8/")

    with pytest.raises(g.MandatoryTorError):
        _run(go(), loop_factory)
    assert rec.seen == []                      # refused BEFORE anything was sent


@pytest.mark.parametrize("loop_factory", _loops())
def test_async_client_refuses_a_redirect_hop_to_a_public_host(loop_factory, guard_on):
    rec = _Recorder({"http://127.0.0.1:9/a": (302, {"location": "http://1.1.1.1/b"})})

    async def go():
        async with g.async_client(transport=httpx.MockTransport(rec), follow_redirects=True) as c:
            await c.get("http://127.0.0.1:9/a")

    with pytest.raises(g.MandatoryTorError):
        _run(go(), loop_factory)
    assert rec.seen == ["http://127.0.0.1:9/a"]


def test_async_client_lets_local_and_proxied_requests_through(guard_on):
    rec = _Recorder({})

    async def go():
        async with g.async_client(transport=httpx.MockTransport(rec)) as c:
            assert (await c.get("http://100.64.0.2:8098/x")).status_code == 200
        async with g.async_client(proxy=None, transport=httpx.MockTransport(rec)) as c:
            assert (await c.get("http://nova:8088/")).status_code == 200

    _run(go())
    assert len(rec.seen) == 2


def test_async_client_is_inert_without_the_guard(monkeypatch):
    monkeypatch.setattr(g, "_INSTALLED", False)
    rec = _Recorder({})

    async def go():
        async with g.async_client(transport=httpx.MockTransport(rec)) as c:
            await c.get("http://8.8.8.8/")

    _run(go())
    assert rec.seen == ["http://8.8.8.8/"]


def test_async_client_ignores_proxy_environment(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    c = g.async_client()
    try:
        assert c._trust_env is False
    finally:
        _run(c.aclose())


def _httpx_async_client_calls():
    """(relative path, line) of every `httpx.AsyncClient(` / `AsyncClient(` call."""
    out = []
    for p in sorted(SRC.rglob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                if name == "AsyncClient":
                    out.append((str(p.relative_to(SRC)), node.lineno))
    return out


#: construction sites NOT yet built through `egress_guard.async_client`.
#: Every other one must be — a NEW raw `httpx.AsyncClient(` fails this test.
#: (§4XC hand-off: the parent migrates these files, then empties the entries.)
_RAW_ASYNC_CLIENT_ALLOWED = {
    "utils/egress_guard.py": 1,      # the factory itself
    "core/llm.py": 0,                # migrated (§4XC reconcile): LLM / worker / vision / coding / image / critic nodes
    "tools/vision.py": 0,           # migrated (§4XC leftovers)
    "tools/labs.py": 0,             # migrated (§4XC reconcile)
    "tools/file_system.py": 0,      # migrated (§4XC leftovers)
    "eval/verify_bench.py": 2,       # offline bench harness, not the live agent
    "eval/behavioral.py": 1,         # offline eval harness
}


def test_every_async_client_goes_through_the_factory():
    from collections import Counter
    got = Counter(path for path, _ in _httpx_async_client_calls())
    extra = {p: n for p, n in got.items() if n > _RAW_ASYNC_CLIENT_ALLOWED.get(p, 0)}
    assert not extra, f"raw httpx.AsyncClient outside egress_guard.async_client: {extra}"


# --------------------------------------------------------------------------
# 4. one classifier: no second routing rule anywhere
# --------------------------------------------------------------------------
#: modules that read address properties for something OTHER than "Tor or
#: direct?" — each with its reason. A new reader fails the test.
_ADDRESS_PROPERTY_READERS = {
    "utils/egress_guard.py": "the classifier",
    "utils/helpers.py": "SSRF internal-target test (`_ip_is_internal`), not routing",
    "main.py": "boot WARNING about LAN IPs a macOS daemon cannot reach",
    "tools/browser_runner.py": "runs INSIDE the sandbox (its own SSRF interceptor)",
    "tools/browser_routes.py": "is this a local page for the browser's routes",
    "tools/host_memo.py": "memo key: which sites are Tor-reached",
    "core/link_grounding.py": "is a cited link a public URL",
}


def test_no_second_routing_classifier():
    props = {"is_global", "is_private", "is_link_local"}
    readers = set()
    for p in sorted(SRC.rglob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        if any(isinstance(n, ast.Attribute) and n.attr in props for n in ast.walk(tree)):
            readers.add(str(p.relative_to(SRC)))
    assert readers <= set(_ADDRESS_PROPERTY_READERS), sorted(readers - set(_ADDRESS_PROPERTY_READERS))


def test_routing_helpers_delegate_to_the_classifier(monkeypatch, guard_on):
    """Flip the classifier: every routing helper must flip with it."""
    from ghost_agent.core.llm import compute_tor_proxy
    from ghost_agent.utils.notify import url_needs_tor
    monkeypatch.setattr(g, "host_is_local", lambda *a, **k: False)
    assert compute_tor_proxy("http://127.0.0.1:1/", TOR) is not None
    assert url_needs_tor("http://127.0.0.1:1/") is True
    assert g.is_allowed_host("127.0.0.1") is False
    monkeypatch.setattr(g, "host_is_local", lambda *a, **k: True)
    assert compute_tor_proxy("http://8.8.8.8/", TOR) is None
    assert url_needs_tor("http://8.8.8.8/") is False


# --------------------------------------------------------------------------
# 5. socks5h everywhere, whatever the case
# --------------------------------------------------------------------------
def test_socks5h_normaliser():
    assert g.socks5h("SOCKS5://127.0.0.1:9050") == "socks5h://127.0.0.1:9050"
    assert g.socks5h("Socks5H://h:1") == "socks5h://h:1"
    assert g.socks5h(" socks5://h:1 ") == "socks5h://h:1"
    assert g.socks5h("http://h:1") == "http://h:1" and g.socks5h(None) is None and g.socks5h("") == ""


def test_owned_sites_resolve_names_inside_tor_for_an_uppercase_scheme(monkeypatch):
    from ghost_agent.tools.darkweb_search import _normalize_tor_proxy
    from ghost_agent.utils.notify import OutboundNotifier
    assert _normalize_tor_proxy("SOCKS5://127.0.0.1:9050") == "socks5h://127.0.0.1:9050"
    n = OutboundNotifier(webhook_url="https://example.com/h", tor_proxy="SOCKS5://127.0.0.1:9050")
    assert n._proxy_for("https://example.com/h") == "socks5h://127.0.0.1:9050"


#: files whose case-SENSITIVE `"socks5://"` rewrite is not yet replaced by
#: `egress_guard.socks5h` (§4XC hand-off to the parent). browser.py turns
#: socks5h back into socks5 for Chromium — a different operation.
_CASE_SENSITIVE_SOCKS_ALLOWED = {
    "tools/file_system.py": 0, "tools/vision.py": 0, "tools/subject_photos.py": 0,
    "tools/search.py": 0, "tools/browser.py": 0,
}


def test_no_case_sensitive_socks5_rewrite():
    from collections import Counter
    hits = Counter()
    for p in sorted(SRC.rglob("*.py")):
        rel = str(p.relative_to(SRC))
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("startswith", "replace")
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "socks5://"):
                hits[rel] += 1
            if (isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant)
                    and node.left.value == "socks5://"):
                hits[rel] += 1
    extra = {p: n for p, n in hits.items() if n > _CASE_SENSITIVE_SOCKS_ALLOWED.get(p, 0)}
    assert not extra, extra


# --------------------------------------------------------------------------
# 6. NO_PROXY, urllib system proxies, argparse, IPv6 liveness, SSRF, yt-dlp
# --------------------------------------------------------------------------
class _Direct(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"DIRECT")

    do_POST = do_GET

    def log_message(self, *a):
        pass


@pytest.fixture
def local_server():
    srv = socketserver.TCPServer(("127.0.0.1", 0), _Direct)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_no_proxy_is_removed_under_mandatory_tor(monkeypatch, local_server):
    """libcurl honours NO_PROXY even with an explicit proxy: before §4XC an
    inherited NO_PROXY sent the request DIRECT past a (dead) Tor proxy."""
    from ghost_agent import _env
    curl = pytest.importorskip("curl_cffi.requests")
    monkeypatch.setattr(sys, "argv", ["ghost", "--mandatory-tor"])
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "*")
    _env.ensure_disabled()
    assert "NO_PROXY" not in os.environ and "no_proxy" not in os.environ
    dead = "socks5h://127.0.0.1:1"
    with pytest.raises(Exception):
        curl.get(local_server + "/", proxies={"http": dead, "https": dead}, timeout=3)


def test_no_proxy_kept_when_tor_is_not_mandatory(monkeypatch):
    from ghost_agent import _env
    monkeypatch.setattr(sys, "argv", ["ghost", "--no-mandatory-tor"])
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    _env.ensure_disabled()
    assert os.environ.get("NO_PROXY") == "127.0.0.1"


def test_llm_server_calls_ignore_proxy_environment(monkeypatch, local_server):
    """`urllib.request.urlopen` would send the /tokenize body to the
    configured proxy (here a dead port → URLError); the agent's calls go
    direct."""
    import urllib.request
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setattr(g, "_NO_PROXY_OPENER", None)
    # urlopen caches a module-wide opener built from the proxy env of its FIRST call:
    # undo it, or every later urlopen in this process goes to the dead proxy.
    monkeypatch.setattr(urllib.request, "_opener", None)
    with pytest.raises(Exception):
        urllib.request.urlopen(local_server + "/", timeout=3).read()
    with g.direct_urlopen(local_server + "/", timeout=3) as r:
        assert r.read() == b"DIRECT"


def test_argparse_refuses_abbreviations(monkeypatch):
    from ghost_agent import main
    monkeypatch.setattr(sys, "argv", ["ghost", "--mandatory"])
    with pytest.raises(SystemExit):
        main.parse_args()
    monkeypatch.setattr(sys, "argv", ["ghost", "--no-mandatory-tor"])
    assert main.parse_args().mandatory_tor is False


def test_tor_liveness_on_an_ipv6_endpoint():
    if not socket.has_ipv6:  # pragma: no cover
        pytest.skip("no IPv6")
    s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    try:
        s.bind(("::1", 0))
    except OSError:  # pragma: no cover
        pytest.skip("no ::1")
    s.listen(1)
    port = s.getsockname()[1]
    try:
        assert g.tor_liveness_ok(f"socks5h://[::1]:{port}") is True
        assert g.tor_liveness_ok(f"socks5h://127.0.0.1:{port}") is False
    finally:
        s.close()


def test_ssrf_internal_covers_the_tailnet():
    from ghost_agent.utils.helpers import _ip_is_internal
    assert _ip_is_internal("100.64.0.5") and _ip_is_internal("100.127.1.1")
    assert _ip_is_internal("::ffff:10.0.0.1")
    assert not _ip_is_internal("8.8.8.8")


def test_ytdlp_never_hands_a_download_to_ffmpeg():
    from ghost_agent.memory.youtube_ingest import ytdlp_base_command
    cmd = ytdlp_base_command("socks5h://127.0.0.1:9050")
    i = cmd.index("--downloader")
    assert cmd[i + 1] == "native"
    assert cmd[cmd.index("--proxy") + 1] == "socks5h://127.0.0.1:9050"


# --------------------------------------------------------------------------
# §4XC review round 1 — classifier edges, redirect hops, sync clients
# --------------------------------------------------------------------------
def test_credential_needs_an_operator_listed_bare_name(monkeypatch):
    """An unlisted bare name may be a top-level domain the search domain fails
    to qualify (`ai`, `to`): the key never goes there. Listed → allowed; a listed
    DOTTED name stays refused for a credential."""
    from ghost_agent.tools.labs import key_refusal
    monkeypatch.delenv("GHOST_LAN_HOSTS", raising=False)
    for h in ("ai", "to", "nova", "labhost"):
        assert g.host_is_local(h) and not g.host_is_local(h, credential=True), h
        assert key_refusal(f"http://{h}:8700/v1/health") != "", h
    for h in ("evil.localhost", "app.localhost", "localhost."):
        assert not g.host_is_local(h, credential=True), h
    monkeypatch.setenv("GHOST_LAN_HOSTS", "labhost, nova.lan")
    assert g.host_is_local("labhost", credential=True)
    assert key_refusal("http://labhost:8700/v1/health") == ""
    assert not g.host_is_local("nova.lan", credential=True)
    assert not g.host_is_local("labhost.", credential=True)


def test_explicit_allow_list_is_honoured_and_only_for_its_names():
    assert g.host_is_local("example.com", allow=["example.com"])
    assert g.host_is_local("EXAMPLE.com", allow=["example.com."])
    assert not g.host_is_local("example.com.", allow=["example.com"])    # §4XC r2: absolute never listed
    assert not g.host_is_local("example.org", allow=["example.com"])
    assert g.is_allowed_host("example.com", allow=["example.com"])


def test_socket_guard_extra_allow_and_sendto():
    """The socket guard's `extra_allow` lets exactly the named host through;
    `sendto` to a public address is refused, to a local one is not."""
    uninstall = g.install(TOR, extra_allow=["example.invalid"])
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            with pytest.raises(g.MandatoryTorError):
                s.sendto(b"x", ("8.8.8.8", 53))
            with pytest.raises(g.MandatoryTorError):
                s.sendto(b"x", ("224.0.1.1", 9))        # global multicast is public now
            s.sendto(b"x", ("127.0.0.1", 9))           # local: allowed (UDP, nothing listens)
        finally:
            s.close()
        assert g.is_installed()
        # the original connect is replaced by a recorder: nothing is resolved or sent
        sent = []
        real_connect = g._ORIGINALS["connect"]
        g._ORIGINALS["connect"] = lambda self, addr: sent.append(addr)
        c = socket.socket()
        try:
            c.connect(("example.invalid", 80))          # allowed by extra_allow
            with pytest.raises(g.MandatoryTorError):
                c.connect(("example.org", 80))          # not listed
        finally:
            g._ORIGINALS["connect"] = real_connect
            c.close()
        assert sent == [("example.invalid", 80)]
    finally:
        uninstall()


def _redirecting(mapping):
    def handler(req):
        target = mapping.get(req.url.path)
        if target:
            return httpx.Response(302, headers={"location": target})
        return httpx.Response(200, text="ok")
    return handler


_HOPS = {"/to-tld": "http://ai/x", "/same": "http://nova/ok", "/ip": "http://10.0.0.2/ok",
         "/lo": "http://localhost/ok", "/abs": "http://nova./x", "/listed": "http://gpu/ok",
         "/pub": "http://example.com/x"}
_HOP_OK = {"/same": True, "/ip": True, "/lo": True, "/listed": True,
           "/to-tld": False, "/abs": False, "/pub": False}


@pytest.mark.parametrize("path", sorted(_HOP_OK))
def test_async_redirect_hop_is_held_to_the_stricter_rule(path, guard_on, monkeypatch):
    monkeypatch.setenv("GHOST_LAN_HOSTS", "gpu")

    async def go():
        async with g.async_client(transport=httpx.MockTransport(_redirecting(_HOPS)),
                                  follow_redirects=True) as c:
            return await c.get(f"http://nova{path}")
    if _HOP_OK[path]:
        assert asyncio.run(go()).status_code == 200
    else:
        with pytest.raises(g.MandatoryTorError):
            asyncio.run(go())


@pytest.mark.parametrize("path", sorted(_HOP_OK))
def test_sync_client_holds_the_same_rules(path, guard_on, monkeypatch):
    monkeypatch.setenv("GHOST_LAN_HOSTS", "gpu")
    with g.client(transport=httpx.MockTransport(_redirecting(_HOPS)), follow_redirects=True) as c:
        if _HOP_OK[path]:
            assert c.get(f"http://nova{path}").status_code == 200
        else:
            with pytest.raises(g.MandatoryTorError):
                c.get(f"http://nova{path}")
        with pytest.raises(g.MandatoryTorError):
            c.get("http://example.com/")              # a direct public request, no redirect


def test_a_proxied_client_is_never_refused(guard_on):
    """The hook judges DIRECT clients only: a public request on a client
    with a Tor proxy passes every egress hook (the proxy routes it). The
    hooks are called on a BUILT request — nothing is sent (§4XC r2: a mock
    mount beside the proxy is now refused, see the next test)."""
    async def go():
        async with g.async_client(proxy=TOR) as c:
            req = c.build_request("GET", "https://example.com/")
            for hook in c.event_hooks["request"]:
                await hook(req)
    asyncio.run(go())
    with g.client(proxy=TOR) as c:
        req = c.build_request("GET", "https://example.com/")
        for hook in c.event_hooks["request"]:
            hook(req)


@pytest.mark.parametrize("factory", ["async_client", "client"])
@pytest.mark.parametrize("extra", ["transport", "mounts"])
def test_a_proxy_and_a_bypassing_transport_are_refused_together(factory, extra):
    """§4XC r2 MINOR-1: with a proxy the hook trusts the proxy; a transport=/
    mounts= beside it could carry a public request through a PLAIN transport
    the hook never judges (reviewer: `mounts={"all://": AsyncHTTPTransport()}`)."""
    mock = httpx.MockTransport(lambda r: httpx.Response(200))
    kw = {"transport": mock} if extra == "transport" else {"mounts": {"all://": mock}}
    with pytest.raises(ValueError):
        getattr(g, factory)(proxy=TOR, **kw)
    getattr(g, factory)(**kw)          # without a proxy the hook judges every request: allowed


def test_a_callers_own_hooks_never_replace_the_egress_hook(guard_on):
    called = []

    async def mine(request):
        called.append(request.url.host)

    async def go(url):
        async with g.async_client(transport=httpx.MockTransport(lambda r: httpx.Response(200)),
                                  event_hooks={"request": [mine], "response": []}) as c:
            return await c.get(url)
    with pytest.raises(g.MandatoryTorError):
        asyncio.run(go("http://example.com/"))
    assert asyncio.run(go("http://nova/")).status_code == 200
    assert called == ["nova"]          # ours ran FIRST: the refused request never reached `mine`


def test_a_callers_hook_that_rewrites_the_url_is_checked_again_last(guard_on):
    """§4XC r2 MINOR-2: a caller's request hook runs after our first check; one
    that rewrites ``request.url`` to a public host is caught by the LAST check."""
    async def rewrite(request):
        request.url = httpx.URL("http://evil.example/")
    sent = []

    def rec(r):
        sent.append(r.url.host)
        return httpx.Response(200)

    async def go():
        async with g.async_client(transport=httpx.MockTransport(rec), event_hooks={"request": [rewrite]}) as c:
            return await c.get("http://nova/")
    with pytest.raises(g.MandatoryTorError):
        asyncio.run(go())

    def rewrite_sync(request):
        request.url = httpx.URL("http://evil.example/")
    with g.client(transport=httpx.MockTransport(rec), event_hooks={"request": [rewrite_sync]}) as c:
        with pytest.raises(g.MandatoryTorError):
            c.get("http://nova/")
    assert sent == []


def test_the_redirect_marker_runs_before_a_callers_response_hooks(guard_on):
    """The redirect marker is the FIRST response hook: a caller's response hook
    that raises on a redirect (or reads it) never stops the next hop from being
    marked and held to the hop rule."""
    def first(resp):
        assert resp.request.extensions.get(g._HOP_KEY) == "nova", "marker must already be set"
    responses = {"/": httpx.Response(302, headers={"Location": "http://10.0.0.9/x"})}

    def handler(r):
        return responses.get(r.url.path, httpx.Response(200))
    with g.client(transport=httpx.MockTransport(handler), follow_redirects=True,
                  event_hooks={"response": [lambda resp: first(resp) if resp.status_code == 302 else None]}) as c:
        assert c.get("http://nova/").status_code == 200


def test_sync_client_ignores_proxy_environment(monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    with g.client() as c:
        assert c.trust_env is False


def test_a_backslash_in_the_authority_has_no_trusted_host(guard_on):
    """`http://evil.com\\@nova/` is `nova` to urlparse/httpx/curl, `evil.com` to
    Chromium: no host is trusted → Tor everywhere."""
    from ghost_agent.core.llm import compute_tor_proxy
    from ghost_agent.utils.notify import url_needs_tor
    url = "http://evil.com\\@nova/"
    assert g.url_host(url) == ""
    assert not g.url_is_local(url)
    assert g.resolve_egress_proxy(None, url) is not None
    assert compute_tor_proxy(url, TOR) is not None
    assert url_needs_tor(url) is True


def test_an_absolute_single_label_url_goes_through_tor(guard_on):
    from ghost_agent.core.llm import compute_tor_proxy
    for url in ("http://to./", "http://AI.:80/x", "http://nova../"):
        assert g.url_host(url).endswith("."), url
        assert compute_tor_proxy(url, TOR) is not None, url
        assert g.resolve_egress_proxy(None, url) is not None, url
    assert compute_tor_proxy("http://nova:8088/", TOR) is None


def _sync_httpx_calls():
    """(path, line) of every `httpx.Client(` and module-level `httpx.get/post/
    put/patch/delete/head/request/stream(` call in src."""
    out = []
    for p in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "httpx"
                    and node.func.attr in ("Client", "get", "post", "put", "patch", "delete",
                                           "head", "request", "stream", "options")):
                out.append((str(p.relative_to(SRC)), node.lineno))
    return out


_RAW_SYNC_HTTPX_ALLOWED = {"utils/egress_guard.py": 1}   # the sync factory itself


def test_every_sync_httpx_call_goes_through_the_factory():
    from collections import Counter
    got = Counter(path for path, _ in _sync_httpx_calls())
    extra = {p: n for p, n in got.items() if n > _RAW_SYNC_HTTPX_ALLOWED.get(p, 0)}
    assert not extra, f"raw sync httpx outside egress_guard.client: {extra}"


def test_the_sync_enumeration_fires_on_a_planted_call(tmp_path, monkeypatch):
    planted = tmp_path / "ghost_agent"
    planted.mkdir()
    (planted / "x.py").write_text("import httpx\nhttpx.get('http://a')\nwith httpx.Client() as c: pass\n")
    monkeypatch.setattr(sys.modules[__name__], "SRC", planted)
    assert len(_sync_httpx_calls()) == 2


# --------------------------------------------------------------------------
# §4XC round 2
# --------------------------------------------------------------------------
@pytest.fixture
def no_dns(monkeypatch):
    """Any name lookup in these tests is a bug (a cleartext query): it raises."""
    def _boom(*a, **k):
        raise AssertionError(f"a DNS lookup was attempted: {a[:1]}")
    monkeypatch.setattr(socket, "getaddrinfo", _boom)


@pytest.mark.parametrize("host", ["10.0.0.5.", "127.0.0.1.", "192.168.1.1.", "100.64.0.5.", "[::1.]"])
def test_an_ip_spelled_with_a_trailing_dot_is_a_name_not_a_local_address(host, monkeypatch, no_dns):
    """§4XC r2 MAJOR: `10.0.0.5.` is NOT numeric to getaddrinfo (AI_NUMERICHOST
    fails) — it is resolved as a NAME in cleartext and connected wherever the
    answer points. Public, for routing, credentials and hops."""
    monkeypatch.delenv("GHOST_LAN_HOSTS", raising=False)
    assert not g.host_is_local(host)
    assert not g.host_is_local(host, credential=True)
    assert not g.host_is_local(host, allow=[host.rstrip(".")])
    from ghost_agent.core.llm import compute_tor_proxy
    bare = host.strip("[]")
    url = f"http://[{bare}]:8080/" if ":" in bare else f"http://{bare}:8080/"
    if g.url_host(url):                            # httpx/urlparse may reject `[::1.]` outright: fine
        assert compute_tor_proxy(url, TOR) == "socks5h://127.0.0.1:9050"


def test_a_redirect_hop_to_an_absolute_ip_is_refused(guard_on, no_dns):
    hops = {"/": httpx.Response(302, headers={"Location": "http://10.0.0.6./x"})}
    sent = []

    def handler(r):
        sent.append(r.url.host)
        return hops.get(r.url.path, httpx.Response(200))
    with g.client(transport=httpx.MockTransport(handler), follow_redirects=True) as c:
        with pytest.raises(g.MandatoryTorError):
            c.get("http://10.0.0.5/")
    assert sent == ["10.0.0.5"]
    assert not g._hop_target_allowed("127.0.0.1.", "nova")
    assert not g._hop_target_allowed("nova.", "nova")


def test_a_listed_name_admits_only_its_plain_spelling(monkeypatch, guard_on):
    """§4XC r2 MINOR-3 + the entry rule: entries fold case and drop ONE trailing
    dot (`Nova.` lists `nova`); the host's absolute spelling never matches."""
    monkeypatch.setenv("GHOST_LAN_HOSTS", "GPU.Lan.,Labhost")
    assert g.host_is_local("gpu.lan") and g.host_is_local("GPU.LAN")
    assert not g.host_is_local("gpu.lan.")
    assert g.host_is_local("labhost", credential=True) and not g.host_is_local("labhost.", credential=True)
    assert g._hop_target_allowed("gpu.lan", "nova") and not g._hop_target_allowed("gpu.lan.", "nova")


@pytest.mark.parametrize("entry,why", [("ghost.lan:8000", "port"), ("http://ghost.lan", "scheme"),
                                       ("*.lan", "wildcard"), ("a.lan b.lan", "space"),
                                       ("a.lan;b.lan", "semicolon")])
def test_a_lan_hosts_entry_that_can_never_match_is_named_once(entry, why, monkeypatch, caplog):
    """§4XC r2 MINOR-4: such entries used to be dropped silently (fail closed but
    invisible). They still match nothing — and are named once at WARNING."""
    monkeypatch.setenv("GHOST_LAN_HOSTS", f"{entry},nova.lan")
    monkeypatch.setattr(g, "_LAN_WARNED", set())
    with caplog.at_level(logging.WARNING):
        assert g.host_is_local("nova.lan")
        assert not g.host_is_local("ghost.lan") and not g.host_is_local("a.lan")
        g.host_is_local("nova.lan")
    hits = [r for r in caplog.records if entry in r.getMessage()]
    assert len(hits) == 1, why


def test_whitespace_around_a_host_classifies_like_the_host():
    assert g.host_is_local(" 10.0.0.1 ") and g.host_is_local("\tnova\n")
    assert not g.host_is_local(" 8.8.8.8 ")


def test_debian_loopback_names_are_not_local_on_this_platform(monkeypatch):
    """`ip6-localhost`/`ip6-loopback` are /etc/hosts names on Debian, not on
    macOS — here they would be looked up in DNS (§4XC r2)."""
    monkeypatch.delenv("GHOST_LAN_HOSTS", raising=False)
    for h in ("ip6-localhost", "ip6-loopback"):
        assert g.host_is_local(h) is True            # a bare dotless name: the LAN rule, like `nova`
        assert h not in g._LOCAL_HOST_NAMES          # …but NOT a built-in loopback name


def test_a_backslash_in_the_query_is_harmless():
    """Only the AUTHORITY is distrusted for a backslash (`url_host` splits the
    query off first)."""
    assert g.url_host("http://nova/?q=a\\b") == "nova"
    assert g.url_host("http://nova/path#x\\y") == "nova"
    assert g.url_host("http://nova?q=a\\b") == "nova"         # query straight after the host
    assert g.url_host("http://nova#x\\y") == "nova"


@pytest.mark.parametrize("url,ok", [
    ("http://100.64.0.7:8095/v1/x", True), ("http://127.0.0.1:1/", True), ("http://localhost:1/", True),
    ("http://svc:8095/", False), ("http://svc.ts.net:8095/", False), ("http://8.8.8.8/", False),
    ("http://10.0.0.5.:1/", False), ("http://169.254.169.254/", False)])
def test_a_key_goes_only_where_the_credential_rule_allows(url, ok, monkeypatch):
    """§4XC r2 MINOR-5: every keyed service (portfolio, sentiment, the image
    node's fleet key) uses the labs rule — never through Tor, never to an
    unlisted bare name."""
    monkeypatch.delenv("GHOST_LAN_HOSTS", raising=False)
    assert (g.credential_refusal(url) == "") is ok
    if not ok:
        assert "GHOST_LAN_HOSTS" in g.credential_refusal(url)


def test_the_image_node_is_sent_no_key_where_the_rule_refuses(monkeypatch, caplog):
    from ghost_agent.core.llm import _fleet_key_headers
    monkeypatch.delenv("GHOST_LAN_HOSTS", raising=False)
    assert _fleet_key_headers("http://100.64.0.7:8000", "k") == {"X-Ghost-Key": "k"}
    with caplog.at_level(logging.WARNING):
        assert _fleet_key_headers("http://imgnode.ts.net:8000", "k") is None
    assert any("refused to send a key" in r.getMessage() for r in caplog.records)
    assert _fleet_key_headers("http://100.64.0.7:8000", None) is None


def test_portfolio_and_sentiment_refuse_to_send_their_key_through_tor(monkeypatch, tmp_path, no_dns):
    """The tools never build a client for a refused target (nothing is sent)."""
    import types
    from ghost_agent.tools import portfolio
    from ghost_agent.selfhood import sentiment
    kf = tmp_path / "k"; kf.write_text("secret")
    built = []
    monkeypatch.setattr(g, "async_client", lambda **kw: built.append(kw) or (_ for _ in ()).throw(AssertionError("client built")))
    monkeypatch.setattr(portfolio, "portfolio_settings", lambda: ("http://svc.ts.net:8095", str(kf)))
    monkeypatch.setattr(portfolio, "_read_key", lambda _f: "secret")
    out = asyncio.run(portfolio.tool_portfolio(action="summary", context=types.SimpleNamespace(tor_proxy=TOR)))
    assert out.startswith("Error:") and "GHOST_LAN_HOSTS" in out and built == []
    monkeypatch.setattr(sentiment, "settings", lambda: ("http://svc:8097", str(kf)))
    failed = []
    monkeypatch.setattr(sentiment, "_failed", lambda why, now: failed.append(why))
    monkeypatch.setattr(sentiment.BREAKER, "may_ask", lambda now: True)
    assert asyncio.run(sentiment.classify("hello", tor_proxy=TOR)) is None
    assert built == [] and failed and "GHOST_LAN_HOSTS" in failed[0]


# --- §4XC round 3 ---------------------------------------------------------

def test_a_keyed_image_node_client_never_follows_a_redirect(monkeypatch):
    """r3 MAJOR-1: httpx strips only `Authorization` across origins, so a keyed client following
    a node's 302 carried X-Ghost-Key to 169.254.169.254 / 0.0.0.0 / multicast. The keyed pool
    must not follow redirects: the key reaches the node it was configured for and nothing else."""
    import asyncio
    from ghost_agent.core.llm import LLMClient
    seen = []

    def rec(req):
        seen.append((str(req.url), req.headers.get("x-ghost-key")))
        if req.url.host == "100.64.0.7":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        return httpx.Response(200)

    llm = LLMClient.__new__(LLMClient)
    import inspect
    src_kwargs = {}
    # build the pool the way the constructor does, then swap in a recording transport
    from ghost_agent.utils import egress_guard as eg
    real = eg.async_client

    def fake(**kw):
        src_kwargs.update(kw)
        kw.pop("proxy", None)
        return real(transport=httpx.MockTransport(rec), **kw)
    monkeypatch.setattr("ghost_agent.core.llm._egress_async_client", fake)
    monkeypatch.delenv("GHOST_LAN_HOSTS", raising=False)
    LLMClient.__init__(llm, "http://127.0.0.1:1", image_gen_nodes=[{"url": "http://100.64.0.7:8000", "model": "m"}],
                       node_api_key="SECRETKEY") if "image_gen_nodes" in inspect.signature(LLMClient.__init__).parameters else pytest.skip("constructor shape changed")
    assert src_kwargs.get("follow_redirects") is False
    client = llm.image_gen_clients[0]["client"]

    async def go():
        return await client.get("/x")
    r = asyncio.run(go())
    assert r.status_code == 302
    assert seen == [("http://100.64.0.7:8000/x", "SECRETKEY")]           # the hop was never made


@pytest.mark.parametrize("url", ["http://10.0.0.5\\@8.8.8.8:8095", "http://10.0.0.5:8095\\@evil.example"])
def test_portfolio_sends_no_key_to_a_url_with_no_trusted_host(url, monkeypatch, tmp_path):
    """r3 MAJOR-2: a URL whose host `url_host` cannot trust skipped the credential check, then httpx
    read a public host from it and the routing sent the key through Tor in plain http."""
    import asyncio
    from ghost_agent.tools import portfolio as pf
    kf = tmp_path / "k"; kf.write_text("PFKEY")
    monkeypatch.setenv("GHOST_PORTFOLIO_URL", url)
    monkeypatch.setenv("GHOST_PORTFOLIO_KEY_FILE", str(kf))
    monkeypatch.setattr(pf, "requester_is_member", lambda: False)
    sent = []
    monkeypatch.setattr("ghost_agent.utils.egress_guard.async_client",
                        lambda **kw: (_ for _ in ()).throw(AssertionError(f"a client was built: {kw}")))
    out = asyncio.run(pf.tool_portfolio("summary"))
    assert out.startswith("Error") and "safely" in out, out
    assert not sent


@pytest.mark.parametrize("entry", ["beef:8080", "cafe:8000", "bad:80", "a..b"])
def test_a_lan_hosts_entry_that_is_not_a_name_or_an_address_never_matches(entry, monkeypatch, caplog):
    monkeypatch.setenv("GHOST_LAN_HOSTS", entry)
    g._LAN_WARNED.clear()
    with caplog.at_level(logging.WARNING):
        assert g._operator_lan_hosts() == set()
    assert any("can never match" in r.getMessage() for r in caplog.records)


def test_a_lan_hosts_entry_is_warned_once_whatever_its_case(monkeypatch, caplog):
    g._LAN_WARNED.clear()
    with caplog.at_level(logging.WARNING):
        for spelled in ("nova:8088", "NOVA:8088", " nova:8088 "):
            monkeypatch.setenv("GHOST_LAN_HOSTS", spelled)
            g._operator_lan_hosts()
    assert sum("can never match" in r.getMessage() for r in caplog.records) == 1


def test_an_ipv6_lan_entry_still_counts(monkeypatch):
    monkeypatch.setenv("GHOST_LAN_HOSTS", "fd7a::5,10.1.2.3")
    assert g._operator_lan_hosts() == {"fd7a::5", "10.1.2.3"}


@pytest.mark.parametrize("entry", ["134744072", "0x08080808", "8.8", "8.8.8.8", "2001:4860:4860::8888", "1.1.1.1"])
def test_a_lan_hosts_entry_that_is_a_public_address_never_counts(monkeypatch, caplog, entry):
    """Final review: numeric spellings (`134744072`, `0x08080808`, `8.8`) are IPv4 addresses to
    getaddrinfo, and a public IP can never be made local by listing it; each is named at WARNING."""
    import logging
    monkeypatch.setenv("GHOST_LAN_HOSTS", entry)
    monkeypatch.setattr(g, "_LAN_WARNED", set())
    with caplog.at_level(logging.WARNING):
        assert entry not in g._operator_lan_hosts()
        assert not g.is_allowed_host(entry)
    assert any("GHOST_LAN_HOSTS" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("entry", ["nova", "gpu.lan", "10.0.0.5", "192.168.1.20", "fd00::7"])
def test_a_lan_hosts_entry_that_is_a_name_or_local_address_still_counts(monkeypatch, entry):
    monkeypatch.setenv("GHOST_LAN_HOSTS", entry)
    assert entry in g._operator_lan_hosts()
