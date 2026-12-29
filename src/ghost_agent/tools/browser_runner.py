#!/usr/bin/env python3
"""In-sandbox Playwright runner. Invoked by tools/browser.py.

Accepts a single argv: a JSON-encoded op dict of the form:
  {"op": "navigate"|"extract_text"|"screenshot"|"click"|"close",
   ...op-specific fields...,
   "proxy": "socks5://host:port" | null,
   "profile_dir": "/workspace/.browser_profile",
   "timeout_ms": 30000}

Cross-call continuity: launch_persistent_context only persists cookies
and localStorage, NOT open pages. To let the LLM chain ops without
re-passing ``url`` each time, the runner writes the final navigated
URL to ``<profile_dir>/.last_url`` after every successful navigation
and reads it when an op is invoked without ``url``. The sidecar lives
inside the profile dir, so the ``close`` op (which rmtree's the whole
directory) wipes it for free.

Emits exactly one output line prefixed with `[BROWSER_OK] ` (JSON
payload) or `[BROWSER_ERR] ` (error string) so the caller can parse
reliably. Exits 0 on success, 1 on failure.
"""
import asyncio
import contextlib
import ipaddress
import json
import os
import re
import time
import shutil
import socket
import sys
import traceback
import zlib
from urllib.parse import urlparse, unquote

from playwright.async_api import async_playwright

# Loopback ports of SUPERVISED sandbox services (sandbox/services.py) —
# populated from the op payload in main(). A service the agent itself
# started (e.g. a dev server it is building) must be reachable at
# http://127.0.0.1:<port> or the whole "host an app, drive it with the
# browser" capability is dead; everything else loopback stays blocked.
ALLOWED_LOCAL_PORTS = set()

_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _is_allowed_local_service(host, port):
    return (str(host or "").lower() in _LOOPBACK_HOSTS
            and port in ALLOWED_LOCAL_PORTS)


def _proxy_args(proxy, ports):
    """The raw Chromium arguments that send EVERY request to the SOCKS/Tor proxy, loopback included, except the
    exact ports of the supervised services (Tor cannot route loopback: a service would be unreachable).

    §5BD: raw, not Playwright's `proxy` option. Chromium applies the LAST bypass rule that matches, and Playwright
    adds `<-loopback>` (no implicit loopback bypass) BEHIND the given rules, so a `127.0.0.1:PORT` in its `bypass`
    never had an effect; `<loopback>`, used instead, opened every loopback port to what `ctx.route` does not see (a
    WebSocket in a worker, a shared worker's requests, speculation rules, redirect hops). Here `<-loopback>` comes
    first and the services' ports after it. The interceptor below stays as the second wall."""
    if not proxy:
        return []
    try:                    # scheme, host and port only: Chromium refuses the rest (a slash, a name and password)
        p = urlparse(str(proxy))
        if p.hostname and p.port:
            scheme = p.scheme.lower().replace("socks5h", "socks5")
            host = f"[{p.hostname}]" if ":" in p.hostname else p.hostname
            proxy = f"{scheme}://{host}:{p.port}"
    except ValueError:
        pass
    rules = ["<-loopback>"] + [f"{host}:{int(p)}" for p in sorted(ports or ())
                               for host in ("127.0.0.1", "localhost")]
    return ["--proxy-server=" + str(proxy), "--proxy-bypass-list=" + ";".join(rules)]


# ── SSRF guard (runner side) ──────────────────────────────────────────
# The host-side guard (_browser_blocked_url) only vets the INITIAL url, but
# the sandbox's network can reach local services (it runs on its own bridge
# netns today — HOST networking in earlier versions), so a page navigated to an untrusted
# public host that 302-redirects to an internal address — http://127.0.0.1:9051
# (Tor control), 169.254.169.254 (cloud metadata), a LAN host — would reach
# host-local services. Chromium does NOT re-vet redirects. With a proxy,
# loopback goes to Tor too (`_proxy_args`), which refuses it; this request interceptor runs at the navigation layer and
# aborts EVERY offending request, so it covers redirects, cross-origin
# subresources (blind-SSRF <img>/<iframe>/fetch), and the .last_url
# re-navigation. It enforces THREE rules (see _ssrf_should_block):
#   1. http(s) to an internal HOST STRING (literal IP / known local name).
#   2. http(s) whose host RE-RESOLVES to an internal IP — the DNS-rebind case
#      (top-level host vetted public, a later fetch flips to internal). Non-Tor
#      only: over Tor DNS is at the exit node, so a local lookup both leaks the
#      query and means nothing (mirrors url_ssrf_reason's `resolve` flag).
#   3. file:// whose resolved real path ESCAPES the sandbox subtree — a
#      container-read SSRF (file:///etc/passwd, any path above the mount).
#      file:// inside the subtree (self-play fixtures) still passes.
_SSRF_BLOCKED_HOSTNAMES = frozenset({
    "localhost", "ip6-localhost", "ip6-loopback",
    "metadata.google.internal", "metadata",
})


def _host_is_internal(host):
    """True if `host` is a loopback / private / link-local / reserved /
    multicast / unspecified / metadata target — an SSRF-relevant internal
    address. Classifies the host STRING only (no DNS, so no Tor leak)."""
    if not host:
        return False
    h = str(host).strip().lower().strip("[]")  # strip IPv6 brackets
    if h in _SSRF_BLOCKED_HOSTNAMES:
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    return (ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_reserved or ip.is_multicast or ip.is_unspecified)


def _resolves_internal(host, port):
    """Best-effort: True if `host` DNS-resolves to an internal IP.

    Defeats DNS-rebind of a subresource/redirect host — the original name was
    vetted while it pointed at a public IP, but a later re-resolution flips it
    to an internal one, which the host-STRING check can't see. Only used in
    non-Tor mode (see _ssrf_should_block). A resolution failure returns False
    so a transient resolver hiccup can't brick a legitimate fetch (matches
    url_ssrf_reason)."""
    if not host or _host_is_internal(host):
        # A literal internal host is already caught by the string check; and a
        # host we can't resolve just falls through to "allow".
        return _host_is_internal(host)
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except Exception:
        return False
    for info in infos:
        if _host_is_internal(info[4][0]):
            return True
    return False


#: the folder of the browser's own profile (cookies, §5BD the kept logins): no page and no step reads it
_PROFILE_DIR = ""


def _file_escapes_sandbox(path, sandbox_root):
    """True if a file:// path resolves OUTSIDE the sandbox subtree.

    file:// renders self-play fixtures, but under HOST mounts a
    file:///etc/passwd (or any path above the mount, incl. `../` escapes and
    symlink hops) is a container-read SSRF. Allowed ONLY when the resolved
    REAL path stays within `sandbox_root` (the sandbox mount, derived from the
    profile dir). No declared root → not applicable, file:// passes (the
    interceptor's caller always declares one in production); an
    unresolvable/relative path fails CLOSED — a guard must not fail open."""
    if not sandbox_root:
        return False
    try:
        real = os.path.realpath(unquote(path or ""))
        root = os.path.realpath(sandbox_root)
        if _PROFILE_DIR:                        # in any case of the letters: some mounts do not tell them apart
            own = os.path.realpath(_PROFILE_DIR).casefold()
            if os.path.commonpath([own, real.casefold()]) == own:
                return True
        return os.path.commonpath([root, real]) != root
    except Exception:
        return True


def _ssrf_should_block(url, sandbox_root=None, anonymous=False):
    """Return True if this request must be aborted. about:/data: (inert) and
    an unparseable URL pass; the three real rules are documented on the guard
    block above. `sandbox_root` scopes file://; `anonymous` (Tor mode) skips
    the DNS re-resolution so no query leaks to the host resolver."""
    try:
        p = urlparse(str(url or ""))
    except Exception:
        return False
    scheme = (p.scheme or "").lower()
    if scheme == "file":
        return _file_escapes_sandbox(p.path, sandbox_root)
    if scheme not in ("http", "https"):
        return False
    host = p.hostname
    port = p.port or (443 if scheme == "https" else 80)
    # Narrow allowance: explicit-loopback URLs whose port belongs to a
    # supervised sandbox service (registry-driven, agent-opened). Literal
    # hosts only — no DNS involved, so no rebind surface.
    if _is_allowed_local_service(host, port):
        return False
    if _host_is_internal(host):
        return True
    if not anonymous:
        if _resolves_internal(host, port):
            return True
    return False


async def _install_ssrf_guard(ctx, sandbox_root=None, anonymous=False):
    """Register the request interceptor on a BrowserContext. Fail-safe: a
    classification is robust (never raises), and route-method errors degrade
    to continue so a guard bug can't brick every navigation.

    `sandbox_root` — the container mount file:// must stay within (/workspace).
    `anonymous` — Tor mode; skips DNS re-resolution (see _ssrf_should_block)."""
    async def _route(route):
        try:
            u = route.request.url or ""
        except Exception:
            u = ""
        if _ssrf_should_block(u, sandbox_root, anonymous):
            try:
                sys.stderr.write("[BROWSER_SSRF_BLOCK] " + str(u)[:200] + "\n")
                sys.stderr.flush()
            except Exception:
                pass
            try:
                await route.abort("blockedbyclient")
            except Exception:
                pass
            return
        try:
            await route.continue_()
        except Exception:
            pass
    await ctx.route("**/*", _route)

    # §4PC: `route()` is HTTP only — a WebSocket to a loopback port that the
    # proxy bypass made reachable never met the guard (verified: a page's
    # `new WebSocket('ws://127.0.0.1:<other port>/')` reached the listener).
    # A blocked socket is simply never connected to a server.
    async def _ws_route(ws):
        try:
            u = ws.url or ""
        except Exception:
            u = ""
        # the guard reasons about http(s); a socket's ws(s) is the same host:port
        hu = ("http" + u[2:]) if u.lower().startswith("ws") else u
        if _ssrf_should_block(hu, sandbox_root, anonymous):
            try:
                sys.stderr.write("[BROWSER_SSRF_BLOCK] ws " + str(u)[:200] + "\n")
                sys.stderr.flush()
            except Exception:
                pass
            return
        try:
            ws.connect_to_server()
        except Exception:
            pass
    try:
        await ctx.route_web_socket("**", _ws_route)
    except Exception:
        pass

    # §4PC: `route()` is called for the FIRST url of a redirect chain only
    # (Playwright's own contract) — the hop goes straight to the network. The
    # hop cannot be aborted from here; it is DETECTED, recorded, and the op
    # fails BLOCKED instead of reading what the hop fetched.
    def _on_request(req):
        try:
            if req.redirected_from is not None and _ssrf_should_block(req.url or "", sandbox_root, anonymous):
                _SSRF_VIOLATIONS.append(str(req.url)[:200])
        except Exception:
            pass
    try:
        ctx.on("request", _on_request)
    except Exception:
        pass


_LAST_URL_FILENAME = ".last_url"
#: §4PC: redirect hops to blocked addresses seen during this op
_SSRF_VIOLATIONS: list = []


#: §4LN: the host keeps at most 256 K characters of exec output and the
#: result is ONE line — past that, the middle is cut and the JSON no longer
#: parses ("malformed OK payload", every retry the same). ASCII escaping
#: made it worse: a Greek page cost 6 characters per letter.
_EMIT_MAX_CHARS = 200_000


def _count_next(holder, key):
    """§5BD: where the next page of a long text starts, counted HERE on the text as the page has it. The host
    counted it on its own copy, in which lines are quoted ("> "): 832 of 9,000 rows were skipped without a word."""
    if key == "text" and "offset" in holder:
        holder["next_offset"] = holder["offset"] + len(holder["text"])


def _trim_payload(payload, limit=_EMIT_MAX_CHARS):
    """Shrink the largest text fields until the line fits; mark them."""
    def _fields(p):
        out = [(p, k) for k in ("text", "value") if isinstance(p.get(k), str)]
        for a in p.get("actions") or []:
            if isinstance(a, dict):
                out += [(a, k) for k in ("text", "value") if isinstance(a.get(k), str)]
        return out
    for _ in range(40):
        line = json.dumps(payload, ensure_ascii=False)
        if len(line) <= limit:
            return line
        fields = _fields(payload)
        if not fields:
            break
        holder, key = max(fields, key=lambda hk: len(hk[0][hk[1]]))
        cur = holder[key]
        if not cur:
            break
        holder[key] = cur[: max(0, len(cur) - (len(line) - limit) - 200)]
        holder["truncated"] = True
        _count_next(holder, key)
        payload["payload_trimmed"] = True
    for holder, key in _fields(payload):          # still too long: drop the texts, keep the shape
        holder[key] = ""
        holder["truncated"] = True
        _count_next(holder, key)
    payload["payload_trimmed"] = True
    return json.dumps(payload, ensure_ascii=False)


#: §4PC: the host hands the runner a per-run nonce; the sentinel lines carry
#: it, so a line a PAGE plants inside an error message (a getter that throws
#: "x\n[BROWSER_OK] {...}") is never read as the frame. Set from the op JSON.
_NONCE = ""


def _sentinel(kind: str) -> str:
    return f"[BROWSER_{kind}:{_NONCE}] " if _NONCE else f"[BROWSER_{kind}] "


def _emit_ok(payload):
    line = _sentinel("OK") + _trim_payload(payload) + "\n"
    try:
        sys.stdout.flush()
        sys.stdout.buffer.write(line.encode("utf-8"))      # whatever the container locale
        sys.stdout.buffer.flush()
    except AttributeError:                                  # a text-only stdout (tests)
        sys.stdout.write(line)
        sys.stdout.flush()


def _emit_err(msg):
    # ONE line: an exception message is page-influenced text (§4PC) — a
    # newline inside it would start a line of the page's choosing
    flat = " | ".join(part for part in str(msg).replace("\r", "").split("\n") if part.strip())
    sys.stdout.write(_sentinel("ERR") + flat + "\n")
    sys.stdout.flush()


def _set_last_url_file(name):
    """§4LN: the sidecar is per REQUEST (`.last_url.<req>`), so a url-less op
    re-opens this request's page — not whatever another conversation, a
    batch-mate or the verifier navigated last. The files are ~50 bytes;
    `close` wipes them with the profile (no tree walk here — §4GI)."""
    global _LAST_URL_FILENAME
    n = os.path.basename(str(name or "")).strip()
    if n.startswith(".last_url") and n.replace(".", "").replace("_", "").replace("-", "").isalnum():
        _LAST_URL_FILENAME = n


#: §4PC: the CONVERSATION's sidecar — a url-less op in a follow-up turn of
#: the same conversation re-opens its page; another conversation's never.
_LAST_URL_CONV_FILENAME = ""


def _set_last_url_conv_file(name):
    global _LAST_URL_CONV_FILENAME
    n = os.path.basename(str(name or "")).strip()
    if n.startswith(".last_url.c") and n.replace(".", "").replace("_", "").replace("-", "").isalnum():
        _LAST_URL_CONV_FILENAME = n
    else:
        _LAST_URL_CONV_FILENAME = ""


def _read_last_url(profile_dir):
    """Return the URL of the most recent navigation — THIS request's
    sidecar first, then the shared one (a url-less op in a follow-up turn
    of the same conversation; the result names the page it re-opened).
    Best-effort — any I/O error is treated as "no record"."""
    # §4PC: THIS request's sidecar only. The shared `.last_url` fallback let a
    # url-less op re-open a page another conversation, a batch-mate or the
    # verifier had asked for — while the schema promised it could not.
    for name in dict.fromkeys((_LAST_URL_FILENAME, _LAST_URL_CONV_FILENAME)):
        if not name:
            continue
        try:
            p = os.path.join(profile_dir, name)
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as f:
                    v = f.read().strip()
                if v:
                    return v
        except Exception:
            pass
    return None


def _write_last_url(profile_dir, url):
    """Persist the post-navigation URL for the next op. Best-effort;
    if disk write fails we still return the op's happy-path result
    (the caller either passed an explicit url next time, or gets a
    clear "no prior navigation recorded" error)."""
    if not url or str(url).startswith("chrome-error:"):
        return
    try:
        os.makedirs(profile_dir, exist_ok=True)
        for name in dict.fromkeys((_LAST_URL_FILENAME, _LAST_URL_CONV_FILENAME)):
            if not name:
                continue
            with open(os.path.join(profile_dir, name), "w", encoding="utf-8") as f:
                f.write(url)
    except Exception:
        pass


def _resolve_url_or_error(op, op_label):
    """Return an explicit or sidecar-resolved URL. If neither source
    has one, raise a clear error. Centralised so every nav-using op
    has identical fallback semantics."""
    url = op.get("url")
    if url:
        return url, False
    fallback = _read_last_url(op["profile_dir"])
    if fallback:
        return fallback, True
    raise ValueError(
        f"{op_label} needs a URL: pass `url=...` or call `operation=\"navigate\"` "
        "first (this op has no recorded last URL in the persistent profile)"
    )


def _chromium_args(proxy):
    """Docker-safe flags + DNS-over-SOCKS hardening.

    --no-sandbox / --disable-dev-shm-usage: required when Chromium runs
        non-root inside a container without a large /dev/shm.
    --host-resolver-rules: force every non-excluded hostname through
        the SOCKS proxy's DNS instead of the container's /etc/resolv.
        Without this, Chromium can resolve names locally (the classic
        SOCKS DNS leak) even when traffic itself goes via SOCKS.

        CRITICAL: the proxy server's OWN host must be excluded from the
        `MAP * ~NOTFOUND` rule. Otherwise Chromium runs the proxy host
        (e.g. `127.0.0.1`) through the same rule, resolves it to NOTFOUND,
        and cannot connect to the proxy at all — every navigation then
        dies with `net::ERR_PROXY_CONNECTION_FAILED`. `EXCLUDE localhost`
        does NOT cover the `127.0.0.1` literal, so we add an explicit
        EXCLUDE for the parsed proxy host. (Verified: with only
        `EXCLUDE localhost` a socks5://127.0.0.1 proxy fails; adding
        `EXCLUDE 127.0.0.1` makes it return 200.)
    WebRTC hardening: `--webrtc-ip-handling-policy=disable_non_proxied_udp`
        stops the browser from gathering host UDP/STUN candidates that would
        expose the real IP even when HTTP is proxied. We do NOT disable
        `WebRtcHideLocalIpsWithMdns` — that feature (on by default) REPLACES
        local interface IPs with mDNS hostnames in ICE candidates, so keeping
        it on hides local IPs from page JS. (The prior code disabled it, which
        was backwards — it exposed 192.168.x.x to a page.)
    """
    # §4UN-fetch: no `navigator.webdriver` automation flag — bot walls read it before anything else
    args = ["--no-sandbox", "--disable-dev-shm-usage", "--disable-blink-features=AutomationControlled"]
    if proxy:
        # `--host-resolver-rules` governs DNS RESOLUTION only. EXCLUDE
        # localhost keeps a bare "localhost" name from being NOTFOUND-mapped,
        # and the proxy host must be excluded so Chromium can reach the SOCKS
        # server itself (else every navigation is ERR_PROXY_CONNECTION_FAILED).
        # Whether loopback traffic goes THROUGH the proxy is `_proxy_args`.
        excludes = ["EXCLUDE localhost"]
        try:
            from urllib.parse import urlparse
            phost = urlparse(proxy).hostname
        except Exception:
            phost = None
        if phost and phost != "localhost":
            excludes.append("EXCLUDE " + phost)
        args.append("--host-resolver-rules=MAP * ~NOTFOUND , " + " , ".join(excludes))
        # Restrictive WebRTC policy: no non-proxied UDP → no host candidate
        # leak. (Do NOT add --disable-features=WebRtcHideLocalIpsWithMdns; that
        # turns OFF the local-IP-hiding feature.)
        args.append("--force-webrtc-ip-handling-policy=disable_non_proxied_udp")
        args.append("--webrtc-ip-handling-policy=disable_non_proxied_udp")
    return args


# Cap captured diagnostics so a console.log-in-a-loop page can't blow the
# LLM context window. Uncaught exceptions (pageerror) are the gold — a
# silent `init()` crash is invisible in a screenshot but fires here — so
# they get their own (larger) budget than ordinary console chatter.
_MAX_JS_ERRORS = 12
_MAX_CONSOLE_MSGS = 25
_MAX_DIAG_CHARS = 600


def _attach_diagnostics(page, js_errors=None, console_msgs=None):
    """Wire console + uncaught-exception listeners onto ``page`` and
    return the (js_errors, console_msgs) lists they fill.

    Playwright fires ``pageerror`` for every uncaught exception in page
    JS (the classic "TypeError: Cannot read properties of undefined" that
    crashes ``init()`` and leaves a loading screen frozen forever — the
    failure mode a screenshot can NEVER reveal) and ``console`` for every
    console.* call. Capturing both turns blind "the page is just stuck"
    debugging into "here's the exact exception and line". Listeners are
    sync callbacks; they only append, so they can't raise into the op."""
    js_errors = [] if js_errors is None else js_errors              # a tab a step opened adds to the same lists
    console_msgs = [] if console_msgs is None else console_msgs

    def _on_error(exc):
        if len(js_errors) >= _MAX_JS_ERRORS:
            return
        # `exc` is a playwright Error (has .message/.stack) on modern
        # builds but is a bare str on some — coerce defensively.
        msg = getattr(exc, "message", None) or str(exc)
        stack = getattr(exc, "stack", "") or ""
        text = (msg + ("\n" + stack if stack and stack != msg else "")).strip()
        js_errors.append(text[:_MAX_DIAG_CHARS])

    def _on_console(msg):
        try:
            mtype = msg.type
            mtext = msg.text
        except Exception:
            return
        # Errors/warnings are diagnostic signal; plain logs are usually
        # noise, so only keep them until the budget fills.
        if mtype not in ("error", "warning") and len(console_msgs) >= _MAX_CONSOLE_MSGS:
            return
        if len(console_msgs) >= _MAX_CONSOLE_MSGS * 2:
            return
        # Source location is the difference between an actionable error
        # and a guessing game: a script PARSE error ("Unexpected
        # identifier 't'") fires pageerror with NO stack frames — the
        # file:line:col only ever arrives on the console event. Without
        # it the agent has the message but not the line (the req-70
        # em-dash misdiagnosis). lineNumber/columnNumber are 0-based.
        loc = ""
        try:
            l = msg.location or {}
            u = str(l.get("url") or "")
            if u:
                # §4XO review 2: a resource that failed to load keeps its WHOLE url — the host tells the page's own
                # server (a loopback 404 = a missing own file) from a CDN (the network)
                if "Failed to load resource" not in str(mtext):
                    u = "/".join(u.rstrip("/").split("/")[-2:])
                loc = f"{u}:{int(l.get('lineNumber', -1)) + 1}:{int(l.get('columnNumber', -1)) + 1}"
        except Exception:
            loc = ""
        entry = {"type": mtype, "text": str(mtext)[:_MAX_DIAG_CHARS]}
        if loc:
            entry["loc"] = loc
        console_msgs.append(entry)

    page.on("pageerror", _on_error)
    page.on("console", _on_console)
    return js_errors, console_msgs


#: §4SK: how long a launch waits for the previous call's Chromium to leave
#: the shared profile (6 × 0.5 s)
_PROFILE_SETTLE_STEPS = 6
_PROC = "/proc"


def _profile_holders(profile_dir) -> int:
    """Processes whose argv carries `--user-data-dir=<profile_dir>` — the
    previous call's Chromium still shutting down (0 where /proc is absent)."""
    # the whole argument (r2: `/tmp/p` counted a Chromium on `/tmp/p2`)
    needle = ("--user-data-dir=" + str(profile_dir or "")).encode() + b"\0"
    n = 0
    try:
        for d in os.listdir(_PROC):
            if not d.isdigit() or int(d) in (os.getpid(), os.getppid()):
                continue
            try:
                with open(f"{_PROC}/{d}/cmdline", "rb") as f:
                    if needle in f.read(65536) + b"\0":
                        n += 1
            except OSError:
                continue
    except OSError:
        return 0
    return n


async def _settle_profile(profile_dir) -> float:
    """§4SK (req a60aa2de): the host lock serialises runner processes, not
    Chromium's own shutdown — 27 of the 34 launch-race retries since 10-09
    came within 10 s of the previous launch (the screenshot+interact pair the
    model issues in one turn hit it every time). Wait here, bounded, until
    no Chromium holds the profile; returns the seconds waited."""
    if not profile_dir or not _profile_holders(profile_dir):
        return 0.0
    t0 = time.time()
    for _ in range(_PROFILE_SETTLE_STEPS):
        await asyncio.sleep(0.5)
        if not _profile_holders(profile_dir):
            break
    return time.time() - t0


# ── §5BD: logins, and what a step of Ghost sets off ───────────────────
#: the session cookies of this profile. Chromium drops them when it closes, and it closes after every call; most
#: logins are session cookies. The file sits IN the profile folder (whatever wipes or skips the profile covers it),
#: mode 0600, and is packed so that a text search over the workspace never prints a login.
_LOGINS_FILE = ".session_logins"
_LOGINS_EVERY_S = 1.0
_logins_written = None


def _read_logins(profile_dir):
    path = os.path.join(profile_dir, _LOGINS_FILE)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as f:
            rows = json.loads(zlib.decompress(f.read()))
        return [r for r in rows if isinstance(r, dict)]
    except (OSError, ValueError, zlib.error):
        return []


def _write_logins(profile_dir, rows):
    """Whole or not at all: a runner killed here leaves the file of before."""
    path = os.path.join(profile_dir, _LOGINS_FILE)
    tmp = f"{path}.{os.getpid()}"
    try:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(zlib.compress(json.dumps(rows).encode("utf-8")))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        return False


def _cookie_id(c):
    return c.get("name"), c.get("domain"), c.get("path"), c.get("partitionKey")


def _drop_half_logins(profile_dir):
    """What a runner killed while it wrote the file left behind: old logins that nothing deletes."""
    with contextlib.suppress(OSError):
        for name in os.listdir(profile_dir):
            if name.startswith(_LOGINS_FILE + "."):
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(profile_dir, name))


async def _restore_logins(ctx, profile_dir):
    """The session cookies of the last call, before the first page. One that Chromium itself kept (the site has
    since given it a date) wins over ours: that one is newer."""
    rows = _read_logins(profile_dir)
    if not rows:
        return
    try:
        there = {_cookie_id(c) for c in await ctx.cookies()}
    except Exception:  # noqa: BLE001
        there = set()
    rows = [{k: v for k, v in r.items() if v is not None} for r in rows if _cookie_id(r) not in there]
    try:
        await ctx.add_cookies(rows)
    except Exception:  # noqa: BLE001 — one that this Chromium refuses must not cost the others
        for r in rows:
            with contextlib.suppress(Exception):
                await ctx.add_cookies([r])


async def _save_logins(ctx, profile_dir):
    """The session cookies as they are NOW, every time the whole set: what a site deleted, changed or gave a date
    is not in the file any more, so a logout stays a logout. Nothing of it is ever printed."""
    global _logins_written
    try:
        rows = [c for c in await asyncio.wait_for(ctx.cookies(), timeout=3.0) if c.get("expires", -1) == -1]
    except Exception:  # noqa: BLE001 — the browser is gone: the last saved set stands
        return
    if rows != _logins_written and _write_logins(profile_dir, rows):
        _logins_written = rows


async def _keep_logins(ctx, profile_dir):
    """While the call runs, so that a runner killed at its time limit loses at most the last second."""
    while True:
        await asyncio.sleep(_LOGINS_EVERY_S)
        await _save_logins(ctx, profile_dir)


#: a file a page sends arrives here; one behind a step of Ghost then waits in the second folder for the host, which
#: checks and names it. Both are inside the profile and emptied at the next call.
_ARRIVING_DIR = ".arriving"
_STAGED_DIR = ".downloads"
_DOWNLOAD_MAX = 50_000_000
_MAX_FILES, _FILES_TOTAL = 8, 200_000_000       # taken in one call, all together
_MORE_FILES_S = 0.3             # after a file: a page that sends several starts them one after the other
_MAX_EVENTS = 8                 # of one kind, per step, and for the page itself
_MAX_TABS = 5                   # tabs a page may open on its own before the rest is closed at once
_MAX_YES = 5                    # questions of one step answered yes (`while (confirm(…))` never ends)
#: how long after a step the page is watched before it is read (a script may leave the page 400 ms later), and
#: before another step that is not a read
_SETTLE_S = 0.5
_OWN_S = 0.5                    # how long after its action a step is the cause of what happens
_QUIET_S = 0.2                  # … and after the answer to a request it sent
_SETTLE_SHORT_S = 0.1
_PENDING_S = 3.0                # … and while a request the step sent (a form's fetch) is still open
_FILES_S = 10.0                 # … and for the file such a request makes (an export); a question is not waited for so long
_LOAD_S = 3.0                   # past the milestone, for the rest of a new page
#: steps that may set something off, and how long to look for it before the page is read
_WATCHED = {"click": _SETTLE_S, "dblclick": _SETTLE_S, "press": _SETTLE_S, "select": _SETTLE_S,
            "upload": _SETTLE_S, "goto": 0.0, "fill": 0.1, "evaluate": 0.1}
_ONCE = frozenset({"click", "dblclick", "press"})      # done twice, these order twice
_READING = frozenset({"extract_text", "evaluate", "screenshot"})
_FRAME_STEPS = frozenset({"click", "dblclick", "press", "fill", "select", "upload", "extract_text",
                          "wait_for_selector", "evaluate"})


def _empty_dir(path):
    if os.path.islink(path):
        os.unlink(path)
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, mode=0o700, exist_ok=True)
    return path


def _dir_bytes(path):
    n = 0
    with contextlib.suppress(OSError), os.scandir(path) as it:
        for e in it:
            with contextlib.suppress(OSError):
                n += e.stat(follow_symlinks=False).st_size
    return n


def _file_bytes(path):
    """Of one file that arrives; Chromium writes it under this name, or beside it until it is whole."""
    for name in (path, path + ".crdownload"):
        with contextlib.suppress(OSError):
            return os.stat(name, follow_symlinks=False).st_size
    return 0


def _flat(text, n=300):
    return " ".join(str(text or "").split())[:n]


class _Watch:
    """§5BD: everything around the steps of ONE browser call that used to go unsaid — tabs, questions, files, pages
    that come late and the status of the document the browser is on.

    A thing belongs to a step of Ghost when it happens from the moment the step touches the page (not while it still
    waits for its element) until `_OWN_S` later, longer only while a request it sent is open. Then a new tab is
    followed, a question is answered yes (unless the step says otherwise) and a file is kept. Whatever a page does
    outside of that is named and not acted on: a timer asks its question while a `sleep` runs."""

    def __init__(self, ctx, page, profile_dir, timeout_ms, wait_until, max_bytes=None, diagnostics=None):
        self.ctx, self.page = ctx, page
        self.dir, self.timeout_s, self.milestone = profile_dir, float(timeout_ms) / 1000.0, wait_until or "load"
        self.max = int(max_bytes or _DOWNLOAD_MAX)
        self.steps, self.loose = [], []
        self.step = None
        self.first, self.docs, self.coming, self.tab_status, self.own_tabs = page, {}, {}, {}, 0
        self.files, self.diagnostics = [], diagnostics
        self.came_from, self.unloaded, self.deadline, self.waiting = {}, None, None, None
        self._dress(page)
        for event, fn in (("page", self._on_page), ("request", self._on_request), ("response", self._on_response),
                          ("requestfailed", self._on_request_failed), ("requestfinished", self._on_request_done)):
            with contextlib.suppress(Exception):
                ctx.on(event, fn)

    def _dress(self, page):
        for event, fn in (("dialog", self._on_dialog), ("download", self._on_download),
                          ("framenavigated", lambda f: self._on_document(page, f))):
            with contextlib.suppress(Exception):
                page.on(event, fn)

    # -- the steps --

    def begin(self, index, name, step=None):
        step = step or {}
        self.step = {"index": index, "name": name, "open": True, "events": [], "performed": False,
                     # a script runs on while `evaluate` waits for its value: its first moment is the action
                     "done": time.monotonic() if name == "evaluate" else None, "quiet": 0.0, "last_file": 0.0,
                     "tabs": [], "files": [], "sent": [], "nav": "", "nav_url": "", "busy": set(), "tab_asked": False,
                     "page": self.page, "new_document": False, "yes": 0, "dialog": str(step.get("dialog") or "").lower(),
                     "prompt_text": step.get("prompt_text")}
        self.steps.append(self.step)
        return self.step

    def _own(self, asks=False):
        """The step that is the cause of what happens NOW. ``asks``: of a question; the page it leaves may still ask
        one from a timer while the next page is on its way."""
        st = self.step
        if not st or not st["open"] or (asks and st["name"] == "goto"):
            return None
        since = 0.0 if st["done"] is None else time.monotonic() - st["done"]
        if since <= _OWN_S or (st["nav"] == "asked" and not asks):
            return st
        waits = st["busy"] or time.monotonic() - st["quiet"] <= _QUIET_S
        return st if waits and since <= _PENDING_S else None

    def _sent_for(self):
        """The step a FILE belongs to: longer than a question does, while its own request is open (an export that is
        put together for 4 s), also when other steps ran since."""
        now = time.monotonic()
        return self._own() or next((s for s in reversed(self.steps) if s["done"] and now - s["done"] <= _FILES_S
                                    and (s["busy"] or now - s["quiet"] <= _OWN_S)), None)

    def _note(self, step, **what):
        rows = step["events"] if step else self.loose
        same = next((r for r in rows if what == {k: v for k, v in r.items() if k not in ("times", "more")}), None)
        if same and what.get("kind") != "file":
            same["times"] = same.get("times", 1) + 1
            return same
        alike = [r for r in rows if (r.get("kind"), r.get("type"), r.get("answer")) ==      # nine messages hide
                 (what.get("kind"), what.get("type"), what.get("answer"))]                  # no question that got a yes
        if len(alike) < _MAX_EVENTS:
            rows.append(what)
        else:
            alike[-1]["more"] = alike[-1].get("more", 0) + 1
        return what

    def events(self, index):
        return [e for st in self.steps if st["index"] == index for e in st["events"]]

    def attach(self, results):
        for r in results:
            ev = self.events(r.get("index"))
            if ev and not r.get("events"):
                r["events"] = ev

    # -- what the browser reports --

    def _on_page(self, tab):
        self._dress(tab)
        self.docs[tab] = self.tab_status.get(str(tab.url or "").split("#")[0])
        with contextlib.suppress(Exception):
            tab.set_default_timeout(self.timeout_s * 1000)
            if self.diagnostics:
                _attach_diagnostics(tab, *self.diagnostics)
        st = self._own(asks=True)
        if st:
            st["tabs"].append(tab)
            return
        self.own_tabs += 1
        self._note(None, kind="tab", url=_flat(tab.url), followed=False)
        if self.own_tabs > _MAX_TABS:
            self._later(tab.close())

    def _main_of(self, req):
        """The page whose main document this request loads; None: something else; "tab": a tab not reported yet."""
        if not req.is_navigation_request():
            return None
        try:
            frame = req.frame
        except Exception:  # noqa: BLE001 — Playwright has no frame to give while a tab is being opened
            return "tab"
        return frame.page if frame.parent_frame is None else None

    def _on_request(self, req):
        st = self._own()
        if not st:
            return
        try:
            main = self._main_of(req)
            if main == "tab":
                st["tab_asked"] = True
            elif main is self.page:
                st["nav"], st["nav_url"] = "asked", req.url
            elif main is None and req.resource_type in ("xhr", "fetch", "document"):
                st["busy"].add(req)
        except Exception:  # noqa: BLE001 — an event never breaks the call
            pass

    def _on_request_done(self, req):
        for st in self.steps:
            if req in st["busy"]:
                st["busy"].discard(req)
                st["quiet"] = time.monotonic()

    def _on_request_failed(self, req):
        self._on_request_done(req)
        try:
            st, main = self._own(), self._main_of(req)
            if st and st["name"] != "goto" and main is self.page and st["nav"] == "asked":
                why = _flat(req.failure)
                if "ERR_ABORTED" in why:                # it became a file (reported next), or another page overtook it
                    st["nav"] = ""
                    return
                st["nav"] = "failed"
                self._note(st, kind="failed_page", url=_flat(req.url), why=why)
        except Exception:  # noqa: BLE001
            pass

    def _on_response(self, resp):
        try:
            main = self._main_of(resp.request)
            if main == "tab":
                self.tab_status[resp.url] = resp.status
            if main is None or main == "tab":
                return
            if resp.status in (204, 205):               # an answer without a page: the browser stays where it is
                if self.step and main is self.page:
                    self.step["nav"] = "none"
                return
            self.coming[main] = resp.status
        except Exception:  # noqa: BLE001
            pass

    def _on_document(self, page, frame):
        try:
            if frame.parent_frame is not None:
                return
            if self.waiting is not None and page is self.page:      # it did answer, only later than was waited for
                self.waiting["kind"], self.waiting = "late_page", None
            if page in self.coming:
                self.docs[page] = self.coming.pop(page)
            elif str(frame.url or "").startswith(("http:", "https:")):
                return                                  # the same document under another address (pushState, #part)
            else:
                self.docs[page] = None
            if self.step and page is self.step["page"]:
                self.step["new_document"] = True
                self.step["nav"] = "there"
        except Exception:  # noqa: BLE001
            pass

    def status(self, page, known=None):
        """The HTTP status of the document this tab shows (not of the page before a click)."""
        return self.docs.get(page, known if page is self.first else None)

    # -- questions --

    async def _on_dialog(self, d):
        """`confirm` and `alert` that a step set off: yes. On load, from a timer, or asked before without a step: no."""
        try:
            kind, text = d.type, _flat(d.message)
            st = self._own(asks=True)
            if kind == "beforeunload":                  # "leave this page?" while Ghost leaves it
                if st and st["dialog"] == "dismiss":
                    self._note(st, kind="question", type=kind, text=text, answer="no")
                    await d.dismiss()
                else:
                    await d.accept()
                return
            if st and (st["new_document"] or d.page is not st["page"]
                       or any(e.get("text") == text and e.get("times", 1) > 1 for e in self.loose
                              if e.get("kind") == "question")):
                st = None                               # a new page asks on load, or a page keeps asking by itself
            yes, give = False, None
            if st and kind == "prompt":
                yes, give = st["prompt_text"] is not None and st["dialog"] != "dismiss", str(st["prompt_text"])
            elif st:
                yes = st["dialog"] != "dismiss"
            if yes and st["yes"] >= _MAX_YES:
                yes = False
            if yes and kind != "alert":                 # a message is no question: five of them used up every yes
                st["yes"] += 1
            self._note(st, kind="question", type=kind, text=text, answer="yes" if yes else "no",
                       **({"gave": _flat(give)} if yes and kind == "prompt" else {}))
            if yes and give is not None:
                await d.accept(give)
            elif yes:
                await d.accept()
            else:
                await d.dismiss()
        except Exception:  # noqa: BLE001 — the page went away with its question
            pass

    # -- files --

    def _later(self, coro):
        t = asyncio.ensure_future(coro)
        t.add_done_callback(lambda f: f.cancelled() or f.exception())
        return t

    def _on_download(self, dl):
        st = self._sent_for()
        if self.step and self.step["nav"] == "asked":
            self.step["nav"] = "file"
        self.coming.pop(self.page, None)
        what = {"kind": "file", "url": _flat(dl.url, 500), "name": _flat(dl.suggested_filename, 200)}
        with contextlib.suppress(Exception):            # where it comes from: the browser may be elsewhere at the end
            what["pages"] = [str(p.url or "")[:500] for p in {self.page, dl.page}]
        if not st:
            self._note(None, **what, state="not_asked")
            self._later(dl.cancel())
            return
        st["last_file"] = time.monotonic()
        if sum(e["state"] != "dropped" for e in self.files) >= _MAX_FILES:
            left = next((e for e in st["events"] if e.get("kind") == "files_left"), None)
            if left is None:
                left = {"kind": "files_left", "count": 0, "names": [], "limit": _MAX_FILES}
                st["events"].append(left)
            left["count"] += 1
            if len(left["names"]) < 20:
                left["names"].append(what["name"])
            self._later(dl.cancel())
            return
        ev = {**what, "state": "arriving"}
        st["events"].append(ev)
        self.files.append(ev)
        st["files"].append(self._later(self._take(dl, ev)))
        st["sent"].append(dl)

    def not_asked(self, st):
        """The files that came during a goto to a PAGE (an iframe of it, a script): named, not kept."""
        for ev, dl in zip([e for e in st["events"] if e["kind"] == "file"], st["sent"]):
            self._later(dl.cancel())
            if ev.get("staged"):
                with contextlib.suppress(OSError):
                    os.unlink(ev["staged"])
            self._note(None, **{k: ev[k] for k in ("kind", "url", "name", "pages") if k in ev}, state="not_asked")
            ev["state"] = "dropped"
        st["events"], st["files"] = [], []

    async def _take(self, dl, ev):
        """The file, counted while it arrives (a link to an endless one wrote 3 GB in 4 s): it alone against the limit
        of one file, and all files of the call together against theirs, where the newest gives way."""
        arriving = os.path.join(self.dir, _ARRIVING_DIR)
        t0 = time.monotonic()
        end = t0 + max(1.0, min(self.timeout_s, self._left() - 1.0))        # in time to say so
        own = ""
        with contextlib.suppress(Exception):            # Playwright knows its name from the start, but does not say it
            own = str(dl._impl_obj._artifact._initializer["absolutePath"])
        whole = asyncio.ensure_future(dl.path())
        why = ""
        while not whole.done():
            await asyncio.wait({whole}, timeout=0.05)
            total = _dir_bytes(arriving)
            size = _file_bytes(own) if own else total
            coming = [e for e in self.files if e["state"] == "arriving"]
            if size > self.max:
                why = "too_big"
            elif (total + _dir_bytes(os.path.join(self.dir, _STAGED_DIR)) > _FILES_TOTAL
                    and coming and coming[-1] is ev):
                why = "too_much"
            elif time.monotonic() > end and not whole.done():
                why = "too_slow"
            if why:
                with contextlib.suppress(Exception):
                    await dl.cancel()
                break
        try:
            path = await whole
            size = os.path.getsize(path)
            if not why and size <= self.max:
                kept = os.path.join(self.dir, _STAGED_DIR, str(self.files.index(ev) + 1))
                os.rename(path, kept)               # Playwright deletes its own copy when the browser closes
                ev.update(state="here", staged=kept, bytes=size)
                return
            why = why or "too_big"
            os.unlink(path)
        except Exception as e:  # noqa: BLE001 — cancelled, or the connection broke
            if ev["state"] == "dropped":
                return
            why = why or "broken"
            ev["why"] = _flat(e, 120)
        ev.update(state=why, limit=_FILES_TOTAL if why == "too_much" else self.max, waited_s=max(1, round(time.monotonic() - t0)))

    # -- waiting --

    async def before(self, name, step):
        """The page the next step works on, after what the last one set off. A step that reads waits the whole
        `_SETTLE_S` out; another one only when its element is not there yet (it may be on the page to come)."""
        st = self.step
        gone = name == "wait_for_selector" and step.get("state") in ("hidden", "detached")
        if st and st["open"]:
            if name == "goto":
                await self.settle(False)
                st["open"] = False
            else:
                whole = name in _READING
                if not whole and step.get("selector") and not step.get("frame") and not gone:
                    await self._look(st, min(_SETTLE_SHORT_S, _WATCHED.get(st["name"], 0.0)))
                    whole = not await self._has(self._here(), step)
                await self.settle(whole)
        page = self._here()
        if name not in ("goto", "sleep", "extract_text", "screenshot", "wait_for_selector"):    # a step that acts
            await self.loaded(page)
        if step.get("selector") and name != "goto" and not gone:
            page = await self._where(page, step)
        return page

    async def loaded(self, page):
        """§5BD: a page whose script starts at `load` did not hear a click that came at `domcontentloaded`."""
        if self.unloaded is not page:
            return
        self.unloaded = None
        with contextlib.suppress(Exception):
            await page.wait_for_load_state("load", timeout=max(1.0, min(_LOAD_S, self._left()) * 1000))

    async def _has(self, page, step):
        """Is the step's element on this page (in the frame it names)?"""
        try:
            root = await _in_frame(page, step["frame"], 0) if step.get("frame") else page
            return await root.query_selector(step["selector"]) is not None
        except Exception:  # noqa: BLE001 — a page on its way out, no such frame, or a selector the step will refuse
            return False

    async def _where(self, page, step):
        """[fill the form, click "Terms" (a new tab), click "Send"]: a step whose element is not in the tab that
        was followed, but in the one it came from, works there. The new tab gets the step's whole time first: a slow
        sign-in page whose button is not there yet once had the shop's own form sent instead."""
        back = self.came_from.get(page)
        while back is not None and back.is_closed():
            back = self.came_from.get(back)
        if back is None or await self._has(page, step) or not await self._has(back, step):
            return page
        end = time.monotonic() + min(float(step.get("timeout_ms") or self.timeout_s * 1000) / 1000.0, self._left() - 3.0)
        while time.monotonic() < end:
            await asyncio.sleep(0.1)
            if await self._has(page, step):
                return page
        self._note(self.step, kind="tab_back", url=_flat(back.url), left=_flat(page.url),
                   selector=_flat(step["selector"], 120))
        self.page = back
        with contextlib.suppress(Exception):
            await back.bring_to_front()
        return back

    def _here(self):
        """The tab the browser is on; one that closed itself (a sign-in window) gives way to the one it came from."""
        if self.page.is_closed():
            back = self.came_from.get(self.page)
            while back is not None and back.is_closed():
                back = self.came_from.get(back)
            left = [p for p in self.ctx.pages if not p.is_closed()]
            if back is not None or left:
                self.page = back or left[-1]
                self._note(self.step, kind="tab_closed", url=_flat(self.page.url))
        return self.page

    def _left(self):
        """Seconds until the call's own clock ends it."""
        return 1e9 if self.deadline is None else max(0.0, self.deadline - time.monotonic())

    async def _look(self, st, least, pending=False, most=_PENDING_S):
        """Until something shows, or ``least`` seconds after the step. ``pending`` (before the page is read): and
        nothing it asked for is open any more."""
        t0 = st["done"] or time.monotonic()
        while True:
            now = time.monotonic()
            if st["nav"] in ("asked", "there", "file", "failed") or st["tabs"] or st["tab_asked"] or st["files"]:
                return True
            busy = st["busy"]
            if now - t0 >= _PENDING_S:          # an export is made by the page's own site, not by a tracker
                busy = [q for q in busy if _same_site(q.url, self.page.url)]
            waits = pending and least and (busy or now - st["quiet"] <= _QUIET_S)
            if now - t0 >= least and (not waits or now - t0 >= most):
                return False
            await asyncio.sleep(0.02)

    async def finish(self):
        """`settle` at the end of the call: nobody looks after it, so a file on its way gets its time."""
        page = await self.settle(True, _FILES_S)
        for st in self.steps:
            await self._files_in(st)
        return page

    async def settle(self, whole=True, most=_PENDING_S):
        """Wait for what the last step set off, follow it, and return the page to go on with."""
        st = self.step
        if not st or not st["open"]:
            return self._here()
        least = _WATCHED.get(st["name"], 0.0)
        for _ in range(4):                      # a page that sends on to another page ("signing you in…")
            if not await self._look(st, least if whole else min(_SETTLE_SHORT_S, least), whole, most):
                break
            if not await self._arrive(st):
                break
            st["busy"].clear()
            least = _SETTLE_SHORT_S
            st["done"] = time.monotonic()
        await self._files_in(st)
        if whole:
            st["open"] = False
        return self._here()

    async def _files_in(self, st):
        end = time.monotonic() + min(self.timeout_s + 1, self._left())
        while st["files"] and time.monotonic() < end:
            open_ = [f for f in st["files"] if not f.done()]
            if not open_ and time.monotonic() - st["last_file"] >= _MORE_FILES_S:
                break
            await asyncio.wait(open_ or {asyncio.ensure_future(asyncio.sleep(0.05))}, timeout=0.2)

    async def _arrive(self, st):
        """Through ONE new page: the document of this tab, or the tab the step opened. False: no new page."""
        end = time.monotonic() + min(self.timeout_s, self._left())

        async def _answered():
            while (st["nav"] == "asked" or (st["tab_asked"] and not st["tabs"] and not st["files"])) \
                    and time.monotonic() < end:
                await asyncio.sleep(0.02)
        await _answered()
        st["tab_asked"] = False
        tabs, st["tabs"], opened = st["tabs"], [], []
        for tab in tabs:
            loaded = self._later(tab.wait_for_load_state(
                "domcontentloaded", timeout=max(1.0, (end - time.monotonic()) * 1000)))
            while not loaded.done() and not (st["files"] and tab.url in ("", "about:blank")):
                await asyncio.wait({loaded}, timeout=0.05)
            loaded.cancel()
            url = "" if tab.is_closed() else str(tab.url or "")
            if not url or (url == "about:blank" and (st["files"] or len(tabs) > 1)):    # it only carried a file
                continue
            opened.append(tab)
        await _answered()                       # `window.open(advert); location = the page`: its own tab went on too
        came = st["nav"] == "there"
        if st["nav"] == "asked":                # the request is out: the step is done, only its answer is missing
            self.waiting = self._note(
                st, kind="failed_page", url=_flat(st["nav_url"]), sent=True,
                why=f"no answer after {max(1, round(time.monotonic() - (st['done'] or end)))} s")
        st["nav"] = ""
        for tab in opened:
            on_it = not came and tab is opened[-1]
            self._note(st, kind="tab", url=_flat(tab.url), followed=on_it)
            if on_it:
                self.came_from[tab] = self.page
                self.page = tab
        came = came or bool(opened)
        if came:
            for state, left in ((self.milestone, end - time.monotonic()), ("load", min(_LOAD_S, self._left()))):
                with contextlib.suppress(Exception):
                    if state != "commit":
                        await self.page.wait_for_load_state(state, timeout=max(1.0, left * 1000))
            passed = await _await_challenge_pass(self.page, _challenge_budget_s(self.timeout_s * 1000,
                                                                                time.monotonic()))
            if passed is not None:
                self.docs[self.page] = passed
            st["page"], st["new_document"] = self.page, True
            _write_last_url(self.dir, self.page.url)
        return came


def _same_site(a, b):
    """Same host, or hosts with the same last two labels (api.example.org for www.example.org)."""
    a, b = ((urlparse(str(u or "")).hostname or "").lower().split(".")[-2:] for u in (a, b))
    return bool(a[0]) and a == b


#: the watch of the call that runs (one call per runner process); None where no browser was started
_WATCH = None


@contextlib.contextmanager
def _acting(index, name, step=None):
    """Around the ONE call that touches the page: from here on, what happens belongs to this step."""
    st = _WATCH.begin(index, name, step) if _WATCH is not None else None
    try:
        yield
        if st:
            st["performed"] = True
    except Exception as e:
        # Playwright's own record tells a click that waited for its button from one whose answer did not come
        if st:
            st["performed"] = (name == "press" and "Timeout" in type(e).__name__ or f"performing {name} action" in str(e)
                               or "has been closed" in str(e))          # the click closed its own page
        raise
    finally:
        if st:
            st["done"] = st["done"] or time.monotonic()


#: may this element be clicked now? What Playwright checks before a click (shown, enabled, at rest, on top), without the
#: mouse: its `trial` sends the page real events, and a page that listens on `window` counted every click twice.
#: "wait" or anything else; ``turn`` moves an element that lies under a fixed bar.
_CLICKABLE_JS = """async (e, turn) => {
  if (getComputedStyle(e).display === 'contents') return 'ready';      // it has no box of its own to look at
  const own = e.closest('button,a,[role=button],[role=link]') || e;
  const box = () => Array.from(e.getClientRects()).find(r => r.width && r.height);
  if (!box() || getComputedStyle(e).visibility !== 'visible' || own.matches(':disabled') ||
      own.closest('[aria-disabled=true]')) return 'wait';
  if (turn) e.scrollIntoView({block: ['center', 'end', 'start'][turn % 3], behavior: 'instant'});
  else e.scrollIntoViewIfNeeded();
  const a = box();
  await new Promise(r => { requestAnimationFrame(() => requestAnimationFrame(r)); setTimeout(r, 300); });
  const b = box();
  if (!a || !b || a.x !== b.x || a.y !== b.y || a.width !== b.width || a.height !== b.height) return 'wait';
  const x = (Math.max(b.left, 0) + Math.min(b.right, innerWidth)) / 2;
  const y = (Math.max(b.top, 0) + Math.min(b.bottom, innerHeight)) / 2;
  let h = document.elementFromPoint(x, y);
  for (let n = h; n && n.shadowRoot; h = n) {
    n = n.shadowRoot.elementFromPoint(x, y);
    if (!n || n === h) break;
  }
  const label = h && h.closest && h.closest('label');
  if (label && label.control === e) return 'ready';
  for (let n = h; n; n = n.assignedSlot || n.parentNode || n.host) if (n === e || n === own) return 'ready';
  return 'wait';
}"""


async def _clickable(root, sel, timeout_ms):
    """Wait until the element may be clicked; False when it never was."""
    end, turn = time.monotonic() + timeout_ms / 1000.0, 0
    while time.monotonic() < end:
        try:
            if await asyncio.wait_for(root.eval_on_selector(sel, _CLICKABLE_JS, turn),
                                      max(0.1, end - time.monotonic())) != "wait":
                return True
        except asyncio.TimeoutError:
            return False
        except Exception as e:  # noqa: BLE001 — gone for a moment (the page draws it anew), or the click will say why
            if not re.search("find element matching|context was destroyed", str(e)):
                return True
        turn += 1
        await asyncio.sleep(0.05 if turn < 4 else 0.2)
    return False


async def _mouse(root, sel, index, name, step, timeout_ms, ready_ms=None):
    """A click or double click. It waits for its element BEFORE it is an action of Ghost, and it does not wait for the
    page that follows (`_Watch.settle` does): a POST that was sent and got no answer in time read "never became
    clickable", and was sent again. The page's own handler has the whole ``timeout_ms`` for its work."""
    do, force = getattr(root, name), bool(step.get("force"))
    if not force and not await _clickable(root, sel, ready_ms or timeout_ms):
        timeout_ms = 1000                       # Playwright's own look, for its account of what is in the way
    with _acting(index, name, step):
        await do(sel, no_wait_after=True, timeout=timeout_ms, **({"force": True} if force else {}))


async def _ready(root, sel, state, timeout_ms):
    """For fill and select: the element's own readiness, before the step begins. A page may put a new field in the
    place of the disabled one."""
    end = time.monotonic() + timeout_ms / 1000.0
    while True:
        el = await root.query_selector(sel)
        left = end - time.monotonic()
        if el is None and left > 0:
            await asyncio.sleep(0.05)
            continue
        if el is None or not hasattr(el, "wait_for_element_state"):
            return
        try:
            return await el.wait_for_element_state(state, timeout=max(1.0, left * 1000))
        except Exception as e:
            if "not attached" not in str(e) or left <= 0:
                raise


def _was_done(index):
    """Did this step reach the page with something that must not be done twice?"""
    return _WATCH is not None and any(st["index"] == index and st["performed"] and st["name"] in _ONCE
                                      for st in _WATCH.steps)


async def _soon(coro, default, seconds=3.0):
    """A look at a page that may be frozen or gone."""
    try:
        return await asyncio.wait_for(coro, timeout=seconds)
    except Exception:  # noqa: BLE001
        return default


async def _in_frame(page, want, timeout_ms):
    """The iframe a step names: its name, a CSS selector of the iframe, or a part of its address."""
    want, end = str(want), time.monotonic() + min(5.0, float(timeout_ms) / 1000.0)
    while True:
        frames = [f for f in page.frames if f is not page.main_frame]
        found = next((f for f in frames if f.name == want), None)
        if found is None:
            with contextlib.suppress(Exception):
                el = await page.query_selector(want)
                found = await el.content_frame() if el else None
        found = found or next((f for f in frames if want in (f.url or "")), None)
        if found is not None:
            return found
        if time.monotonic() >= end:
            named = "; ".join(f.name or f.url for f in frames[:8]) or "none"
            raise ValueError(f"frame {want!r} is not on this page. Frames here: {named}")
        await asyncio.sleep(0.2)


async def _frames_unread(page):
    """The iframes a reader of the page sees with text in them that `innerText` of the page does not hold. All are
    asked at once; one that does not answer (its page is still on its way) is named without a number."""
    async def _one(f):
        box = await (await f.frame_element()).bounding_box()
        if not box or box["width"] < 50 or box["height"] < 20:
            return 0
        return int(await f.evaluate("() => document.body ? document.body.innerText.trim().length : 0"))

    async def _asked(f):
        try:
            n = await asyncio.wait_for(_one(f), timeout=0.8)
        except asyncio.TimeoutError:
            n = None
        except Exception:  # noqa: BLE001 — a frame that went away
            n = 0
        return None if n == 0 else {"frame": _flat(f.name or f.url or "(no name)", 200), "chars": n}
    try:
        return [r for r in await asyncio.gather(*(_asked(f) for f in list(page.frames)[1:13])) if r][:5]
    except Exception:  # noqa: BLE001
        return []


_OPTIONS_JS = """(e) => e.tagName !== 'SELECT' ? null
  : Array.from(e.options).map(o => ({value: o.value, text: (o.label || o.text || '').trim()}))"""


async def _with_context(profile_dir, proxy, timeout_ms, op_fn, total_ms=None, on_timeout=None,
                        wait_until="load", download_max=None):
    """Open a persistent context, run op_fn(page), close cleanly.

    ``total_ms`` is the whole op's wall clock when it differs from the
    per-step ``timeout_ms`` (interact: the per-action share is
    ``timeout_ms``, the sequence gets ``total_ms``). ``on_timeout(page,
    budget_ms)`` may turn a budget overrun into a partial result instead
    of an error; returning None keeps the error.

    Every op funnels through here, so this is also where we attach the
    console/pageerror diagnostics: any dict an op returns is augmented
    with ``js_errors`` and ``console`` keys (only when non-empty) so the
    agent can SEE a silent JS crash instead of guessing at a frozen page.
    """
    global _WATCH, _PROFILE_DIR
    os.makedirs(profile_dir, exist_ok=True)
    _PROFILE_DIR = profile_dir
    arriving = _empty_dir(os.path.join(profile_dir, _ARRIVING_DIR))
    _empty_dir(os.path.join(profile_dir, _STAGED_DIR))      # what a killed call left
    _drop_half_logins(profile_dir)
    _waited = await _settle_profile(profile_dir)           # §4SK
    async with async_playwright() as p:
        launch_kwargs = dict(
            user_data_dir=profile_dir,
            headless=True,
            args=_chromium_args(proxy) + _proxy_args(proxy, ALLOWED_LOCAL_PORTS),
            # §4PC: `route()` never sees a service worker's fetches — a page
            # could register one in the shared profile and fetch past the
            # guard on later turns
            service_workers="block",
            downloads_path=arriving,
        )
        ctx = await p.chromium.launch_persistent_context(**launch_kwargs)
        # Install the redirect/subresource SSRF guard BEFORE any navigation so
        # it covers the very first goto (and its redirect chain). The sandbox
        # subtree file:// must stay inside is the mount holding the profile dir
        # (/workspace); a set proxy means Tor mode, where we skip DNS
        # re-resolution so the guard itself leaks no query.
        sandbox_root = os.path.dirname(os.path.abspath(profile_dir))
        await _install_ssrf_guard(ctx, sandbox_root=sandbox_root, anonymous=bool(proxy))
        keeper = None
        try:
            await _restore_logins(ctx, profile_dir)
            keeper = asyncio.ensure_future(_keep_logins(ctx, profile_dir))
            page = ctx.pages[0] if ctx.pages else await ctx.new_page()
            page.set_default_timeout(timeout_ms)
            js_errors, console_msgs = _attach_diagnostics(page)
            _WATCH = _Watch(ctx, page, profile_dir, timeout_ms, wait_until, download_max,
                            (js_errors, console_msgs))
            # §4PC: one wall-clock budget for the WHOLE op. Per-step waits
            # summed past the exec kill (goto 30 s + probe + click + load
            # 30 s), and `page.evaluate` honours no default timeout at all —
            # a spinning getter kept the runner alive until `timeout -k`
            # killed it with no sentinel. The host's exec timeout is this
            # budget + 30 s, so a budget overrun is reported, not killed.
            # §4RX: interact passes its TOTAL here — the per-action share
            # used to be the clock for the whole sequence (21 actions got
            # 27 s of a 570 s budget, live 43fe95a2/ff6c2096).
            budget_ms = int(total_ms) if total_ms else int(timeout_ms)
            _WATCH.deadline = time.monotonic() + budget_ms / 1000.0
            try:
                result = await asyncio.wait_for(op_fn(page), timeout=max(1.0, budget_ms / 1000.0 + 5.0))
            except asyncio.TimeoutError:
                result = on_timeout(page, budget_ms) if on_timeout else None
                if result is None:
                    # §4RI (request 43fe95a2): two interact calls timed out on a page
                    # with a 3.3 s boot animation; the model was never told that the
                    # budget is its own `timeout_ms` (divided per action for
                    # interact) and tried smaller selectors instead.
                    raise RuntimeError(
                        f"the op exceeded its {budget_ms} ms budget — the page kept the browser busy "
                        "(a slow load, a spinning script, or waits that add up); pass a larger timeout_ms "
                        "(for interact it is split across the actions, so a page with a boot animation or "
                        "a long wait needs more — e.g. timeout_ms=60000 — or fewer actions per call), "
                        "or use a different source or a smaller selector")
            if _SSRF_VIOLATIONS:
                raise RuntimeError(
                    "blocked: the page redirected to a non-public address "
                    f"({_SSRF_VIOLATIONS[0]}) — policy refused it; the page was not read")
            if isinstance(result, dict):
                # Errors can fire microtasks after the op's last await
                # (e.g. a setTimeout-deferred crash). A zero-ish settle
                # gives the event loop one more tick to drain them
                # without materially slowing the op.
                try:
                    await page.wait_for_timeout(50)
                except Exception:
                    pass
                if _WATCH.loose:                # §5BD: what the page did on its own
                    result.setdefault("page_events", _WATCH.loose)
                if js_errors:
                    result.setdefault("js_errors", js_errors)
                if console_msgs:
                    result.setdefault("console", console_msgs)
                if _waited >= 0.4:
                    result.setdefault("profile_settle_s", round(_waited, 1))
            return result
        finally:
            if keeper is not None:
                keeper.cancel()
                await _save_logins(ctx, profile_dir)
            _WATCH = None
            try:
                await ctx.close()
            except Exception:
                pass


async def _probe_main_image(page):
    """The page's own main image, as a URL that can be downloaded.

    §4JY: asked to fetch a photo of a person, the agent could not get one —
    it GUESSED Wikimedia thumbnail paths (`800px-…`, `640px-…` → HTTP 400,
    because only some widths are pre-rendered), fell back to screenshotting
    the file PAGE, and ended up passing a 1280x2290 picture of a web page as
    a "photo". Every page already publishes the answer in `og:image`; that
    exact URL fetched 200 over Tor. So stop making the model guess and hand
    it the URL the SITE declares.

    ⚠ The obvious fallback — "the biggest <img>" — is a trap: HTML width/
    height attributes are INTRINSIC, so on the same page it selected a
    7651x5103 photo of a different politician entirely. Only RENDERED
    geometry says what the page is actually showing, so the fallback reads
    `getBoundingClientRect` and prefers what sits near the top of the
    document. `source` travels with the URL so the caller knows which of the
    two it got. Returns {} on any failure — never raises into the op."""
    js = """() => {
      // http(s) ONLY, and bounded. The og:image branch used to return
      // whatever the page declared: `data:` URIs (megabytes of base64 that
      // flood the caller's context), `javascript:` and `file:///etc/passwd`
      // all passed straight through to a line that says "download this".
      const abs = (u) => {
        try {
          const h = new URL(u, location.href);
          if (h.protocol !== 'http:' && h.protocol !== 'https:') return null;
          return h.href.length > 2048 ? null : h.href;
        } catch(e) { return null; }
      };
      const meta = (sel) => { const el = document.querySelector(sel); return el && el.content ? abs(el.content) : null; };
      const og = meta('meta[property="og:image"]') || meta('meta[name="og:image"]');
      const tw = meta('meta[name="twitter:image"]') || meta('meta[property="twitter:image"]');
      const declared = og || tw;
      const declaredSource = og ? 'og:image' : 'twitter:image';
      if (declared) return { url: declared, source: declaredSource };
      let best = null;
      for (const img of document.querySelectorAll('img')) {
        const src = img.currentSrc || img.src || '';
        if (!src || src.startsWith('data:') || /\\.svg(\\?|$)/i.test(src)) continue;
        let r; try { r = img.getBoundingClientRect(); } catch(e) { continue; }
        if (r.width < 128 || r.height < 128) continue;          // icons, spacers, tracking pixels
        const area = r.width * r.height;
        const score = area / (1 + Math.max(0, r.top + window.scrollY) / 1000);  // prefer near the top
        if (!best || score > best.score) best = { score, area, url: abs(src), w: Math.round(r.width), h: Math.round(r.height) };
      }
      return best ? { url: best.url, source: 'largest-rendered', w: best.w, h: best.h } : {};
    }"""
    try:
        # ⚠ BOUNDED. `page.evaluate` honours no default timeout, so a page with
        # a busy main thread (or a getter that spins) made this non-essential
        # probe hang the whole op until the subprocess was killed — losing the
        # page text that had already been collected. It is a nicety; it must
        # never cost the caller the result.
        out = await asyncio.wait_for(page.evaluate(js), timeout=3.0)
        return out if isinstance(out, dict) and out.get("url") else {}
    except Exception:
        return {}


async def _page_links(page, cap: int = 40):
    """Up to `cap` http(s) hrefs on the page, same-host first, deduplicated —
    so the model can FOLLOW a link instead of composing an address (§4PC:
    88 % of 404s were composed paths). Bounded; never costs the result."""
    js = """(cap) => {
      const out = []; const seen = new Set(); const here = location.host;
      const all = Array.from(document.querySelectorAll('a[href]'));
      const abs = (h) => { try { return new URL(h, location.href).href; } catch (e) { return ''; } };
      const pick = (sameHost) => { for (const a of all) {
        const u = abs(a.getAttribute('href')); if (!u || !/^https?:/.test(u)) continue;
        const h = u.split('#')[0]; if (seen.has(h)) continue;
        let host = ''; try { host = new URL(h).host; } catch (e) { continue; }
        if ((host === here) !== sameHost) continue;
        seen.add(h); out.push(h); if (out.length >= cap) return; } };
      pick(true); if (out.length < cap) pick(false); return out; }"""
    try:
        out = await asyncio.wait_for(page.evaluate(js, cap), timeout=3.0)
        return [str(u)[:300] for u in out if isinstance(u, str)][:cap] if isinstance(out, list) else []
    except Exception:
        return []


async def _probe_pre_interaction(page):
    """Detect a visible start / play / loading control on the page.

    A "Click to Play" button or a loading screen means the app has NOT
    started — a screenshot then shows the MENU, not the running app, and a
    claim that "the game works / renders" is grading the wrong thing (the
    exact false-positive seen live: the agent declared a Minecraft clone
    "fully functional" from a capture that still had the start modal up).
    Returns ``{pre_interaction: bool, controls: [text,…]}`` (or {} on any
    failure — never raises into the op)."""
    # ⚠ RAW string. Non-raw, Python ate the JS regex's word boundaries: `\b`
    # became U+0008 BACKSPACE, so `\bloading\b` could never match a loading
    # screen — the exact false-positive this probe exists to catch. It went
    # unnoticed because the test extracted the SOURCE TEXT (where `\b`
    # survives) while production evaluated the escape, so the harness and the
    # runtime were running different regexes (§4JY; the trap in
    # tests/helpers.py::eval_js, now also enforced by an AST-scoped extractor).
    js = r"""() => {
      const KW = /click to (play|start)|press (to )?start|start game|tap to (play|start)|enter game|^play$|^start$|^begin$|\bloading\b/i;
      const vis = (el) => { try { const r = el.getBoundingClientRect(); const s = getComputedStyle(el); return r.width>4 && r.height>4 && s.visibility!=='hidden' && s.display!=='none' && parseFloat(s.opacity||'1')>0.1; } catch(e){ return false; } };
      const out = [];
      const sel = 'button,a,[role=button],h1,h2,[id*=start i],[id*=play i],[class*=start i],[class*=play i],[class*=overlay i],[class*=modal i]';
      for (const el of document.querySelectorAll(sel)) {
        const t = (el.innerText||el.textContent||'').trim();
        if (t && t.length<80 && KW.test(t) && vis(el)) { out.push(t.slice(0,40)); if(out.length>=3) break; }
      }
      return { pre_interaction: out.length>0, controls: out };
    }"""
    try:
        return await page.evaluate(js)
    except Exception:
        return {}


async def _body_excerpt(page, max_chars: int):
    """Rendered body innerText, capped. Returns (text, truncated, full_len).
    Every browser op opens a FRESH context + reloads the page, so a bare
    `navigate` that returned only status/title forced a second op
    (`extract_text`) that re-launched Playwright and re-fetched the SAME page
    over Tor. Returning a capped excerpt from navigate/click removes that
    second launch + full page-load + model turn from the dominant flow."""
    try:
        text = await page.evaluate("() => document.body ? document.body.innerText : ''")
    except Exception:
        return "", False, 0
    text = (text or "").strip()
    full_len = len(text)
    if full_len > max_chars:
        return text[:max_chars], True, full_len
    return text, False, full_len


#: §4UN-fetch: interstitials that pass on their own after a few seconds (Cloudflare's passive check, Anubis'
#: proof-of-work, DDoS-Guard) — the runner waits for the page to move on before reading it. r1: a bare
#: brand word only as the whole title (a "DDoS-Guard outage" story is not an interstitial)
_PASSING_CHALLENGE_RE = re.compile(
    r"^\s*(?:just a moment|checking your browser|making sure you(?:'|\u2019)?re not a bot|one moment, please|"
    r"please wait|ddos-guard\s*$|security check\b|verifying)", re.I)
#: §5BD: Chromium's own title while the next page is on its way: the check is not behind us yet
_LEAVING_RE = re.compile(r"^Loading https?://")
CHALLENGE_WAIT_S = 8.0
#: r1: the title is polled at this period (expect_navigation held the whole budget when no navigation came)
CHALLENGE_POLL_S = 0.5
#: the share of an op's timeout kept for reading the page after the wait
_CHALLENGE_RESERVE_S = 3.0


def _challenge_budget_s(timeout_ms, started: float) -> float:
    """r1: the wait never pushes the op past its own ``timeout_ms`` — what is left of it (since ``started``,
    a monotonic time), less a reserve for reading the page, capped at `CHALLENGE_WAIT_S`."""
    try:
        left = float(timeout_ms) / 1000.0 - (time.monotonic() - started) - _CHALLENGE_RESERVE_S
    except (TypeError, ValueError):
        left = CHALLENGE_WAIT_S
    return max(0.0, min(CHALLENGE_WAIT_S, left))


async def _await_challenge_pass(page, budget_s=CHALLENGE_WAIT_S):
    """When the loaded page is a self-passing interstitial, wait up to ``budget_s`` for it to move on — the
    title is polled every `CHALLENGE_POLL_S`. Returns the HTTP status of the document it moved to (the last
    main-frame navigation response seen), or None. Never raises."""
    try:
        if budget_s <= 0 or not _PASSING_CHALLENGE_RE.match(await page.title() or ""):
            return None
    except Exception:
        return None
    seen = {}

    def _on_response(r):
        try:
            if r.request.is_navigation_request() and r.frame == page.main_frame:
                seen["status"] = r.status
        except Exception:
            pass
    try:
        page.on("response", _on_response)
    except Exception:
        pass
    try:
        deadline = time.monotonic() + budget_s
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return seen.get("status")
            await asyncio.sleep(min(CHALLENGE_POLL_S, left))
            try:
                title = await page.title() or ""
            except Exception:
                continue                     # mid-navigation: the context is being replaced
            if not _PASSING_CHALLENGE_RE.match(title) and not _LEAVING_RE.match(title):
                try:
                    await page.wait_for_load_state(
                        "load", timeout=max(100, int((deadline - time.monotonic()) * 1000)))
                except Exception:
                    pass
                return seen.get("status")
    finally:
        try:
            page.remove_listener("response", _on_response)
        except Exception:
            pass


async def _goto(page, url, wait_until, timeout_ms):
    """THE way every operation and step opens an address: load it, let a self-passing check pass, and return the
    HTTP status of the document it ended on. §5BD: interact, click and screenshot did not wait for the check, so a
    page `navigate` read was BLOCKED there."""
    t0 = time.monotonic()
    resp = await page.goto(url, wait_until=wait_until)
    if _WATCH is not None and wait_until in ("domcontentloaded", "commit"):
        _WATCH.unloaded = page
    passed = await _await_challenge_pass(page, _challenge_budget_s(timeout_ms, t0))
    return passed if passed is not None else getattr(resp, "status", None)


async def _goto_or_file(page, url, wait_until, timeout_ms, index):
    """`_goto` for an address Ghost itself opens: (status, []) for a page, (None, its events) when it is a file —
    that file was asked for and is kept like one a click brings."""
    if _WATCH is None:
        return await _goto(page, url, wait_until, timeout_ms), []
    st = _WATCH.begin(index, "goto")
    _WATCH.waiting = None                       # what comes now is this page, not the late one of a click before
    try:
        status = await _goto(page, url, wait_until, timeout_ms)
        _WATCH.not_asked(st)
        return status, []
    except Exception as e:
        if "ownload is starting" not in str(e):
            _WATCH.not_asked(st)
            raise
        end = time.monotonic() + 1.0
        while not st["files"] and time.monotonic() < end:
            await asyncio.sleep(0.02)
        if not st["files"]:
            raise
        await _WATCH._files_in(st)
        return None, st["events"]
    finally:
        st["open"] = False


_A_FILE = "(a file, not a page)"


async def op_navigate(op):
    url = op.get("url")
    if not url:
        raise ValueError("navigate requires 'url'")
    wait_until = op.get("wait_until", "load")  # load | domcontentloaded | networkidle
    # Capped text preview so the common navigate→extract_text→read flow
    # collapses to a single op. 8 KB default is a readable excerpt without the
    # 64 KB extract_text budget; pass nav_text_chars=0 to opt out.
    nav_text_chars = int(op.get("nav_text_chars", 8 * 1024))

    # §4LN: record the page ASKED for before loading it — a navigate that
    # times out or is refused must not leave the PREVIOUS page in the
    # sidecar for the next url-less extract to read as this one (live:
    # "now the Bytebase article" returned postgresql.org).
    _write_last_url(op["profile_dir"], url)

    async def run(page):
        status, came = await _goto_or_file(page, url, wait_until, op["timeout_ms"], 0)
        if came:
            return {"status": None, "url": url, "title": _A_FILE, "events": came}
        final_url = page.url
        title = await page.title()
        _write_last_url(op["profile_dir"], final_url)
        result = {"status": status, "url": final_url, "title": title}
        result["links"] = await _page_links(page)
        if nav_text_chars > 0:
            text, truncated, full_len = await _body_excerpt(page, nav_text_chars)
            result["length"], result["truncated"] = full_len, truncated     # 0 too: "no text" is said, not left out
            if text:
                result["text"] = text
            frames = await _frames_unread(page)
            if frames:
                result["unread_frames"] = frames
        probe = await _probe_pre_interaction(page)
        if probe.get("pre_interaction"):
            result["pre_interaction"] = probe
        main_img = await _probe_main_image(page)
        if main_img:
            result["main_image"] = main_img
        return result

    return await _with_context(op["profile_dir"], op.get("proxy"), op["timeout_ms"], run)


async def op_extract_text(op):
    selector = op.get("selector")  # optional CSS selector
    max_chars = int(op.get("max_chars", 64 * 1024))
    url, used_fallback = _resolve_url_or_error(op, "extract_text")
    wait_until = op.get("wait_until", "load")

    async def run(page):
        # ALWAYS navigate — since every op opens a fresh persistent
        # context, there's no "current page" to carry over across ops.
        # The LLM's ergonomic expectation (Step N continues where
        # Step N-1 left off) is honoured via the last_url sidecar.
        # §4HH: keep the DOCUMENT's response status — a 403 challenge page
        # read as STATUS: OK for 12.8% of corpus fetches because this op
        # threw the response away (op_navigate never did).
        status = await _goto(page, url, wait_until, op["timeout_ms"])
        if selector:
            el = await page.query_selector(selector)
            if not el:
                raise ValueError(f"selector {selector!r} did not match any element")
            text = (await el.inner_text()).strip()
        else:
            # `innerText` on <body> gives the rendered, whitespace-
            # collapsed text the user would see — a much cleaner target
            # than raw HTML for LLM consumption.
            text = await page.evaluate("() => document.body ? document.body.innerText : ''")
        full_len = len(text)  # capture BEFORE truncating
        truncated = False
        offset = max(0, int(op.get("offset") or 0))          # §4PC: read past the cap in pages
        if offset:
            text = text[offset:]
        if len(text) > max_chars:
            text = text[:max_chars]
            truncated = True
        final_url = page.url
        _write_last_url(op["profile_dir"], final_url)
        return {
            "url": final_url,
            "status": status,
            "title": await page.title(),
            "text": text,
            "truncated": truncated,
            "offset": offset,
            "next_offset": offset + len(text),
            **({"unread_frames": _uf} if not selector and (_uf := await _frames_unread(page)) else {}),
            "links": await _page_links(page),
            # Report the TRUE page length, not the capped length — else
            # `length` always equals max_chars on truncation, hiding how
            # much was dropped from any downstream "got the whole page?" check.
            "length": full_len,
            "used_last_url": used_fallback,
            # The page's own main image, so a caller after a PHOTO does not
            # have to guess thumbnail URLs (§4JY).
            **({"main_image": _mi} if (_mi := await _probe_main_image(page)) else {}),
        }

    return await _with_context(op["profile_dir"], op.get("proxy"), op["timeout_ms"], run)


_CANDIDATES_JS = """() => {
  const out = [];
  const els = document.querySelectorAll('button, a[href], input, select, textarea, [onclick], [role=button]');
  for (const e of els) {
    if (out.length >= 12) break;
    let sel = e.tagName.toLowerCase();
    if (e.id) sel = '#' + e.id;
    else if (e.name) sel += '[name="' + e.name + '"]';
    else if (e.classList.length) sel += '.' + [...e.classList].slice(0, 2).join('.');
    const t = (e.innerText || e.value || e.getAttribute('aria-label') || '').trim().slice(0, 40);
    out.push(sel + (t ? ' "' + t + '"' : ''));
  }
  return out;
}"""


_MISSING_SELECTORS: set = set()       # per runner process = per browser call

#: §4SK: the `[attr="value"]` tests in a selector (`#dock .dock-app[data-app="calculator"]`);
#: r2: escaped quotes inside a value, the `i`/`s` case flag
_ATTR_TEST_RE = re.compile(
    r'\[\s*([A-Za-z_][\w:-]*)\s*(?:[~|^$*]?=\s*(?:"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\'|([^\]\s]+)))?'
    r'\s*(?:[iIsS]\s*)?\]')
#: an attribute test inside `:not(…)` asks for its ABSENCE (r2); the text
#: pseudo-classes take TEXT, not attribute tests (r3: `a:has-text("[Edit]")`
#: blamed an `Edit` attribute) — both skipped with their balanced arguments
_PSEUDO_SKIP_RE = re.compile(r":(?:not|has-text|text|text-is|text-matches)\(", re.IGNORECASE)
#: a Playwright engine prefix that is not CSS (`text=[foo]`, `xpath=…`, `//…`,
#: `internal:role=…`, `nth=3`) — judged per `>>` part (r3)
_ENGINE_RE = re.compile(r"^\s*(?://|\.\.|(?!css=)[A-Za-z_:-]+=)")
_ATTR_HINT_TESTS = 3                  # at most this many page evaluates per hint

#: r2: does THIS attribute test match anything (operators kept: `~=`, `^=` …),
#: and which values does the attribute take (first 24) — the document and
#: every open shadow root, as Playwright's CSS engine sees them
_ATTR_TEST_JS = """([test, a]) => {
  const roots = [document];
  const vals = [];
  let hit = false, more = false, capped = false, seen = 0;
  for (let r = 0; r < roots.length && seen < 20000; r++) {
    const root = roots[r];
    try { if (root.querySelector(test)) hit = true; } catch (e) { return null; }
    for (const e of root.querySelectorAll('*')) {
      if (++seen > 20000) { capped = true; break; }
      if (e.shadowRoot) roots.push(e.shadowRoot);
      const v = e.getAttribute(a);
      if (v !== null && !vals.includes(v)) {
        if (vals.length < 24) vals.push(v); else more = true;
      }
    }
  }
  return {hit, vals, more: more || capped, capped};
}"""


def _skip_quoted(s: str, i: int) -> int:
    """Index after the quoted string that opens at ``s[i]`` (backslash
    escapes respected); ``len(s)`` when it never closes."""
    q, i = s[i], i + 1
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == q:
            return i + 1
        i += 1
    return len(s)


def _skip_to(s: str, i: int, open_c: str, close_c: str) -> int:
    """Index after the ``close_c`` that balances an ``open_c`` just before
    ``s[i]``, quotes respected; -1 when it never closes."""
    depth = 1
    while i < len(s):
        c = s[i]
        if c in "\"'":
            i = _skip_quoted(s, i)
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if not depth:
                return i + 1
        i += 1
    return -1


def _attr_tests(sel):
    """§4SK r4: the attribute tests of a Playwright selector the hint may
    name, read in ONE quote-aware pass — r2/r3 layered regexes over the raw
    text and each round found a quoted value leaking into the structure
    (`[aria-label="Next >>"]` was cut at its `>>`; `[title=":not(x)"]` lost
    its value). `>>` splits only outside quotes; an engine part (`text=`,
    `nth=`, `internal:role=`, xpath) is skipped; `:not(…)` and the text
    pseudo-classes are skipped with their arguments; every `[…]` outside
    quotes is a candidate. Returns [(test text, match of _ATTR_TEST_RE)]."""
    s = str(sel or "")
    parts, start, i = [], 0, 0
    while i < len(s):
        if s[i] in "\"'":
            i = _skip_quoted(s, i)
            continue
        if s.startswith(">>", i):
            parts.append(s[start:i])
            i += 2
            start = i
            continue
        i += 1
    parts.append(s[start:])
    out = []
    for part in parts:
        if _ENGINE_RE.match(part):
            continue
        p = part.strip()
        p = p[4:] if p.startswith("css=") else p
        i = 0
        while i < len(p):
            c = p[i]
            if c in "\"'":
                i = _skip_quoted(p, i)
                continue
            m = _PSEUDO_SKIP_RE.match(p, i) if c == ":" else None
            if m:
                j = _skip_to(p, m.end(), "(", ")")
                if j < 0:
                    break
                i = j
                continue
            if c == "[":
                j = _skip_to(p, i + 1, "[", "]")
                if j < 0:
                    break
                mm = _ATTR_TEST_RE.fullmatch(p[i:j])
                if mm:
                    out.append((p[i:j], mm))
                i = j
                continue
            i += 1
    return out


async def _attribute_hint(page, sel) -> str:
    """§4SK (req a60aa2de): the selector tested `data-app="calculator"` on a
    page whose dock items say `data-app="calc"`. The candidates list names
    buttons, links and inputs — the dock items are divs with listeners, so
    it listed the open windows' controls and the model blamed timing, two
    interact turns. The certain fact: this attribute test matches nothing,
    and the values the attribute DOES take. r2: the test itself is asked of
    the page (the 24-value list and a dropped `~=`/`^=` named a matching
    test as the cause); a test that matches is never named."""
    parts = []
    seen = set()
    tried = 0
    for test, m in _attr_tests(sel):
        attr = m.group(1)
        if attr.lower() in seen or attr.lower() in ("id", "class", "style"):
            continue
        seen.add(attr.lower())
        if tried >= _ATTR_HINT_TESTS:
            break
        tried += 1
        try:
            res = await page.evaluate(_ATTR_TEST_JS, [test, attr])
        except Exception:
            continue
        if not isinstance(res, dict) or res.get("hit") or not isinstance(res.get("vals"), list):
            continue
        vals = res["vals"]
        if not vals:
            if not res.get("capped"):           # r3: past the scan cap, absence is not known
                parts.append(f"no element on the page has a {attr} attribute")
        elif any(g is not None for g in m.groups()[1:]):
            shown = ", ".join(str(v) if len(str(v)) <= 60 else str(v)[:60] + "…(cut)" for v in vals)
            parts.append(f"no element matches {test}; {attr} values on the page: "
                         + shown + (", …" if res.get("more") else ""))
        if len(parts) >= 2:
            break
    return " ".join(p + "." for p in parts)

#: §4NW: a cheap signature of what the page shows — the URL plus a hash of
#: the live DOM (inline styles and classes included, so an opened window, a
#: toggled class or a typed digit all change it).
_PAGE_SIG_JS = """() => {
  const h = document.documentElement ? document.documentElement.outerHTML : '';
  let x = 5381;
  for (let i = 0; i < h.length; i++) { x = ((x << 5) + x + h.charCodeAt(i)) | 0; }
  return location.href + '#' + h.length + ':' + x;
}"""

#: §4NW: does the target (or an ancestor) bind a dblclick handler in markup
#: and no click handler? (`addEventListener` handlers are invisible here —
#: the page-changed check covers those.)
_DBLCLICK_ONLY_JS = """(el) => {
  // only where the page signature can see a change: the top document, no
  // shadow root, not a form control (its value/checked are properties)
  if (window !== window.top || el.getRootNode() !== el.ownerDocument) return false;
  if (el.closest('input, textarea, select, option, label, [contenteditable]')) return false;
  const d = (e) => e.tagName.toLowerCase() + (e.id ? '#' + e.id : '')
    + (e.classList && e.classList.length ? '.' + Array.from(e.classList).slice(0, 2).join('.') : '');
  for (let e = el; e && e.getAttribute; e = e.parentElement) {
    if (e.getAttribute('onclick') || typeof e.onclick === 'function') return false;
    if (e.getAttribute('ondblclick') || typeof e.ondblclick === 'function') return e === el ? 'this element' : d(e);
    // a button/link between the target and an ancestor's ondblclick is a
    // control of its own (a close button inside a title bar — review)
    if (e !== el || el.matches('button, a[href]')) {
      if (e.matches('button, a[href], [role=button]')) return false;
    }
  }
  return false;
}"""


#: §4NW (req 92dfdd7d): what is ON TOP at the target's centre — the
#: auto-opened Terminal window covered the Calculator icon, so every forced
#: click landed on the window's title bar. "" when the target itself (or
#: its child/parent) is on top.
_COVERED_BY_JS = """(el) => {
  const r = el.getBoundingClientRect();
  if (!r.width || !r.height) return 'nothing — the element has no size (hidden)';
  const root = el.getRootNode();      // a shadow root has its own hit-test
  const top = (root && root.elementFromPoint ? root : document).elementFromPoint(
    r.left + r.width / 2, r.top + r.height / 2);
  if (!top || el.contains(top) || top.contains(el)) return '';
  // a styled checkbox/switch: the knob over the input is inside its label
  if (el.labels && Array.from(el.labels).some((l) => l.contains(top))) return '';
  const via = top.closest && top.closest('label, a, button');
  if (via && via.contains(el)) return '';
  const d = (e) => e.tagName.toLowerCase() + (e.id ? '#' + e.id : '')
    + (e.classList && e.classList.length ? '.' + Array.from(e.classList).slice(0, 2).join('.') : '');
  let host = top.parentElement;
  while (host && !host.id) host = host.parentElement;
  return d(top) + (host && host !== top ? ' inside ' + d(host) : '');
}"""

#: §4VG (req 9d5bbe77): at the end of an interact on the model's OWN page, the
#: visible controls a user could not click — another element sits on their
#: centre. The live case: a "LOADING…" overlay (z-index 3) left over the
#: app's ▶ Launch button; the sequence only ran `evaluate`, so nothing ever
#: hit-tested the button and the app shipped unusable. A cover that holds
#: controls of its own (another window, a dialog with buttons, a menu) is a
#: layer the user can act on and is not reported; a cover with none (a
#: loading screen, an invisible layer, a backdrop) is.
_COVERED_CONTROLS_JS = """() => {
  const out = [], t0 = performance.now();
  const sel = 'button, [role=button], a[href], input:not([type=hidden]), select, textarea, [onclick]';
  // what is scanned: the controls, and the page's own frames (review r2 m7: an overlay left over an app's
  // iframe — DOOM after Start — is the same bug)
  const scan = sel + ', iframe';
  // page-made ids/classes reach the model: word characters only (review r1 m5)
  const clean = (t) => String(t || '').replace(/[^\\w-]+/g, '').slice(0, 40);
  const d = (e) => e.tagName.toLowerCase() + (e.id ? '#' + clean(e.id) : '')
    + (e.classList && e.classList.length ? '.' + Array.from(e.classList).slice(0, 2).map(clean).join('.') : '');
  const up = (a) => a.parentElement || (a.getRootNode && a.getRootNode().host) || null;
  // drawn and visible: a box, and no ancestor (across shadow roots) hidden or fully transparent (review r1 m4)
  const shown = (e) => {
    if (!e.getClientRects().length) return false;
    for (let a = e; a && a.nodeType === 1; a = up(a)) {
      const cs = getComputedStyle(a);
      if (cs.visibility === 'hidden' || cs.display === 'none' || parseFloat(cs.opacity) === 0) return false;
      // the screen-reader-only idiom: clipped to nothing (review r4)
      if (a === e && ((cs.clip && cs.clip !== 'auto') || /inset\\((50|100)%/.test(cs.clipPath || ''))) return false;
    }
    return true;
  };
  // a SHOWN control anywhere in the subtree, shadow roots included (review r1 M2: a display:none Retry
  // button made the live overlay "actionable"; a web-component dialog's Close button sits in its shadow root)
  // review r4 M4: a control in the cover counts only if the user can use it (a greyed "Cancel" on a stuck
  // splash is not a way out); r4 M1: a frame counts only if it holds something — a blank or empty iframe
  // left over the button is the bug (a cross-origin frame is unknown, so it counts)
  const frameHolds = (f) => {
    try {
      const doc = f.contentDocument;
      return !doc || !!(doc.body && doc.body.querySelector(sel));
    } catch (e) { return true; }
  };
  const usable = (x) => {
    const r = x.getBoundingClientRect();
    if (r.width < 3 || r.height < 3 || x.disabled || !shown(x)) return false;
    if (getComputedStyle(x).pointerEvents === 'none') return false;
    return x.tagName !== 'IFRAME' || frameHolds(x);
  };
  const seen = new Map();          // review r2 M2: one walk per cover, however many controls it covers
  const hasControl = (root) => {
    if (seen.has(root)) return seen.get(root);
    const stack = [root];
    let found = false;
    for (let n = 0; stack.length && n < 5000; n++) {
      const x = stack.pop();
      if (x.nodeType === 1 && x.matches(scan) && usable(x)) { found = true; break; }
      if (x.shadowRoot) stack.push(x.shadowRoot);
      for (const c of (x.children || [])) stack.push(c);
    }
    if (stack.length) found = true;  // review r3 m5: past the cap the answer is unknown — never a report
    seen.set(root, found);
    return found;
  };
  // scrolled out of a scrolling / clipping ancestor: not on screen, not covered (review r1 M1)
  // the clip follows the containing-block chain: a fixed node escapes every ancestor (review r2 m5), an
  // absolute one every static ancestor up to its containing block (review r3 m6)
  const root = document.documentElement;
  const clipped = (el, x, y) => {
    let n = el;
    for (let a = up(el); a && a.nodeType === 1 && a !== root; a = up(a)) {
      const p = getComputedStyle(n).position;
      if (p === 'fixed') return false;
      if (p === 'absolute') {
        while (a && a.nodeType === 1 && a !== root && getComputedStyle(a).position === 'static') a = up(a);
        if (!a || a.nodeType !== 1 || a === root) return false;
      }
      const cs = getComputedStyle(a);
      if (/auto|scroll|hidden|clip/.test(cs.overflowX + ' ' + cs.overflowY)) {
        const r = a.getBoundingClientRect();
        if (x < r.left || x >= r.right || y < r.top || y >= r.bottom) return true;
      }
      n = a;
    }
    return false;
  };
  // a fixed / sticky bar or toast (under a quarter of the viewport tall) hides what scrolls under it: the
  // user scrolls, it is not a stuck layer (review r1 m4)
  // a bar or a toast: EVERY element from the hit one up to its fixed / sticky container is shorter than a
  // quarter of the viewport (review r2 m6: a full-screen overlay in a zero-height portal is not a bar; r3 M1:
  // nor is the small "LOADING…" text inside a full-screen fixed overlay)
  // review r4 M3: a FIXED one sits at an edge of the viewport — a small fixed box in the middle is a spinner
  const band = (n) => {
    for (let a = n; a && a.nodeType === 1; a = up(a)) {
      const r = a.getBoundingClientRect(), cs = getComputedStyle(a), p = cs.position;
      // a click-through layer (a toaster's full-screen container) is no wall, whatever its size (review r4 m6)
      if (r.height >= window.innerHeight / 4 && cs.pointerEvents !== 'none') return false;
      if (p === 'sticky') return true;
      if (p === 'fixed') {
        const m = 96;
        return r.top <= m || r.left <= m || r.bottom >= window.innerHeight - m || r.right >= window.innerWidth - m;
      }
    }
    return false;
  };
  let topModal = null;
  try { topModal = document.querySelector(':modal'); } catch (e) { topModal = null; }
  // no whole-page modal skip (review r3 M2/M3): a dialog with buttons is a cover with a shown control already,
  // and a modal with none — an accessible loading screen — is the bug this looks for
  // newest first: the window just opened (appended last, drawn on top) is what the sequence was testing, and a
  // huge page runs out of the budget below (a hit test costs ~0.5 ms with thousands of positioned elements)
  const clear = [];                // controls the hit test reached: checked again below for a click-through wall
  for (const el of Array.from(document.querySelectorAll(scan)).reverse()) {
    if (out.length >= 5 || performance.now() - t0 > 1500) break;     // review r2 M2: partial rows, never none
    const r = el.getBoundingClientRect();
    if (r.width < 3 || r.height < 3) continue;          // no box, or a 1 px screen-reader-only control
    // cheapest first (review r2 M2): the hit test, then the cover (cached), then the style walks
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    const top = document.elementFromPoint(cx, cy);        // null off-screen; a native modal's backdrop hits it
    if (!top) continue;
    if (el.contains(top)) { if (clear.length < 300) clear.push([el, cx, cy, r]); continue; }
    let cover = top;
    if (top.contains(el)) {
      // review r4 M2: an ANCESTOR answering at a point inside the control's own boxes painted over it — a
      // `::after` loading layer, a control behind its parent (a wrapped inline link's centre is between its
      // boxes, so it is not this)
      if (!Array.from(el.getClientRects()).some((b) => cx >= b.left && cx < b.right && cy >= b.top && cy < b.bottom))
        continue;
    } else {
      if (el.labels && Array.from(el.labels).some((l) => l.contains(top))) continue;
      const via = top.closest && top.closest('label, a, button');
      if (via && via.contains(el)) continue;
      // the cover is the topmost ancestor of the hit element that does not contain the control
      while (cover.parentElement && !cover.parentElement.contains(el)) cover = cover.parentElement;
      // (a modal dialog is small and fixed, never a bar)
      if (hasControl(cover) || (!(topModal && topModal.contains(top)) && band(top))) continue;
    }
    const cs = getComputedStyle(el);
    if (cs.pointerEvents === 'none' || el.disabled || !shown(el)) continue;
    if (clipped(el, cx, cy)) continue;
    const text = String(el.innerText || el.value || el.getAttribute('aria-label') || el.title || '')
      .replace(/\\s+/g, ' ').trim().slice(0, 40);              // one line (the host prints it with repr)
    out.push({control: d(el), text, cover: d(top) + (cover !== top ? ' inside ' + d(cover) : '')});
  }
  // review r5 M1 — the live DOOM app's "fix": an opaque loading layer with pointer-events:none. Clicks pass
  // through to the button, so every hit test (Playwright's actionability check too) says it is fine, yet the
  // user sees only the loading screen. Hit-test the reached controls again in PAINT order (every element
  // answering), and report those an opaque layer is drawn over. The sheet goes in and out inside this one
  // synchronous call: no frame is painted with it, and an adopted sheet is invisible to MutationObservers.
  // the alpha of every colour in a computed value (rgb()/rgba() legacy commas, any modern `/ a` form: oklch, lab…)
  const alphas = (v) => Array.from(String(v || '').matchAll(/(?:rgba?|hsla?|oklch|oklab|lab|lch|color)\\(([^()]*)\\)/g),
    (m) => {
      const args = m[1], slash = args.split('/');
      const raw = slash.length > 1 ? slash[1] : (args.split(',').length > 3 ? args.split(',')[3] : '1');
      if (/^\\s*none\\s*$/.test(raw)) return 0;              // a missing alpha is 0 (review r7 n7)
      const n = parseFloat(raw);
      return isNaN(n) ? 1 : (/%/.test(raw) ? n / 100 : n);
    });
  // the top-level comma-separated layers of a computed value
  const layers = (v) => {
    const out = [];
    let depth = 0, cur = '';
    for (const ch of String(v || '')) {
      if (ch === '(') depth++;
      if (ch === ')') depth--;
      if (ch === ',' && depth === 0) { out.push(cur.trim()); cur = ''; } else cur += ch;
    }
    if (cur.trim()) out.push(cur.trim());
    return out;
  };
  // painted solid: an opaque colour, or ONE gradient layer that fills the box with every stop opaque (review r6
  // M2: a fade, a vignette, scanlines are see-through; r7 M1: an image cannot be judged — a grain texture, a
  // watermark, a spinner gif on a clear layer — so no url() counts; r7 m3: a vignette over a solid gradient)
  const solid = (cs) => {
    const bg = alphas(cs.backgroundColor);
    if (bg.length && bg[0] >= 0.9) return true;
    const sizes = layers(cs.backgroundSize);
    return layers(cs.backgroundImage).some((im, i) => {
      if (!/gradient\\(/.test(im) || /url\\(/.test(im)) return false;
      const size = (sizes[i % Math.max(1, sizes.length)] || 'auto').trim();
      if (!/^(auto|auto auto|cover|100% 100%|100%)$/.test(size)) return false;
      const st = alphas(im);
      return st.length > 0 && st.every((x) => x >= 0.9);
    });
  };
  const opaque = (h, el, r) => {
    for (let a = h; a && a.nodeType === 1 && !a.contains(el); a = up(a)) {
      const cs = getComputedStyle(a);
      if (!shown(a) || parseFloat(cs.opacity) < 0.9) return null;
      const b = a.getBoundingClientRect();
      if (solid(cs) && b.left <= r.left + 1 && b.top <= r.top + 1
          && b.right >= r.right - 1 && b.bottom >= r.bottom - 1) return a;
    }
    return null;
  };
  if (clear.length && out.length < 5 && performance.now() - t0 < 1500) {
    let hits = [];
    try {
      const sheet = new CSSStyleSheet();
      sheet.replaceSync('*, *::before, *::after { pointer-events: auto !important; }');
      const before = Array.from(document.adoptedStyleSheets);   // a COPY: the property is a live array
      try {
        document.adoptedStyleSheets = [...before, sheet];
        hits = clear.map(([el, cx, cy]) => document.elementFromPoint(cx, cy));
      } finally { document.adoptedStyleSheets = before; }
    } catch (e) { hits = []; }
    for (let i = 0; i < hits.length && out.length < 5; i++) {
      const [el, cx, cy, r] = clear[i], h = hits[i];
      if (!h || el.contains(h) || h.contains(el)) continue;
      const wall = opaque(h, el, r);
      if (!wall) continue;
      let cover = wall;
      while (cover.parentElement && !cover.parentElement.contains(el)) cover = cover.parentElement;
      // review r6 M1: an opaque wall a quarter of the viewport or taller is no bar, whatever it lets through
      if (hasControl(cover) || (wall.getBoundingClientRect().height < window.innerHeight / 4 && band(h))) continue;
      const cs = getComputedStyle(el);
      if (cs.pointerEvents === 'none' || el.disabled || !shown(el) || clipped(el, cx, cy)) continue;
      const text = String(el.innerText || el.value || el.getAttribute('aria-label') || el.title || '')
        .replace(/\\s+/g, ' ').trim().slice(0, 40);
      out.push({control: d(el), text, cover: d(wall) + (cover !== wall ? ' inside ' + d(cover) : ''), hidden: true});
    }
  }
  return out;
}"""
#: a frame element drawn in its parent: no ancestor (in the parent document) hidden or fully transparent
_FRAME_SHOWN_JS = """(e) => {
  if (!e.getClientRects().length) return false;
  for (let a = e; a && a.nodeType === 1; a = a.parentElement) {
    const cs = getComputedStyle(a);
    if (cs.visibility === 'hidden' || cs.display === 'none' || parseFloat(cs.opacity) === 0) return false;
  }
  return true;
}"""
#: pages the scan runs on: the model's own work, never a public site
_OWN_PAGE_RE = re.compile(r"^(?:file:|https?://(?:127\.0\.0\.1|localhost|\[::1\])(?:[:/]|$))", re.I)
#: a frame of the model's own page (review r1 m3: a webOS app window is often an iframe)
_OWN_FRAME_RE = re.compile(r"^about:(?:srcdoc|blank)$", re.I)


async def _covered_controls(page):
    """§4VG: [] unless the page is the model's own and a visible control is covered — in the page and in its
    own frames (`srcdoc` / same-origin), each row of a frame prefixed with ``iframe > ``."""
    try:
        if not _OWN_PAGE_RE.match(page.url or ""):
            return []
        out = []
        for fr in list(page.frames)[:12]:
            main = fr == page.main_frame
            if not main and not (_OWN_PAGE_RE.match(fr.url or "") or _OWN_FRAME_RE.match(fr.url or "")):
                continue
            if not main:                         # review r2 m7: a frame its parent hides shows the user nothing
                try:
                    fe = await fr.frame_element()
                    if not await asyncio.wait_for(fe.evaluate(_FRAME_SHOWN_JS), timeout=2.0):
                        continue
                except Exception:  # noqa: BLE001
                    continue
            try:
                got = await asyncio.wait_for(fr.evaluate(_COVERED_CONTROLS_JS), timeout=3.0)
            except Exception:  # noqa: BLE001 — a frame that went away, or a slow one
                continue
            for g in got or []:
                if isinstance(g, dict):
                    out.append(g if main else dict(g, control="iframe > " + str(g.get("control"))))
            if len(out) >= 5:
                break
        return out[:5]
    except Exception:  # noqa: BLE001 — a probe never fails the interact
        return []


def _write_replacing(out_path: str, data: bytes) -> None:
    """Write ``data`` to a temp name next to ``out_path`` and rename it over
    the target. §4NW: re-writing a PNG on the macOS bind mount a few seconds
    after it was created failed EAGAIN (BlockingIOError) — the host still
    holds the fresh file; a rename never opens or truncates it. A short
    retry covers a rename that hits the same window."""
    import errno
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)   # page.screenshot(path=) did
    _d, _b = os.path.split(out_path)
    tmp = os.path.join(_d, f".{_b}.{os.getpid()}.tmp")    # hidden: a killed runner leaves no visible file
    for attempt in range(4):
        try:
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, out_path)
            return
        except OSError as e:
            if e.errno not in (errno.EAGAIN, errno.EBUSY) or attempt == 3:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            time.sleep(0.5)


def _screenshot_type(out_path: str) -> str:
    """The type `page.screenshot(path=…)` inferred from the extension — the
    bytes form does not infer it (review: a `.jpg` became PNG bytes)."""
    ext = os.path.splitext(out_path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        return "jpeg"
    if ext in (".png", ""):
        return "png"
    raise ValueError(f"screenshot out_path must end in .png, .jpg or .jpeg (got {ext!r})")


async def _save_screenshot(page, out_path: str, full_page: bool) -> None:
    data = await page.screenshot(full_page=full_page, type=_screenshot_type(out_path))
    await asyncio.to_thread(_write_replacing, out_path, data)


async def _page_sig(page):
    try:
        return await page.evaluate(_PAGE_SIG_JS)
    except Exception:  # noqa: BLE001 — a navigation mid-read: no signature
        return None


async def _covered_note(page, sel, action):
    """§4NW: "" unless another element is on top of the target's centre —
    then where a FORCED click really went (a forced click on a covered icon
    lands on the cover: the Terminal's title bar). Only for `force`: a plain
    click does its own hit-test and either lands or fails (review: a sticky
    header or a fading overlay read as "covered" on clicks that landed)."""
    try:
        covered = await page.eval_on_selector(sel, _COVERED_BY_JS)
    except Exception:  # noqa: BLE001
        return ""
    if not covered:
        return ""
    return (f"the target is COVERED by {covered} — the {action} landed on THAT, not on "
            f"{sel!r}. Close or move what covers it first (e.g. its close button), or "
            "reach the target another way (a menu). `force` does not help: it clicks the "
            "same covered point.")


async def _dblclick_only(page, sel) -> str:
    """The element (it or an ancestor) whose ondblclick handler the target
    reaches with no click handler on the way — "" when none."""
    try:
        r = await page.eval_on_selector(sel, _DBLCLICK_ONLY_JS)
    except Exception:  # noqa: BLE001
        return ""
    if r is True:
        return "this element"
    return str(r) if isinstance(r, str) and r else ""


async def _dblclick_only_effect(page, sel, before, owner: str = ""):
    """§4NW (req 92dfdd7d): a `click` on a target whose markup reaches ONLY
    an ondblclick handler, after which the page did not change — the open
    handler never ran. Narrow on purpose (review: a generic "nothing
    changed" check fired on value/checkbox/canvas/iframe/shadow-DOM and
    slow-network clicks that worked). "" otherwise."""
    if before is None:
        return ""
    for wait in (0.15, 0.6):           # a handler may render a beat later
        await asyncio.sleep(wait)
        after = await _page_sig(page)
        if after is None or after != before:
            return ""                  # the page changed: see _dblclick_hint
    return (f"{_dbl_owner_phrase(owner)} reacts only to a DOUBLE-click (ondblclick) and this click "
            f"changed nothing — use {{\"action\":\"dblclick\",\"selector\":\"{sel}\"}}. A screenshot "
            "now shows the page as it was before the click.")


def _dbl_owner_phrase(owner: str) -> str:
    o = str(owner or "")
    return "this element" if o in ("", "this element") else f"the element around it ({o})"


def _dblclick_hint(sel, owner: str = "") -> str:
    """§4NV verify (req 1c343374 11:01): the page was still animating (a boot
    screen fading out), so it "changed" and the missed open went unsaid. The
    certain fact is said anyway — as a note, not a miss: a single click
    never runs an ondblclick handler, whatever else changed."""
    return (f"{_dbl_owner_phrase(owner)} has a DOUBLE-click handler (ondblclick); a single click does "
            f"not run it. If this click already did what you wanted, ignore this; otherwise use "
            f"{{\"action\":\"dblclick\",\"selector\":\"{sel}\"}}.")


async def _require_selector(page, sel, timeout_ms):
    """§4LN: fail FAST when a selector is not on the page, naming what IS —
    interact's click/fill waited Playwright's full 30 s per action (live
    probe: three clicks on a guessed '#add-btn' burned 90 s; the page's
    button was '#add'). state='attached', so a present-but-animating
    element still goes on to the action's own actionability wait."""
    # The FULL action timeout (an element can appear late over Tor — review:
    # the 8 s probe failed clicks Playwright's 30 s wait would have made);
    # a selector this sequence already found missing fails at once, so a
    # guessed selector costs one wait, not one per action (live: 3 × 30 s).
    probe_ms = 0 if sel in _MISSING_SELECTORS else max(500, int(timeout_ms))
    try:
        await page.wait_for_selector(sel, state="attached", timeout=probe_ms or 1)
        return
    except Exception as e:
        # only a TIMEOUT means "not on the page"; anything else (an invalid
        # selector, a page shape without the API) is left to the action
        # itself, which reports its own error
        if "Timeout" not in type(e).__name__:
            return
    try:
        cands = await page.evaluate(_CANDIDATES_JS)
    except Exception:
        cands = []
    _attr_hint = await _attribute_hint(page, sel)
    _MISSING_SELECTORS.add(sel)
    listed = "; ".join(cands) if cands else "none found"
    raise ValueError(
        f"selector {sel!r} did not match any element within {probe_ms}ms. "
        + (_attr_hint + " " if _attr_hint else "")
        + f"Clickable elements on this page: {listed}. Use one of those "
        f"selectors (or read the page with extract_text first) — do not guess.")


async def op_click(op):
    selector = op.get("selector")
    if not selector:
        raise ValueError("click requires 'selector'")
    url, used_fallback = _resolve_url_or_error(op, "click")
    wait_until = op.get("wait_until", "load")
    result = {}

    async def run(page):
        status = start_status = await _goto(page, url, wait_until, op["timeout_ms"])        # §4PC: a 403 read as OK
        # FAIL-FAST SELECTOR PROBE (2026-07-14). Every atomic op runs in a
        # fresh context and re-navigates, so DOM created by a PREVIOUS click
        # (an opened window/menu/dialog) does not exist on this freshly
        # loaded page — page.click would then burn the FULL timeout waiting
        # for a selector that can never appear (observed live: two 30s click
        # timeouts on '.wp-option', which only exists after clicking the
        # Wallpapers icon, ate the turn's verification budget and tripped
        # the no-progress loop breaker — twice in one evening). Probe
        # existence with a short bounded wait; when absent, fail fast and
        # NAME the escape (op='interact' keeps one context alive across
        # steps). state='attached' not 'visible' so a present-but-animating
        # element still proceeds to page.click's own actionability wait.
        probe_ms = min(8000, int(op["timeout_ms"]))
        try:
            await page.wait_for_selector(selector, state="attached",
                                         timeout=probe_ms)
        except Exception:
            raise RuntimeError(
                f"selector {selector!r} not found within {probe_ms}ms on the "
                f"freshly-loaded page. Each atomic browser op reloads the "
                f"page in a fresh context, so elements created by a PREVIOUS "
                f"click (an opened window, menu or dialog) no longer exist. "
                f"Run the whole flow in ONE context with op='interact', e.g. "
                f"actions=[{{\"action\":\"click\",\"selector\":\"<the "
                f"opener>\"}}, {{\"action\":\"click\",\"selector\":"
                f"\"{selector}\"}}]."
            )
        # Attached ≠ actionable: an element can be IN the DOM yet hidden
        # until its opener is clicked (start-menu items, dropdown rows) —
        # the probe above passes, then an unbounded page.click waits the
        # FULL default 30s for visibility and dies with a raw
        # TimeoutError that carries no escape hint (req 43, 2026-07-17:
        # '.start-menu-item:nth-child(1)' on a freshly-loaded page whose
        # menu was closed). Bound the actionability wait like the probe
        # and NAME the op='interact' escape on timeout.
        trouble = ""
        try:
            if _WATCH is not None:
                await _WATCH.loaded(page)
            await _mouse(page, selector, 0, "click", {}, int(op["timeout_ms"]), probe_ms)
        except Exception as _ce:
            if _was_done(0):
                trouble = _flat(_ce)
            # Type-name check ONLY (playwright raises TimeoutError): a
            # message-content check matched unrelated errors that merely
            # mention the word (e.g. a TypeError about the timeout kwarg).
            elif "Timeout" not in type(_ce).__name__:
                raise
            else:
                raise RuntimeError(
                    f"selector {selector!r} is in the DOM but never became "
                    f"clickable within {probe_ms}ms — it is likely HIDDEN until "
                    f"an opener (menu/dialog/dropdown) is clicked first, and "
                    f"this atomic op reloaded the page so that opened state is "
                    f"gone. Run the whole flow in ONE context with "
                    f"op='interact', e.g. actions=[{{\"action\":\"click\","
                    f"\"selector\":\"<the opener>\"}}, {{\"action\":\"click\","
                    f"\"selector\":\"{selector}\"}}]."
                )
        # §5BD: the click IS done. What it set off (a page, a tab, a question, a file) and the page now: whatever
        # goes wrong from here on is told beside it, never in its place.
        result.update(url=page.url, title="", used_last_url=used_fallback, status=status, start_status=start_status)
        for _ in range(2):
            try:
                if _WATCH is not None:
                    page = await _WATCH.finish()
                    result["status"] = _WATCH.status(page, status)
                result["url"] = page.url
                if _WATCH is not None and _WATCH.waiting is not None:
                    break                       # the browser shows nothing of a page it is leaving
                _write_last_url(op["profile_dir"], page.url)
                result["title"] = await asyncio.wait_for(page.title(), timeout=3.0)
                # Post-click page text, same rationale as navigate — the state after a
                # click is usually what the model wants to read next.
                nav_text_chars = int(op.get("nav_text_chars", 8 * 1024))
                if nav_text_chars > 0:
                    text, truncated, full_len = await _body_excerpt(page, nav_text_chars)
                    result["length"], result["truncated"] = full_len, truncated     # 0 too: "no text" is said
                    if text:
                        result["text"] = text
                    frames = await _frames_unread(page)
                    if frames:
                        result["unread_frames"] = frames
                break
            except Exception as e:  # noqa: BLE001 — a tab that closed itself meanwhile: once more, on the one before
                if not page.is_closed():
                    trouble = trouble or _flat(f"{type(e).__name__}: {e}")
                    break
        if trouble:
            result["unfinished"] = trouble
        if _WATCH is not None and _WATCH.events(0):
            result["events"] = _WATCH.events(0)
        return result

    def done_but_late(page, budget_ms):
        """The call's time ran out after the click: that it was done is the news."""
        if not _was_done(0):
            return None
        result.setdefault("url", _WATCH.page.url)
        result.update(unfinished=f"the time of the call ({budget_ms} ms) ran out", events=_WATCH.events(0))
        return result

    return await _with_context(op["profile_dir"], op.get("proxy"), op["timeout_ms"], run,
                               on_timeout=done_but_late, wait_until=wait_until,
                               download_max=op.get("download_max_bytes"))


async def op_screenshot(op):
    out_path = op.get("out_path")
    if not out_path:
        raise ValueError("screenshot requires 'out_path'")
    full_page = bool(op.get("full_page", True))
    url, used_fallback = _resolve_url_or_error(op, "screenshot")
    wait_until = op.get("wait_until", "load")

    settle_ms = int(op.get("settle_ms") or 0)
    click_center = bool(op.get("click_center"))

    async def run(page):
        status = await _goto(page, url, wait_until, op["timeout_ms"])   # §4HH: the document's status
        # Interaction-gated content (e.g. a pointer-lock WebGL game that only
        # starts rendering after a click, or a scene that needs a beat to
        # paint) is invisible to a bare goto→shoot. settle_ms waits for the
        # first frames; click_center clicks the viewport centre to focus/lock
        # a canvas before capturing what a USER would actually see.
        if settle_ms > 0:
            await page.wait_for_timeout(settle_ms)
        if click_center:
            try:
                vp = page.viewport_size or {"width": 1280, "height": 720}
                with _acting(0, "click"):
                    await page.mouse.click(vp["width"] // 2, vp["height"] // 2)
                await page.wait_for_timeout(int(op.get("post_click_ms") or 800))
            except Exception:
                pass
            if _WATCH is not None:
                page = await _WATCH.settle()
                status = _WATCH.status(page, status)
        await _save_screenshot(page, out_path, full_page)
        final_url = page.url
        _write_last_url(op["profile_dir"], final_url)
        result = {"path": out_path, "url": final_url, "status": status,
                  "used_last_url": used_fallback}
        if _WATCH is not None and _WATCH.events(0):
            result["events"] = _WATCH.events(0)
        try:
            result["title"] = await page.title()
        except Exception:
            pass
        # How much TEXT was on the page at capture time. The pixel-side
        # render check cannot tell a rendered page from page chrome on a
        # gradient (measured: a Telegram share overlay and a correctly
        # rendered desktop UI sit on opposite sides of every pixel
        # statistic), so carry the one cheap number that separates them
        # for a text page: an almost-empty DOM means nothing had loaded.
        # Reported as a NUMBER, never as a verdict — a canvas game or a
        # chart legitimately renders with no text at all.
        try:
            _, _, _dom_len = await _body_excerpt(page, 1)
            result["dom_text_chars"] = int(_dom_len)
        except Exception:
            pass
        # Reflect the state AT capture time: if a start/play control is still
        # visible the screenshot shows the menu, not the running app (and
        # click_center, if used, failed to dismiss it).
        probe = await _probe_pre_interaction(page)
        if probe.get("pre_interaction"):
            result["pre_interaction"] = probe
        return result

    return await _with_context(op["profile_dir"], op.get("proxy"), op["timeout_ms"], run,
                               wait_until=wait_until, download_max=op.get("download_max_bytes"))


async def op_close(op):
    """Nuke the persistent profile so the next session starts fresh.

    Every other op closes its context cleanly on exit, so there's no
    long-lived browser process to kill — the only cross-call state is
    the profile directory (which contains both the Chromium user-data
    and the .last_url sidecar). rmtree clears both in one shot.
    """
    profile_dir = op["profile_dir"]
    if os.path.isdir(profile_dir):
        shutil.rmtree(profile_dir, ignore_errors=True)
    # §4LN: report what happened — rmtree(ignore_errors) can leave files
    return {"closed": not os.path.exists(profile_dir), "profile_dir": profile_dir}


async def op_interact(op):
    """Run a list of sub-actions inside a single Chromium context.

    The atomic ops (navigate/click/extract_text/...) each launch a
    fresh persistent context and re-navigate via the sidecar — great
    for simple scrape/interact, but it wipes any transient DOM
    mutations between ops. For multi-step SPA flows (open window →
    click button → read result) the mutations need to survive, so
    this op runs everything in ONE context and returns the per-action
    results.

    Each action is a dict with an "action" field and action-specific
    params:
      {"action": "goto", "url": "..."}   # waits like `navigate`
      {"action": "click", "selector": "..."}
      {"action": "dblclick", "selector": "..."}  # required for
          # ondblclick-bound UIs (desktop-icon launchers etc.)
      {"action": "extract_text", "selector": "...", "max_chars": N}
      {"action": "fill", "selector": "...", "text": "..."}
      {"action": "wait_for_selector", "selector": "...", "timeout_ms": N}
      {"action": "screenshot", "out_path": "..."}
      {"action": "sleep", "ms": N}
      {"action": "evaluate", "js": "...", "max_chars": N}
      {"action": "press", "key": "Enter", "selector": "..."}   # no selector: where the focus is
      {"action": "select", "selector": "...", "value": "..."}  # the option's value or its text
      {"action": "upload", "selector": "...", "path": "/workspace/..."}

    A step with ``frame`` (an iframe's CSS selector, name or part of its URL)
    works inside that iframe. ``dialog: "dismiss"`` answers no to a question
    the step sets off, ``prompt_text`` answers a prompt() (§5BD; see _Watch).

    ``evaluate`` runs a JS expression (or arrow function) in the page and
    returns its JSON-serialised value. This is the ground-truth probe for
    app STATE the agent itself built — reading `ball.x` beats judging a
    screenshot of a moving ball (the 2026-07-31 pinball session burned
    five ~30s vision round-trips on a question one evaluate answers
    exactly). Runs in the page context, same trust domain as click/fill;
    JS-initiated fetches still pass through the context's SSRF route
    guard.

    Failures are reported per-action: a click that times out doesn't
    abort the whole sequence by default (``stop_on_error=False``),
    so the caller sees "step 3 failed; steps 4-6 ran anyway". Set
    ``stop_on_error`` true in the op dict to short-circuit instead.

    **Navigation failures are ALWAYS fatal**, regardless of
    ``stop_on_error``. If ``page.goto(...)`` raises (ERR_FILE_NOT_FOUND,
    connection refused, DNS failure, …), every subsequent click/fill/
    extract_text would be operating on Chromium's error page and would
    just time out one by one. This used to cause multi-hour hangs: a
    54-action sequence whose first goto 404'd ran clicks that each
    waited the full per-action timeout (120 s) trying to find elements
    that don't exist on the error page — 54 × 120 s ≈ 108 min. The
    rule now is: a failed goto aborts the sequence immediately with
    the original error surfaced clearly. Actions AFTER a successful
    goto still honour the per-action ``stop_on_error`` contract.
    """
    actions = op.get("actions")
    if not isinstance(actions, list) or not actions:
        raise ValueError("interact requires a non-empty 'actions' list")
    stop_on_error = bool(op.get("stop_on_error", False))

    # Initial navigation: use explicit url → sidecar → error, same
    # semantics as every other op. If the first action is "goto", it
    # takes over; otherwise we navigate to the resolved URL first so
    # subsequent actions have a real DOM to work on.
    first_is_goto = (
        isinstance(actions[0], dict) and actions[0].get("action") == "goto"
    )
    if first_is_goto:
        initial_url = None
        used_fallback = False
    else:
        initial_url, used_fallback = _resolve_url_or_error(op, "interact")
    initial_wait_until = op.get("wait_until", "load")

    results = []
    # §4RX: the step in flight, so a budget overrun keeps what already ran
    progress = {"idx": None, "name": None, "initial_goto": None}

    async def run(page):
        initial_goto = None
        # Implicit initial navigation (when the first action is NOT a
        # `goto`). Same rule as explicit goto: if it fails, the whole
        # sequence is un-salvageable — abort with a single clear
        # error rather than running dozens of actions against an
        # error page.
        if initial_url is not None:
            _write_last_url(op["profile_dir"], initial_url)       # §4LN: the page asked for
            try:
                _istatus, _came = await _goto_or_file(page, initial_url, initial_wait_until, op["timeout_ms"], -1)
                if _came:
                    results.append({"index": -1, "action": "goto", "ok": True, "url": initial_url, "title": _A_FILE,
                                    "events": _came})
                _write_last_url(op["profile_dir"], page.url)
                # §4PC: the implicit goto used to discard its response, so a
                # 403 challenge page read as STATUS: OK through `interact`
                try:
                    _ititle = await asyncio.wait_for(page.title(), timeout=3.0)
                except Exception:
                    _ititle = ""
                initial_goto = {"status": _istatus, "url": page.url, "title": _ititle}
                progress["initial_goto"] = initial_goto
            except Exception as e:
                return {
                    "actions": [{
                        "index": -1, "action": "goto", "ok": False,
                        "error": f"initial navigation failed ({type(e).__name__}): {e}",
                        "url": initial_url,
                    }],
                    "aborted": True,
                    "abort_reason": "initial_goto_failed",
                    "final_url": initial_url,
                    "final_title": "",
                    "used_last_url": used_fallback,
                }

        for idx, step in enumerate(actions):
            progress["idx"], progress["name"] = idx, (step.get("action") if isinstance(step, dict) else None)
            if not isinstance(step, dict):
                results.append({
                    "index": idx, "action": None, "ok": False,
                    "error": f"action at index {idx} must be a dict, got {type(step).__name__}",
                })
                if stop_on_error:
                    break
                continue
            name = step.get("action")
            try:
                if _WATCH is not None:          # §5BD: what the step before set off comes first (a page, a tab)
                    page = await _WATCH.before(name, step)
                root = (await _in_frame(page, step["frame"], op["timeout_ms"])
                        if step.get("frame") and name in _FRAME_STEPS else page)
                if name == "goto":
                    url = step.get("url")
                    if not url:
                        raise ValueError("goto requires 'url'")
                    wu = step.get("wait_until") or initial_wait_until     # §5BD: the milestone `navigate` uses
                    _write_last_url(op["profile_dir"], url)        # §4LN: the page asked for
                    try:
                        _gstatus, _came = await _goto_or_file(page, url, wu, op["timeout_ms"], idx)
                    except Exception as nav_exc:
                        # A failed navigation is terminal for the whole
                        # sequence — see the docstring above. Record
                        # the failure and break out of the loop REGARDLESS
                        # of stop_on_error. The final snapshot at the
                        # end of `run` still fires so the caller gets
                        # a consistent shape.
                        results.append({
                            "index": idx, "action": "goto", "ok": False,
                            "error": f"{type(nav_exc).__name__}: {nav_exc}",
                            "url": url,
                            "aborted_sequence": True,
                        })
                        break
                    if _came:
                        results.append({"index": idx, "action": "goto", "ok": True, "url": url, "title": _A_FILE,
                                        "events": _came})
                        continue
                    _write_last_url(op["profile_dir"], page.url)
                    # §4LN: the document status, so the host can tell a 403 /
                    # challenge page from the page itself (interact had no
                    # blocked check — the route the blocked hint recommends)
                    results.append({
                        "index": idx, "action": "goto", "ok": True,
                        "url": page.url, "title": await page.title(),
                        "status": _gstatus,
                    })
                elif name == "click":
                    sel = step.get("selector")
                    if not sel:
                        raise ValueError("click requires 'selector'")
                    # Optional pre-click guard: wait for an overlay
                    # selector to leave the page before issuing the
                    # click. The 2026-04-26 webOS session lost ~70 min
                    # to a sequence like:
                    #   click(#unlock-btn)   → JS hides #lock-screen
                    #   click(#start-btn)   → blocked: #lock-screen
                    #                         still intercepts events
                    # Playwright's bare ``click`` auto-waits for the
                    # TARGET to be actionable but doesn't know about
                    # an unrelated overlay. ``wait_for_hidden`` lets
                    # the LLM express "make sure this thing is gone
                    # before I click my real target" without inserting
                    # a separate sleep+wait_for_selector pair (which
                    # also works, but is two extra actions).
                    wait_for_hidden = step.get("wait_for_hidden")
                    if wait_for_hidden:
                        try:
                            await root.wait_for_selector(
                                wait_for_hidden,
                                state="hidden",
                                timeout=int(step.get(
                                    "wait_for_hidden_ms",
                                    min(5000, op["timeout_ms"])
                                )),
                            )
                        except Exception as wait_exc:
                            # The overlay may already be gone (best
                            # case) — but if it didn't disappear in
                            # time, surface that as the click failure
                            # rather than letting the click itself
                            # report a generic "intercepts pointer
                            # events" error. The LLM gets a clearer
                            # signal: "the thing you said was blocking
                            # you didn't actually go away".
                            raise RuntimeError(
                                f"wait_for_hidden({wait_for_hidden!r}) "
                                f"timed out before click({sel!r}): "
                                f"{type(wait_exc).__name__}: {wait_exc}"
                            )
                    # ``force=True`` skips Playwright's actionability
                    # check (visibility, stability, hit-test). Use case:
                    # a CSS transition that Playwright deems "not
                    # stable" but whose target is still the right
                    # element — explicit LLM-driven escape hatch.
                    await _require_selector(root, sel, op["timeout_ms"])
                    _cover = (await _covered_note(root, sel, "click")
                              if step.get("force") else "")
                    _dbl = (not _cover) and await _dblclick_only(root, sel)
                    _before = await _page_sig(root) if _dbl else None
                    await _mouse(root, sel, idx, name, step, op["timeout_ms"])
                    _r = {"index": idx, "action": "click", "ok": True, "selector": sel}
                    _note = _cover or (await _dblclick_only_effect(root, sel, _before, _dbl) if _dbl else "")
                    if _note:
                        _r["no_effect"] = _note
                    elif _dbl:
                        _r["hint"] = _dblclick_hint(sel, _dbl)
                    results.append(_r)
                elif name == "dblclick":
                    # Double-click — required for "desktop-icon" UIs that
                    # bind their open/launch handler to `ondblclick` (the
                    # common pattern in OS-style web apps). Without this
                    # action type the LLM has to choose between (a)
                    # emitting `click` and watching nothing happen, or
                    # (b) dispatching synthetic events via evaluate(),
                    # which doesn't trigger native handlers reliably.
                    # Playwright's `page.dblclick` fires a proper
                    # mousedown-mouseup-mousedown-mouseup sequence that
                    # cross-browser dblclick listeners actually receive.
                    sel = step.get("selector")
                    if not sel:
                        raise ValueError("dblclick requires 'selector'")
                    wait_for_hidden = step.get("wait_for_hidden")
                    if wait_for_hidden:
                        try:
                            await root.wait_for_selector(
                                wait_for_hidden,
                                state="hidden",
                                timeout=int(step.get(
                                    "wait_for_hidden_ms",
                                    min(5000, op["timeout_ms"])
                                )),
                            )
                        except Exception as wait_exc:
                            raise RuntimeError(
                                f"wait_for_hidden({wait_for_hidden!r}) "
                                f"timed out before dblclick({sel!r}): "
                                f"{type(wait_exc).__name__}: {wait_exc}"
                            )
                    await _require_selector(root, sel, op["timeout_ms"])
                    _cover = (await _covered_note(root, sel, "dblclick")
                              if step.get("force") else "")
                    await _mouse(root, sel, idx, name, step, op["timeout_ms"])
                    _r = {"index": idx, "action": "dblclick", "ok": True, "selector": sel}
                    _note = _cover
                    if _note:
                        _r["no_effect"] = _note
                    results.append(_r)
                elif name == "extract_text":
                    sel = step.get("selector")
                    max_chars = int(step.get("max_chars", 64 * 1024))
                    if sel:
                        el = await root.query_selector(sel)
                        if not el:
                            raise ValueError(
                                f"selector {sel!r} did not match any element"
                            )
                        text = (await el.inner_text()).strip()
                    else:
                        _w = _WATCH.waiting if _WATCH is not None else None       # it was waited for already
                        try:
                            text = await asyncio.wait_for(
                                root.evaluate("() => document.body ? document.body.innerText : ''"),
                                min(op["timeout_ms"] / 1000.0, 3.0 if _w else 1e9))
                        except asyncio.TimeoutError:
                            raise RuntimeError("timed out: the page could not be read" + (
                                f" while the browser still waits for {_w['url']}" if _w else ""))
                    full_len = len(text)  # capture BEFORE truncating
                    truncated = False
                    if len(text) > max_chars:
                        text = text[:max_chars]
                        truncated = True
                    results.append({
                        "index": idx, "action": "extract_text", "ok": True,
                        "selector": sel, "text": text,
                        # True length, not the capped length (see extract_text above).
                        "length": full_len, "truncated": truncated,
                        **({"unread_frames": _uf} if not sel and root is page
                           and (_uf := await _frames_unread(page)) else {}),
                    })
                elif name == "fill":
                    sel = step.get("selector")
                    text = step.get("text", "")
                    if not sel:
                        raise ValueError("fill requires 'selector'")
                    wait_for_hidden = step.get("wait_for_hidden")
                    if wait_for_hidden:
                        try:
                            await root.wait_for_selector(
                                wait_for_hidden,
                                state="hidden",
                                timeout=int(step.get(
                                    "wait_for_hidden_ms",
                                    min(5000, op["timeout_ms"])
                                )),
                            )
                        except Exception as wait_exc:
                            raise RuntimeError(
                                f"wait_for_hidden({wait_for_hidden!r}) "
                                f"timed out before fill({sel!r}): "
                                f"{type(wait_exc).__name__}: {wait_exc}"
                            )
                    await _require_selector(root, sel, op["timeout_ms"])
                    await _ready(root, sel, "editable", op["timeout_ms"])
                    with _acting(idx, name, step):
                        await root.fill(sel, text)
                    results.append({
                        "index": idx, "action": "fill", "ok": True,
                        "selector": sel, "length": len(text),
                    })
                elif name == "wait_for_selector":
                    sel = step.get("selector")
                    timeout_ms = int(step.get("timeout_ms", op["timeout_ms"]))
                    # ``state`` controls what we're waiting FOR. The
                    # default ("visible") matches Playwright's own
                    # default. Crucially, "hidden" / "detached" let the
                    # LLM wait on something to GO AWAY — this is the
                    # missing primitive that turned the 2026-04-26
                    # webOS session into a 70-min loop: the LLM kept
                    # clicking #unlock-btn and immediately #start-btn
                    # without any way to say "wait for the lock screen
                    # to actually finish disappearing first." Bare
                    # wait_for_selector(sel) with no state arg waits
                    # for the selector to APPEAR — useless for an
                    # element that's already in the DOM and just needs
                    # to fade out. Valid values mirror Playwright:
                    # attached, detached, visible, hidden.
                    state = step.get("state", "visible")
                    if state not in ("attached", "detached", "visible", "hidden"):
                        raise ValueError(
                            f"wait_for_selector got invalid state {state!r}; "
                            "valid: attached, detached, visible, hidden"
                        )
                    if not sel:
                        raise ValueError("wait_for_selector requires 'selector'")
                    await root.wait_for_selector(sel, state=state, timeout=timeout_ms)
                    results.append({
                        "index": idx, "action": "wait_for_selector", "ok": True,
                        "selector": sel, "state": state,
                    })
                elif name == "screenshot":
                    out_path = step.get("out_path")
                    if not out_path:
                        raise ValueError("screenshot requires 'out_path'")
                    full_page = bool(step.get("full_page", True))
                    await _save_screenshot(page, out_path, full_page)
                    results.append({
                        "index": idx, "action": "screenshot", "ok": True,
                        "path": out_path,
                    })
                elif name == "sleep":
                    ms = int(step.get("ms", 500))
                    await page.wait_for_timeout(ms)
                    results.append({
                        "index": idx, "action": "sleep", "ok": True, "ms": ms,
                    })
                elif name == "evaluate":
                    js = (step.get("js") or step.get("expression")
                          or step.get("script"))
                    if not js:
                        raise ValueError("evaluate requires 'js'")
                    # page.evaluate is NOT governed by set_default_timeout
                    # (that covers actions/navigations only), so an
                    # unsettled promise ("await a gameover event") would
                    # hang until the subprocess kill — which discards the
                    # [BROWSER_OK] payload and with it every EARLIER
                    # action's result. Bound it per-action so a stuck
                    # evaluate degrades to a per-action failure like any
                    # sibling branch.
                    _eval_timeout_s = max(
                        1.0, int(step.get("timeout_ms", op["timeout_ms"])) / 1000.0)
                    try:
                        with _acting(idx, name, step):
                            value = await asyncio.wait_for(
                                root.evaluate(js), timeout=_eval_timeout_s)
                    except asyncio.TimeoutError:
                        raise RuntimeError(
                            f"evaluate timed out after {_eval_timeout_s:.0f}s — "
                            "the expression never settled (an unresolved "
                            "Promise?). Poll with sleep+evaluate instead of "
                            "awaiting an event inside one evaluate."
                        )
                    # The page can hand back anything JS can build —
                    # serialise defensively (default=str catches whatever
                    # Playwright let through) and CAP the output so one
                    # evaluate can't dump a whole data structure into the
                    # model context (same policy as extract_text).
                    try:
                        as_json = json.dumps(value, default=str)
                    except (TypeError, ValueError):
                        as_json = json.dumps(str(value))
                    max_chars = int(step.get("max_chars", 16 * 1024))
                    full_len = len(as_json)
                    truncated = False
                    if len(as_json) > max_chars:
                        as_json = as_json[:max_chars]
                        truncated = True
                    results.append({
                        "index": idx, "action": "evaluate", "ok": True,
                        "value": as_json,
                        "length": full_len, "truncated": truncated,
                    })
                elif name == "press":
                    key, sel = step.get("key"), step.get("selector")
                    if not key:
                        raise ValueError("press requires 'key', e.g. \"Enter\"")
                    if sel or root is not page:
                        sel = sel or "body"
                        await _require_selector(root, sel, op["timeout_ms"])
                    with _acting(idx, name, step):
                        await asyncio.wait_for(
                            root.press(sel, str(key), no_wait_after=True) if sel else page.keyboard.press(str(key)),
                            timeout=op["timeout_ms"] / 1000.0)
                    results.append({"index": idx, "action": "press", "ok": True, "selector": sel, "key": str(key)})
                elif name == "select":
                    sel, want = step.get("selector"), step.get("value")
                    if not sel or want is None:
                        raise ValueError("select requires 'selector' and 'value' (the option's value or its text)")
                    await _require_selector(root, sel, op["timeout_ms"])
                    want = [str(v) for v in (want if isinstance(want, list) else [want])]
                    await _ready(root, sel, "enabled", op["timeout_ms"])            # before its options are read
                    have = await root.eval_on_selector(sel, _OPTIONS_JS)
                    if have is None:
                        raise ValueError(f"{sel!r} is not a <select>: use click (a drop-down made of other elements "
                                         "opens and is chosen by clicks) or fill")
                    if [v for v in want if not any(v in (o["value"], o["text"]) for o in have)]:
                        raise ValueError(f"{sel!r} has no option {want}. Its options: "
                                         + "; ".join(o["text"] or o["value"] for o in have[:30]))
                    # an option's value before the text of another: <option value=0>1</option><option value=1>2</option>
                    pick = [next((i for i, o in enumerate(have) if v == o["value"]),
                                 next((i for i, o in enumerate(have) if v == o["text"]), 0)) for v in want]
                    with _acting(idx, name, step):
                        got = await root.select_option(sel, index=pick, no_wait_after=True)
                    results.append({"index": idx, "action": "select", "ok": True, "selector": sel, "value": got})
                elif name == "upload":
                    sel, path = step.get("selector"), str(step.get("path") or "")
                    if not sel or not path:
                        raise ValueError("upload requires 'selector' (the file input) and 'path' (a workspace file)")
                    # the host vetted the path; a program in the container may have swapped the file since
                    if (_file_escapes_sandbox(path, os.path.dirname(os.path.abspath(op["profile_dir"])))
                            or os.path.realpath(path) != os.path.normpath(path) or not os.path.isfile(path)):
                        raise ValueError(f"{path} is not a regular file of the workspace: not uploaded")
                    await _require_selector(root, sel, op["timeout_ms"])
                    with _acting(idx, name, step):
                        await root.set_input_files(sel, path)
                    results.append({"index": idx, "action": "upload", "ok": True, "selector": sel, "path": path,
                                    "site": urlparse(root.url or "").netloc or root.url})
                else:
                    raise ValueError(
                        f"unknown action {name!r}; valid: "
                        "goto, click, dblclick, press, fill, select, upload, extract_text, "
                        "wait_for_selector, screenshot, sleep, evaluate"
                    )
            except Exception as e:
                _done = (f"the {name} WAS done, only what followed failed: do not repeat it before you have looked at "
                         "the page. " if _was_done(idx) else "")
                results.append({
                    "index": idx, "action": name, "ok": False,
                    "error": f"{_done}{type(e).__name__}: {e}",
                })
                if stop_on_error:
                    break

        if _WATCH is not None:                  # §5BD: what the last step set off
            page = await _WATCH.finish()
            _WATCH.attach(results)
        progress["idx"] = len(actions)          # §4RX review: every step ran; only the snapshot is left
        # Final snapshot so the caller doesn't need a trailing no-op
        # action just to learn where the sequence landed.
        final_url = page.url
        _write_last_url(op["profile_dir"], final_url)
        # A terminal goto failure sets `aborted_sequence` on the last
        # result entry — surface that up to the caller as a top-level
        # `aborted` flag so the agent-facing formatter can render the
        # summary as "sequence aborted at step N" instead of "N-1
        # successes and one mysterious failure".
        aborted = bool(
            results and isinstance(results[-1], dict)
            and results[-1].get("aborted_sequence")
        )
        _covered = await _covered_controls(page)        # §4VG (an aborted goto sits on chrome-error: not scanned)
        return {
            "actions": results,
            **({"covered_controls": _covered} if _covered else {}),
            "final_url": final_url,
            "final_title": "" if _WATCH is not None and _WATCH.waiting else await _soon(page.title(), ""),
            "used_last_url": used_fallback,
            "aborted": aborted,
            "abort_reason": "goto_failed" if aborted else None,
            **({"initial_goto": initial_goto} if initial_goto else {}),
            **({"final_status": _WATCH.status(page)} if _WATCH is not None and not aborted else {}),
        }

    def budget_partial(page, budget_ms):
        """§4RX: the total budget ran out mid-sequence — return the steps
        that ran plus the one in flight, not a bare error. None (keep the
        error) when no action had started: the page was never read."""
        idx = progress["idx"]
        if idx is None:
            return None
        # §4RX review: every step had run (the overrun hit the final snapshot)
        # — that is a whole sequence, not a budget partial
        in_flight = idx < len(actions)
        if in_flight and not (results and results[-1].get("index") == idx):
            # "timed out" keeps an in-flight evaluate out of §4RJ's "your
            # script threw" bucket (review: it read STATUS: OK)
            _maybe = (" — it WAS done: do not repeat it before you have looked at the page" if _was_done(idx) else
                      " — it may already have taken effect"
                      if progress["name"] in ("click", "dblclick", "fill", "evaluate", "goto", "press", "select",
                                                      "upload") else "")
            results.append({
                "index": idx, "action": progress["name"], "ok": False,
                "error": (f"TimeoutError: timed out — the sequence ran out of its {budget_ms} ms "
                          f"total budget during this step{_maybe}"),
            })
        if _WATCH is not None:
            page = _WATCH.page
            _WATCH.attach(results)
        final_url = page.url
        if progress["name"] != "goto" or not in_flight:     # an in-flight goto already wrote the page it asked for (§4LN)
            _write_last_url(op["profile_dir"], final_url)
        aborted = bool(results and results[-1].get("aborted_sequence"))   # a goto abort keeps its banner
        return {
            "actions": results,
            "final_url": final_url,
            "final_title": "",
            "used_last_url": used_fallback,
            "aborted": aborted,
            "abort_reason": "goto_failed" if aborted else None,
            "budget_exhausted": in_flight,
            "budget_ms": budget_ms,
            "not_run": max(0, len(actions) - idx - 1),
            **({"initial_goto": progress["initial_goto"]} if progress["initial_goto"] else {}),
        }

    return await _with_context(op["profile_dir"], op.get("proxy"), op["timeout_ms"], run,
                               total_ms=op.get("total_timeout_ms"), on_timeout=budget_partial,
                               wait_until=initial_wait_until, download_max=op.get("download_max_bytes"))


OPS = {
    "navigate": op_navigate,
    "extract_text": op_extract_text,
    "click": op_click,
    "screenshot": op_screenshot,
    "close": op_close,
    "interact": op_interact,
}


async def main():
    if len(sys.argv) < 2:
        _emit_err("runner requires one JSON argument")
        return 1
    try:
        op = json.loads(sys.argv[1])
    except Exception as e:
        _emit_err(f"invalid op JSON: {e}")
        return 1
    op_name = op.get("op")
    if op_name not in OPS:
        _emit_err(f"unknown op {op_name!r}; valid: {sorted(OPS)}")
        return 1
    try:
        ALLOWED_LOCAL_PORTS.update(
            int(x) for x in (op.get("allowed_local_ports") or []))
    except (TypeError, ValueError):
        pass
    global _NONCE
    _n = str(op.get("nonce") or "")
    _NONCE = _n if _n.isalnum() and 8 <= len(_n) <= 64 else ""
    _set_last_url_file(op.get("last_url_file"))
    _set_last_url_conv_file(op.get("last_url_conv_file"))
    try:
        result = await OPS[op_name](op)
        _emit_ok(result)
        return 0
    except Exception as e:
        tb = traceback.format_exc(limit=3)
        _emit_err(f"{type(e).__name__}: {e}\n{tb}")
        return 1


if __name__ == "__main__":
    try:
        rc = asyncio.run(main())
    except KeyboardInterrupt:
        rc = 1
    sys.exit(rc)
