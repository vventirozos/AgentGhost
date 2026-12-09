"""Runtime fail-closed Tor egress guard.

The README promises Ghost "fails closed if ``TOR_PROXY`` is unset or the
Tor daemon is unreachable — a silently-cleartext agent is worse than a
stalled one." Historically that promise was *aspirational*: every
outbound helper degraded to a direct cleartext connection when the
proxy was absent or down (``core.llm.get_proxy`` returns ``None``,
``tools.search`` adds ``proxy=`` only ``if tor_proxy``, …). This module
makes the promise real.

The mechanism is the production-grade sibling of
``eval.network_guard.no_external_network``: it monkeypatches the
outbound socket primitives (``connect`` / ``connect_ex`` / ``sendto`` /
``sendmsg``) process-wide and raises :class:`MandatoryTorError` on any
connection to a **globally-routable (public) address**.

Why that policy is exactly right for anonymity, not over-broad:

  * All *anonymised* traffic egresses through the Tor SOCKS proxy at
    ``127.0.0.1:9050`` — i.e. the socket layer sees a **loopback**
    connect, which is allowed. With ``socks5h`` the hostname is resolved
    by Tor's exit, so even DNS doesn't produce a public connect here.
  * Local infrastructure — the llama.cpp upstream, ChromaDB, a LAN
    Postgres, LAN swarm / image-gen nodes — lives on loopback or
    RFC1918 / link-local addresses, which are allowed (LAN traffic does
    not deanonymise via a Tor exit).
  * The ONLY thing blocked is a **direct connection to a public IP** —
    which, by construction, is a connection that bypassed Tor. That is
    precisely the leak the README claims is impossible.

Plus a boot-time liveness probe (:func:`tor_liveness_ok`) so the agent
can *fail to start* rather than start cleartext when ``--mandatory-tor``
is set and Tor is unreachable.

Opt-in via ``--mandatory-tor`` so existing deployments are never
perturbed; when set, the guard is installed for the whole process
lifetime and the liveness probe gates boot.

⚠ SCOPE — what this monkeypatch does NOT cover (§4P audit, 2026-08-08):
the patch is on ``socket.socket`` (the CPython layer). It is BLIND to:

  * **curl_cffi** — opens its sockets in libcurl/C, below the Python
    socket module (measured: a ``curl_cffi.get`` produces ZERO
    ``socket.socket.connect`` calls). ``tools.search`` / ``darkweb_search``
    / ``file_system`` (download) / ``system`` (weather) / ``utils.helpers``
    all egress via curl_cffi — i.e. *every real egress path* — so for them
    this guard enforces nothing. Their fail-closed guarantee comes from the
    call site itself passing a proxy: see :func:`resolve_egress_proxy`,
    which forces the loopback Tor proxy for a public target when the guard
    is installed and no proxy was threaded (the call-site backstop this
    socket guard cannot be).
  * **Subprocesses** — Chromium (playwright) and the docker sandbox have
    their own address space + libc; their egress is enforced by the
    browser ``--proxy-server`` arg + in-runner SSRF interceptor and, for
    the sandbox, by TRANSPARENT Tor in the network namespace it shares with
    its network sidecar (the sidecar's own read-only image loads the
    iptables REDIRECT rules before its Tor starts — sandbox/tor_egress.py,
    §4XC 2026-12-09; from §4FU 2026-09-09 until then the rules and Tor were
    inside the sandbox, where its root could subvert them; before 09-09 this
    line claimed an "internal Tor daemon" that never ran, and the sandbox
    was direct). Not by this patch.
  * **libc getaddrinfo** — a cleartext DNS lookup that precedes a (blocked)
    direct connect still leaks the target name. The real egress paths avoid
    it by using ``socks5h`` (DNS at the Tor exit) and ``resolve=not
    anonymous`` SSRF gates, not by this guard.

  * **uvloop** (§4XC B-MAJOR-1, measured) — the live agent runs under
    uvicorn, which picks uvloop when it is installed (it is). uvloop opens
    its sockets in C, so NOTHING on the event loop — every
    ``httpx.AsyncClient`` (LLM/worker/vision/image nodes, notify, portfolio,
    sentiment, labs) — ever reaches this patch. Before §4XC this docstring
    named "the notify webhook" as covered; it never was.

So this patch is a real backstop ONLY for SYNCHRONOUS stdlib-socket egress
(urllib, sync httpx, the HF hub, threads). The async backstop is
:func:`async_client`: an ``httpx.AsyncClient`` whose request hook runs
:func:`host_is_local` on every request it sends, redirect hops included,
and refuses a public host when the client has no Tor proxy. Every async
client is built through it (enumerated by ``tests/test_4xc_egress.py``).
Treat the socket patch as defence-in-depth, and keep every curl_cffi /
browser call site independently fail-closed via :func:`resolve_egress_proxy`.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
from typing import Callable, Iterable, Optional, Set, Tuple
from urllib.parse import urlparse

logger = logging.getLogger("GhostAgent")


class MandatoryTorError(RuntimeError):
    """Raised when a direct connection to a public address is attempted
    while the mandatory-Tor guard is installed."""


# ---------------------------------------------------------------------------
# THE classifier (§4XC B-MAJOR-2): "may this host be contacted DIRECTLY?"
# ---------------------------------------------------------------------------
# One rule, one implementation. Every routing decision in the agent — the
# socket guard below, `resolve_egress_proxy`, `core.llm.compute_tor_proxy`
# (LLM/worker/vision/image nodes, portfolio, sentiment), `utils.notify`,
# the labs key check and the SSRF helper's internal test — asks THIS
# function. Before §4XC each kept its own copy, and they disagreed:
# `compute_tor_proxy`/`url_needs_tor` sent `http://134744072/` (8.8.8.8 to
# the system resolver), 6to4/Teredo forms of a public address and
# 64:ff9b:1::/48 DIRECT, while the guard blocked them; `.home`/`.arpa` were
# LAN to one helper and public to another; a bare `nova` was LAN to two and
# public to two.
#
# The rule is CLOSED — it names what may go direct; everything else is
# public and goes through Tor:
#   * an IP address (any spelling `ipaddress` accepts; an IPv4-mapped IPv6
#     address is judged by its IPv4) inside `LOCAL_NETS`: loopback, RFC1918,
#     the tailnet's CGNAT 100.64/10, link-local, the unspecified address
#     0.0.0.0 (NOT the rest of 0/8: Linux 5.3+ routes it as unicast), LINK- and
#     site-scoped multicast only (224.0.0.0/24, 239.255.0.0/16, ff02::/16 —
#     LAN discovery; globally scoped multicast is public), ::1/::, fc00::/7
#     unique-local, fe80::/10. 6to4 (2002::/16), Teredo (2001::/32) and
#     NAT64 (64:ff9b::/96, 64:ff9b:1::/48) embed or relay to PUBLIC IPv4 and
#     are public whatever `ipaddress` says. Reserved/documentation/benchmark
#     ranges are NOT listed → public (Tor refuses them; nothing real lives
#     there for this agent).
#   * `localhost`, `ip6-localhost`, `ip6-loopback` — exact names. NOT
#     `*.localhost` (§4XC r1): RFC 6761 loopback for those is done by curl and
#     Chromium, not by the OS resolver httpx and the socket guard use, which
#     may send the name to the configured DNS server and connect wherever it
#     answers.
#   * a BARE name — no dot, starts with a letter (`nova`, `ghost`), spelled
#     WITHOUT a trailing dot: the resolver makes it relative (hosts file, mDNS,
#     the LAN search domain). A trailing dot (`to.`, `ai.`, `nova..`) makes it
#     ABSOLUTE — a top-level-domain apex, resolved at the public root (`to.`
#     and `ai.` have carried public A records): public (§4XC r1). A bare name
#     can still be a TLD the search domain fails to qualify, so the narrower
#     credential policy accepts a bare name only when the operator listed it
#     in GHOST_LAN_HOSTS, and a REDIRECT hop on a direct client may not move
#     to a bare name the request did not start at (see `_egress_request_hook`). This was a live bug in July (a
#     worker node `http://nova:8088` forced through Tor); labs settled the
#     same rule in §4UD. Not a bare name: digits first (`134744072`,
#     `0x08080808` — the resolver reads them as public IPv4), `http`/`https`
#     (a mangled URL parses to them).
#   * a name the OPERATOR listed in ``GHOST_LAN_HOSTS`` (comma separated,
#     exact names) or a caller's explicit allow-list.
# Everything else — EVERY dotted name, `.local`/`.lan`/`.internal`/`.home`/
# `.arpa`/`*.ts.net` included — is public: we never resolve a name to check
# (a cleartext DNS query is the leak), and `.lan`/`.home`/`.internal` are
# forwarded to the ISP's resolver by many home routers. A LAN node on a
# dotted name is configured by its IP or listed in GHOST_LAN_HOSTS;
# `lan_name_hint` names that rule when such a name is routed through Tor.

LOCAL_NETS = tuple(ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
    "100.64.0.0/10", "169.254.0.0/16", "0.0.0.0/32", "224.0.0.0/24", "239.255.0.0/16",
    "::1/128", "::/128", "fc00::/7", "fe80::/10", "ff02::/16",
))
#: local for EGRESS but never a place for a CREDENTIAL (the labs key,
#: ``credential=True``): link-local (169.254.169.254 is a cloud metadata
#: service; nobody runs a labs host on fe80::), multicast, "this network"
#: and the unspecified address.
_NOT_FOR_CREDENTIALS = tuple(ipaddress.ip_network(n) for n in (
    "169.254.0.0/16", "fe80::/10", "224.0.0.0/4", "ff00::/8", "0.0.0.0/8", "::/128"))
# IPv6 ranges that embed / relay to PUBLIC IPv4 (§4P C-LOW 2026-08-08,
# §4XC): never local, whatever `ipaddress` reports.
_SIXTO4 = ipaddress.ip_network("2002::/16")   # RFC 3056 6to4
_TEREDO = ipaddress.ip_network("2001::/32")   # RFC 4380 Teredo
_PUBLIC_V6_WRAPPERS = (_SIXTO4, _TEREDO,
                       ipaddress.ip_network("64:ff9b::/96"),     # RFC 6052 NAT64
                       ipaddress.ip_network("64:ff9b:1::/48"))   # RFC 8215 local-use NAT64
#: names local WITHOUT a lookup. Only `localhost`: macOS's /etc/hosts carries no
#: `ip6-localhost`/`ip6-loopback` (Debian's names), so those go to DNS here (§4XC r2).
_LOCAL_HOST_NAMES: Tuple[str, ...] = ("localhost",)
#: the dotted names people use for LAN hosts — public under the rule above;
#: kept only so `lan_name_hint` can say why such a name went through Tor.
LAN_LOOKING_SUFFIXES: Tuple[str, ...] = (".local", ".lan", ".internal", ".home",
                                         ".arpa", ".ts.net", ".home.arpa", ".intranet")
_BARE_NAME_RE = re.compile(r"^(?!https?$)[a-z][a-z0-9-]*$")


#: a GHOST_LAN_HOSTS entry: one host name or IP, nothing else
#: a bare host name; an IP entry must PARSE as an address (§4XC r3: the old
#: `^[0-9a-f:]+$` branch took `beef:8080` / `cafe:8000` silently).
#: A NAME entry starts with a letter (final review: `134744072`, `0x08080808` and `8.8`
#: are IPv4 addresses to getaddrinfo, not names).
_LAN_ENTRY_RE = re.compile(r"^[a-z][a-z0-9.-]*$")
_LAN_WARNED: Set[str] = set()


def _local_ip_entry(text: str) -> bool:
    """An IP entry counts only when the address is itself local: listing a public
    address can never make it local, so it is named at WARNING like any entry that
    cannot match."""
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip.version == n.version and ip in n for n in LOCAL_NETS)


def _operator_lan_hosts() -> Set[str]:
    """GHOST_LAN_HOSTS, comma-separated. Each entry is compared case-folded
    with ONE trailing dot dropped from the ENTRY (`Nova.` lists `nova`); a
    host spelled absolute (`nova.`) never matches (§4XC r2). An entry that
    cannot match any host (`host:port`, a URL, a wildcard, several names in
    one entry) is named once at WARNING — it used to be dropped silently."""
    raw = os.environ.get("GHOST_LAN_HOSTS", "")
    out: Set[str] = set()
    for entry in raw.split(","):
        e = entry.strip().lower()
        if not e:
            continue
        e = e[:-1] if e.endswith(".") else e
        if (_LAN_ENTRY_RE.match(e) and ".." not in e) or _local_ip_entry(e):
            out.add(e)
        elif e not in _LAN_WARNED:                 # §4XC r3: one warning per entry, whatever its case/spaces
            _LAN_WARNED.add(e)
            logger.warning("GHOST_LAN_HOSTS entry %r can never match a host (one host name starting "
                           "with a letter, or one LOCAL IP, per comma-separated entry — no port, scheme, "
                           "wildcard, spaces or public address); ignored",
                           entry.strip())
    return out


def _bare_host(host) -> str:
    h = str(host or "").strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    return h.rstrip(".")


def _is_ip_literal(h: str) -> bool:
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        return False


def host_is_local(host, allow: Iterable[str] = (), *, credential: bool = False) -> bool:
    """True when ``host`` may be contacted DIRECTLY (not through Tor). See
    the rule above. ``""``/None → False (an unknown host is public).
    ``credential=True`` is the narrower question "may a secret be sent
    there?" (the labs key): `_NOT_FOR_CREDENTIALS`, IPv4-mapped spellings,
    a trailing-dot spelling and GHOST_LAN_HOSTS names are refused too."""
    h = _bare_host(host)
    if not h:
        return False
    absolute = str(host).strip().strip("[]").endswith(".")
    if absolute:
        # §4XC r1+r2: a trailing dot makes the spelling ABSOLUTE. A name is then
        # resolved at the public root (`to.`, `ai.`), never by the LAN search domain;
        # and an IP spelled `10.0.0.5.` is NOT numeric to getaddrinfo (AI_NUMERICHOST
        # fails) — it is looked up as a NAME, in cleartext, and connected wherever the
        # resolver points. No list makes an absolute spelling local.
        return False
    allow_set = {_bare_host(a) for a in allow if a}
    if h in allow_set:
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        ip = None
    if ip is not None:
        if ip.version == 6:
            if ip.ipv4_mapped is not None:
                if credential:
                    return False    # a secret goes to the plain IPv4 spelling only (labs r3)
                ip = ip.ipv4_mapped
            elif any(ip in n for n in _PUBLIC_V6_WRAPPERS):
                return False
        if credential and any(ip.version == n.version and ip in n for n in _NOT_FOR_CREDENTIALS):
            return False
        return any(ip.version == n.version and ip in n for n in LOCAL_NETS)
    if h in _LOCAL_HOST_NAMES:
        return True
    if _BARE_NAME_RE.match(h):
        # credential: a bare name could be a TLD the search domain failed to
        # qualify — the key goes to one only when the operator listed it
        return (not credential) or h in _operator_lan_hosts()
    return (not credential) and h in _operator_lan_hosts()


def url_host(url) -> str:
    """The host of ``url`` (scheme optional), lowercased, brackets kept off,
    a trailing dot KEPT (it decides the classification). ``""`` when there is
    none, the URL does not parse, or its authority holds a backslash."""
    try:
        u = str(url or "").strip()
        if "://" not in u:
            u = "http://" + u
        # §4XC r1: parsers disagree on a backslash in the authority —
        # `http://evil.com\@nova/` is host `nova` to urlparse/httpx/curl and
        # `evil.com` to Chromium. Such a URL has no host we can trust → "" →
        # public (Tor), whoever reads it.
        authority = u.split("://", 1)[1].split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
        if "\\" in authority:
            return ""
        # `hostname` keeps a trailing dot: an ABSOLUTE spelling (`to.`) must
        # reach the classifier as such, or it reads as the bare name `to`.
        return (urlparse(u).hostname or "").strip().lower()
    except Exception:  # noqa: BLE001
        return ""


def credential_refusal(url) -> str:
    """Why a CREDENTIAL (a service key, the fleet key) must not be sent to
    ``url``, or ``""`` when it may (§4XC r2, the labs rule for every keyed
    service): only to a host `host_is_local(credential=True)` accepts — never
    over Tor (a Tor exit reads plain http), never to an unlisted bare name."""
    host = url_host(url)
    if host and host_is_local(host, credential=True):
        return ""
    return (f"refused to send a key to {host or url!r}: a key goes only to a local IP address, "
            f"localhost, or a bare host name listed in GHOST_LAN_HOSTS — never through Tor")


def url_is_local(url, allow: Iterable[str] = ()) -> bool:
    """`host_is_local` for a URL; an unparseable/hostless URL is public."""
    return host_is_local(url_host(url), allow)


_HINTED: Set[str] = set()


def lan_name_hint(host) -> str:
    """When a LAN-looking dotted name is routed through Tor (which cannot
    reach a LAN), the sentence that says why; ``""`` for any other host.
    Logged once per host by the routing helpers so a misconfigured node URL
    is not a silent generic connection error."""
    h = _bare_host(host)
    if not h or host_is_local(h):
        return ""
    if h.endswith(LAN_LOOKING_SUFFIXES):
        return (f"{h!r} looks like a LAN name, but under mandatory Tor every dotted name goes "
                f"through Tor, which cannot reach a LAN host: configure it by its IP address "
                f"or list it in GHOST_LAN_HOSTS")
    return ""


def note_lan_name(host) -> str:
    """`lan_name_hint`, logged as a WARNING the first time per host."""
    hint = lan_name_hint(host)
    if hint and hint not in _HINTED:
        _HINTED.add(hint)
        logger.warning("egress routing: %s", hint)
    return hint


def socks5h(proxy):
    """Normalise a SOCKS5 proxy URL to ``socks5h://`` (names resolved INSIDE
    Tor, no cleartext lookup on the host), whatever the scheme's case
    (§4XC B-MINOR-4: ``SOCKS5://`` slipped past seven case-sensitive
    ``startswith("socks5://")`` rewrites). Anything else is returned as
    given (stripped)."""
    if not proxy:
        return proxy
    s = str(proxy).strip()
    low = s.lower()
    for scheme in ("socks5h://", "socks5://"):
        if low.startswith(scheme):
            return "socks5h://" + s[len(scheme):]
    return s


# Default loopback Tor SOCKS endpoint — the fail-closed fallback proxy when a
# call site under --mandatory-tor was handed no explicit proxy.
_DEFAULT_TOR_PROXY = "socks5://127.0.0.1:9050"


def parse_socks_endpoint(tor_proxy: Optional[str]) -> Optional[Tuple[str, int]]:
    """Return ``(host, port)`` for a ``socks5[h]://host:port`` URL, or
    ``None`` when ``tor_proxy`` is falsy / unparseable."""
    if not tor_proxy:
        return None
    try:
        # urlparse needs a scheme it recognises for netloc parsing; the
        # socks5h scheme parses fine on modern Python.
        parsed = urlparse(tor_proxy)
        host = parsed.hostname or "127.0.0.1"
        port = int(parsed.port or 9050)
        return host, port
    except Exception:
        return None


def _host_from_addr(addr) -> str:
    """Extract the host string from a getaddrinfo-shaped address.

    ``connect`` accepts ``(host, port)`` (AF_INET), ``(host, port,
    flowinfo, scopeid)`` (AF_INET6), or a path/bytes for AF_UNIX (local).
    """
    if isinstance(addr, (tuple, list)) and addr:
        return str(addr[0])
    # AF_UNIX path (str/bytes) or anything else → treat as local.
    return ""


def is_allowed_host(host: str, allow: Iterable[str] = ()) -> bool:
    """The socket guard's question: may a connect to ``host`` go out?
    ``""`` is an AF_UNIX path (local); everything else is `host_is_local`.
    A direct connect to a public address is, by construction, traffic that
    bypassed the Tor SOCKS proxy (Tor egress is a loopback connect), so
    blocking it is exactly the fail-closed guarantee."""
    if not host:
        return True  # AF_UNIX / empty → local
    return host_is_local(host, allow)


def resolve_egress_proxy(tor_proxy: Optional[str], url: Optional[str] = None) -> Optional[str]:
    """Fail-closed proxy resolution for a curl_cffi / httpx / browser egress.

    Returns the SOCKS proxy the caller should use (raw ``socks5://``/
    ``socks5h://`` form — callers normalise to what their client wants), or
    ``tor_proxy`` unchanged when a direct connect is legitimate.

    The socket-layer guard is BLIND to curl_cffi and to subprocess egress
    (see the module docstring), so a call site that forgot to thread the proxy
    would connect cleartext with NO backstop. This is that backstop, at the
    only layer that can be one for curl_cffi — the call site:

      * ``tor_proxy`` truthy  → return it unchanged (normal Tor path).
      * ``tor_proxy`` falsy and the mandatory-tor guard is NOT installed
        (``--no-mandatory-tor``) → return it unchanged; direct egress is the
        operator's explicit choice.
      * ``tor_proxy`` falsy, guard installed, and ``url`` targets a LOCAL /
        LAN host (or no url given but... see below) → return unchanged; Tor
        cannot route loopback and LAN traffic doesn't deanonymise.
      * ``tor_proxy`` falsy, guard installed, PUBLIC target → fall back to
        ``$TOR_PROXY`` / the loopback default so the call still routes through
        Tor. A dead Tor daemon then yields connection-refused (fail closed),
        never a cleartext public connect.

    When ``url`` is None the target host is unknown; under the installed guard
    we assume public (fail toward Tor) — every url-less caller here (weather,
    search) only ever fetches public endpoints.
    """
    if tor_proxy:
        return tor_proxy
    if not is_installed():
        return tor_proxy  # --no-mandatory-tor: unchanged (direct is allowed)
    if url is not None:
        host = url_host(url)        # the ONE URL reading (backslash authority → "" → Tor)
        # A local/LAN target legitimately connects direct (Tor can't route it).
        if host and is_allowed_host(host):
            return tor_proxy
    import os as _os
    return _os.environ.get("TOR_PROXY") or _DEFAULT_TOR_PROXY


#: request extension key: set on a request that is a REDIRECT hop, holding
#: the host of the request that answered with the redirect.
_HOP_KEY = "ghost_egress_redirected_from"


def _hop_target_allowed(host: str, came_from: str) -> bool:
    """May a direct (no-proxy) client FOLLOW a redirect to ``host``? Stricter
    than `host_is_local` (§4XC r1): a local node answering ``302`` to
    ``http://ai/`` must not send the client to whatever the resolver makes of
    a bare name the request never started at. Allowed: the same host, a local
    IP literal, ``localhost``, or a name the operator listed in GHOST_LAN_HOSTS."""
    if not host_is_local(host):
        return False                    # an absolute spelling (`nova.`, `10.0.0.6.`) stops here
    h = _bare_host(host)
    if str(host).strip().lower() == str(came_from or "").strip().lower():   # the dot stays significant
        return True
    return _is_ip_literal(h) or h in _LOCAL_HOST_NAMES or h in _operator_lan_hosts()


def _check_direct_request(proxy, url, extensions) -> None:
    """The shared decision of the async and sync hooks (raises on refusal)."""
    if not _INSTALLED or proxy:
        return
    host = url.host
    came_from = (extensions or {}).get(_HOP_KEY)
    if came_from is not None:
        if _hop_target_allowed(host, came_from):
            return
        raise MandatoryTorError(
            f"mandatory-tor: refused to follow a redirect from {came_from!r} to {host!r} on a direct "
            f"client — only the same host, a local IP address, localhost or a GHOST_LAN_HOSTS name")
    if host_is_local(host):
        return
    hint = note_lan_name(host)
    raise MandatoryTorError(
        f"mandatory-tor: refused a direct request to {host!r} — public egress must route "
        f"through Tor and this client has no Tor proxy" + (f" ({hint})" if hint else ""))


def _mark_redirect(response) -> None:
    """Response hook: a redirect marks the request's extensions (httpx hands
    the SAME extensions dict to the redirect request it builds), so the next
    hop is judged by `_hop_target_allowed`."""
    try:
        if response.has_redirect_location:
            response.request.extensions[_HOP_KEY] = response.request.url.host
    except Exception:  # noqa: BLE001 — a hook must never break a response
        pass


def _egress_request_hook(proxy):
    """httpx request hook: under the installed guard, a request to a public
    host on a client WITHOUT a proxy is refused before it is sent — the
    async twin of the socket patch, which uvloop never reaches. Runs for
    every request the client sends, redirect hops included; a hop is held to
    the stricter `_hop_target_allowed`."""
    async def _hook(request):
        _check_direct_request(proxy, request.url, request.extensions)
    return _hook


def _hooks_with_egress(kwargs, request_hook, response_hook) -> dict:
    """The caller's ``event_hooks`` kept, with the egress request check FIRST
    and again LAST (§4XC r2: a caller's hook that rewrites ``request.url``
    after the first check would otherwise send it unchecked), and the redirect
    marker first among the response hooks."""
    hooks = dict(kwargs.pop("event_hooks", None) or {})
    hooks["request"] = [request_hook, *list(hooks.get("request") or []), request_hook]
    hooks["response"] = [response_hook, *list(hooks.get("response") or [])]
    return hooks


def _refuse_bypassing_transport(proxy, kwargs) -> None:
    """§4XC r2: with a proxy, the hook trusts that every request takes it —
    a ``transport=``/``mounts=`` beside it can route a request through a plain
    transport the hook never sees. The two are refused together."""
    if proxy and (kwargs.get("transport") is not None or kwargs.get("mounts")):
        raise ValueError("egress_guard: a client with a proxy takes no transport= or mounts= "
                         "(they could route a request around the proxy)")


def async_client(*, proxy=None, **kwargs):
    """THE way to build an ``httpx.AsyncClient`` in this agent (§4XC): the
    egress hooks above are installed first, and ``trust_env`` defaults to
    False so neither ``HTTP(S)_PROXY``/``ALL_PROXY``/``NO_PROXY`` nor the
    macOS system proxy settings change where a request goes."""
    import httpx
    kwargs.setdefault("trust_env", False)
    _refuse_bypassing_transport(proxy, kwargs)

    async def _resp(response):
        _mark_redirect(response)
    hooks = _hooks_with_egress(kwargs, _egress_request_hook(proxy), _resp)
    return httpx.AsyncClient(proxy=proxy, event_hooks=hooks, **kwargs)


def client(*, proxy=None, **kwargs):
    """`async_client`'s synchronous twin (§4XC r1): the same hooks and
    ``trust_env=False`` for ``httpx.Client`` — the audio/STT uploads (private
    audio) and the PO-token ping honoured ``HTTP(S)_PROXY``/``ALL_PROXY`` and
    the macOS system proxy before."""
    import httpx
    kwargs.setdefault("trust_env", False)
    _refuse_bypassing_transport(proxy, kwargs)

    def _req(request):
        _check_direct_request(proxy, request.url, request.extensions)
    hooks = _hooks_with_egress(kwargs, _req, _mark_redirect)
    return httpx.Client(proxy=proxy, event_hooks=hooks, **kwargs)


_NO_PROXY_OPENER = None


def direct_urlopen(req, timeout=None):
    """``urllib.request.urlopen`` with NO proxy (§4XC B-MINOR-8): plain
    ``urlopen`` honours ``http_proxy``/``https_proxy`` and the macOS system
    proxy settings, so a configured system proxy would receive the prompt
    text sent to the LLM server's /tokenize and /apply-template. For the
    agent's own LAN/loopback services only."""
    global _NO_PROXY_OPENER
    import urllib.request
    if _NO_PROXY_OPENER is None:
        _NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if timeout is None:
        return _NO_PROXY_OPENER.open(req)
    return _NO_PROXY_OPENER.open(req, timeout=timeout)


# Module-level handle so install/uninstall is idempotent and testable.
_INSTALLED: bool = False
_ORIGINALS: dict = {}


def is_installed() -> bool:
    return _INSTALLED


def install(tor_proxy: Optional[str], extra_allow: Iterable[str] = ()) -> Callable[[], None]:
    """Install the process-wide guard. Returns an idempotent uninstall
    callable. Safe to call twice (second call is a no-op that returns the
    same uninstaller)."""
    global _INSTALLED, _ORIGINALS

    allow: Set[str] = set(extra_allow)
    ep = parse_socks_endpoint(tor_proxy)
    if ep is not None:
        allow.add(ep[0])  # loopback already allowed, but explicit is clearer

    def _uninstall() -> None:
        global _INSTALLED
        if not _INSTALLED:
            return
        socket.socket.connect = _ORIGINALS["connect"]          # type: ignore[assignment]
        socket.socket.connect_ex = _ORIGINALS["connect_ex"]    # type: ignore[assignment]
        socket.socket.sendto = _ORIGINALS["sendto"]            # type: ignore[assignment]
        socket.socket.sendmsg = _ORIGINALS["sendmsg"]          # type: ignore[assignment]
        _INSTALLED = False

    if _INSTALLED:
        return _uninstall

    _ORIGINALS = {
        "connect": socket.socket.connect,
        "connect_ex": socket.socket.connect_ex,
        "sendto": socket.socket.sendto,
        "sendmsg": socket.socket.sendmsg,
    }

    def guarded_connect(self, addr):
        host = _host_from_addr(addr)
        if not is_allowed_host(host, allow):
            raise MandatoryTorError(
                f"mandatory-tor guard blocked direct connect to {addr!r}: "
                "public egress must route through Tor (socks5h loopback). "
                "A silently-cleartext connection is worse than a stalled one."
            )
        return _ORIGINALS["connect"](self, addr)

    def guarded_connect_ex(self, addr):
        host = _host_from_addr(addr)
        if not is_allowed_host(host, allow):
            raise MandatoryTorError(
                f"mandatory-tor guard blocked direct connect_ex to {addr!r}"
            )
        return _ORIGINALS["connect_ex"](self, addr)

    def guarded_sendto(self, data, *args):
        # destination is the last positional arg; guards connectionless
        # egress (UDP / DNS-tunnel / QUIC) that never calls connect().
        if args:
            host = _host_from_addr(args[-1])
            if not is_allowed_host(host, allow):
                raise MandatoryTorError(
                    f"mandatory-tor guard blocked direct sendto to {args[-1]!r}"
                )
        return _ORIGINALS["sendto"](self, data, *args)

    def guarded_sendmsg(self, buffers, ancdata=(), flags=0, address=None):
        if address is not None:
            host = _host_from_addr(address)
            if not is_allowed_host(host, allow):
                raise MandatoryTorError(
                    f"mandatory-tor guard blocked direct sendmsg to {address!r}"
                )
            return _ORIGINALS["sendmsg"](self, buffers, ancdata, flags, address)
        return _ORIGINALS["sendmsg"](self, buffers, ancdata, flags)

    socket.socket.connect = guarded_connect          # type: ignore[assignment]
    socket.socket.connect_ex = guarded_connect_ex    # type: ignore[assignment]
    socket.socket.sendto = guarded_sendto            # type: ignore[assignment]
    socket.socket.sendmsg = guarded_sendmsg          # type: ignore[assignment]
    _INSTALLED = True
    return _uninstall


def tor_liveness_ok(tor_proxy: Optional[str], *, timeout: float = 5.0) -> bool:
    """Boot-time probe: can we reach the Tor SOCKS port?

    A plain TCP connect to the SOCKS host:port is a sufficient liveness
    signal — if the daemon is down the connect is refused. Uses the
    *original* socket so it works whether or not the guard is installed
    (the SOCKS endpoint is loopback and allowed regardless). Returns
    ``False`` on any failure rather than raising.
    """
    ep = parse_socks_endpoint(tor_proxy)
    if ep is None:
        return False
    host, port = ep
    connect = _ORIGINALS.get("connect", socket.socket.connect)
    # §4XC gap: an IPv6 endpoint (`socks5h://[::1]:9050`) was dialled on an
    # AF_INET socket — always "unreachable", and boot refused with a
    # misleading message. The family follows the address.
    host = host.strip("[]")
    try:
        family = socket.AF_INET6 if ipaddress.ip_address(host).version == 6 else socket.AF_INET
        targets = [(family, (host, port))]
    except ValueError:
        # a NAME (``localhost``): the Tor endpoint is local by configuration
        try:
            targets = [(fam, sa) for fam, _t, _p, _c, sa
                       in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
        except OSError:
            return False
    for family, addr in targets:
        s = socket.socket(family, socket.SOCK_STREAM)
        try:
            s.settimeout(timeout)
            connect(s, addr)
            return True
        except Exception:
            continue
        finally:
            try:
                s.close()
            except Exception:
                pass
    return False


__all__ = [
    "MandatoryTorError",
    "async_client",
    "direct_urlopen",
    "host_is_local",
    "url_is_local",
    "url_host",
    "lan_name_hint",
    "socks5h",
    "install",
    "is_installed",
    "is_allowed_host",
    "resolve_egress_proxy",
    "tor_liveness_ok",
    "parse_socks_endpoint",
]
