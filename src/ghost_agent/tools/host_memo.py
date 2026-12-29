"""§4LG: memory of CLEARNET sites that keep failing the same way.

Measured over 3 weeks: 65 fetches of a host that had already failed in the
last 24 h, 60 of them failed again (one host: 19 attempts across 12 requests,
all HTTP/2 errors). Two strikes of a repeatable kind (HTTP/2 protocol error,
timeout, 403 / bot challenge) inside the TTL and the site is skipped with its
cause; a clean load clears it. ``GHOST_DEAD_HOST_MEMO=0`` disables it. The
onion twin (a Tor-layer failure means the service is offline) stays in
``browser``.
"""
import os
import re
import time
from typing import Dict
from urllib.parse import urlparse as _urlparse


def _cap(d: Dict[str, list], key_time, limit: int = 512) -> None:
    """Bound the map: drop the oldest entries past ``limit``."""
    if len(d) > limit:
        for k in sorted(d, key=key_time)[: len(d) - limit]:
            d.pop(k, None)


_HOST_FAILS: Dict[str, list] = {}
_HOST_FAIL_TTL = 6 * 3600.0
#: a timeout is often OUR side (a Tor stall, a slow circuit) — remembered
#: for an hour, not six
_HOST_TIMEOUT_TTL = 3600.0
_HOST_FAIL_STRIKES = 2
#: §4PC: a site-level BLOCK (403 / bot challenge) is one strike — 0 of 24
#: same-host re-hits after a challenge ever loaded; timeouts keep two
_HOST_BLOCK_STRIKES = 1
#: §4RX: `socks_connection_failed` is how a clearnet host that does not exist
#: (or refuses) fails over Tor — 37 in 11 days, never remembered, so one
#: guessed domain was dialled 11 times. Tor-side, so it keeps the 1 h TTL.
_HOST_FAIL_MARKERS = ("http2", "timeout", "timed out", "timed_out", "socks_connection_failed")
#: §4RX review: when Tor cannot build circuits EVERY host fails with the same
#: SOCKS error. A SOCKS strike therefore bans a host only when a clearnet page
#: loaded between its failures (Tor worked while this host did not); the time
#: of the last clean clearnet load also tells the log whether Tor is working.
_LAST_CLEARNET_OK = [0.0]
_TOR_OK_WINDOW_S = 600.0


#: §5BD: when a page of each host last loaded. One refused page of a site that just worked (a members' area, a
#: forbidden link) is that PAGE's answer: it closed the whole site for 6 h.
_LOADED: Dict[str, float] = {}
_LOADED_WINDOW_S = 3600.0
#: … but not for ever: refused pages since the last one that loaded, by memo key (a probe's are its own)
_REFUSED_SINCE: Dict[str, int] = {}
_REFUSALS_OF_PAGES = 2


def note_host_loaded(url: str, status=None) -> None:
    """A page of this host loaded (``status``: its HTTP status, None when it is not known)."""
    host = _clearnet_host(url)
    if host and not (isinstance(status, int) and status >= 400):
        _LOADED.pop(host, None)
        _LOADED[host] = time.monotonic()
        for k in [k for k in _REFUSED_SINCE if k.split(_PROBE_SEP)[-1] == host]:
            _REFUSED_SINCE.pop(k, None)
        while len(_LOADED) > 512:
            _LOADED.pop(next(iter(_LOADED)))


def _loaded_recently(host: str) -> bool:
    return host in _LOADED and time.monotonic() - _LOADED[host] < _LOADED_WINDOW_S


def tor_recently_ok(window: float = _TOR_OK_WINDOW_S) -> bool:
    """A clearnet page loaded through the browser in the last `window` s."""
    return _LAST_CLEARNET_OK[0] > 0 and (time.monotonic() - _LAST_CLEARNET_OK[0]) < window


def _clearnet_host(url: str) -> str:
    """``host[:port]`` of a public clearnet URL, or "" — never an onion, and
    never a loopback / private / .local host (§4LH final review: two slow
    starts of a local dev server banned every local port for 6 h)."""
    try:
        p = _urlparse(str(url or ""))
        host = (p.hostname or "").lower()
        port = p.port
    except Exception:  # noqa: BLE001
        return ""
    if not host or host.endswith(".onion") or host.endswith(".local") or host == "localhost":
        return ""
    if any(ord(ch) < 33 for ch in host):
        return ""                                  # §4WJ r2: no real host holds a control character (NUL keys the probe map)
    if "." not in host and ":" not in host:
        return ""                                  # §4RX r2: a container / LAN name, never a Tor-reached site
    try:
        import ipaddress
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            return ""
    except ValueError:
        pass
    return f"{host}:{port}" if port else host


def _host_memo_on() -> bool:
    return os.environ.get("GHOST_DEAD_HOST_MEMO", "1") == "1"


#: §4WJ: a probe's strikes live in a map of their own, under "<request id>\x00<host>" — its own request sees
#: them, no other does, and they can never push an owner's record out of `_HOST_FAILS` (r1: 512 shared slots)
_PROBE_SEP = "\x00"
_PROBE_HOST_FAILS: Dict[str, list] = {}
_PROBE_FAILS_CAP = 128
#: a probe id can come back (a client's own X-Request-ID, `probe-adv-<project>`): its record is short-lived
_PROBE_FAIL_TTL = 1800.0


def _memo_for(key: str) -> Dict[str, list]:
    return _PROBE_HOST_FAILS if _PROBE_SEP in key else _HOST_FAILS


def _memo_key(host: str) -> str:
    """The memo key for ``host`` in the CURRENT request: the host itself, or
    a key of the probe's own when a probe is asking."""
    try:
        from ..utils.logging import request_kind, request_id_context
        if request_kind() == "probe":
            return f"{request_id_context.get() or 'probe'}{_PROBE_SEP}{host}"
    except Exception:  # noqa: BLE001
        pass
    return host


def host_level_block(reason: str) -> bool:
    """A BLOCKED page that speaks for the whole SITE (a refusal or a bot
    challenge) — not a 404 or a 5xx of one page (§4LH final review: two
    mistyped Wikipedia paths banned en.wikipedia.org)."""
    r = str(reason or "")
    return r.startswith(("HTTP 403", "HTTP 429")) or "bot challenge" in r


def _mark_host_failed(url: str, cause: str) -> None:
    """Record a NAVIGATION failure of a repeatable kind (HTTP/2 protocol
    error, navigation timeout) or a site-level block. A selector timeout
    (`Locator.click: Timeout`) is the page's shape, not the site's health,
    and the URL inside a cause is not read as the cause."""
    host = _clearnet_host(url)
    c = str(cause or "")
    if not (host and _host_memo_on()):
        return
    # §4PC: a probe's failures must not ban a host for the owner. §4WJ: they are kept under the probe's OWN
    # request instead of dropped (a probe told nothing dialled one refusing site for 15 minutes, 21 model turns)
    key = _memo_key(host)
    lc = re.sub(r"https?://\S+", " ", c).lower()
    if c.startswith("blocked:"):
        if not host_level_block(c[len("blocked:"):].strip()):
            return
        if "HTTP 403" in c and "bot challenge" not in c and _loaded_recently(host):
            _REFUSED_SINCE[key] = _REFUSED_SINCE.get(key, 0) + 1
            while len(_REFUSED_SINCE) > 512:
                _REFUSED_SINCE.pop(next(iter(_REFUSED_SINCE)))
            if _REFUSED_SINCE[key] <= _REFUSALS_OF_PAGES:
                return                                       # §5BD: the page, not the site
        kind = "block"
    elif ("page.goto" in lc or "net::err_" in lc) and any(m in lc for m in _HOST_FAIL_MARKERS):
        kind = "http2" if "http2" in lc else "timeout"     # socks: the short TTL too
    else:
        return
    ttl = _HOST_TIMEOUT_TTL if kind == "timeout" else _HOST_FAIL_TTL
    memo = _memo_for(key)
    if memo is _PROBE_HOST_FAILS:
        ttl = min(ttl, _PROBE_FAIL_TTL)
    now = time.monotonic()
    rec = memo.get(key)
    # [count, last, cause, ttl, a clearnet load succeeded since the first
    # failure, a strike landed after such a load, any strike was SOCKS (§4RX)]
    socks = "socks_connection_failed" in lc
    if rec is None or (now - rec[1]) >= rec[3]:
        memo[key] = [1, now, c[:120], ttl, False, False, socks]
    else:
        rec[0], rec[1], rec[2], rec[3] = rec[0] + 1, now, c[:120], min(rec[3], ttl)
        rec[5] = rec[5] or rec[4]
        rec[6] = rec[6] or socks
    _cap(memo, lambda h: memo[h][1], limit=_PROBE_FAILS_CAP if memo is _PROBE_HOST_FAILS else 512)


def _mark_host_ok(url: str) -> None:
    host = _clearnet_host(url)
    if host:
        note_host_loaded(url)
        _HOST_FAILS.pop(host, None)
        for k in [k for k in _PROBE_HOST_FAILS if k.endswith(_PROBE_SEP + host)]:
            _PROBE_HOST_FAILS.pop(k, None)                   # the site loads: every probe's record of it goes too
        _LAST_CLEARNET_OK[0] = time.monotonic()
        for rec in (*_HOST_FAILS.values(), *_PROBE_HOST_FAILS.values()):   # Tor works: later failures are the host's
            rec[4] = True


def _dead_host_notice(url: str):
    """A directive message when `url`'s clearnet host failed recently (two strikes, or one site-level block)."""
    host = _clearnet_host(url)
    if not (host and _host_memo_on()):
        return None
    for key in dict.fromkeys((_memo_key(host), host)):       # a probe: its own strikes first, then the owner's
        note = _notice_for(host, _memo_for(key).get(key))
        if note:
            return note
    return None


def _notice_for(host: str, rec):
    if rec is None or (time.monotonic() - rec[1]) >= rec[3]:
        return None
    need = _HOST_BLOCK_STRIKES if str(rec[2]).startswith("blocked:") else _HOST_FAIL_STRIKES
    if rec[0] < need:
        return None
    if len(rec) > 6 and rec[6] and not rec[5]:
        return None                                          # §4RX: a SOCKS strike could be Tor, not the host
    return (f"{host} failed {rec[0]} times in the last few hours ({rec[2][:80]}) — fetching it again "
            f"will fail the same way. Use a DIFFERENT source from your results; if none loads, "
            f"answer from what you have and say which pages could not be read.")




# ── onion addresses that cannot load (§4LG, live probe D2) ─────────────────
# Asked for DuckDuckGo's onion, the agent navigated to the 16-character v2
# address (retired by Tor in Oct 2021), got ERR_SOCKS_CONNECTION_FAILED on it
# and on two other one-off onions, and told the owner "Tor's SOCKS proxy is
# failing for all .onion addresses" while presenting the v2 address as
# "official v3". A v2 address is refused before it is dialled, with the
# reason; a first Tor-layer failure says what it means.
_V2_ONION_LABEL_LEN = 16


def _retired_onion_notice(url: str):
    """A directive message when ``url`` is a v2 (16-character) onion address."""
    try:
        host = (_urlparse(str(url or "")).hostname or "").lower()
    except (ValueError, TypeError):
        return None
    if not host.endswith(".onion"):
        return None
    label = host[: -len(".onion")].rsplit(".", 1)[-1]
    if len(label) != _V2_ONION_LABEL_LEN:
        return None
    return (f"{host} is a v2 onion address (16 characters). Tor removed v2 onion services in October "
            f"2021, so it cannot load anywhere and it is NOT a current address — this says nothing about "
            f"Tor working. Current (v3) addresses are 56 characters; an organisation's current one is "
            f"listed on its own clearnet site. Do not report this address as the official one.")


ONION_FIRST_FAILURE_HINT = (
    "This hidden service did not answer over Tor. For an onion address that means the service is offline "
    "or the address does not exist (onion search results and remembered addresses are often dead or "
    "wrong) — it does NOT mean Tor is broken, so do not diagnose or restart Tor. Use a different "
    "address, ideally one taken from the organisation's own clearnet site.")
