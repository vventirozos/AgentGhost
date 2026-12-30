"""Web Push for the ghost web client (2026-08-01).

iOS delivers web push ONLY to Home-Screen-installed PWAs over trusted
HTTPS (APNs-backed, standard Web Push API + VAPID) — the in-page bell
cannot reach a locked phone. This module owns the transport:

- VAPID keys: `$GHOST_VAPID_FILE` (default `~/Data/AI/.ghost_vapid.json`,
  0600, generated once out-of-band; NEVER regenerate casually — existing
  subscriptions are bound to the public key and all die with it).
- Subscriptions: `$GHOST_PUSH_SUBS_FILE` (default
  `~/Data/AI/.ghost_push_subs.json`, 0600), keyed by endpoint URL —
  re-subscribing the same device is an upsert, not a duplicate.
- The contact (`sub`) sent with every push: `$GHOST_VAPID_SUB`, else the key file's `sub`,
  else a neutral address (`vapid_sub`). Apple refuses one on localhost or a private name.
- `broadcast()` fans out to every subscription; a 404/410 from the push
  service means the subscription is dead and it is pruned in place.
- `delivery_state()`: did the last send reach a device, or was every device refused?

pywebpush is synchronous (requests-based) — callers on the event loop
must use `broadcast_async` (thread offload), never `broadcast` directly.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("uvicorn.error")

_VAPID_FILE = Path(os.environ.get(
    "GHOST_VAPID_FILE", str(Path.home() / "Data/AI/.ghost_vapid.json")))
_SUBS_FILE = Path(os.environ.get(
    "GHOST_PUSH_SUBS_FILE", str(Path.home() / "Data/AI/.ghost_push_subs.json")))

_lock = threading.Lock()
_vapid_cache: Optional[Dict[str, str]] = None
_vapid_signer = None  # py_vapid.Vapid built from the PEM, cached


def vapid_config() -> Optional[Dict[str, str]]:
    """{'private_key_pem', 'public_key_b64url', 'sub'} or None (push off)."""
    global _vapid_cache
    if _vapid_cache is not None:
        return _vapid_cache
    try:
        data = json.loads(_VAPID_FILE.read_text())
        if data.get("private_key_pem") and data.get("public_key_b64url"):
            _vapid_cache = data
            return data
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning(f"webpush: VAPID file unreadable: {e}")
    return None


# Bound every outbound push. See the call site for why the library's own
# default cannot be relied on.
def _push_timeout_s() -> float:
    """`or 10` survived an EMPTY value but not a malformed one — and this
    module is imported by the interface at startup, so `GHOST_PUSH_HTTP_TIMEOUT=abc`
    crash-looped the daemon (R3 lens A). The R2 push fix joined the family it
    should have avoided."""
    raw = os.environ.get("GHOST_PUSH_HTTP_TIMEOUT")
    try:
        v = float(raw) if raw not in (None, "") else 10.0
    except (TypeError, ValueError):
        logger.warning("GHOST_PUSH_HTTP_TIMEOUT=%r is not a number — using 10", raw)
        return 10.0
    return v if v > 0 else 10.0


_PUSH_TIMEOUT_S = _push_timeout_s()


def public_key() -> Optional[str]:
    """The public key a device subscribes with: the one that belongs to the PRIVATE key, whatever the file's
    own field says (§5BJ: a key file put together by hand can hold two halves of different pairs; every device
    then subscribed to a key nothing here can sign for). The field is the answer only when the PEM is unusable."""
    cfg = vapid_config()
    if cfg is None:
        return None
    try:
        from cryptography.hazmat.primitives import serialization as _ser
        raw = _vapid_key_object().public_key.public_bytes(
            _ser.Encoding.X962, _ser.PublicFormat.UncompressedPoint)
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    except Exception:  # noqa: BLE001 — no usable private key (can_send() says so)
        return cfg["public_key_b64url"]


#: Names that no push service can reach. Apple refuses a `sub` on one of them with 403 BadJwtToken (§5BJ).
_PRIVATE_TLDS = frozenset({"localhost", "local", "localdomain", "internal", "intranet", "lan", "home",
                           "corp", "private", "invalid", "test", "example", "arpa", "onion"})
#: The contact when none is set: names nobody, and is a public domain. The push services see this value.
_DEFAULT_SUB = "mailto:push@example.com"
_sub_warned = False
_SUB_RE = re.compile(r"(?:mailto:[^\s@<>,?]+@|https://)([a-z0-9-]+(?:\.[a-z0-9-]+)+)/?", re.IGNORECASE)


def _usable_sub(value: Any) -> Optional[str]:
    """``value`` as a VAPID contact, or None: `mailto:name@host` or `https://host` with a public host name."""
    m = _SUB_RE.fullmatch(value.strip()) if isinstance(value, str) else None
    if m is None:
        return None
    last = m.group(1).rsplit(".", 1)[1].lower()
    if last in _PRIVATE_TLDS or last.isdigit():
        return None
    return value.strip().rstrip("/")


def vapid_sub() -> str:
    """The contact in every send: GHOST_VAPID_SUB, else the key file's `sub`, else the neutral default."""
    global _sub_warned
    for where, value in (("GHOST_VAPID_SUB", os.environ.get("GHOST_VAPID_SUB")),
                         ("the key file's `sub`", (vapid_config() or {}).get("sub"))):
        usable = _usable_sub(value)
        if usable:
            return usable
        if value and not _sub_warned:
            _sub_warned = True
            logger.warning("webpush: %s is not used: it must be mailto:name@host or https://host, "
                           "with a public host name", where)
    return _DEFAULT_SUB


# ── does push get through? ──────────────────────────────────────────────
#: "ok" = the last send reached a device; "refused" = every device of the last send was refused; "unknown" =
#: nothing sent since the start, or a new device came after a refusal.
_delivery = "unknown"


def delivery_state() -> str:
    return _delivery


def _set_delivery(state: str) -> None:
    global _delivery
    if state != _delivery:
        logger.info("webpush: delivery is now %s (was %s)", state, _delivery)
    _delivery = state


#: address -> "ok" / "refused": the last answer of its push service since the start. An outage is no answer.
_last: Dict[str, str] = {}
_wakes = 0


def last_outcome(endpoint: str) -> str:
    """What the last send to this address met: "ok", "refused" or "unknown"."""
    return _last.get(endpoint, "unknown")


def _note_outcome(endpoint: str, outcome: str) -> None:
    global _wakes
    if outcome == "sent":
        _last[endpoint] = "ok"
        _wakes += 1
    elif outcome in ("refused", "mismatch"):
        _last[endpoint] = "refused"


def wakes() -> int:
    """Grows with every sign that a send may work now: a page posted its address, or a send got through. The
    notice poller, waiting after a refusal or an outage, tries at once when it has grown."""
    return _wakes


def can_send() -> bool:
    """Can this process ACTUALLY send a push right now?

    `public_key()` only proves the VAPID json parses and has two fields —
    a strictly weaker condition than `broadcast()` needs, which additionally
    requires pywebpush importable and `Vapid.from_pem()` to accept the stored
    PEM. With a corrupt PEM the endpoint answered `enabled: true`, the page
    subscribed, the UI showed push as ON, and every send returned 0 with no
    caller checking the return value. That is the SAME defect class the
    2026-08-01 CRITICAL fixed in the sender — the fix landed, but the health
    signal was left on the weaker condition (R2 lens A)."""
    if public_key() is None:
        return False
    return _have_pywebpush() and _vapid_key_object() is not None


def _vapid_key_object():
    """py_vapid.Vapid built from the stored PEM — pywebpush accepts a
    Vapid INSTANCE (or a raw-base64 string or a file path) but NOT PEM
    text: `Vapid.from_string()` b64-decodes and dies on a PEM blob, and
    that ValueError was being swallowed per-endpoint into a debug-level
    "send failed" — push silently dead (2026-08-01 review CRITICAL)."""
    global _vapid_signer
    if _vapid_signer is not None:
        return _vapid_signer
    cfg = vapid_config()
    if cfg is None:
        return None
    try:
        from py_vapid import Vapid
        _vapid_signer = Vapid.from_pem(cfg["private_key_pem"].encode())
    except Exception as e:
        logger.warning(f"webpush: VAPID PEM unusable: {e}")
        return None
    return _vapid_signer


class SubscriptionsUnreadable(RuntimeError):
    """The file exists but could not be parsed. NOT the same as 'no
    subscriptions' — see `_load_subs`."""


def _load_subs() -> Dict[str, Dict[str, Any]]:
    """Absent file -> {}. UNREADABLE file -> raise.

    Both used to return `{}`, and two callers write the result straight back
    (`add_subscription`, and `broadcast`'s dead-subscription prune). So one
    truncated or hand-edited file — or a JSON list where a dict was expected
    — turned into: load {} , add the one new device, save. Every other
    device's push subscription destroyed, silently, on this live multi-device
    deployment (R2 lens A). Fail loudly instead; a refused write keeps the
    file for repair."""
    try:
        data = json.loads(_SUBS_FILE.read_text())
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.warning(f"webpush: subscriptions file UNREADABLE, refusing to "
                       f"overwrite it: {e}")
        raise SubscriptionsUnreadable(str(e) or type(e).__name__) from e
    if not isinstance(data, dict):
        logger.warning("webpush: subscriptions file is %s, not an object — "
                       "refusing to overwrite it", type(data).__name__)
        raise SubscriptionsUnreadable(f"top level is {type(data).__name__}")
    return data


def _load_subs_or_empty() -> Dict[str, Dict[str, Any]]:
    """Read-only callers that must never raise into a request."""
    try:
        return _load_subs()
    except SubscriptionsUnreadable:
        return {}


def _save_subs(subs: Dict[str, Dict[str, Any]]) -> None:
    # 0600 from the first byte: the endpoint+auth+p256dh triple is a
    # bearer capability to push to that device — a create-then-chmod
    # left a world-readable window.
    _SUBS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _SUBS_FILE.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(subs, indent=1))
    tmp.replace(_SUBS_FILE)


def subscription_count() -> int:
    with _lock:
        return len(_load_subs_or_empty())


# Hostnames the browser vendors actually terminate Web Push on. An endpoint
# URL arrives from the CLIENT and is later POSTed to by this daemon, so an
# unconstrained endpoint is a STORED SSRF: whoever can reach
# `/api/push/subscribe` picks a URL, and every later broadcast makes the
# host fetch it — with the daemon's network position, not the caller's.
# `startswith("https://")` was the only check until §4DW (2026-08-29); it
# accepts `https://100.64.0.1:8000/...` (the tailnet), `https://[::1]/`,
# and `https://user:pw@evil/` alike.
#
# It also matters for the no-identity-egress rule: a push POST is keyed,
# non-Tor traffic. Confining it to the four vendor services keeps that
# exception enumerable instead of arbitrary.


# ⚠ STRUCTURAL GUARD ON THE TABLE ITSELF. Every entry must be at least three
# labels. Appending a single bare `"com"` to the tuple above silently turns
# the allowlist into "any .com host" and restores the stored SSRF in full —
# a one-word edit that no host-matching test would notice, because every
# hostile fixture uses a made-up TLD. This fails the import instead.
def _validate_suffix_table(suffixes):
    """Return `suffixes` iff every entry is specific enough to be safe.

    A FUNCTION rather than a bare `assert` so the guard can be executed by a
    test: a bare assertion is unpinnable, because neutering it leaves the
    real table valid and every host-matching test still passes.

    ⚠ AND IT RETURNS THE TABLE, so the call cannot be dropped. Written first
    as a separate statement below the tuple, it had the same problem one
    level up: the guard was correct, the table was correct, and deleting the
    CALL changed nothing observable — that mutant survived the whole suite.
    Making the validated tuple the only way to obtain the table means
    removing the call leaves `_PUSH_HOST_SUFFIXES` undefined and the module
    unimportable. A guard nothing is forced to call is a comment.
    """
    for sfx in suffixes:
        if len(sfx.split(".")) < 3:
            raise ValueError(
                f"push-host suffix {sfx!r} is too short: a suffix of fewer "
                "than three labels allows an entire TLD, which restores the "
                "stored SSRF this allowlist exists to close")
    return tuple(suffixes)


# ⚠ THE TUPLE IS INLINE INSIDE THE CALL, ON PURPOSE.
#
# Written as `_RAW = (...)` followed by `_PUSH_HOST_SUFFIXES =
# _validate_suffix_table(_RAW)`, the guard was still bypassable in one edit:
# assigning the raw tuple directly skips validation, and because the table
# is currently correct NOTHING observable changes — that mutant survived the
# whole suite. There is no name to bypass to now. Removing the call leaves
# the table undefined; widening it trips the guard at import.
_PUSH_HOST_SUFFIXES = _validate_suffix_table((
    "push.services.mozilla.com",   # Firefox
    "web.push.apple.com",          # Safari / iOS PWA — the one in use here
    "notify.windows.com",          # Edge / WNS
    "fcm.googleapis.com",          # Chrome
    "android.googleapis.com",      # Chrome (legacy GCM path)
))

# A hostname, as DNS defines one: letters, digits, hyphens, dot-separated,
# no label starting or ending with a hyphen.
#
# ⚠ THIS IS THE ANTI-BYPASS. `urlsplit` and `requests` disagree about where
# the authority ends when it contains a backslash:
#     urlsplit("https://evil.tld\\.web.push.apple.com/x").hostname
#         -> 'evil.tld\\.web.push.apple.com'   (ends with the allowed suffix!)
#     requests.prepare_url(same)
#         -> 'https://evil.tld/%5C.web.push.apple.com/x'   (POSTs to evil.tld)
# So the suffix check passed on a string that is not the host the request
# actually goes to. Any character DNS cannot carry means the two parsers may
# disagree, so the host must be a legal hostname before its suffix means
# anything. Found by review, 2026-08-29, against the first version of this
# very guard.
_HOSTNAME_RE = re.compile(
    r"\A[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*\Z")


def _push_endpoint_allowed(endpoint: str) -> bool:
    """True only for an https URL on a known push-service host.

    Rejects a userinfo component (`https://evil.tld@web.push.apple.com/` —
    note the direction that actually needs this clause: the part before `@`
    is NOT the host, so the reverse spelling is already caught by the host
    check), an explicit port (a vendor never needs one, and it is how an
    internal service gets addressed), any host that is not a syntactically
    legal hostname, and any host that merely CONTAINS an allowed name
    (`web.push.apple.com.evil.tld`, `xweb.push.apple.com`) by requiring a
    dot-boundary suffix match.
    """
    from urllib.parse import urlsplit
    try:
        u = urlsplit(endpoint)
        # ⚠ INSIDE the try. `urlsplit` is lazy: it does not parse the port
        # until `.port` is read, and an out-of-range port raises ValueError
        # THERE. With this access outside the try, one stored row like
        # `https://web.push.apple.com:99999/x` aborted the whole of
        # `broadcast()` before any device was reached — the guard meant to
        # contain a poisoned row instead let it silence every push.
        if u.scheme != "https" or u.username or u.password or u.port:
            return False
        host = (u.hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if not host or not _HOSTNAME_RE.match(host):
        return False
    return any(host == sfx or host.endswith("." + sfx)
               for sfx in _PUSH_HOST_SUFFIXES)


#: the pages a notification may open (§4XY): a device opens the one it subscribed from
_CLICK_PAGES = {"dash": "/dash", "/dash": "/dash", "classic": "/", "/": "/"}


def click_page(page: Any) -> str:
    """Our own page for a client-supplied name; anything unknown is the classic page."""
    return _CLICK_PAGES.get(page, "/") if isinstance(page, str) else "/"


def add_subscription(subscription: Dict[str, Any], page: Any = None) -> bool:
    """Store (upsert by endpoint). Returns False on a malformed payload."""
    if not isinstance(subscription, dict):
        return False
    endpoint = subscription.get("endpoint")
    keys = subscription.get("keys")
    # §4PR: a non-dict `keys` raised AttributeError (500), and non-string
    # values were stored — a row that fails every broadcast, never pruned
    if (not isinstance(endpoint, str) or not _push_endpoint_allowed(endpoint)
            or not isinstance(keys, dict)
            or not isinstance(keys.get("p256dh"), str) or not keys.get("p256dh")
            or not isinstance(keys.get("auth"), str) or not keys.get("auth")):
        return False
    # only what a send needs (the client dict may carry anything else)
    subscription = {"endpoint": endpoint,
                    "keys": {"p256dh": keys["p256dh"], "auth": keys["auth"]}}
    with _lock:
        try:
            subs = _load_subs()
        except SubscriptionsUnreadable:
            return False      # refuse: writing here destroys every device
        # one browser has ONE endpoint for both pages, and each page posts it again at every start: the page is the
        # one that posted last and named itself. A post that names none (or a name we do not know) keeps what is there.
        old = subs.get(endpoint)
        target = _CLICK_PAGES.get(page) if isinstance(page, str) else None
        if target is None:
            target = click_page(old.get("page")) if isinstance(old, dict) else "/"
        if target != "/":
            subscription["page"] = target
        subs[endpoint] = subscription
        _save_subs(subs)
        global _wakes
        _wakes += 1
        if old is None and _delivery == "refused":
            _set_delivery("unknown")      # a device not tried yet: the sends start again
    return True


def remove_subscription(endpoint: str) -> bool:
    """True = removed; False = no such subscription. A store that cannot be read raises
    SubscriptionsUnreadable and one that cannot be written raises OSError: "not there" and
    "could not look" are different answers (both used to be False)."""
    with _lock:
        subs = _load_subs()
        if endpoint in subs:
            subs.pop(endpoint)
            _save_subs(subs)
            _last.pop(endpoint, None)
            if not subs:
                _set_delivery("unknown")
            return True
    return False


def store_is_readable() -> bool:
    """Can the subscriptions file be read? Distinguishes "malformed payload"
    from "the server refuses to touch a corrupt store" at the API layer."""
    try:
        _load_subs()
        return True
    except SubscriptionsUnreadable:
        return False


_REFUSED_STATUSES = (400, 401, 403)
#: how the push services say "this device was subscribed with another key" (Apple, Chrome, Firefox)
_KEY_MISMATCH_RE = re.compile(r"VapidPkHashMismatch|do not correspond to the credentials|public key mismatch",
                              re.IGNORECASE)
_REASON_RE = re.compile(r'"reason"\s*:\s*"([A-Za-z]{1,40})"')


def _send_one(signer, endpoint: str, sub: Dict[str, Any], payload: str,
              timeout: float) -> "tuple[str, str]":
    """One push to one device: ``(outcome, detail)``.

    outcome: "sent"; "gone" (the device unsubscribed); "mismatch" (it was subscribed with another key);
    "refused" (the push service does not take our request); "failed" (anything else, worth another try)."""
    from pywebpush import webpush, WebPushException
    try:
        webpush(
            subscription_info={"endpoint": endpoint, "keys": sub.get("keys")},   # the address that was CHECKED
            data=payload,
            vapid_private_key=signer,
            vapid_claims={"sub": vapid_sub()},
            ttl=PUSH_TTL_S,
            # ⚠ EXPLICIT. `webpush()`'s own default is timeout=None and it
            # passes that INTO `WebPusher.send`, whose `kwargs.pop(
            # "timeout", 10000)` therefore yields None -> requests.post
            # blocks forever. One unresponsive push endpoint then stalls
            # every later subscription in the broadcast AND parks
            # `_notify_push_poller` permanently — no more pushes, no more
            # watermark acks, and not one further log line (R2 lens A).
            timeout=timeout,
        )
        return "sent", ""
    except WebPushException as e:
        resp = getattr(e, "response", None)
        status = getattr(resp, "status_code", None)
        if status in (404, 410):
            return "gone", str(status)
        body = getattr(resp, "text", "")
        body = body if isinstance(body, str) else ""
        said = _REASON_RE.search(body)
        reason = f"{status}" + (f" {said.group(1)}" if said else "")
        if status in _REFUSED_STATUSES:
            logger.warning(f"webpush: send rejected ({reason}) for one endpoint: {e}")
            return ("mismatch" if _KEY_MISMATCH_RE.search(body) else "refused"), reason
        logger.warning(f"webpush: send failed ({status}): {e}")
        return "failed", reason if status else ""
    except Exception as e:
        logger.warning(f"webpush: send failed: {type(e).__name__}: {e}")
        return "failed", ""


#: how long a push service keeps a push for a device that is off
PUSH_TTL_S = 3600


def _service_of(endpoint: str) -> str:
    from urllib.parse import urlsplit
    return next((s for s in _PUSH_HOST_SUFFIXES if (urlsplit(endpoint).hostname or "").endswith(s)), "")


def _payload_for(sub: Dict[str, Any], title: str, body: str, url: str, tag: str, key: str) -> str:
    # §4XY: the default click target is the page this device subscribed from
    own = click_page(sub.get("page")) if url == "/" else url
    data = {"title": title[:120], "body": body[:400], "url": own, "tag": tag}
    if key:
        data["key"] = key         # sw.js shows pushes with different keys side by side
    return json.dumps(data)


def _drop(endpoints: List[str]) -> None:
    with _lock:
        try:
            fresh = _load_subs()
        except SubscriptionsUnreadable:
            return                # prune later; never rewrite from a bad read
        for ep in endpoints:
            fresh.pop(ep, None)
            _last.pop(ep, None)
        try:
            _save_subs(fresh)
        except OSError as e:      # the sends happened: raised, the caller took them for failed and sent again
            logger.warning("webpush: dead subscriptions not removed: %s: %s", type(e).__name__, e)


def _have_pywebpush() -> bool:
    try:
        from pywebpush import webpush  # noqa: F401
    except ImportError:
        return False
    return True


def _ready_signer(subs: Dict[str, Any]):
    """The signing key, or None with the reason in the log.

    ⚠ The "reached 0 of N" alarm at the bottom of `broadcast` cannot fire from these exits, and they are
    the LIKELIEST ways push dies. Report here too (R3 lens A)."""
    if vapid_config() is None:
        logger.warning("webpush: %d subscription(s) but NO VAPID config — push is off", len(subs))
        return None
    if not _have_pywebpush():
        logger.warning("webpush: pywebpush not installed — push disabled")
        return None
    signer = _vapid_key_object()
    if signer is None:
        logger.warning("webpush: %d subscription(s) but the VAPID key is "
                       "unusable — push is off", len(subs))
    return signer


def broadcast(title: str, body: str, *, url: str = "/", tag: str = "", key: str = "") -> int:
    """Send to every subscription; prune dead ones. Returns sent count.
    ``key``: this alert's own name; alerts with one ``tag`` and different keys do not replace each other.
    BLOCKING (pywebpush/requests) — use broadcast_async on the loop."""
    with _lock:
        subs = _load_subs_or_empty()
    if not subs:
        return 0
    signer = _ready_signer(subs)
    if signer is None:
        return 0
    outcomes: Dict[str, str] = {}
    for endpoint, sub in subs.items():
        # The egress is the sink, so the allowlist is enforced HERE too, not
        # only at `add_subscription`. The subscriptions file predates the
        # ingest check (and is a plain JSON file on disk that anything with
        # write access can edit), so an ingest-only guard would leave every
        # already-stored endpoint — and every future hand-edit — unchecked.
        if not _push_endpoint_allowed(endpoint):
            logger.warning("webpush: refusing non-push-service endpoint %r",
                           endpoint[:80])
            continue
        outcomes[endpoint] = _send_one(signer, endpoint, sub,
                                       _payload_for(sub, title, body, url, tag, key), _PUSH_TIMEOUT_S)[0]
        _note_outcome(endpoint, outcomes[endpoint])
    results = list(outcomes.values())
    sent = results.count("sent")
    if sent == 0:
        logger.warning("webpush: broadcast reached 0 of %d subscription(s) — "
                       "push is not working", len(subs))
    tried = [o for o in results if o != "gone"]
    if sent:
        _set_delivery("ok")
    elif tried and all(o in ("refused", "mismatch") for o in tried):
        _set_delivery("refused")
    # A refusal is the device's fault only when something shows that OUR side is right. A key mismatch: any
    # device that accepted the key. Any other refusal: a device of the SAME push service that got through —
    # one service can refuse what another takes (Apple refused our contact address, Chrome's service did not,
    # and the iPhone was dropped as if it were stale, §5BJ). Else nothing is pruned: it would empty the store.
    accepted_by = {_service_of(ep) for ep, o in outcomes.items() if o == "sent"}
    dead = [ep for ep, o in outcomes.items()
            if o == "gone" or (o == "mismatch" and sent) or (o == "refused" and _service_of(ep) in accepted_by)]
    if dead:
        _drop(dead)
    return sent


_TEST_REASONS = {
    "gone": "The push service no longer knows this device.",
    "mismatch": "This device was registered with another key of the server.",
    "refused": "The push service refuses this server",
    "failed": "The push service did not take the alert",
    "off": "The server has no usable key for alerts.",
    "nolib": "The server cannot send alerts: its Python package pywebpush is missing.",
    "slow": "The push service did not answer in time.",
}


def _test_answer(outcome: str, detail: str = "") -> Dict[str, Any]:
    """What the page is told about a test alert (see `POST /api/push/subscribe`)."""
    if outcome == "sent":
        return {"sent": True}
    words = _TEST_REASONS[outcome]
    if not words.endswith("."):
        words += f" ({detail})." if detail else "."
    return {"sent": False, "reason": words, "stale": outcome in ("gone", "mismatch")}


def send_test(endpoint: str) -> Dict[str, Any]:
    """One alert to THIS stored address; the answer says whether the push service took it. BLOCKING."""
    with _lock:
        subs = _load_subs_or_empty()
    sub = subs.get(endpoint)
    if not isinstance(sub, dict) or not _push_endpoint_allowed(endpoint):
        return _test_answer("gone")
    signer = _ready_signer({endpoint: sub})
    if signer is None:
        return _test_answer("off" if _have_pywebpush() else "nolib")
    outcome, detail = _send_one(
        signer, endpoint, sub,
        _payload_for(sub, "Ghost", "Alerts work on this device.", "/", "ghost-test", ""),
        min(_PUSH_TIMEOUT_S, TEST_TIMEOUT_S))
    _note_outcome(endpoint, outcome)
    if outcome == "sent":
        _set_delivery("ok")
    elif outcome == "refused" and len(subs) == 1:
        _set_delivery("refused")              # with other devices stored it says nothing about them
    elif outcome in ("gone", "mismatch"):
        _drop([endpoint])                     # the page subscribes anew and posts the new address
    return _test_answer(outcome, detail)


#: a test alert is waited for by a page: all of it, connecting included, ends after this long
TEST_TIMEOUT_S = 9.0


async def send_test_async(endpoint: str) -> Dict[str, Any]:
    job = asyncio.ensure_future(asyncio.to_thread(send_test, endpoint))
    done, _ = await asyncio.wait({job}, timeout=TEST_TIMEOUT_S)
    return job.result() if done else _test_answer("slow")


async def broadcast_async(title: str, body: str, *, url: str = "/",
                          tag: str = "", key: str = "") -> int:
    return await asyncio.to_thread(broadcast, title, body, url=url, tag=tag, key=key)
