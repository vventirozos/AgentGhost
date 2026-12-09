"""Outbound push notifications — the delivery half of the agent's "mouth".

Transports (both optional, both may be configured together):

* **Generic webhook** (``--notify-webhook`` / ``GHOST_NOTIFY_WEBHOOK``) —
  one JSON POST per record: ``{title, body, severity, phase, ts}``.
  Points at anything that accepts JSON (ntfy in JSON mode, a Matrix/Gotify
  bridge, a home-lab relay...).
* **ntfy** (``--notify-ntfy`` / ``GHOST_NOTIFY_NTFY``) — a full topic URL
  (e.g. ``http://ghost.lan:8090/ghost-agent``); plain-text POST with the
  ``Title``/``Priority`` headers ntfy expects.

Egress posture: this module must respect fail-closed Tor. A public target
is only ever reached through the Tor SOCKS proxy (socks5h — DNS inside
Tor); loopback / RFC1918 / CGNAT-Tailscale (100.64/10) / link-local /
``.local``-style LAN hostnames go direct, which the egress guard permits.
With mandatory-tor active and NO tor proxy available, a public target is
skipped outright rather than attempting a direct connect the guard would
(rightly) kill.

Delivery is best-effort by contract: one retry per transport, failures are
logged and swallowed — the durable record already lives in the activity
ledger, and pull consumers (digest, /api/notifications) don't depend on
push succeeding.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Optional

logger = logging.getLogger("GhostAgent")

_TIMEOUT_S = 8.0


def url_needs_tor(url: str) -> bool:
    """True when ``url`` targets a PUBLIC host (must route via Tor under the
    fail-closed posture); False for the hosts ``egress_guard.host_is_local``
    lets go direct — the ONE classifier (§4XC: this module's own copy sent
    number-only hosts and 6to4/Teredo/NAT64 forms of a public address
    direct). Unparseable/hostless → public (fail toward Tor)."""
    from .egress_guard import host_is_local, note_lan_name, url_host
    host = url_host(url)
    if host and host_is_local(host):
        return False
    note_lan_name(host)
    return True


class OutboundNotifier:
    """Push an :class:`ActivityRecord`-shaped payload to the configured
    transports. ``send()`` never raises; ``send_soon()`` is the
    fire-and-forget entry the activity log's ``on_notify`` uses."""

    def __init__(self, webhook_url: Optional[str] = None,
                 ntfy_url: Optional[str] = None,
                 tor_proxy: Optional[str] = None,
                 timeout: float = _TIMEOUT_S,
                 transport=None):
        self.webhook_url = (webhook_url or "").strip() or None
        self.ntfy_url = (ntfy_url or "").strip() or None
        self.tor_proxy = (tor_proxy or "").strip() or None
        self.timeout = float(timeout)
        # Test seam: an httpx-compatible transport injected into every
        # client this notifier builds (httpx.MockTransport in tests).
        self._transport = transport
        self.sent_count = 0
        self.failed_count = 0
        # Strong refs to in-flight fire-and-forget send tasks. asyncio holds
        # only a WEAK ref to a bare create_task result, so a push could be
        # GC-dropped mid-flight; retain until done.
        self._pending: set = set()

    @property
    def configured(self) -> bool:
        return bool(self.webhook_url or self.ntfy_url)

    # -- egress routing ----------------------------------------------------

    def _proxy_for(self, url: str) -> Optional[str]:
        """SOCKS proxy to use for ``url``, or None for direct. Raises
        ``PermissionError`` when the target is public, Tor is mandatory,
        and no proxy exists (caller skips the transport)."""
        if not url_needs_tor(url):
            return None
        if self.tor_proxy:
            from .egress_guard import socks5h
            return socks5h(self.tor_proxy)   # names resolved INSIDE Tor
        raise PermissionError(
            f"public notify target {url!r} with no Tor proxy available")

    # -- delivery ----------------------------------------------------------

    async def _post(self, url: str, *, json_body=None, content=None,
                    headers=None) -> bool:
        from .egress_guard import async_client
        proxy = self._proxy_for(url)
        kwargs = {"timeout": self.timeout}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        async with async_client(proxy=proxy, **kwargs) as client:
            r = await client.post(url, json=json_body, content=content,
                                  headers=headers or {})
            return 200 <= r.status_code < 300

    async def send(self, *, title: str, body: str, severity: str = "notify",
                   phase: str = "", ts: float = 0.0) -> bool:
        """Deliver to every configured transport; True if ANY succeeded.
        One retry per transport. Never raises."""
        if not self.configured:
            return False
        delivered = False
        targets = []
        if self.webhook_url:
            targets.append((self.webhook_url, {
                "json_body": {"title": title, "body": body,
                              "severity": severity, "phase": phase,
                              "ts": ts},
            }))
        if self.ntfy_url:
            targets.append((self.ntfy_url, {
                "content": body.encode("utf-8", "ignore"),
                "headers": {
                    "Title": title.encode("ascii", "ignore").decode("ascii"),
                    "Priority": "high" if severity == "notify" else "default",
                },
            }))
        for url, kwargs in targets:
            for attempt in (1, 2):
                try:
                    if await self._post(url, **kwargs):
                        delivered = True
                        break
                except PermissionError as e:
                    logger.debug("notify skipped: %s", e)
                    break  # routing verdict won't change on retry
                except Exception as e:  # noqa: BLE001
                    if attempt == 2:
                        logger.debug("notify delivery failed (%s): %s",
                                     url, e)
        if delivered:
            self.sent_count += 1
        else:
            self.failed_count += 1
        return delivered

    def send_soon(self, record) -> None:
        """Fire-and-forget delivery of an ActivityRecord (or anything with
        ``phase``/``summary``/``severity``/``ts`` attributes). Safe to call
        from sync code with or without a running event loop; never raises."""
        try:
            phase = getattr(record, "phase", "") or ""
            title = f"Ghost Agent — {phase or 'notification'}"
            kwargs = {
                "title": title,
                "body": getattr(record, "summary", "") or "",
                "severity": getattr(record, "severity", "notify") or "notify",
                "phase": phase,
                "ts": float(getattr(record, "ts", 0.0) or 0.0),
            }
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                t = loop.create_task(self.send(**kwargs))
                self._pending.add(t)
                t.add_done_callback(self._pending.discard)
            else:
                # No loop (sync caller, e.g. a thread) — one daemon thread
                # per push is fine at notification volume.
                threading.Thread(
                    target=lambda: asyncio.run(self.send(**kwargs)),
                    daemon=True,
                ).start()
        except Exception as e:  # noqa: BLE001
            logger.debug("send_soon failed: %s", e)


def notifier_from_config(args=None, *, tor_proxy: Optional[str] = None,
                         transport=None) -> OutboundNotifier:
    """Build a notifier from CLI args (flags win) with env fallbacks
    (``GHOST_NOTIFY_WEBHOOK`` / ``GHOST_NOTIFY_NTFY``)."""
    webhook = getattr(args, "notify_webhook", None) if args is not None else None
    ntfy = getattr(args, "notify_ntfy", None) if args is not None else None
    if not isinstance(webhook, str):
        webhook = None
    if not isinstance(ntfy, str):
        ntfy = None
    return OutboundNotifier(
        webhook_url=webhook or os.getenv("GHOST_NOTIFY_WEBHOOK", ""),
        ntfy_url=ntfy or os.getenv("GHOST_NOTIFY_NTFY", ""),
        tor_proxy=tor_proxy,
        transport=transport,
    )


__all__ = ["OutboundNotifier", "notifier_from_config", "url_needs_tor"]
