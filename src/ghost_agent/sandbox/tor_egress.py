"""Transparent Tor for the sandbox — the network-namespace sidecar (§4FU 2026-09-09, §4XC 2026-12-09).

The sandbox reaches the internet only through Tor. §4FU did that with a Tor and
iptables rules INSIDE the sandbox container, loaded by privileged ``docker exec``.
§4XC (reader A, reproduced on a throwaway replica) showed that every such exec
resolved its programs and names through a filesystem the sandbox's own root can
write: a planted ``/usr/local/bin/iptables`` ran with every capability, a planted
``pgrep`` ran as the Tor uid the firewall exempts, and ``debian-tor`` edited to uid 0
in ``/etc/passwd`` made the next rule load exempt ROOT — a plain curl then left with
the host's real address. And a dead Tor stayed "enforced" (the live Tor died on
2026-12-09 and nothing noticed).

So egress moved out of the sandbox's filesystem. A SIDECAR container owns the
network namespace:

  * its own image (``SIDECAR_IMAGE``, never committed from the sandbox), read-only
    root filesystem, no shell the sandbox can reach (separate mount and pid
    namespaces — the sandbox only SHARES the network namespace);
  * its entrypoint loads the v4 and v6 rules with ONE ``iptables-nft-restore`` each
    (atomic — no flush-then-append window) BEFORE Tor starts, on EVERY start of the
    sidecar (a restarted sidecar has a fresh namespace with no rules; rules loaded
    later by the agent would leave a window — measured in the trial: a sandbox
    restarted into a rule-less namespace answered ``IsTor: false``);
  * Tor runs under a restart loop as the NUMERIC uid ``TOR_UID`` via ``setpriv`` with
    no capabilities; the rules exempt that number, never a name;
  * the sandbox is created with ``network_mode=container:<sidecar>``: its first
    process already runs under the rules, and nothing privileged ever runs inside
    the sandbox's filesystem. Published service ports belong to the sidecar.

The sandbox's root cannot reach uid ``TOR_UID`` BECAUSE the sandbox is created with
``cap_drop ALL`` + the kept set (no SETUID/SETGID/NET_RAW), no-new-privileges, and is
never exec'd into as that uid. That condition is FORCED in sidecar mode (the
``GHOST_SANDBOX_DROP_CAPS=0`` opt-out is ignored there) and CHECKED on the live
container before every "enforced" (docker.py ``_sandbox_not_confined``): with SETUID a
sandbox root took uid 101 and sent around the redirect (§4XC review r1). Known limit:
the sandbox shares the sidecar's loopback, so in Tor's ~2 s restart gap it could bind
Tor's ports first — that denies service (traffic loops to the squatter, the TLS check
cannot be faked) but does not leak.

This module holds the CONFIGURATION as data — the torrc, the rules, the entrypoint,
the probes — so it can be pinned without a container. ``sandbox/docker.py`` owns
the sequencing.
"""
from __future__ import annotations

import json
import os
import shlex
from typing import Optional, Tuple

#: The sidecar's image. Built by ``sandbox/Dockerfile.net`` (or frozen once from a
#: verified image); NEVER a tag the agent commits the sandbox into.
SIDECAR_IMAGE = os.environ.get("GHOST_SANDBOX_NET_IMAGE", "ghost-sandbox-net:1")
#: Tor's uid and gid inside the sidecar — numeric, so no passwd file decides them.
TOR_UID = 101
TOR_GID = 103
SOCKS_PORT = 9050
TRANS_PORT = 9040
DNS_PORT = 5353
#: Tor maps .onion names to addresses in this block when resolved through
#: the DNSPort, so a following TCP connection can be recognised at the
#: TransPort (AutomapHostsOnResolve).
VIRTUAL_NET = "10.192.0.0/10"
NAT_CHAIN = "GHOST_TOR"
FILTER_CHAIN = "GHOST_TOR_F"
V6_CHAIN = "GHOST_TOR6"
#: Where Tor's state lives in the sidecar (a named volume: a restart keeps the
#: consensus, so a bootstrap takes seconds, not minutes).
TOR_DATA = "/var/lib/tor"
#: Tor's notice log — on the sidecar's tmpfs, truncated before every Tor start so
#: "Bootstrapped 100" always describes the Tor that is running now.
TOR_LOG = "/tmp/tor-notices.log"
TORRC_PATH = "/tmp/torrc"
BOOTSTRAP_TIMEOUT_S = 75.0
BOOTSTRAP_POLL_S = 2.0
#: An UNUSABLE verification answer (no connection, HTML, another schema) is asked
#: again this many times; a definite IsTor answer is never retried here.
VERIFY_RETRIES = 2
VERIFY_RETRY_S = 3.0
VERIFY_RETRY_TIMEOUT_S = 10
#: Capabilities of the sidecar's entrypoint (root): load the rules, own Tor's data
#: dir, and drop to TOR_UID. Tor itself runs with none.
SIDECAR_CAPS = ("NET_ADMIN", "SETUID", "SETGID", "CHOWN", "FOWNER")
#: The uid the verification request runs as — any uid other than TOR_UID goes
#: through the redirect exactly like sandbox code does.
VERIFY_UID = 65534

TORRC = f"""DataDirectory {TOR_DATA}
SocksPort 127.0.0.1:{SOCKS_PORT}
TransPort 127.0.0.1:{TRANS_PORT}
DNSPort 127.0.0.1:{DNS_PORT}
AutomapHostsOnResolve 1
VirtualAddrNetworkIPv4 {VIRTUAL_NET}
Log notice file {TOR_LOG}
Log notice stdout
"""

#: iptables-restore input. Order inside the nat chain is the contract — Tor's own
#: traffic and loopback must be exempted BEFORE the redirects, or Tor would be sent
#: to itself. §4UY N6: the SOCKS-port rule decides nothing (the next rule RETURNs all
#: loopback anyway) — it COUNTS the connections sandbox code opens to Tor's SocksPort,
#: the one way out the redirect rules never see (`counters_cmd`, `parse_net_counters`).
RULES_V4 = f"""*nat
:{NAT_CHAIN} - [0:0]
-A OUTPUT -j {NAT_CHAIN}
-A {NAT_CHAIN} -m owner --uid-owner {TOR_UID} -j RETURN
-A {NAT_CHAIN} -o lo -p tcp -m tcp --dport {SOCKS_PORT} -j RETURN
-A {NAT_CHAIN} -o lo -j RETURN
-A {NAT_CHAIN} -d 127.0.0.0/8 -j RETURN
-A {NAT_CHAIN} -p udp -m udp --dport 53 -j REDIRECT --to-ports {DNS_PORT}
-A {NAT_CHAIN} -p tcp -m tcp --dport 53 -j REDIRECT --to-ports {DNS_PORT}
-A {NAT_CHAIN} -p tcp -j REDIRECT --to-ports {TRANS_PORT}
COMMIT
*filter
:{FILTER_CHAIN} - [0:0]
-A OUTPUT -j {FILTER_CHAIN}
-A {FILTER_CHAIN} -m owner --uid-owner {TOR_UID} -j ACCEPT
-A {FILTER_CHAIN} -o lo -j ACCEPT
-A {FILTER_CHAIN} -d 127.0.0.0/8 -j ACCEPT
-A {FILTER_CHAIN} -m state --state RELATED,ESTABLISHED -j ACCEPT
-A {FILTER_CHAIN} -j REJECT --reject-with icmp-port-unreachable
COMMIT
"""

RULES_V6 = f"""*filter
:{V6_CHAIN} - [0:0]
-A OUTPUT -j {V6_CHAIN}
-A {V6_CHAIN} -o lo -j ACCEPT
-A {V6_CHAIN} -j REJECT
COMMIT
"""

#: The sidecar's whole program. `set -eu`: a rule load that fails ends the
#: container — the sandbox, which lives in this namespace, then has no network at
#: all (fail-closed by construction). Absolute paths only; the image is trusted.
ENTRYPOINT = f"""set -eu
/usr/sbin/iptables-nft-restore <<'GHOST_RULES_V4'
{RULES_V4}GHOST_RULES_V4
/usr/sbin/ip6tables-nft-restore <<'GHOST_RULES_V6'
{RULES_V6}GHOST_RULES_V6
/bin/mkdir -p {TOR_DATA}
/bin/chown {TOR_UID}:{TOR_GID} {TOR_DATA}
/bin/chmod 700 {TOR_DATA}
/usr/bin/printf '%s' {shlex.quote(TORRC)} > {TORRC_PATH}
echo GHOST_RULES_LOADED
# From here on nothing may end the container: the rules are in, and a sidecar that
# exits takes the sandbox's whole network with it. Tor is simply started again.
set +e
while :; do
  /bin/rm -f {TOR_LOG}
  : > {TOR_LOG}
  /bin/chown {TOR_UID}:{TOR_GID} {TOR_LOG}
  /usr/bin/setpriv --reuid={TOR_UID} --regid={TOR_GID} --clear-groups --inh-caps=-all --no-new-privs \
    /usr/bin/tor --defaults-torrc /dev/null -f {TORRC_PATH} --__ReloadTorrcOnSIGHUP 0 || true
  echo "GHOST_TOR_EXITED"
  /bin/sleep 2
done
"""

#: The one address whose answer is a verdict, not just an echo.
CHECK_URL = "https://check.torproject.org/api/ip"


def sidecar_command() -> list:
    """The sidecar container's command (the entrypoint script, run by /bin/sh of the
    trusted image)."""
    return ["/bin/sh", "-c", ENTRYPOINT]


def rules_present_cmd() -> list:
    """Run IN THE SIDECAR as root: prints the loaded v4 ruleset."""
    return ["/usr/sbin/iptables-nft-save"]


#: every rule line of RULES_V4, as `iptables-nft-save` prints it back.
def _rule_lines_by_table(text: str) -> dict:
    """``{table: [rule line, …]}`` in order, from iptables-save format (``*table`` …
    ``COMMIT``). Comments, chain declarations and policies are not rule lines."""
    tables, cur = {}, None
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if line.startswith("*"):
            cur = line[1:].strip()
            tables.setdefault(cur, [])
        elif line == "COMMIT":
            cur = None
        elif line.startswith(("-A ", "-I ")):
            tables.setdefault(cur or "", []).append(line)
    return tables


#: The rule lines RULES_V4 loads, per table, in order — what iptables-nft-save prints
#: back (measured identical on the sidecar image, iptables v1.8.11).
_RULES_V4_BY_TABLE = _rule_lines_by_table(RULES_V4)


def rules_look_loaded(output) -> bool:
    """True only when the saved IPv4 ruleset is EXACTLY what the entrypoint loads: per
    table, the same rule lines in the same order, and no rule anywhere else (§4XC review
    r2). Presence alone let an extra exemption pass — an ``ACCEPT``/``RETURN`` inserted
    before the redirect, a ``--gid-owner`` or another ``--uid-owner`` exemption, a rule
    in another table. Anything else is not enforcement."""
    if isinstance(output, (bytes, bytearray)):
        output = output.decode("utf-8", "replace")
    have = _rule_lines_by_table(str(output or ""))
    have = {t: lines for t, lines in have.items() if lines}
    return bool(have) and have == _RULES_V4_BY_TABLE


def tor_running_cmd() -> list:
    """Run IN THE SIDECAR: exit 0 when a Tor process runs as TOR_UID."""
    return ["/bin/sh", "-c",
            f"/usr/bin/pgrep -u {TOR_UID} -x tor >/dev/null"]


def bootstrapped_cmd() -> list:
    """Run IN THE SIDECAR: exit 0 once the RUNNING Tor has bootstrapped."""
    return ["/bin/grep", "-q", "Bootstrapped 100", TOR_LOG]


def verify_cmd(timeout_s: int = 30) -> list:
    """Run IN THE SIDECAR as root: a plain request (no proxy flags) from an uid that
    is not Tor's, so it takes the same transparent redirect sandbox code takes."""
    return ["/usr/bin/setpriv", f"--reuid={VERIFY_UID}", f"--regid={VERIFY_UID}",
            "--clear-groups", "--inh-caps=-all", "--no-new-privs",
            "/usr/bin/curl", "-s", "-m", str(int(timeout_s)), CHECK_URL]


def parse_tor_check(output: str) -> Tuple[Optional[bool], str]:
    """``(is_tor, ip)`` from the check endpoint's JSON; ``(None, "")`` when
    the output is not that JSON (blocked, timed out, HTML challenge)."""
    try:
        data = json.loads((output or "").strip())
    except Exception:  # noqa: BLE001
        return None, ""
    if not isinstance(data, dict) or "IsTor" not in data:
        # ⚠ A MISSING KEY IS "DON'T KNOW", NOT "LEAK" (§4GK round 4).
        # `bool(data.get("IsTor"))` made valid JSON without that key read as
        # a confirmed direct answer — and since round 4 a confirmed leak
        # DISCONNECTS the container, so an endpoint that changed its shape
        # would cut the sandbox off its network on every boot. The two
        # unknown shapes (unparseable, and parseable but not this schema)
        # now agree: inconclusive, which the caller treats as
        # enforced-unverified and re-checks next generation.
        return None, ""
    _is_tor = data.get("IsTor")
    if not isinstance(_is_tor, bool):
        return None, str(data.get("IP") or "")
    return _is_tor, str(data.get("IP") or "")


def describe_unusable(code, output: str) -> str:
    """Why a verification answer was unusable, for the log: curl's exit code and
    the answer's SHAPE, never its text (a challenge page can carry an IP)."""
    text = (output or "").strip()
    shape = ("empty" if not text else "html" if text.startswith("<")
             else "json" if text.startswith("{") else "other")
    return f"curl exit {code}, {shape}, {len(text)} chars"


def counters_cmd() -> list:
    """§4UY N6: the nat chain's rules with their exact packet counters. Run IN THE
    SIDECAR (it has NET_ADMIN; the sandbox does not)."""
    return ["/usr/sbin/iptables-nft", "-t", "nat", "-L", NAT_CHAIN, "-v", "-x", "-n"]


def parse_net_counters(output) -> Optional[Tuple[int, bool]]:
    """``(connections, socks_counted)`` from `counters_cmd`'s output: the NEW
    connections the sandbox sent out — every REDIRECT (TCP to the TransPort,
    DNS to the DNSPort) plus the SOCKS-port counting rule. The nat table sees
    the first packet of a connection only, so the packet count IS the
    connection count. ``socks_counted`` is False on a chain loaded before the
    counting rule existed (that sandbox cannot see SOCKS use). None when the
    output is not this chain's listing."""
    if isinstance(output, (bytes, bytearray)):
        output = output.decode("utf-8", "replace")
    text = str(output or "")
    if f"Chain {NAT_CHAIN}" not in text:
        return None
    total, socks = 0, False
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        target = parts[2]
        if target == "REDIRECT":
            total += int(parts[0])
        elif target == "RETURN" and f"dpt:{SOCKS_PORT}" in line:
            total += int(parts[0])
            socks = True
    return total, socks
