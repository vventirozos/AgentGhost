"""Tor-only egress for the sandbox (§4FU 2026-09-09; the network sidecar, §4XC 2026-12-09).

§4FU put Tor and the iptables rules INSIDE the sandbox container, loaded by a
privileged ``docker exec``. §4XC showed that every such exec resolved its
programs and names through a filesystem the sandbox's own root can write (a
planted ``iptables`` ran with every capability, a planted ``pgrep`` ran as the
exempt uid, ``debian-tor`` edited to uid 0 exempted root on the next load).
Egress now lives in a SIDECAR container that owns the network namespace: its
own read-only image loads the rules before Tor starts, on every start, and the
sandbox only shares the namespace (``network_mode=container:<sidecar>``).

Two halves: the CONFIGURATION (tor_egress.py — pinned as data) and the
CHECKS (docker.py `_enforce_tor_egress` — driven through a fake sandbox and a
fake sidecar whose ``exec_run`` answers the probes). The other egress test
files import `_stub`, `_drive` and `_cmds` from here.
"""
import os
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

from ghost_agent.sandbox import tor_egress as T
from ghost_agent.sandbox.docker import DockerSandbox


# --- the configuration, as data ------------------------------------------

def test_tor_has_trans_dns_and_socks_ports_and_no_user_line():
    # Tor is STARTED as its numeric uid by the entrypoint (setpriv) — never asked to switch
    assert "\nUser " not in T.TORRC
    assert f"TransPort 127.0.0.1:{T.TRANS_PORT}" in T.TORRC
    assert f"DNSPort 127.0.0.1:{T.DNS_PORT}" in T.TORRC
    assert "AutomapHostsOnResolve 1" in T.TORRC and f"VirtualAddrNetworkIPv4 {T.VIRTUAL_NET}" in T.TORRC
    assert f"SocksPort 127.0.0.1:{T.SOCKS_PORT}" in T.TORRC, "the browser and any proxy-aware tool keep a SOCKS port"
    assert f"DataDirectory {T.TOR_DATA}" in T.TORRC and f"Log notice file {T.TOR_LOG}" in T.TORRC


def _table(text, table):
    """The lines of one ``*table`` … ``COMMIT`` block of an iptables-restore file."""
    out, inside = [], False
    for line in text.splitlines():
        if line == f"*{table}":
            inside = True
        elif line == "COMMIT":
            inside = False
        elif inside:
            out.append(line)
    return out


def _nat_rules():
    return [l for l in _table(T.RULES_V4, "nat") if l.startswith(f"-A {T.NAT_CHAIN} ")]


def _filter_rules():
    return [l for l in _table(T.RULES_V4, "filter") if l.startswith(f"-A {T.FILTER_CHAIN} ")]


def test_tors_own_traffic_and_loopback_are_exempted_BEFORE_any_redirect():
    """The contract of the nat chain: exempt first, redirect after. World
    where it fails: Tor's guard connections are redirected into Tor."""
    rules = _nat_rules()
    exempt = [i for i, r in enumerate(rules) if "-j RETURN" in r]
    redirect = [i for i, r in enumerate(rules) if "-j REDIRECT" in r]
    assert exempt and redirect and max(exempt) < min(redirect), rules
    assert any(f"--uid-owner {T.TOR_UID} " in rules[i] for i in exempt)
    assert any("-o lo -j RETURN" in rules[i] for i in exempt)


def test_the_exemption_is_a_NUMBER_never_a_name():
    """§4XC B3: a NAME is resolved through some /etc/passwd at load time — the
    sandbox's root edited `debian-tor` to uid 0 and the next load exempted root."""
    for text in (T.RULES_V4, T.RULES_V6):
        for tok in [l.split("--uid-owner ", 1)[1].split()[0] for l in text.splitlines() if "--uid-owner" in l]:
            assert tok == str(T.TOR_UID), tok


def test_all_tcp_goes_to_the_transport_and_dns_to_the_dnsport():
    rules = _nat_rules()
    assert rules[-1] == f"-A {T.NAT_CHAIN} -p tcp -j REDIRECT --to-ports {T.TRANS_PORT}", "the catch-all TCP redirect must be LAST"
    assert any(f"-p udp -m udp --dport 53 -j REDIRECT --to-ports {T.DNS_PORT}" in r for r in rules)
    assert any(f"-p tcp -m tcp --dport 53 -j REDIRECT --to-ports {T.DNS_PORT}" in r for r in rules)


def test_everything_else_is_rejected_and_ipv6_is_off():
    """UDP other than DNS, ICMP, and every IPv6 packet: no path out."""
    f = _filter_rules()
    assert f[-1].endswith("-j REJECT --reject-with icmp-port-unreachable"), f
    assert any("--state RELATED,ESTABLISHED -j ACCEPT" in r for r in f), "replies to redirected connections must pass"
    assert any(f"--uid-owner {T.TOR_UID} -j ACCEPT" in r for r in f)
    v6 = [l for l in _table(T.RULES_V6, "filter") if l.startswith(f"-A {T.V6_CHAIN} ")]
    assert v6[-1].endswith("-j REJECT") and any("-o lo -j ACCEPT" in r for r in v6)


def test_each_table_declares_its_chain_hooks_output_once_and_commits():
    """A restore file replaces the table in ONE transaction — no flush-then-append
    window. Each chain is declared, hooked into OUTPUT exactly once, committed."""
    for text, table, chain in ((T.RULES_V4, "nat", T.NAT_CHAIN), (T.RULES_V4, "filter", T.FILTER_CHAIN),
                               (T.RULES_V6, "filter", T.V6_CHAIN)):
        lines = _table(text, table)
        assert f":{chain} - [0:0]" in lines, (table, chain)
        assert [l for l in lines if l.startswith("-A OUTPUT ")] == [f"-A OUTPUT -j {chain}"], (table, chain)
    assert T.RULES_V4.count("COMMIT") == 2 and T.RULES_V6.count("COMMIT") == 1


def test_the_verification_request_uses_no_proxy_flags_and_is_not_the_tor_uid():
    """The point is that a PLAIN request is transparently Tor — so it must not
    carry a proxy, and must not run as the uid the rules exempt."""
    cmd = T.verify_cmd()
    assert T.CHECK_URL in cmd
    assert not any("socks" in a or "proxy" in a or a in ("-x", "--preproxy") for a in cmd), cmd
    assert f"--reuid={T.VERIFY_UID}" in cmd and T.VERIFY_UID != T.TOR_UID
    assert cmd[0].startswith("/"), "absolute program path (the sidecar's own image)"


def test_parse_tor_check():
    assert T.parse_tor_check('{"IsTor":true,"IP":"37.221.208.71"}') == (True, "37.221.208.71")
    assert T.parse_tor_check('{"IsTor":false,"IP":"1.2.3.4"}') == (False, "1.2.3.4")
    assert T.parse_tor_check("<html>challenge</html>") == (None, "")
    assert T.parse_tor_check("") == (None, "")


def test_the_probe_commands_are_argv_with_absolute_programs():
    """Every probe runs in the sidecar's read-only image by absolute path —
    nothing a PATH or a shell profile could redirect."""
    for cmd in (T.rules_present_cmd(), T.tor_running_cmd(), T.bootstrapped_cmd(),
                T.verify_cmd(), T.counters_cmd()):
        assert isinstance(cmd, list) and cmd[0].startswith("/"), cmd
    assert f"-u {T.TOR_UID} -x tor" in T.tor_running_cmd()[2]
    assert T.bootstrapped_cmd()[-1] == T.TOR_LOG


# --- the checks, through a fake sandbox + a fake sidecar --------------------

CHROMIUM = "find /root/.cache/ms-playwright"
CHROMIUM_PRESENT = (0, b"/root/.cache/ms-playwright/chromium-1/x/headless_shell\n")
TOR_OK = '{"IsTor":true,"IP":"37.221.208.71"}'
SAVE_OK = ("# Generated by iptables-nft-save v1.8.11 (nf_tables)\n" + T.RULES_V4).encode()
SIDECAR_ID = "sc0000000001"
SIDECAR_STARTED = "2026-12-09T10:00:00.123456789Z"
SANDBOX_STARTED = "2026-12-09T10:00:05.5Z"


#: the HostConfig privilege flags the create path gives a sandbox in the sidecar
#: (cap_drop ALL + the kept set + no-new-privileges) — enforcement checks them (§4XC r1)
CONFINED_PRIVILEGES = {"CapDrop": ["ALL"], "CapAdd": ["CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID"],
                       "SecurityOpt": ["no-new-privileges"], "Privileged": False}


def _sidecar(net_names=("bridge",)):
    sc = MagicMock(name="sidecar")
    sc.id = SIDECAR_ID
    sc.status = "running"
    sc.attrs = {"Config": {"Image": T.SIDECAR_IMAGE},
                "State": {"Status": "running", "StartedAt": SIDECAR_STARTED},
                "NetworkSettings": {"Networks": {n: {} for n in net_names}}}
    return sc


def _stub(workspace, network="bridge"):
    """A sandbox adopted INSIDE a running sidecar (``network="bridge"``, the
    default), or a container on ``host`` / ``none`` networking (no sidecar)."""
    sb = DockerSandbox.__new__(DockerSandbox)
    sb.host_workspace = Path(workspace)
    sb.image = "ghost-agent-base:latest"
    sb.container_name = "ghost-test-egress"
    sb.tor_proxy = "socks5://127.0.0.1:9050"
    sb.network_override = network
    sb.client = MagicMock()
    sb.docker_lib = MagicMock()
    _NF = type("ImageNotFound", (Exception,), {})
    sb.docker_lib.errors.ImageNotFound = _NF
    sb.ImageNotFound = _NF
    sb.NotFound = type("NotFound", (Exception,), {})
    sb.APIError = type("APIError", (Exception,), {})
    sb._lock = threading.Lock()
    sb.container = MagicMock(name="sandbox")
    sb.container.id = "sbx000000001"
    sb.container.status = "running"
    sidecar_mode = network == "bridge"
    sb.container.attrs = {
        "HostConfig": {"NetworkMode": f"container:{SIDECAR_ID}" if sidecar_mode else network,
                       **CONFINED_PRIVILEGES},
        "State": {"Status": "running", "StartedAt": SANDBOX_STARTED},
        # §4XC r2: the confinement check reads the user; r4: the owner label marks a sandbox
        # the agent created (directly in a sidecar it made — never a chained namespace)
        "Config": {"User": "", "Labels": {"ghost.owner_pid": "1", "ghost.owner_boot": "b"}},
        # a container in another container's namespace reports no networks of its own
        "NetworkSettings": {"Networks": {} if sidecar_mode else {network: {}}}}
    sb.sidecar = _sidecar() if sidecar_mode else None

    def _get(name):
        if name == f"{sb.container_name}-net" and sb.sidecar is not None:
            return sb.sidecar
        if name == sb.container_name and sb.container is not None:
            return sb.container
        raise sb.NotFound(name)
    sb.client.containers.get.side_effect = _get
    sb._is_container_ready = MagicMock(return_value=True)
    return sb


def _no_tor_policy(sb):
    """No Tor policy: no sidecar; the sandbox sits on the plain bridge."""
    sb.tor_proxy = None
    sb.sidecar = None
    sb.container.attrs.update({"HostConfig": {"NetworkMode": "bridge"},
                               "NetworkSettings": {"Networks": {"bridge": {}}}})
    return sb


def _text(cmd):
    return " ".join(cmd) if isinstance(cmd, (list, tuple)) else str(cmd)


def _drive(sb, overrides=None, marker_present=True):
    """Every exec — sandbox OR sidecar — is recorded as ``(cmd_text, kwargs)``,
    kwargs carrying ``where`` = "sandbox"/"sidecar". An override key is a
    substring of the command text; its value is the answer or a callable of
    the text. Defaults: marker and Chromium present, the sidecar's rules
    loaded, Tor bootstrapped, verify → IsTor."""
    overrides = overrides or {}
    seen = []

    def _answer(where):
        def _exec(cmd, *a, **k):
            text = _text(cmd)
            seen.append((text, dict(k, where=where)))
            for key, val in overrides.items():
                if key in text:
                    return val(text) if callable(val) else val
            if where == "sidecar":
                if text == _text(T.rules_present_cmd()):
                    return (0, SAVE_OK)
                if "Bootstrapped 100" in text:
                    return (0, b"")
                if T.CHECK_URL in text:
                    return (0, TOR_OK.encode())
                return (0, b"")
            if "test -f /root/.supercharged" in text:
                return (0, b"") if marker_present else (1, b"")
            if CHROMIUM in text:
                return CHROMIUM_PRESENT
            return (0, b"")
        return _exec

    sb.container.exec_run.side_effect = _answer("sandbox")
    if sb.sidecar is not None:
        sb.sidecar.exec_run.side_effect = _answer("sidecar")
    with patch("ghost_agent.sandbox.docker.pretty_log") as plog, \
         patch("ghost_agent.sandbox.docker.time.sleep", lambda *_a: None):
        sb.ensure_running()
    return seen, plog


def _cmds(seen):
    return [c for c, _ in seen]


def _disconnect(sb):
    return sb.client.networks.get.return_value.disconnect


def _logs(plog):
    return " ".join(str(c.args[1]) for c in plog.call_args_list if len(c.args) > 1)


def test_a_joined_sandbox_with_loaded_rules_is_enforced(tmp_path):
    sb = _stub(tmp_path)
    seen, _ = _drive(sb)
    assert sb._egress_state == "enforced" and sb._egress_exit_ip == "37.221.208.71"
    assert not _disconnect(sb).called


def test_no_egress_probe_runs_in_the_sandbox_filesystem(tmp_path):
    """§4XC B1/B2: every egress exec into the SANDBOX resolved its program
    through a filesystem the sandbox's root writes. Now each probe runs in the
    sidecar, and NO exec anywhere is privileged. Fails in any tree that probes
    rules, Tor or the exit through the sandbox container again."""
    sb = _stub(tmp_path)
    seen, _ = _drive(sb, marker_present=False)
    egress = [(c, k) for c, k in seen
              if any(w in c for w in ("iptables", T.CHECK_URL, "Bootstrapped", "setpriv", "pgrep", T.TOR_LOG))
              and "apt-get install" not in c]      # the package LIST names iptables/procps
    assert egress and all(k["where"] == "sidecar" for _c, k in egress), egress
    assert all(k.get("user") == "root" for _c, k in egress)
    assert not any(k.get("privileged") for _c, k in seen), "a privileged exec ran"


def test_the_rules_are_checked_before_bootstrap_is_awaited(tmp_path):
    sb = _stub(tmp_path)
    cmds = _cmds(_drive(sb)[0])
    rules_at = cmds.index(_text(T.rules_present_cmd()))
    boot_at = next(i for i, c in enumerate(cmds) if "Bootstrapped 100" in c)
    verify_at = next(i for i, c in enumerate(cmds) if T.CHECK_URL in c)
    assert rules_at < boot_at < verify_at


def test_host_networking_is_never_enforced_and_says_so(tmp_path):
    """Rules in a shared namespace would rewrite the HOST's traffic."""
    sb = _stub(tmp_path, network="host")
    seen, plog = _drive(sb)
    assert not any("iptables" in c for c in _cmds(seen))
    assert sb._egress_state == "unavailable"
    assert any(c.args and c.args[0] == "Sandbox Egress" and "host networking" in str(c.args[1]) for c in plog.call_args_list)


def test_rules_that_are_not_the_entrypoints_cut_the_SIDECAR_off(tmp_path):
    """A sidecar whose ruleset is empty (or otherwise not what its entrypoint
    loads) is not enforcement: the namespace owner — the SIDECAR, not the
    sandbox — is disconnected, and the state is "blocked"."""
    sb = _stub(tmp_path)
    seen, plog = _drive(sb, {"iptables-nft-save": (0, b"# empty\n")})
    assert sb._egress_state == "blocked" and sb._cut_off is True
    assert _disconnect(sb).call_args.args[0] is sb.sidecar
    assert _disconnect(sb).call_args.kwargs.get("force") is True
    assert not any(T.CHECK_URL in c for c in _cmds(seen)), "verified over rules that were not there"
    assert "rules are not as loaded" in _logs(plog)


def test_a_failed_rules_read_cuts_the_sidecar_off(tmp_path):
    sb = _stub(tmp_path)
    _drive(sb, {"iptables-nft-save": (126, SAVE_OK)})
    assert sb._egress_state == "blocked" and _disconnect(sb).called


def test_an_exemption_for_another_uid_is_not_enforcement(tmp_path):
    """§4XC B3 in the check: rules that ALSO exempt uid 0 carry every required
    line and still leak root's traffic. Fails in any tree whose check only
    looks for the required lines."""
    sb = _stub(tmp_path)
    bad = SAVE_OK.replace(f"-A {T.NAT_CHAIN} -o lo -j RETURN".encode(),
                          f"-A {T.NAT_CHAIN} -m owner --uid-owner 0 -j RETURN\n-A {T.NAT_CHAIN} -o lo -j RETURN".encode())
    assert bad != SAVE_OK
    _drive(sb, {"iptables-nft-save": (0, bad)})
    assert sb._egress_state == "blocked" and _disconnect(sb).called


def test_no_bootstrap_stays_blocked_and_never_touches_the_rules(tmp_path):
    """Fail-closed: Tor that never bootstraps leaves the sandbox OFFLINE,
    not exposed. World where it fails: the timeout path removes the rules
    'so the user is not stuck'."""
    sb = _stub(tmp_path)
    with patch.object(T, "BOOTSTRAP_TIMEOUT_S", 0.0):
        seen, plog = _drive(sb, {"Bootstrapped 100": (1, b"")})
    assert sb._egress_state == "blocked"
    assert not any(w in c for c in _cmds(seen) for w in ("-F", "-X", "-D ", "restore", "flush")), "rules were touched"
    assert not _disconnect(sb).called
    assert "BLOCKED" in _logs(plog)


def test_a_direct_answer_CUTS_THE_CONTAINER_OFF_not_just_labels_it(tmp_path):
    """§4GK round 4. A verification that comes back `IsTor=false` (twice) is a
    MEASURED leak. Labelling it "blocked" writes a string over a live
    network; the namespace owner must be disconnected for real.

    Fails in any tree where the leak branch labels instead of disconnecting."""
    sb = _stub(tmp_path)
    seen, plog = _drive(sb, {T.CHECK_URL: (0, b'{"IsTor":false,"IP":"9.9.9.9"}')})
    assert sb._egress_state == "blocked"
    assert "LEAK" in _logs(plog)
    assert _disconnect(sb).called and _disconnect(sb).call_args.args[0] is sb.sidecar, (
        "the leak branch did not disconnect the namespace owner — a state string "
        "that says 'blocked' over a live network is the fail-open this "
        "module exists to close")


def test_an_unusable_verification_answer_is_enforced_unverified(tmp_path):
    sb = _stub(tmp_path)
    seen, plog = _drive(sb, {T.CHECK_URL: (0, b"<html>challenge</html>")})
    assert sb._egress_state == "enforced"
    assert "no usable answer" in _logs(plog)


def _answers(*seq):
    left = list(seq)

    def _next(_cmd):
        # past the end: a definite leak, so an extra request changes the result
        # (a raise here would be swallowed by the retry's own except)
        v = left.pop(0) if left else (0, b'{"IsTor":false,"IP":"8.8.8.8"}')
        if isinstance(v, Exception):
            raise v
        return v
    return _next, left


def test_an_unusable_answer_is_retried_until_usable(tmp_path):
    sb = _stub(tmp_path)
    nxt, left = _answers((7, b""), (0, b"<html>x</html>"), (0, TOR_OK.encode()))
    _, plog = _drive(sb, {T.CHECK_URL: nxt})
    assert left == [] and sb._egress_state == "enforced"
    assert sb._egress_exit_ip == "37.221.208.71"
    msg = _logs(plog)
    assert "no usable answer" not in msg and "after 2 unusable answer(s): curl exit 7, empty" in msg


def test_a_usable_first_answer_is_not_retried(tmp_path):
    seen, plog = _drive(_stub(tmp_path))
    assert sum(1 for c in _cmds(seen) if T.CHECK_URL in c) == 1
    assert "unusable" not in _logs(plog)


def test_exhausted_retries_log_shapes_and_never_the_text(tmp_path):
    sb = _stub(tmp_path)
    nxt, left = _answers((28, b""), (0, b"<html>9.9.9.9</html>"), (0, b'{"x":"9.9.9.9"}'))
    seen, plog = _drive(sb, {T.CHECK_URL: nxt})
    msg = _logs(plog)
    assert left == [] and sb._egress_state == "enforced"
    probes = [c for c, _k in seen if T.CHECK_URL in c]
    assert len(probes) == 3 and all(f" -m {T.VERIFY_RETRY_TIMEOUT_S} " in c for c in probes[1:])
    warn = [c for c in plog.call_args_list if "no usable answer" in str(c.args[1])]
    assert len(warn) == 1 and warn[0].kwargs.get("no_truncate") is True   # the reasons come last
    assert "curl exit 28, empty" in msg and "html" in msg and "json" in msg and "9.9.9.9" not in msg


def test_a_leak_seen_on_a_retry_is_corroborated_and_cut_off(tmp_path):
    sb = _stub(tmp_path)
    leak = (0, b'{"IsTor":false,"IP":"9.9.9.9"}')
    nxt, left = _answers((7, b""), leak, leak)
    _drive(sb, {T.CHECK_URL: nxt})
    assert left == [] and sb._egress_state == "blocked"
    assert _disconnect(sb).called


def test_a_retry_that_raises_does_not_leave_the_sandbox_blocked(tmp_path):
    sb = _stub(tmp_path)
    nxt, _ = _answers((7, b""), RuntimeError("wedged 9.9.9.9"))
    seen, plog = _drive(sb, {T.CHECK_URL: nxt})
    msg = _logs(plog)
    assert sb._egress_state == "enforced"
    assert sum(1 for c in _cmds(seen) if T.CHECK_URL in c) == 2
    assert "RuntimeError" in msg and "9.9.9.9" not in msg


def test_the_retry_waits_and_is_bounded(tmp_path, monkeypatch):
    """The exec runs with self._lock held: each retry has its own client deadline."""
    sb = _stub(tmp_path)
    nxt, _ = _answers((7, b""), (0, TOR_OK.encode()))
    deadlines, naps = [], []

    def _run(cmd, deadline_s=None, _target=None, **k):
        if T.CHECK_URL in cmd:
            assert _target is sb.sidecar
            deadlines.append(deadline_s)
            return nxt(cmd)
        if cmd == T.rules_present_cmd():
            return (0, SAVE_OK)
        return (0, b"")
    monkeypatch.setattr(sb, "_exec_run", _run, raising=False)
    import ghost_agent.sandbox.docker as D
    monkeypatch.setattr(D.time, "sleep", naps.append)
    monkeypatch.setattr(D, "pretty_log", MagicMock())
    sb._enforce_tor_egress()
    assert sb._egress_state == "enforced"
    assert deadlines == [60.0, 30.0] and naps == [T.VERIFY_RETRY_S]


def test_enforcement_runs_once_per_generation_and_again_after_recreation(tmp_path):
    sb = _stub(tmp_path)
    rules = _text(T.rules_present_cmd())
    seen1, _ = _drive(sb)
    seen2, _ = _drive(sb)
    assert sum(1 for c in _cmds(seen1) if c == rules) == 1
    assert sum(1 for c in _cmds(seen2) if c == rules) == 0, "re-checked on every command"
    # what container recreation does: the generation flags AND the
    # readiness stamp go back to their class defaults
    sb._tor_attempted = False
    sb._env_verified = False
    sb._last_ready_ok = 0.0 if isinstance(getattr(type(sb), '_last_ready_ok', 0.0), float) else False
    seen3, _ = _drive(sb)
    assert sum(1 for c in _cmds(seen3) if c == rules) == 1


def test_without_a_tor_proxy_policy_nothing_is_enforced(tmp_path):
    sb = _no_tor_policy(_stub(tmp_path))
    seen, _ = _drive(sb)
    assert not any("iptables" in c or T.CHECK_URL in c for c in _cmds(seen))
