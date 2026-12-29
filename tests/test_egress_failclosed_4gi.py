"""§4GI (2026-09-13): when Tor-only egress cannot be established the sandbox
has NO network, not direct network.

§4FU's enforcement was fail-closed only from the moment the iptables rules
went in. Every branch BEFORE that — iptables missing from the image, the
privileged exec refused, an exception before the rules landed — logged an
ERROR, set ``_egress_state = "unavailable"`` and left the container serving
``execute``/browser calls with cleartext egress. Nothing read the flag. Now
``_block_egress_hard`` disconnects the container from every docker network
it is attached to, the state becomes "blocked", and
``egress_is_enforced_or_blocked()`` is the one predicate a tool can consult.

§4XC (2026-12-09): the namespace now belongs to a network SIDECAR, so the
container cut off is the sidecar; the branches are "the sidecar is missing or
the sandbox is not in it", "its rules are not the ones its entrypoint loads",
a corroborated leak, and an exception before the rules were confirmed.

Harness: the sandbox + sidecar fakes of tests/test_sandbox_tor_egress.py. Every pin
names the pre-fix world: no disconnect call, state "unavailable", predicate
False.
"""
import ast
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ghost_agent.sandbox import docker as docker_mod
from tests.test_sandbox_tor_egress import _cmds, _drive, _stub


def _disconnects(sb):
    return sb.client.networks.get.return_value.disconnect.call_args_list


def test_unloaded_rules_disconnect_the_sidecar_from_every_network_and_read_as_blocked(tmp_path):
    """§4XC: the namespace belongs to the SIDECAR, so the cut-off is the
    sidecar's — every docker network it is attached to, forced."""
    sb = _stub(tmp_path)
    sb.sidecar.attrs["NetworkSettings"] = {"Networks": {"ghostnet": {}, "bridge": {}}}
    seen, plog = _drive(sb, {"iptables-nft-save": (0, b"")})
    assert sb._egress_state == "blocked"
    assert sb.egress_is_enforced_or_blocked() is True
    nets = [c.args[0] for c in sb.client.networks.get.call_args_list]
    assert sorted(nets) == ["bridge", "ghostnet"]
    assert len(_disconnects(sb)) == 2
    assert all(c.args[0] is sb.sidecar and c.kwargs.get("force") is True for c in _disconnects(sb))
    assert any("DISCONNECTED" in str(c.args[1]) for c in plog.call_args_list)


def test_a_rules_read_that_fails_disconnects_the_sidecar(tmp_path):
    sb = _stub(tmp_path)
    seen, plog = _drive(sb, {"iptables-nft-save": (1, b"iptables-nft-save: Permission denied")})
    assert sb._egress_state == "blocked"
    assert sb.egress_is_enforced_or_blocked() is True
    assert _disconnects(sb)


def test_a_missing_sidecar_reads_as_blocked_without_a_network(tmp_path, monkeypatch):
    """The sidecar is gone: the sandbox's namespace went with it (loopback
    only) and it reports no networks of its own — blocked by construction,
    flagged cut off so the recreate retries."""
    sb = _stub(tmp_path)
    sb.sidecar = None
    monkeypatch.setattr(docker_mod, "pretty_log", MagicMock())
    sb._enforce_tor_egress()
    assert sb._egress_state == "blocked" and sb._cut_off is True
    assert sb.egress_is_enforced_or_blocked() is True
    assert not _disconnects(sb)


@pytest.mark.parametrize("answer", ["raises", 126, 137])
def test_a_rules_read_that_did_not_run_stops_the_command_and_cuts_off_only_when_it_lasts(tmp_path, answer):
    """§5BB: one docker call without an answer took the network from a healthy pair, and the
    recreate then ended its services. No command runs without an answer; after 3 tries over
    300 s the network is cut off."""
    sb, now = _stub(tmp_path), [1000.0]

    def _boom(cmd):
        if answer == "raises":
            raise RuntimeError("daemon wedged")
        return (answer, b"")
    with patch.object(docker_mod.time, "monotonic", lambda: now[0]):
        for _ in range(4):
            with pytest.raises(docker_mod.SidecarProbeUnknown):
                _drive(sb, {"iptables-nft-save": _boom})
            assert not _disconnects(sb) and sb.egress_is_enforced_or_blocked() is False
            now[0] += 70
        now[0] += 700
        _drive(sb, {"iptables-nft-save": _boom})
    assert sb._egress_state == "blocked" and _disconnects(sb)


def test_an_exception_before_the_rules_land_disconnects_the_container(tmp_path):
    sb = _stub(tmp_path)
    sb._sandbox_not_confined = MagicMock(side_effect=ValueError("a fault of ours"))
    seen, plog = _drive(sb)
    assert sb._egress_state == "blocked"
    assert _disconnects(sb)
    assert any("raised before the rules landed" in str(c.args[1]) for c in plog.call_args_list)


def test_an_exception_after_the_rules_landed_keeps_the_rules_and_does_not_disconnect(tmp_path):
    """The rules are in (fail-closed by themselves); a later hiccup must not
    tear the network down on top."""
    sb = _stub(tmp_path)

    def _boom(cmd):
        raise RuntimeError("verify hiccup")
    from ghost_agent.sandbox import tor_egress as T
    seen, plog = _drive(sb, {T.CHECK_URL: _boom})
    assert sb._egress_state == "blocked"
    assert not _disconnects(sb)


def test_a_disconnect_that_itself_fails_stays_unavailable_and_screams(tmp_path):
    sb = _stub(tmp_path)
    sb.client.networks.get.return_value.disconnect.side_effect = RuntimeError("API down")
    seen, plog = _drive(sb, {"iptables-nft-save": (0, b"")})
    assert sb._egress_state == "unavailable"
    assert sb.egress_is_enforced_or_blocked() is False
    assert any(c.kwargs.get("level") == "CRITICAL" for c in plog.call_args_list)


def test_host_networking_reads_as_not_blocked_and_is_not_disconnected(tmp_path):
    """The one branch that cannot be closed: the container IS the host's
    namespace. The predicate says so; nothing is disconnected."""
    sb = _stub(tmp_path, network="host")
    _drive(sb)
    assert sb._egress_state == "unavailable"
    assert sb.egress_is_enforced_or_blocked() is False
    assert not _disconnects(sb)


def test_the_happy_path_is_unchanged(tmp_path):
    sb = _stub(tmp_path)
    seen, plog = _drive(sb)
    assert sb._egress_state == "enforced"
    assert sb.egress_is_enforced_or_blocked() is True
    assert not _disconnects(sb)


# ── R1 enumeration ───────────────────────────────────────────────────────────

def _egress_state_assignments(tree):
    """Every egress-state TRANSITION, as (function, state, lineno).

    §4GJ round 3 made `_set_egress_state(state, reason="")` the one writer —
    the reason has to travel with the state, or a later branch inherits the
    previous one's remedy. So a transition is now a CALL to that setter, and
    a bare `self._egress_state = …` outside the setter is a bypass: it is
    reported here as a `(function, state, lineno)` row too, so the rules
    below judge it exactly as they judged the old direct assignments.
    """
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and getattr(
                    node.func, "attr", "") == "_set_egress_state":
                arg = node.args[0] if node.args else None
                val = arg.value if isinstance(arg, ast.Constant) else None
                out.append((fn.name, val, node.lineno))
            elif isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Attribute) and t.attr == "_egress_state"
                    for t in node.targets):
                if fn.name == "_set_egress_state":
                    continue          # the setter's own body, not a bypass
                val = node.value.value if isinstance(node.value, ast.Constant) else None
                out.append((fn.name, val, node.lineno))
    return out


def test_the_setter_is_the_only_writer_of_the_egress_state():
    """The class §4GJ round 3 closed: the reason is part of the transition.
    Fails in any tree where a branch assigns `_egress_state` directly again
    and so leaves `_egress_unavailable_reason` holding the last branch's
    remedy."""
    tree = ast.parse(Path(docker_mod.__file__).read_text())
    assert _bare_state_writes(tree) == [], (
        f"bare _egress_state writes bypass the setter: {_bare_state_writes(tree)}")


def _bare_state_writes(tree):
    """Assignments to `_egress_state` outside the one setter. ONE
    implementation, shared with the fires-check below: a fires-check that
    re-implements the rule proves nothing about the rule that runs (the
    §4GJ battery survived a mutant that neutered the assertion because
    nothing else exercised this logic)."""
    return [(fn.name, node.lineno)
            for fn in ast.walk(tree)
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
            and fn.name != "_set_egress_state"
            for node in ast.walk(fn)
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Attribute) and t.attr == "_egress_state"
                for t in node.targets)]


def test_the_setter_enumeration_fires_on_a_bypass():
    """R7-2, through the same helper."""
    bypass = ("class D:\n"
              "    def sneaky(self):\n"
              "        self._egress_state = 'enforced'\n")
    assert _bare_state_writes(ast.parse(bypass)) == [("sneaky", 3)]
    through = ("class D:\n"
               "    def _set_egress_state(self, s, reason=''):\n"
               "        self._egress_state = s\n"
               "    def ok(self):\n"
               "        self._set_egress_state('blocked')\n")
    assert _bare_state_writes(ast.parse(through)) == []


def test_every_egress_state_write_is_enforced_blocked_or_the_two_named_exceptions():
    """`"unavailable"` may be written in exactly three places: the host-mode
    branch of `_enforce_tor_egress` (cannot be closed), the failure tail
    of `_block_egress_hard` (the disconnect itself failed), and its
    holder-unknown head (§4XC r2: cannot tell what to disconnect). Every other
    write is "enforced" or "blocked". A new branch that writes
    "unavailable" anywhere else reddens this."""
    tree = ast.parse(Path(docker_mod.__file__).read_text())
    writes = _egress_state_assignments(tree)
    assert writes, "no _egress_state writes found — the enumeration lost its subject"
    unavailable = sorted((fn, ln) for fn, val, ln in writes if val == "unavailable")
    # §4XC review r2: the third named exception — `_block_egress_hard` cannot tell which
    # container holds the sandbox's network (its mode unreadable, or a daemon error on the
    # owner lookup), so nothing can be claimed cut off
    assert [fn for fn, _ in unavailable] == ["_block_egress_hard", "_block_egress_hard",
                                             "_enforce_tor_egress"], unavailable
    others = [(fn, val) for fn, val, _ in writes if val != "unavailable"]
    # R3 round 2: `_recreate_if_cut_off` resets the state to "" (a NEW
    # generation is about to be provisioned and enforced) — the one allowed
    # reset, in the one function that drops the container.
    # §4MD C1: `_enforce_egress_once` resets it too, when the container was
    # RESTARTED IN PLACE (a new generation) — and enforces in the same call.
    # §4XC: `_rejoin_sidecar` resets it too — the sandbox is restarted into (or
    # recreated inside) the sidecar's current namespace, a new generation.
    # §4XC review r3: `_gate_adopted_sandbox` too — an unconfined adopted container is
    # removed unstarted; the one created in its place is a new generation.
    _resets = ("_recreate_if_cut_off", "_enforce_egress_once", "_rejoin_sidecar", "_gate_adopted_sandbox")
    assert others and all(val in ("enforced", "blocked")
                          or (val == "" and fn in _resets)
                          for fn, val in others), others
    # §5BB: `_enforce_egress_once` resets it a second time, when docker did not answer one of the
    # questions: no command runs and the next one asks again
    assert sorted(fn for fn, val in others if val == "") == sorted(_resets + ("_enforce_egress_once",))
    # ⚠ EVERY BRANCH THAT LEARNS EGRESS IS NOT TOR MUST CUT THE CONTAINER
    # OFF — counted, because a count is what catches a new branch that only
    # LABELS the state. §4GK round 4 added the fourth: a verification that
    # came back `IsTor=false` (a MEASURED leak) used to call
    # `_set_egress_state("blocked")`, which writes a string and touches no
    # network, so the gate answered "blocked" over a container that had just
    # been proven to reach the internet directly with the host's IP.
    enforce = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                   and n.name == "_enforce_tor_egress")
    calls = [n for n in ast.walk(enforce) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "_block_egress_hard"]
    # §4XC: six — not in a sidecar, sidecar missing/not joined, the sandbox's own
    # privileges could step around the rules (review r1), rules not the
    # entrypoint's, a corroborated leak, an exception before the rules landed
    # §5BB: seven — a sidecar that has not answered its rules check for 300 s
    assert len(calls) == 7, len(calls)
    # (Whether the LEAK branch in particular blocks is pinned by execution in
    # tests/test_sandbox_tor_egress.py, which drives the branch and asserts
    # the container was really disconnected — a stronger instrument than any
    # AST rule here, because one legitimate branch above DOES label "blocked"
    # after the rules load successfully.)


def test_the_enumeration_fires_on_a_stray_unavailable_write():
    src = Path(docker_mod.__file__).read_text()
    needle = '            self._set_egress_state("blocked")\n            pretty_log("Sandbox Egress", "Tor-only rules in place'
    assert src.count(needle) == 1
    broken = src.replace(needle, needle.replace('"blocked"', '"unavailable"'))
    writes = _egress_state_assignments(ast.parse(broken))
    unavailable = sorted(fn for fn, val, _ in writes if val == "unavailable")
    assert unavailable != ["_block_egress_hard", "_enforce_tor_egress"]
