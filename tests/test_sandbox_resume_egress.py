"""A RESUMED sandbox is a new egress generation (§4FW, 2026-09-10).

§4FU enforced Tor-only egress "once per container generation" and made the
creation path do it. The resume path returns before that code: it starts a
stopped container and reports it ready. `docker start` gives the container a
FRESH network namespace — the GHOST_TOR rules are gone — and starts none of
its processes, so the in-container Tor is not running either.

Measured on the live box, 2026-09-10 11:56, after a restart that resumed the
sandbox rather than recreating it: `iptables -t nat -S` empty, and a plain
`curl https://check.torproject.org/api/ip` from inside the container
answering {"IsTor": false} with the host's real address. Every guarantee
§4FU shipped was off, silently, from the first restart onwards.

The pins drive the real `_try_resume_stopped` through the same exec stub the
§4FU tests use; the last one enumerates the class so the next path that
starts a container cannot skip the enforcement.
"""
import ast
import inspect
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ghost_agent.sandbox import docker as docker_mod
from ghost_agent.sandbox import tor_egress as T
from ghost_agent.sandbox.docker import DockerSandbox

from tests.test_sandbox_tor_egress import _cmds, _drive, _no_tor_policy, _stub

#: §4XC: the rules are loaded by the network sidecar's entrypoint; what the
#: agent does per generation is CHECK them and verify the exit — the verification
#: request is the one exec that only the enforcement makes.
CHAIN_CREATE = T.CHECK_URL


def _stopped(tmp_path, **kw):
    """A stub whose container is EXITED and whose readiness probe says 'not
    ready' once (the caller's check) and 'ready' after the start — the real
    sequence `_ensure_running_impl` sees when a stopped container resumes."""
    sb = _stub(tmp_path, **kw)
    sb.container.status = "exited"
    sb._is_container_ready = MagicMock(side_effect=[False, True] + [True] * 20)
    return sb


def test_a_resumed_container_gets_the_rules_and_tor_again(tmp_path):
    """World where it fails: the resume path returns after `mark_ready()`,
    as it did until §4FW — the sandbox comes back with an empty nat table
    and direct egress."""
    sb = _stopped(tmp_path)
    seen, plog = _drive(sb)
    assert sb.container.start.called, "the resume path did not run"
    assert sum(1 for c in _cmds(seen) if CHAIN_CREATE in c) == 1, _cmds(seen)
    assert sb._egress_state == "enforced"


def test_the_resume_re_enforces_even_after_an_enforced_generation(tmp_path):
    """The flag §4FU used says 'already done for this container'. A start is
    a new namespace, so the flag must be RESET by the resume, not honoured."""
    sb = _stub(tmp_path)
    first, _ = _drive(sb)                       # created + enforced
    assert sum(1 for c in _cmds(first) if CHAIN_CREATE in c) == 1
    assert sb._tor_attempted is True
    sb.container.status = "exited"              # the box was restarted
    sb._is_container_ready = MagicMock(side_effect=[False, True] + [True] * 20)
    sb._last_ready_ok = 0.0
    second, _ = _drive(sb)
    assert sum(1 for c in _cmds(second) if CHAIN_CREATE in c) == 1, (
        "the resumed generation kept the previous one's flag")


def test_an_unpaused_container_is_covered_too(tmp_path):
    """Pause/unpause keeps the namespace and the processes, so this is a
    no-op re-apply — but the code must not have to know which of the two it
    is doing."""
    sb = _stopped(tmp_path)
    sb.container.status = "paused"
    seen, _ = _drive(sb)
    assert sb.container.unpause.called
    assert sum(1 for c in _cmds(seen) if CHAIN_CREATE in c) == 1


def test_the_flag_is_what_stops_a_re_apply_not_the_readiness_ttl(tmp_path):
    """Once per generation, proven with the TTL fast path OUT OF THE WAY.

    The §4FU pin drove `ensure_running()` twice and read one application —
    but the second call returned at `_ready_is_fresh()` before reaching the
    enforcement at all, so removing the generation flag left that pin green
    (mutation W3, 2026-09-10). Reset the stamp between the drives and the
    flag is the only thing left holding the line: without it the whole check
    (rules, bootstrap, a request to the check endpoint) runs on every command.
    """
    sb = _stub(tmp_path)
    first, _ = _drive(sb)
    assert sum(1 for c in _cmds(first) if CHAIN_CREATE in c) == 1
    sb._last_ready_ok = 0.0          # the TTL cannot mask the second call
    second, _ = _drive(sb)
    assert sum(1 for c in _cmds(second) if CHAIN_CREATE in c) == 0, (
        "the rules were re-applied for a generation already enforced")


def test_without_a_tor_policy_a_resume_enforces_nothing(tmp_path):
    """The discriminating negative: the enforcement is policy-gated, so the
    assertions above are not passing on an unconditional call."""
    sb = _no_tor_policy(_stopped(tmp_path))
    seen, _ = _drive(sb)
    assert sb.container.start.called
    assert not any(T.CHECK_URL in c or "iptables" in c for c in _cmds(seen))


def test_a_resume_outside_a_usable_sidecar_is_refused_so_the_caller_recreates(tmp_path):
    """§4XC: a stopped sandbox can only start inside the running sidecar it was
    created in. With no sidecar image (none can be made) the resume declines —
    starting it would put it in a dead namespace — and nothing is enforced."""
    sb = _stopped(tmp_path)
    sb.sidecar = None
    sb.client.images.get.side_effect = sb.ImageNotFound("no such image")
    with patch("ghost_agent.sandbox.docker.pretty_log"), \
         patch("ghost_agent.sandbox.docker.time.sleep", lambda *_a: None):
        assert sb._try_resume_stopped() is False
    assert not sb.container.start.called


def test_a_resume_that_never_becomes_ready_enforces_nothing(tmp_path):
    """Fail-closed ordering: a container that did not come back is
    recreated by the caller, and the recreation path does the enforcing."""
    sb = _stub(tmp_path)
    sb.container.status = "exited"
    sb._is_container_ready = MagicMock(return_value=False)
    with patch("ghost_agent.sandbox.docker.pretty_log"), \
         patch("ghost_agent.sandbox.docker.time.sleep", lambda *_a: None):
        assert sb._try_resume_stopped() is False
    assert sb._egress_state == ""


# --- the class, not the site ----------------------------------------------

_START_METHODS = {"start", "unpause", "restart"}
#: Local names docker.py binds a container handle to. A rename drops the
#: enumeration's count and reds the assertion below rather than silently
#: shrinking what it checks.
_CONTAINER_NAMES = {"c", "container", "old", "sc"}


def _starts_a_container(fn) -> bool:
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if (isinstance(f, ast.Attribute) and f.attr in _START_METHODS
                and isinstance(f.value, ast.Name)
                and f.value.id in _CONTAINER_NAMES):
            return True
        if (isinstance(f, ast.Attribute) and f.attr in ("run", "create")
                and isinstance(f.value, ast.Attribute)
                and f.value.attr == "containers"):
            return True
    return False


def _start_rule_violations(tree):
    """(starters, violations) over docker.py. A function that starts or creates
    a container must, in the same function, EITHER enforce the egress
    (`_enforce_egress_once`) OR — when it starts the network SIDECAR — wait for
    the sidecar's own rules (`_wait_sidecar_rules`) OR — when it restarts the
    sandbox into a sidecar's new namespace — reset the generation flag
    (`_tor_attempted = False`) and be called only from `_ensure_running_impl`,
    whose tail enforces. ONE implementation, shared with the fires check."""
    fns = [fn for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))]
    callers = {}
    for fn in fns:
        for n in ast.walk(fn):
            if isinstance(n, ast.Call):
                callers.setdefault(getattr(n.func, "attr", ""), set()).add(fn.name)
    starters, bad = [], []
    for fn in fns:
        if not _starts_a_container(fn):
            continue
        starters.append(fn.name)
        calls = {getattr(n.func, "attr", "") for n in ast.walk(fn) if isinstance(n, ast.Call)}
        resets = any(isinstance(n, ast.Assign) and any(ast.unparse(t) == "self._tor_attempted" for t in n.targets)
                     and isinstance(n.value, ast.Constant) and n.value.value is False for n in ast.walk(fn))
        if "_enforce_egress_once" in calls or "_wait_sidecar_rules" in calls:
            continue
        if resets and callers.get(fn.name) == {"_ensure_running_impl"}:
            continue
        bad.append(fn.name)
    return starters, bad


def test_every_path_that_starts_a_container_enforces_the_egress():
    """The defect, as a rule: creation enforced and resume did not. Any new
    path that starts or creates a container must keep the egress closed in
    the same function (see `_start_rule_violations`)."""
    starters, bad = _start_rule_violations(ast.parse(inspect.getsource(docker_mod)))
    assert bad == [], f"started a container without enforcing the egress: {bad}"
    assert set(starters) == {"_try_resume_stopped", "_ensure_running_impl", "_ensure_sidecar",
                             "_rejoin_sidecar"}, (
        f"the start-path enumeration no longer sees every path: {starters}")


def test_the_start_rule_fires():
    base = ("class D:\n"
            "    def _ensure_running_impl(self):\n"
            "        self.bounce()\n"
            "    def bounce(self):\n"
            "        c = self.container\n"
            "        self._tor_attempted = False\n"
            "        c.restart()\n")
    assert _start_rule_violations(ast.parse(base))[1] == []
    # without the reset
    assert _start_rule_violations(ast.parse(base.replace("self._tor_attempted = False", "pass")))[1] == ["bounce"]
    # called from somewhere that does not enforce
    other = base + "    def elsewhere(self):\n        self.bounce()\n"
    assert _start_rule_violations(ast.parse(other))[1] == ["bounce"]
    # a sidecar starter that does not wait for its rules
    sc = ("class D:\n    def make(self):\n        self.client.containers.run(image='x')\n")
    assert _start_rule_violations(ast.parse(sc))[1] == ["make"]


def test_the_enforcement_entry_point_is_the_only_caller_of_the_worker():
    """One implementation: `_enforce_tor_egress` is invoked through the
    guarded entry point, never directly, so the generation flag cannot be
    bypassed."""
    tree = ast.parse(inspect.getsource(docker_mod))
    callers = [fn.name for fn in ast.walk(tree)
               if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
               and fn.name != "_enforce_egress_once"
               and any(getattr(n.func, "attr", "") == "_enforce_tor_egress"
                       for n in ast.walk(fn) if isinstance(n, ast.Call))]
    assert callers == [], callers


def test_the_policy_attribute_is_real_not_only_a_class_default():
    """`tor_proxy` has a class default so a `__new__` stub can reach the
    resume path — but the real constructor must still bind it, or every
    sandbox would silently run with no egress policy."""
    src = inspect.getsource(DockerSandbox.__init__)
    assert "self.tor_proxy" in src and DockerSandbox.tor_proxy is None
