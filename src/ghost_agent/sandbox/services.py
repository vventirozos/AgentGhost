"""Supervised long-lived services inside the sandbox container (2026-07-11).

``execute`` wraps every command in ``timeout -k 5s <t>s`` and the container
is PID-isolated, so before this module the agent could BUILD a web app but
never KEEP it running — anything it started died with the exec (600 s cap),
and the 2026-07 feature survey called the gap out explicitly ("build and
host me a dashboard" is implied by the toolset and impossible).

The trick: the sandbox container is persistent (``sleep infinity``), and a
``setsid nohup``-detached process re-parents to the container's PID 1 when
its exec shell exits — so it survives the exec, the turn, and even agent
restarts (the container outlives the agent process). This module makes that
a *supervised* capability instead of an accident:

* one command script + pidfile + logfile per service under
  ``/workspace/.services/`` (host-visible via the bind mount, so the
  registry and logs are plain files the agent/operator can read);
* start / stop / restart / status / logs with liveness (``kill -0``) and an
  optional TCP port probe;
* hard rails: bounded service count, name whitelist, and the
  mock-server guard — ports 8000/8088 (the agent's own API / upstream LLM
  — the sandbox-loopback blind spot), 8080 (NetMon) and 9050 (Tor) are
  refused, as is any command that references 127.0.0.1:8000/:8088.

Reachability: in-sandbox consumers (the ``browser`` tool's embedded runner,
``execute``) reach a service at ``http://127.0.0.1:<port>`` — the browser's
SSRF guard admits loopback ports that appear in this registry (see
``active_service_ports``). Operator access from the HOST depends on the
sandbox network mode: ``host`` mode (an explicit choice since §4KF) exposes the port
directly; ``bridge`` mode (macOS default) publishes the
``GHOST_SANDBOX_SERVICE_PORTS`` range (default 8100-8104) to
``127.0.0.1`` when the container is (re)created.
"""

from __future__ import annotations

import json
import logging
import os
import posixpath
import re
import secrets
import shlex
import threading
import time
from pathlib import Path

# A service/job registry is a few KB; anything larger is an attack.
_REGISTRY_MAX_BYTES = 8 * 1024 * 1024
from typing import Dict, FrozenSet, Optional

logger = logging.getLogger("GhostAgent")

SERVICES_DIRNAME = ".services"
CONTAINER_SERVICES_DIR = "/workspace/.services"
CONTAINER_WORKDIR = "/workspace"

# 8000/8088: the agent's API / upstream LLM — inside the sandbox these are
# NOT reachable and standing in for them is the forbidden mock-server
# pathology (see tools/execute.py's guard). 8080: NetMon on this host
# (host-network Linux would collide). 9050/9051: Tor SOCKS + CONTROL port.
# 9051 matters for defence-in-depth: a registered service on 9051 lands in
# active_service_ports, which the browser SSRF allowlist consults — and the
# browser guard explicitly names 127.0.0.1:9051 (Tor control) as must-block.
BLOCKED_PORTS: FrozenSet[int] = frozenset({8000, 8080, 8088, 9050, 9051})
SUGGESTED_PORTS = "8100-8104"

# Operator helpers that put a published sandbox port on the tailnet
# (2026-07-12). Exposing a service to the network is a HOST action, run by
# the operator — the agent lives in the sandbox and cannot (and should not)
# flip `tailscale serve` itself. The service report points here; the script
# self-discovers the tailscale CLI + tailnet name. Overridable for a host
# whose ops scripts live elsewhere.
# 2026-12-18: ONE script, `remote.sh serve|funnel|off|status` (it replaced
# serve-remote.sh / unserve-remote.sh). The two names below are COMMAND
# PREFIXES, written before a port: `<prefix> 8100`.
# §5AK: the default is THIS checkout's own `bin/remote.sh`, so the path the
# agent prints exists on every host. It was one host's absolute path before,
# and a second host printed a command that did not exist there.
_OWN_REMOTE_SCRIPT = str(Path(__file__).resolve().parents[3] / "bin" / "remote.sh")
REMOTE_SCRIPT = os.environ.get("GHOST_REMOTE_SCRIPT") or _OWN_REMOTE_SCRIPT
# Quoted for the shell: the owner pastes the line, and a checkout may live in a folder with a space in its name.
REMOTE_SERVE_SCRIPT = os.environ.get("GHOST_REMOTE_SERVE_SCRIPT") or f"{shlex.quote(REMOTE_SCRIPT)} serve"
REMOTE_UNSERVE_SCRIPT = os.environ.get("GHOST_REMOTE_UNSERVE_SCRIPT") or f"{shlex.quote(REMOTE_SCRIPT)} off"

MAX_SERVICES = 5
#: §4UY C13: at the cap, on the OWNER's own turn, a conversation's (project-less) server IDLE this long (no start,
#: status/logs by name, or line in its log) is stopped to make room
STALE_SERVER_S = 24 * 3600
#: §4XD M2 (operator): a row DEAD this long (best-known death: its last sign of life) is removed by maintenance
DEAD_ROW_MAX_AGE_S = 7 * 86400
#: §4XD M2: a dead row's $GHOST_SERVICE_TOKEN still authenticates this long after the death became KNOWN (the
#: crash → restart window); refused after that, and at once when the row is removed
DEAD_TOKEN_GRACE_S = 600
#: §4XD r1: the reaper records every service row's liveness this often (dead_since / its clearing), so the token
#: check — which does NO container work — answers from a reading at most this old
LIVENESS_SWEEP_EVERY_S = 300.0
#: §4XD r2 m-2: how long a launching row (no pid recorded yet) authenticates its token from its start
LAUNCH_TOKEN_WINDOW_S = 120.0
#: §4XD r1: the most a shutdown spends reading service liveness; rows not read in time count as live (keep)
_LIVE_COUNT_BUDGET_S = 20.0
# ⚠ `--` IS ILLEGAL IN A BARE NAME. `_file_stem` maps `project:service` to
# `project--service`, so a bare name containing `--` collides with a scoped
# key: `acme:api` and `acme--api` both validate and both derive the stem
# `acme--api`. Demonstrated 2026-08-30: `purge_state('acme--api')` deleted
# `acme:api`'s saved state and `logs('acme--api')` returned its log.
#: §5BB (operator): the most a service's log keeps, the newest part of it.
SERVICE_LOG_MAX_BYTES = 200 * 1000 * 1000
#: First line of a log that lost its older part (written by `_LOG_KEEPER_PL`).
_LOG_DROPPED = "[older lines were dropped: a service's log keeps its newest part, at most "
#: Starts the service with its output in a pipe, and a small process of its own that writes the pipe to the log
#: (stdout of this launcher, opened by the shell for appending). So the limit holds for a program that writes
#: gigabytes a second and for one that never reopens its output, and nothing of the agent has to run for it.
#: * The service keeps the pid of the launcher (`exec`). The writer is nobody's child (two forks: a service that
#:   waits for all its children would wait for it for ever) and has a session of its own, so a stop does not end it:
#:   it ends by itself when the last process holding the pipe has ended, with everything written.
#: * At the limit the newest half moves to the start of the same file and the rest is cut off: the file stays the
#:   same one for a reader that has it open, and at no moment does it take more than the limit.
#: * A write that fails (disk full) loses that output, said in the log later; the service never notices.
#: * perl: part of every Debian image, a few MB of memory, and it can rename itself, so `pkill python` spares it.
_LOG_KEEPER_PL = r"""
my $cap=shift; my ($r,$w); my $k;
if (pipe($r,$w) and defined($k=fork)) {
  if (!$k) {
    my $g=fork; exit(defined $g ? 0 : 1) if !defined $g or $g;
    require POSIX; POSIX::setsid(); $0="ghost-service-log"; chdir "/";
    $SIG{$_}="IGNORE" for qw(TERM INT HUP QUIT PIPE USR1 USR2);
    close $w; open STDIN,"<","/dev/null"; open STDERR,">","/dev/null";
    eval { fcntl($r,1031,1<<20) };
    my ($n,$lost,$b,$got)=(-s STDOUT||0,0);
    my $head="__HEAD__".int($cap/1e6)." MB]
";
    my $put=sub { my ($d,$o)=($_[0],0);
      while ($o<length $d) { my $m=syswrite(STDOUT,$d,length($d)-$o,$o); return $o if !$m; $o+=$m; $n+=$m }
      return $o };
    my $shrink=sub { $n=-s STDOUT; return if $n+$got<=$cap;
      my ($ok,$to,$x)=(0,length $head); my $from=$n-int($cap/2);
      if ($from>$to and open(my $f,"+<","/proc/self/fd/1")) {
        sysseek($f,$from,0); sysread($f,$x,65536); my $i=index($x,"
"); $from+=$i+1 if $i>=0;
        sysseek($f,0,0); $ok=(syswrite($f,$head)||0)==$to;
        while ($ok and $from<$n) { sysseek($f,$from,0); my $m=sysread($f,$x,4<<20); if (!$m) { $ok=0; last }
          sysseek($f,$to,0); $ok=(syswrite($f,$x)||0)==$m; $from+=$m; $to+=$m }
        $ok&&=truncate($f,$to); $n=$to if $ok }
      if (!$ok) { truncate(STDOUT,0); $n=0; $put->($head) } };
    my $most=$cap/8<1<<20 ? int($cap/8) : 1<<20;
    while (1) { $got=sysread($r,$b,$most); if (!defined $got) { next if $!{EINTR}; last } last if !$got;
      $shrink->() if $n+$got+200>$cap;
      if ($lost) { my $s="
[$lost bytes of output were lost here: the log could not be written, disk full?]
";
        $lost=0 if $put->($s)==length $s }
      $lost+=$got-$put->($b) }
    exit 0 }
  waitpid($k,0);
  if (!$?) { open(STDOUT,">&",$w); open(STDERR,">&",$w) }
  close $w; close $r }
exec { $ARGV[0] } @ARGV; exit 127;
""".replace("__HEAD__", _LOG_DROPPED).strip()

from . import registry_guard as _rg  # noqa: E402 — ONE home for pid/port/kill rules (§4GI)
from ..utils.logging import Icons, pretty_log  # noqa: E402 — the §4GI operator lines

_NAME_RE = _rg.NAME_RE
_FORBIDDEN_CMD_RE = re.compile(
    r"(?:127\.0\.0\.1|localhost|0\.0\.0\.0)\s*:\s*(?:8000|8088)\b")
_MAX_CMD_CHARS = 4000
_LOG_TAIL_BYTES = 8 * 1024


def _port_free(port: int) -> bool:
    """Best-effort: can 127.0.0.1:<port> be bound right now? Used to filter
    the publish list — see ``publishable_service_ports``."""
    import socket
    s = socket.socket()
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", int(port)))
        return True
    except OSError:
        return False
    finally:
        try:
            s.close()
        except OSError:
            pass


def publishable_service_ports(spec: Optional[str] = None) -> list:
    """``default_service_ports`` minus any port already taken on the host.

    Publishing a taken port makes ``containers.run`` fail OUTRIGHT (and
    leaves a created-but-unstarted container behind), so we filter first.
    This is not a corner case: a second agent instance — a throwaway for an
    ablation, or the test suite — cannot publish the same fixed host ports as
    the one already running, and must degrade to no-published-ports rather
    than failing to get a sandbox at all. The (rarer) bind race between this
    check and ``containers.run`` is handled by docker.py's retry.
    """
    return [p for p in default_service_ports(spec) if _port_free(p)]


def is_published_port(port: int, spec: Optional[str] = None,
                      published_ports: Optional[set] = None) -> bool:
    """True when docker publishes ``port`` to the host loopback — reachable at
    ``127.0.0.1:<port>`` on the host and thus a candidate for remote exposure.

    ``published_ports`` is the set docker ACTUALLY published for the live
    container (from the docker manager). When supplied it is authoritative;
    pass it whenever a manager is in reach. It matters in the ≥2-instance case
    (2026-07-15): a second agent — a throwaway for an ablation, the test suite
    — filters the already-taken ports out of its publish list, so it publishes
    NOTHING, yet the configured-range fallback below would still report the
    port as published and point the operator at the FIRST instance's forwarder.
    With no manager in reach, we fall back to the CONFIGURED range (the old
    behaviour): the single-instance common case, where free-at-create ⇒
    published."""
    try:
        p = int(port)
    except Exception:
        return False
    if published_ports is not None:
        return p in published_ports
    return p in set(default_service_ports(spec))


#: §4XO (probe D1, req e0d3c676): the route the agent can take ITSELF to keep a page up for other devices — the
#: start/url answers named only a host script, so the model handed the owner a command with a placeholder host.
STATIC_PUBLISH_ROUTE = (
    "Or, when the owner wants it to stay up on other devices, publish it yourself — inside a project, in a turn "
    "the owner asked for (unattended task turns and probes are refused keep/deploy): a static page (HTML/JS/CSS) "
    "goes to `lab create template=static-site` → `lab keep` with params.app {name} only → `lab deploy` "
    "params.folder = the folder holding its index.html (\".\" when that is the project folder) — a tailnet URL; "
    "a kept lab is production, so only on the owner's word.")


def file_server_root(command, workdir: str) -> str:
    """The folder a plain file server serves (§4XO probe 89): its OWN segment's `--directory X` / `-d X` (python
    http.server) or `-t X` (php -S), after any `cd X` segments before it, resolved against ``workdir``; ``workdir``
    when the command runs no plain file server or a folder is not literal. A page URL built from the workdir alone
    pointed the end-of-turn web check at /probe_mod/index.html on a server rooted at probe_mod. (r12: another
    program's `-d` in a chained command, and `cd www && … -d dist`, were read wrong.)"""
    cur = str(workdir or "").rstrip("/") or "/"
    _lit = r"(['\"]?)([^\s'\";&|]+)\1"
    for seg in re.split(r"&&|\|\||;|&|\|", str(command or "")):
        m = re.match(r"\s*cd\s+" + _lit + r"\s*$", seg)
        if m:
            if re.search(r"[$`~]|^-", m.group(2)):
                return str(workdir or "").rstrip("/") or "/"
            cur = posixpath.normpath(posixpath.join(cur, m.group(2)))
            continue
        if re.search(r"\bhttp\.server\b", seg):
            d = re.search(r"(?:--directory(?:=|\s+)|(?<![\w-])-d\s+)" + _lit, seg)
        elif re.search(r"\bphp\s+-S\b", seg):
            d = re.search(r"\s-t\s+" + _lit, seg)
        else:
            continue
        if d is None:
            return cur
        if re.search(r"[$`~]", d.group(2)):
            return str(workdir or "").rstrip("/") or "/"
        return posixpath.normpath(posixpath.join(cur, d.group(2)))
    return str(workdir or "").rstrip("/") or "/"


def remote_access_hint(port: int) -> str:
    """Operator recipe for reaching a published sandbox service from another
    device on the tailnet (2026-07-12). Assumes the app binds 0.0.0.0 (the
    manager exports ``HOST``/``PORT`` for it) so docker's bridge-publish
    actually forwards. The exposure step is a HOST action; see
    ``REMOTE_SERVE_SCRIPT``."""
    return (
        f"Remote access: published to the host at http://127.0.0.1:{port}. "
        f"To reach it from another device on your tailnet, run ON THE HOST:\n"
        f"    {REMOTE_SERVE_SCRIPT} {port}\n"
        f"→ serves https://<this-host>.<tailnet>.ts.net:{port}/ "
        f"(tear down: {REMOTE_UNSERVE_SCRIPT} {port}). The app must bind "
        f"0.0.0.0 — HOST=0.0.0.0 and PORT={port} are exported for it. "
        f"The script is the owner's to run (it is not in the sandbox), and <this-host>.<tailnet> is a "
        f"placeholder, not an address to hand on. " + STATIC_PUBLISH_ROUTE
    )


# (The service texts below go into TOOL RESULTS. Until §4KT the evidence
# digest read every line of them for failure words, and a warning that said
# "cannot" made a successful start an "error hit"; a service report is
# content now and is not scanned — the plain wording is kept.)
def unpublished_port_warning(port: int, published_ports: Optional[set] = None,
                             spec: Optional[str] = None,
                             command: Optional[str] = None,
                             workdir: Optional[str] = None) -> str:
    """The other half of ``remote_access_hint`` (2026-09-03). A service on a
    port docker did NOT publish is reachable ONLY inside the sandbox: the
    in-sandbox browser and execute see it, the operator's browser does not,
    and ``remote.sh serve <port>`` maps the tailnet onto an empty host port.
    Live: the model started ``python3 -m http.server 8899`` (a port it chose
    itself), the report said only "listening ✓", and the operator spent the
    afternoon wondering why the serve script gave nothing. Says so, and steers
    the next start back to the published range."""
    if published_ports:
        span = ",".join(str(p) for p in sorted(published_ports))
    elif published_ports is None:
        span = spec or os.environ.get("GHOST_SANDBOX_SERVICE_PORTS", SUGGESTED_PORTS)
    else:
        span = "none"
    _suggest = (span if published_ports else
                os.environ.get("GHOST_SANDBOX_SERVICE_PORTS", SUGGESTED_PORTS))   # live probe 12-10: the configured range
    _stored = ""
    if command:
        _stored = (f"\nStored command: {command}"
                   + (f"\nStored workdir: {workdir}" if workdir else ""))
    return (
        f"⚠ NOT reachable from the host: port {port} is not published by the "
        f"sandbox (published: {span}), so http://127.0.0.1:{port} exists only "
        f"INSIDE the sandbox — the user's browser can't open it and "
        f"`{REMOTE_SERVE_SCRIPT} {port}` would map the tailnet onto an empty "
        f"port. For user/remote access it has to MOVE to a published port "
        f"(one of {_suggest}): action='stop', then action='start' "
        f"with the new port and the same command and workdir — and if the "
        f"command itself names {port}, change it there too, or make the app "
        f"bind $PORT. A restart KEEPS port {port}." + _stored
    )


#: Local addresses that are loopback INSIDE the container's network namespace.
_LOOPBACK_ADDR_RE = re.compile(
    # 127.x, ::1, and the v4-mapped form a dual-stack runtime reports; `ss`
    # may append a scope (`127.0.0.1%lo`)
    r"^(?:(?:::ffff:)?127(?:\.\d{1,3}){3}|::1)(?:%[\w.-]+)?$",
    re.IGNORECASE)


def loopback_only(addrs) -> bool:
    """True when every listening address in ``addrs`` is loopback — the app
    bound 127.0.0.1/::1 and nothing else. Empty / unknown → False: the
    warning it gates must never fire on a probe that answered nothing."""
    addrs = [str(a).strip().strip("[]") for a in (addrs or []) if str(a).strip()]
    return bool(addrs) and all(_LOOPBACK_ADDR_RE.match(a) for a in addrs)


def loopback_bind_warning(port: int) -> str:
    """§4KS (2026-09-30, req 43199788). A PUBLISHED port whose app bound the
    container's loopback is unreachable from the host: docker forwards the
    published port to the container's external interface, where nothing
    listens. The in-sandbox probe and browser still answer (they ARE inside),
    so the report said "listening ✓ … published to the host" and the reply
    told the user "Live at http://127.0.0.1:8100" — the host got an empty
    reply. Flask's ``app.run(port=…)`` and most dev servers default to
    127.0.0.1."""
    return (
        f"⚠ NOT reachable from the host: the app bound port {port} on "
        f"loopback only (127.0.0.1 / ::1 INSIDE the sandbox). Port {port} is published, but docker "
        f"forwards it to the container's external interface, where nothing "
        f"listens — the user's browser gets an empty reply while the "
        f"in-sandbox browser works. Bind 0.0.0.0: HOST=0.0.0.0 and "
        f"PORT={port} are exported to the app (e.g. Flask "
        f"`app.run(host=os.environ.get('HOST', '0.0.0.0'), "
        f"port=int(os.environ['PORT']))`), then action='restart'. Do NOT tell "
        f"the user it is live until this warning is gone."
    )


def default_service_ports(spec: Optional[str] = None) -> list:
    """Parse a ports spec like ``"8100-8104"`` or ``"8100,8101"`` into a
    bounded list of ints. Empty/invalid → []. Shared by docker.py's
    publish step and the docs."""
    if spec is None:
        spec = os.environ.get("GHOST_SANDBOX_SERVICE_PORTS", SUGGESTED_PORTS)
    spec = (spec or "").strip()
    if not spec:
        return []
    ports: list = []
    try:
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                lo, hi = int(lo), int(hi)
                if lo > hi or hi - lo > 32:
                    continue
                ports.extend(range(lo, hi + 1))
            else:
                ports.append(int(part))
    except (TypeError, ValueError):
        return []
    return sorted({p for p in ports
                   if 1024 <= p <= 65535 and p not in BLOCKED_PORTS})[:32]


# ── Project-scoped identity + port-lease helpers (2026-07-30, §4G) ────
#
# Services are PROJECT-OWNED resources: registry keys are scoped
# "<project_id>:<name>" (plain "<name>" for project-less utilities), so two
# projects can both run a "web" without colliding, and lifecycle coupling
# (archive/delete stops MY services) reads a first-class field instead of
# grepping the command string. Ports are LEASES the supervisor grants —
# the registry is the single source of truth for "who owns which port".

_PROJ_HINT_RE = re.compile(r"projects/([0-9a-f]{6,32})(?:/|\b)")

# Conservative "the command names its own port" patterns — used when the
# port argument is omitted so the allocator can treat the hardcoded number
# as the PREFERENCE (and substitute it if the lease lands elsewhere).
_CMD_PORT_RES = (
    re.compile(r"\bhttp\.server\s+(\d{4,5})\b"),
    re.compile(r"--port[=\s]+(\d{4,5})\b"),
    re.compile(r"(?<![\w-])-p\s+(\d{4,5})\b"),
    re.compile(r"\bPORT=(\d{4,5})\b"),
    re.compile(r"\bphp\s+-S\s+[\w.]+:(\d{4,5})\b"),
)


def entry_key(project_id, name) -> str:
    """Registry key for a service: ``<project_id>:<name>`` when owned,
    plain ``<name>`` for project-less services (also the legacy shape)."""
    pid = str(project_id or "").strip()
    return f"{pid}:{name}" if pid else str(name)


def split_key(key) -> tuple:
    """Inverse of :func:`entry_key` → ``(project_id | None, name)``."""
    key = str(key or "")
    if ":" in key:
        pid, name = key.split(":", 1)
        return (pid or None), name
    return None, key


# A project id, as `tools/file_system.py::_safe_project_id` defines one.
# Re-stated here rather than imported: `sandbox/` must not depend on
# `tools/`, and this guard has to hold even if that helper moves.
_SAFE_PROJECT_ID_RE = re.compile(r"\A[a-z0-9][a-z0-9_-]{0,63}\Z")


# Anything outside this set cannot appear in a derived filename. `/` and
# `\` are the traversal characters; everything else is defence in depth.
_UNSAFE_STEM_CHARS = re.compile(r"[^A-Za-z0-9._-]")


from ..tools.file_system import (  # noqa: E402
    read_bytes_nofollow as _read_bytes_nofollow,
    write_text_nofollow as _write_text_nofollow,
)


def _file_stem(key) -> str:
    """Per-service filename stem (cmd.sh / log / pid). ':' is shell-hostile
    inside the container, so scoped keys map to ``<project>--<name>``.

    ⚠ SANITISED AT THE CHOKE POINT. This used to be a bare
    ``str(key).replace(":", "--")``, so every ``/`` and ``..`` in a key
    survived into a filename — and the derived path is then written,
    tailed, unlinked and **rmtree'd**:

        start()       <host_dir>/<stem>.cmd.sh        (model-authored shell)
        logs()        <host_dir>/<stem>.log           (read back to the model)
        stop()        <host_dir>/<stem>.{log,pid}     (unlink)
        purge_state() <host_dir>/state/<stem>         (shutil.rmtree)

    Validating the KEY at `start()` was not enough: `stop`, `restart`,
    `logs` and `purge_state` accept a key straight out of
    `.services/registry.json`, which lives INSIDE the bind mount at
    `/workspace/.services` — so the sandboxed model rewrites it with one
    `execute` call. `purge_state` had no validation of any kind and is
    reached by `manage_projects(action='delete')`; a registry entry named
    `../../../HOST_TREE/src` deleted a host directory outside the sandbox
    (demonstrated 2026-08-30).

    Sanitising HERE rather than at each entry point is deliberate: this is
    the single function every filename derivation goes through, so a future
    fifth caller inherits the guard instead of re-opening the hole.
    """
    stem = _UNSAFE_STEM_CHARS.sub("_", str(key).replace(":", "--"))
    # A stem of "." or ".." (or one containing "..") still walks up even
    # with every separator gone, because it is joined onto a directory.
    stem = stem.replace("..", "_")
    # "." is not traversal but it IS the parent directory itself — a stem of
    # "." makes `purge_state` rmtree `<host_dir>/state`, every service's
    # saved state at once.
    if stem in (".", ""):
        stem = "_service"
    return stem


#: http.server options that take a value (the port is its one POSITIONAL)
_HTTP_SERVER_VALUE_OPTS = {"-d", "--directory", "-b", "--bind", "-p", "--protocol"}


def _http_server_port(command) -> Optional[int]:
    """§4NW (req 6b3e22a6): `http.server --directory webos 8100` names its
    port AFTER the options — the regex above only knew `http.server 8100`,
    so a second port was added and argparse refused the command."""
    try:
        toks = shlex.split(str(command or ""))
    except ValueError:
        return None
    for i, t in enumerate(toks):
        if t != "http.server" or i == 0 or toks[i - 1] != "-m":
            continue
        j = i + 1
        while j < len(toks) and toks[j] not in ("&&", ";", "|", "||", "&"):
            a = toks[j]
            if a in _HTTP_SERVER_VALUE_OPTS:
                j += 2
                continue
            if a.startswith("-"):
                j += 1
                continue
            return int(a) if re.fullmatch(r"\d{4,5}", a) else None   # same span as the regexes
        return None
    return None


def extract_command_port(command) -> Optional[int]:
    """Port literal the command itself binds, per the conservative patterns
    above; None when the command doesn't name one."""
    _hs = _http_server_port(command)
    if _hs is not None:
        return _hs
    for rx in _CMD_PORT_RES:
        m = rx.search(str(command or ""))
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                continue
    return None


def add_default_port(command, port, *, loopback: bool = False):
    """``(command, note)``: give a server that names NO port the leased one
    (§4LR M2). ``python3 -m http.server`` defaults to 8000 — a RESERVED port
    (the agent's own API in host mode) that the guard never saw, and the
    report said "nothing listening on 8100". Same for ``uvicorn`` (8000) and
    ``flask run`` (5000). ``loopback`` (host netns): also bind http.server to
    127.0.0.1 — it ignores $HOST and would listen on every host interface
    (§4LR M6).

    Only the program that RUNS is edited, read as shell tokens: the command
    itself, or what follows one leading ``cd <dir> &&``. Anything else —
    compound commands, ``$PORT`` already passed, the name inside quoted code
    (``python3 -c "import http.server"``), ``pip install uvicorn && …`` — is
    left exactly as written (fix review N1)."""
    cmd = str(command or "")
    if port is None or extract_command_port(cmd) is not None \
            or re.search(r"\$\{?(?:PORT|GHOST_SERVICE_PORT)\b", cmd):
        return cmd, None
    prefix, body = "", cmd
    m = re.match(r"^(\s*cd\s+[^\s;&|]+\s*&&\s*)(.+)$", cmd, re.DOTALL)
    if m:
        prefix, body = m.group(1), m.group(2)
    if re.search(r"[;&|\n`]|\$\(", body):
        return cmd, None
    try:
        toks = shlex.split(body)
    except ValueError:
        return cmd, None
    i = 0
    while i < len(toks) and re.fullmatch(r"[A-Za-z_]\w*=.*", toks[i]):
        i += 1                                   # FOO=1 env assignments
    if i >= len(toks):
        return cmd, None
    head = Path(toks[i]).name
    rest = toks[i + 1:]
    p = int(port)
    mod, pre, after = None, [], []
    if re.fullmatch(r"python[0-9.]*", head) and len(rest) >= 2 and rest[0] == "-m":
        mod, after = rest[1], rest[2:]
        pre = toks[:i + 3]
    elif head in ("uvicorn", "flask"):
        mod, after = head, rest
        pre = toks[:i + 1]
    if mod == "http.server":
        add = [str(p)]
        if loopback and not any(a in ("--bind", "-b") or a.startswith("--bind=") for a in after):
            add += ["--bind", "127.0.0.1"]
        new = pre + add + after
        note = f"the command named no port — added {' '.join(add)} to http.server"
    elif mod == "uvicorn":
        new = pre + ["--port", str(p)] + after
        note = f"the command named no port — added --port {p} to uvicorn"
    elif mod == "flask" and "run" in after:
        k = after.index("run") + 1
        new = pre + after[:k] + ["--port", str(p)] + after[k:]
        note = f"the command named no port — added --port {p} to flask run"
    else:
        return cmd, None
    return prefix + shlex.join(new), note


#: §4XD r2 M-3: shell operators end a word outside quotes (`8100||true` → `8100`)
_SHELL_OPS = frozenset(";&|()")
#: hosts whose `host:PORT` is this service's own listen/loopback address
_LOCAL_HOSTS = frozenset({"", "localhost", "127.0.0.1", "0.0.0.0", "[::]", "[::1]", "::1", "::", "*"})
#: shells whose `-c` argument is itself a command line (re-scanned)
_C_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ash", "ksh"})


def _heredoc_delim(word: str) -> Optional[str]:
    """The terminator a ``<<WORD`` / ``<<-'WORD'`` redirection names (up to a
    following redirection, ``<<'EOF'>a``), or None (``<<<`` is a
    here-string)."""
    if not word.startswith("<<") or word.startswith("<<<"):
        return None
    d = word[2:].lstrip("-")
    if d[:1] in ("'", '"'):
        j = d.find(d[0], 1)
        return (d[1:j] if j > 0 else None) or None
    k = next((i for i, c in enumerate(d) if c in "<>"), len(d))
    return d[:k].replace("\\", "") or None


def _shell_words(cmd: str):
    """``(start, end, new_segment)`` of each shell word: whitespace and the
    operators ``; & | ( )`` end a word outside quotes, quotes and backslash
    escapes stay inside it; ``new_segment`` marks the first word after an
    operator or a newline. A here-document's BODY is opaque text (§4XD r3:
    an apostrophe in ``<<'EOF'`` … ``EOF`` used to open a quote that swallowed
    the rest of the command); scanning resumes after its terminator line.
    One linear pass — no regex, no backtracking (§4XD r1 m-2)."""
    i, n = 0, len(cmd)
    seg = True
    pending = []                      # heredoc terminators whose bodies start at the next newline
    prev_heredoc_op = False
    arith = 0                         # inside $(( … )) / (( … )): `<<` is a shift, not a here-document
    while i < n:
        while i < n and (cmd[i].isspace() or cmd[i] in _SHELL_OPS):
            if cmd.startswith("((", i):
                arith += 1
                i += 2
                continue
            if arith and cmd.startswith("))", i):
                arith -= 1
                i += 2
                continue
            if cmd[i] == "\n" and pending:
                i += 1
                for d in pending:     # skip each body up to its terminator line
                    while i < n:
                        j = cmd.find("\n", i)
                        line = cmd[i:j if j >= 0 else n]
                        i = (j + 1) if j >= 0 else n
                        if line.strip() == d:
                            break
                pending = []
                seg = True
                continue
            if cmd[i] in _SHELL_OPS or cmd[i] == "\n":
                seg = True
            i += 1
        if i >= n:
            return
        start, quote = i, None
        while i < n:
            ch = cmd[i]
            if quote:
                if ch == quote:
                    quote = None
                elif ch == "\\" and quote == '"':
                    i += 1
            elif ch in "'\"":
                quote = ch
            elif ch == "\\":
                i += 1
            elif ch.isspace() or ch in _SHELL_OPS:
                break
            i += 1
        end = min(i, n)
        word = cmd[start:end]
        # the redirection may be glued to the word before it (`cat<<EOF`); quotes before it are not ours
        hd = word.find("<<")
        hd_part = word[hd:] if hd >= 0 and not any(c in word[:hd] for c in "'\"\\") else ""
        if arith:
            prev_heredoc_op = False
        elif prev_heredoc_op:
            d = _heredoc_delim("<<" + word)
            if d:
                pending.append(d)
            prev_heredoc_op = False
        elif hd_part in ("<<", "<<-"):
            prev_heredoc_op = True
        elif hd_part:
            d = _heredoc_delim(hd_part)
            if d:
                pending.append(d)
        yield start, end, seg
        seg = False


def _host_is_local(prefix: str) -> bool:
    """The host part of ``prefix`` (what precedes ``:PORT``): after a scheme,
    a ``/``, ``@``, ``=``, ``,`` or a last ``:`` (``TCP:127.0.0.1``);
    ``[v6]`` kept whole."""
    p = prefix
    if p.endswith("]") and "[" in p:
        host = p[p.rindex("["):]
    else:
        cut = max(p.rfind(c) for c in "/@=,:")
        host = p[cut + 1:]
    return host.lower() in _LOCAL_HOSTS


def _rewrite_port_word(word: str, old: str, new: str) -> str:
    """One shell word with the port ``old`` replaced: the whole word is the
    port; its value after a final ``=`` is; or it carries ``:PORT`` (end of
    word, or before a ``/`` path) on a LOCAL host (``:8100``,
    ``0.0.0.0:8100``, ``http://localhost:8100/x``) — never another host's
    port (``http://other:8100``). Quotes kept. Digits inside a word never
    match."""
    core = word
    q = ""
    if len(core) >= 4 and core.startswith('\\"') and core.endswith('\\"'):
        q, core = '\\"', core[2:-2]                        # §4XD r3: \"8100\" inside a "…" script
    elif len(core) >= 2 and core[0] == core[-1] and core[0] in "'\"":
        q, core = core[0], core[1:-1]
    if core == old:
        return q + new + q
    eq = core.rfind("=")
    if eq >= 0:
        val = core[eq + 1:]
        for vq in ("", '"', "'", '\\"'):
            if val == f"{vq}{old}{vq}":
                return q + core[:eq + 1] + vq + new + vq + q
    needle = ":" + old
    out, i, changed = [], 0, False
    while True:
        j = core.find(needle, i)
        if j < 0:
            break
        after = j + len(needle)
        if (after == len(core) or core[after] in "/?#") and _host_is_local(core[:j]):
            out.append(core[i:j] + ":" + new)
            changed = True
        else:
            out.append(core[i:after])
        i = after
    if not changed:
        return word
    out.append(core[i:])
    return q + "".join(out) + q


#: wrappers that run the command after them — and how many argument words each option takes
_WRAPPERS = {"exec": {}, "command": {}, "nohup": {}, "setsid": {}, "env": {"-u": 1, "-C": 1, "-S": 1},
             "nice": {"-n": 1}, "stdbuf": {"-i": 1, "-o": 1, "-e": 1}, "timeout": {"-s": 1, "-k": 1},
             "ionice": {"-c": 1, "-n": 1}, "chrt": {}, "taskset": {}}
_ASSIGN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*", re.DOTALL)
#: wrappers that take one positional before the command (`timeout 3600 …`)
_WRAPPER_POSITIONALS = {"timeout": 1, "chrt": 1, "taskset": 1}


def _segment_program(words) -> Optional[str]:
    """The program a segment runs: past ``VAR=…`` assignments and the wrapper
    commands above with their options and positionals (§4XD r3 m-1:
    ``timeout 3600 sh -c '…'``, ``setsid bash -c '…'``)."""
    i, n = 0, len(words)
    while i < n:
        w = words[i]
        base = w.rsplit("/", 1)[-1]
        if _ASSIGN_RE.fullmatch(w):
            i += 1
            continue
        if base in _WRAPPERS:
            opts, pos = _WRAPPERS[base], _WRAPPER_POSITIONALS.get(base, 0)
            i += 1
            while i < n and words[i].startswith("-") and words[i] != "--":
                i += 1 + opts.get(words[i], 0)
            if i < n and words[i] == "--":
                i += 1
            i += pos
            continue
        return w
    return None


def _rewrite_ports(cmd: str, old: str, new: str, changes: list, depth: int = 0) -> str:
    parts, last = [], 0
    seg_words: list = []
    script_next = False
    for start, end, seg in _shell_words(cmd):
        if seg:
            seg_words, script_next = [], False
        word = cmd[start:end]
        if script_next and depth < 3:
            script_next = False
            q = word[0] if len(word) >= 2 and word[0] == word[-1] and word[0] in "'\"" else ""
            inner = word[1:-1] if q else word
            new_inner = _rewrite_ports(inner, old, new, changes, depth + 1)
            nw = q + new_inner + q
        else:
            nw = _rewrite_port_word(word, old, new)
            if nw != word:
                changes.append((word, nw))
            prog = _segment_program(seg_words)
            if (prog is not None and prog.rsplit("/", 1)[-1] in _C_SHELLS
                    and re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", word)):
                script_next = True
        seg_words.append(word)
        if nw != word:
            parts += [cmd[last:start], nw]
            last = end
    parts.append(cmd[last:])
    return "".join(parts)


def rewrite_command_port(command, old_port, new_port):
    """``(command, rewritten, left)``: the command with the port ``old_port``
    moved to ``new_port`` (see `substitute_command_port`), the ``(before,
    after)`` of every word rewritten, and every word still carrying the old
    number as written — so a partial or missed rewrite is said, not silent
    (§4XD r2 M-3)."""
    cmd = str(command or "")
    old, new = str(int(old_port)), str(int(new_port))
    changes: list = []
    out = _rewrite_ports(cmd, old, new, changes)
    left = []
    for m in re.finditer(rf"(?<!\d){old}(?!\d)", out):
        a = max(out.rfind(c, 0, m.start()) for c in " \t\n") + 1
        bs = [out.find(c, m.end()) for c in " \t\n"]
        b = min([x for x in bs if x >= 0] or [len(out)])
        w = out[a:b]
        if w not in left:
            left.append(w)
    return out, changes, left


def _port_rewrite_note(old, new, rewritten, left) -> str:
    """The start/restart note for a moved port: every word rewritten, and —
    whenever any remain, a partial rewrite included — every word still
    carrying the old number, left as written (§4XD r2 M-3)."""
    bits = []
    if rewritten:
        bits.append(f"rewrote the hardcoded {old} in the command to {new}: "
                    + ", ".join(f"`{a}` → `{b}`" for a, b in rewritten[:8]))
    if left:
        bits.append(f"the command still contains {old} in "
                    + ", ".join(f"`{w[:80]}`" for w in left[:8])
                    + f" — left as written (not a local port this supervisor rewrites); the service "
                    f"was given port {new} ($PORT): make sure the app binds it")
    return "; ".join(bits)


def substitute_command_port(command, old_port, new_port) -> str:
    """Rewrite a hardcoded port when the lease lands elsewhere —
    ``http.server 8102`` must become ``http.server 8103`` or the app binds
    the port the report doesn't name.

    At the shell-WORD level (§4XD r1 M-C, r2 M-3). Words end at whitespace
    and at ``; & | ( )`` outside quotes. A word that IS the port
    (``python app.py 8100``, ``serve -l 8100``, ``--port 8100||true`` —
    also ``sleep 8100``: the note names every rewrite), whose value after a
    final ``=`` is (``-Dserver.port=8100``, ``APP_PORT=8100``), or that
    carries ``:PORT`` on a LOCAL host (``--bind :8100``, ``0.0.0.0:8100``,
    ``http://localhost:8100/``) is rewritten; another host's port
    (``http://other:8100``) and digits inside a word (``build-8101``,
    ``v8100x``) never are. The script argument of ``sh/bash/zsh -c`` is
    re-scanned the same way, its quotes kept."""
    return rewrite_command_port(command, old_port, new_port)[0]


def _norm_cmd(c) -> str:
    return " ".join(str(c or "").split())


def _abs_workdir(wd) -> str:
    import posixpath
    wd = str(wd or "").strip()
    if not wd.startswith("/"):
        wd = f"{CONTAINER_WORKDIR}/{wd}"
    return posixpath.normpath(wd)


def same_command(entry: dict, command, *, workdir=None, port=None) -> bool:
    """Is ``command`` the one ``entry`` already runs? The stored command is
    the one that RAN: a dropped `cd <workdir> &&` and an added port are not
    a different command; another port literal IS (§4NW). The command as it
    was ASKED (before the allocator moved a taken port) is the same too —
    §4SK r2: re-issuing it killed and relaunched a healthy service. An
    explicit ``workdir``/``port`` the entry does not have is a difference."""
    if workdir is not None and str(workdir).strip():
        _have = _abs_workdir(entry.get("workdir") or CONTAINER_WORKDIR)
        _want = _abs_workdir(workdir)
        if _have not in (_want, _abs_workdir(CONTAINER_WORKDIR + _want)):
            return False
    if port is not None:
        try:
            _p = int(port)
        except (TypeError, ValueError):
            _p = None
        if _p and _p not in (entry.get("port"), entry.get("asked_port")):
            return False
    old, new = _norm_cmd(entry.get("command")), _norm_cmd(command)
    if new and entry.get("asked") and _norm_cmd(entry.get("asked")) == new:
        return True
    _variants = {new}
    _m = re.match(r"^\s*cd\s+([^\s;&|]+)\s*&&\s*(.+)$", new, re.DOTALL)
    _wd = str(entry.get("workdir") or "").rstrip("/")
    if _m and _wd and _wd.endswith("/" + _m.group(1).strip("/")):
        _variants.add(_norm_cmd(_m.group(2)))      # the start dropped this same cd
    for v in list(_variants):
        try:
            _variants.add(_norm_cmd(add_default_port(v, entry.get("port"))[0]))
            _variants.add(_norm_cmd(add_default_port(v, entry.get("port"), loopback=True)[0]))
        except Exception:  # noqa: BLE001
            pass
    return bool(old) and old in _variants


def _join_dir(base: str, rel: str) -> str:
    import posixpath
    rel = str(rel or "").strip().strip("'\"")
    if not rel:
        return base
    return posixpath.normpath(rel if rel.startswith("/") else posixpath.join(base, rel))


def _start_outcome_failed(out) -> bool:
    """§4XE r2 m1: a start's result is a failure — its status (a ToolOutcome FAILED, REJECTED or UNRESOLVED: e.g.
    alive but not listening) or the legacy "Error: …" text."""
    st = getattr(out, "status", None)
    return getattr(st, "value", st) in ("failed", "rejected", "unresolved") or str(out or "").startswith("Error:")


_CD_PREFIX_RE = re.compile(r"""^\s*cd\s+("[^"]*"|'[^']*'|[^\s;&|]+)\s*&&\s*""")


def run_dir(entry: dict) -> str:
    """§4XE r1: the folder the stored command RUNS in — the workdir moved by every leading `cd X &&` (absolute in the
    container). `served_dir` goes further (a static server's `--directory`)."""
    wd = str(entry.get("workdir") or CONTAINER_WORKDIR).rstrip("/") or "/"
    cmd = str(entry.get("command") or "")
    while True:
        m = _CD_PREFIX_RE.match(cmd)
        if not m:
            return wd
        wd = _join_dir(wd, m.group(1))
        cmd = cmd[m.end():]


def served_dir(entry: dict) -> str:
    """The directory the stored command serves, absolute in the container:
    the workdir, moved by a leading `cd X &&`, then by a static server's
    `--directory X`/`-d X`. §4SK (req a60aa2de): the note said "serving
    /workspace" for `cd /workspace/webos && python3 -m http.server` — the
    workdir, not the directory the command cd'd into, which no longer
    existed."""
    wd = str(entry.get("workdir") or CONTAINER_WORKDIR).rstrip("/") or "/"
    cmd = str(entry.get("command") or "")
    # every leading `cd X &&`, quoted or not (r2: `cd a && cd b` stopped at a)
    while True:
        m = _CD_PREFIX_RE.match(cmd)
        if not m:
            break
        wd = _join_dir(wd, m.group(1))
        cmd = cmd[m.end():]
    # `-d`/`--directory` is http.server's flag only (r2: `php -S … -d
    # display_errors=1`, `serve -d -l 8100` and `rails s -d` are options,
    # not directories — a healthy service read as gone and was relaunched)
    try:
        toks = shlex.split(cmd)
    except ValueError:
        toks = []
    if "http.server" in toks:
        for i, t in enumerate(toks[toks.index("http.server") + 1:], toks.index("http.server") + 1):
            if t in ("-d", "--directory") and i + 1 < len(toks):
                wd = _join_dir(wd, toks[i + 1])
                break
            if t.startswith("--directory="):
                wd = _join_dir(wd, t.split("=", 1)[1])
                break
    # a path the shell expands (~, $VAR) is not known here: say nothing
    return "" if ("~" in wd or "$" in wd or "`" in wd) else wd


def already_running_message(name, entry: dict, command, served: Optional[str] = None) -> str:
    """§4NW (req 6b3e22a6): the refusal said "use restart to replace it" to
    a start with a NEW command — restart relaunches the STORED one (the
    model's fix of a wrong --directory served the old root again).
    §4SK: `start` itself now replaces a service on a different command, so
    the DIFFERENT branch here is reached only by direct callers."""
    old, new = _norm_cmd(entry.get("command")), _norm_cmd(command)
    _same = same_command(entry, command)
    # §4RI (request 43fe95a2): "already running" is INFORMATION, not a
    # refusal. The `Error:` head made the tool declare it REJECTED, which
    # counted as a failure strike — strike 1 of the 4 that fired a recovery
    # plan — for a call whose only fault was that the server was already
    # there. The note names the port and the directory it serves, so the
    # model can use it without a second call.
    _dir = served if served is not None else served_dir(entry)
    _where = ((f" serving {_dir}" if _dir else "")
              + (f" at http://127.0.0.1:{entry.get('port')}/" if entry.get("port") else ""))
    head = f"Note: service '{name}' is already running (pid {entry.get('pid')}){_where} — nothing was launched"
    if old and new and not _same:
        return (f"{head}; it runs a DIFFERENT command: `{old[:200]}`"
                + (f" (port {entry.get('port')})" if entry.get("port") else "") + ". "
                f"Use it as it is if it serves what you need. action='restart' would relaunch THAT stored "
                f"command, not yours — to run `{new[:200]}`, do action='stop' (name='{name}') and then "
                f"action='start' with the new command.")
    _port = f" on port {entry.get('port')}" if entry.get("port") else ""
    return (f"{head}; same command{_port} — nothing to do. action='restart' "
            f"relaunches it (e.g. to pick up changed code).")


def _same_port(port, entry: dict) -> bool:
    """Is ``port`` (as a caller wrote it) the port ``entry`` already has?
    Read the way `start` reads a port — 8100, "8100", 8100.0 are one port;
    0 / "none" / "no" / "off" name a portless entry. Anything else (a bool,
    a word, another port) is not the stored one."""
    text = str(port).strip().lower()
    try:
        as_float = float(text)
        number = int(as_float) if as_float == int(as_float) else None
    except (TypeError, ValueError, OverflowError):
        number = None
    stored = entry.get("port")
    if stored is None:
        return number == 0 or text in ("none", "no", "off")
    try:
        return number is not None and number == int(stored)
    except (TypeError, ValueError):
        return False


from ..tools.outcome import ToolOutcome

#: §4SK r2: a start that stopped the running service to replace it, then
#: failed — (note, key, old entry) for the `start` wrapper (per thread)
_REPLACE_TLS = threading.local()


def _replace_record() -> tuple:
    """This thread's (note, old key, old entry, new key), or () — never None,
    so every caller unpacks a sequence."""
    rec = getattr(_REPLACE_TLS, "done", None)
    return rec if isinstance(rec, tuple) else ()


class SandboxSilent(RuntimeError):
    """§5BB: the sandbox did not run a question, so it has no answer: never "missing", "taken" or "free"."""


def _refusal_line(out) -> str:
    """The sandbox's own first line on why it ran nothing, without its label (the caller says who failed)."""
    line = (str(out or "").strip().splitlines() or ["no answer"])[0]
    return re.sub(r"^\[SANDBOX [^\]]*\]\s*", "", line)[:400]


def _launch_redirect_failed(out: str) -> bool:
    """The background launch's log redirection failed (§4RD): sh says
    "cannot create …" ("Directory nonexistent", "Permission denied")."""
    return "cannot create" in str(out or "")


class ServiceSupervisor:
    """Manage named detached processes in the sandbox container.

    All methods are SYNC (they shell into the container via
    ``sandbox_manager.execute``) and return operator-readable strings —
    call them through ``asyncio.to_thread`` from tool code. State lives in
    ``<host_workspace>/.services/registry.json`` (host side of the bind
    mount), so it survives agent restarts alongside the container."""

    def __init__(self, sandbox_manager):
        self.sandbox = sandbox_manager
        # Reentrant: restart() holds it across its stop()+start() pair (each
        # of which also acquires it) so a concurrent start of the same name
        # can't slip into the stop→start window (review 2026-07-22).
        self._lock = threading.RLock()
        self._tl = threading.local()
        #: §4XE r2 m2: keys (old and new) of a promotion move between its stop and its start — the copy runs
        #: OUTSIDE the lock; start/stop/restart of THESE keys answer "being moved" meanwhile (other keys never wait)
        self._moving: Dict[str, str] = {}
        #: §4XE r4: `_moving` is read and written only under this lock (a snapshot is read)
        self._moving_lock = threading.Lock()

    # -- paths / registry ---------------------------------------------------

    @property
    def host_dir(self) -> Path:
        """``<host_workspace>/.services`` — verified to be a REAL directory
        inside the sandbox, not a symlink out of it.

        ⚠ THE OTHER HALF OF THE FILE GUARDS. `jobs.py` has had this check
        since its own audit ("`ln -s /somewhere/else /workspace/.jobs` made
        the host side write the runner script into — and delete files from —
        an arbitrary directory at the agent's uid, with no race needed") and
        its comment names services.py as the unsafe twin. It was never
        applied here: §4DX r4 hardened the individual FILES in this
        directory against symlinks and left the directory itself open, which
        is the same defect one level up.
        """
        root = Path(self.sandbox.host_workspace)
        path = root / SERVICES_DIRNAME
        try:
            if path.is_symlink() or (
                    path.exists()
                    and path.resolve().parent != root.resolve()):
                raise RuntimeError(
                    f"sandbox services dir {path} is not a real directory "
                    f"inside {root} (symlink or redirected) — refusing")
        except RuntimeError:
            raise
        except OSError:
            pass
        return path

    @property
    def _registry_path(self) -> Path:
        return self.host_dir / "registry.json"

    def _load(self) -> Dict[str, dict]:
        try:
            # ⚠ O_NOFOLLOW + bounded. `registry.json` is a FIXED name in a
            # model-writable directory: a symlink there made this read any
            # host file, and an unbounded read of an attacker-sized file is
            # a host-OOM lever from one poll tick. Found by the AST
            # enumeration in tests/test_model_writable_root_ops.py, not by a
            # sixth review round.
            data = json.loads(_read_bytes_nofollow(
                self._registry_path,
                max_bytes=_REGISTRY_MAX_BYTES).decode("utf-8", "replace"))
            self._registry_unreadable = False
            return self._validated_rows(data)
        except RuntimeError:
            # ⚠ NOT SWALLOWED. `host_dir` raises RuntimeError only when the
            # services directory has been REPLACED BY A SYMLINK — a security
            # condition, not the "absent or corrupt registry" this broad
            # except exists for. Folding it into `return {}` reported "No
            # services registered" to the operator while the directory was
            # hijacked: the guard fires, nothing is written through the
            # link, and nobody is told. Let it out so the tool layer can
            # render it.
            raise
        except Exception as _lexc:  # noqa: BLE001 — absent / damaged / unreadable (§4MD M9)
            from .registry_guard import registry_load_failed
            return registry_load_failed(self._registry_path, _lexc, self)

    def _validated_rows(self, data) -> Dict[str, dict]:
        """§4GI: the registry is on the bind mount — every row is attacker
        input. The same validation jobs.py got in §4DX, from the ONE module
        (`registry_guard.validate_row`): a pid of 0/1 (or above pid_max)
        would signal the whole container, a bad port would be leased, a bad
        name becomes a path component. Dropped rows are logged, never
        trusted. A service row may carry ``pid: None`` (registered before
        its launcher reported)."""
        if not isinstance(data, dict):
            self._quarantined_rows = {}
            return {}
        clean: Dict[str, dict] = {}
        quarantined: Dict[str, dict] = {}
        for key, entry in data.items():
            why = _rg.validate_row(entry, require_pid=False)
            if why is not None or not isinstance(key, str):
                logger.warning(
                    "sandbox service registry: quarantining unsafe row %r (%s)",
                    key, why or "bad key")
                if isinstance(key, str):
                    quarantined[key] = entry
                continue
            clean[key] = entry
        # Kept OUT of the live map (never acted on) but written back by
        # `_save`, so a legacy row — a name from before the 2026-08-30
        # pattern, a port outside the lease range — is not erased by the
        # next unrelated save, leaving its process squatting a port with no
        # row (R3 review).
        self._quarantined_rows = quarantined
        return clean

    def _mkdir_in_ws(self, path) -> None:
        """§4XC r2: `mkdir(parents=True, exist_ok=True)` of a folder inside the
        workspace, every component created/opened O_NOFOLLOW relative to its
        parent's fd from the workspace root (a link planted at `.services` or
        `state/` is refused, never followed)."""
        from ..utils.host_paths import makedirs_in_sandbox
        makedirs_in_sandbox(Path(self.sandbox.host_workspace), path)

    def _unlink_pidfile(self, stem: str) -> None:
        """§4XC r2: ``.services/<stem>.pid`` removed through the pinned walk from
        the workspace root (a `.services` swapped for a link after `host_dir`
        checked it is refused, never followed). Never raises."""
        try:
            from ..utils.host_paths import unlink_under
            hd = self.host_dir                           # verified a real folder inside the workspace
            ws = hd.parent.resolve()
            unlink_under(ws, ws / hd.name / f"{stem}.pid")
        except (OSError, ValueError, RuntimeError):
            pass

    def _save(self, reg: Dict[str, dict]) -> None:
        self._mkdir_in_ws(self.host_dir)
        # ⚠ UNIQUE temp name (§4BW MAJOR). jobs.py fixed this exact shape and
        # its comment names services.py as the unsafe twin — and it was never
        # applied here. A fixed `registry.tmp` is not safe against a second
        # process sharing the workspace (an ablation instance, the test
        # suite): writer B can truncate the tmp that writer A is mid-write on,
        # then rename it into place, so A's trailing bytes land in the LIVE
        # registry. It then parses as garbage, `_load()` returns {}, and every
        # running service silently loses its row — ports, tokens and project
        # coupling gone, `valid_service_token` 403s every sandbox app.
        from .registry_guard import refuse_save_if_unreadable
        refuse_save_if_unreadable(self)              # §4MD M9
        # §4GI R3: quarantined (invalid, legacy) rows ride along on disk
        # so an unrelated save cannot erase them; they never enter `reg`.
        _q = getattr(self, "_quarantined_rows", None) or {}
        _on_disk = {**{k: v for k, v in _q.items() if k not in reg}, **reg}
        # §4XC leftovers: unique temp (O_EXCL|O_NOFOLLOW) + rename, both relative to ONE fd on `.services` opened
        # O_NOFOLLOW from the workspace root — a directory swapped for a link after `host_dir` checked it is
        # refused, not followed; the temp is removed on failure by the helper.
        from ..utils.host_paths import write_text_atomic_under
        write_text_atomic_under(Path(self.sandbox.host_workspace), self._registry_path,
                                json.dumps(_on_disk, indent=2))

    def list_entries(self) -> list:
        """Public read-only snapshot of the registered services
        (``[{name, command, port, workdir, pid, project_id, key, …}]``).
        Added for the project release rehearsal (2026-07-25); ``key`` is the
        registry key — pass it to stop/restart for exact addressing across
        project scopes (2026-07-30)."""
        return [{**e, "key": k} for k, e in self._load().items()]

    # -- container helpers ---------------------------------------------------

    def _published_ports(self) -> Optional[set]:
        """The set docker ACTUALLY published for the live container, or None
        when unknown (no container created yet) — passed to is_published_port
        so a second instance that published nothing doesn't claim the first
        instance's ports (2026-07-15)."""
        try:
            return self.sandbox.published_service_ports()
        except Exception:
            return None

    def _binds_host_netns(self) -> bool:
        """True in host network mode (explicit `GHOST_SANDBOX_NETWORK=host`, or an adopted pre-§4KF container): every service port is
        then on the host loopback already, so "not published" does not mean
        "not reachable from the host". Stub/older managers → bridge."""
        try:
            return bool(self.sandbox.binds_host_netns())
        except Exception:  # noqa: BLE001
            return False

    def _exec(self, cmd: str, timeout: int = 30):
        # §4NV: the supervisor's commands (port/pid/workdir probes, but also
        # the launch and every TERM/KILL) printed as "sandbox exec" lines —
        # 8 for one service restart. They go to the durable record here
        # (the manager's `quiet` path keeps its own line off the stream AND
        # out of the file), so a kill or relaunch is still on record.
        if not getattr(getattr(self, "_tl", None), "quiet", False):
            pretty_log("Sandbox Exec", f"service supervisor: {cmd}", icon=Icons.TOOL_SHELL,
                       durable_only=True)
        if _rg.accepts_quiet(self.sandbox.execute):
            out, code = self.sandbox.execute(cmd, timeout=timeout, quiet=True)
        else:                      # a manager without the `quiet` switch
            out, code = self.sandbox.execute(cmd, timeout=timeout)
        return (out or ""), code

    def _silent(self) -> str:
        """Why the sandbox runs nothing right now, "" when it does. Asked before a "no" that a silent sandbox gives
        as well is told as a fact (§5BB: "nothing is listening on port 8100" about a live server)."""
        out, code = self._exec("true", timeout=10)
        return _refusal_line(out) if code != 0 and _rg.sandbox_refused(out) else ""

    def _is_dir(self, path: str) -> bool:
        """Is ``path`` a folder in the sandbox? Raises `SandboxSilent` when it could not be asked."""
        out, code = self._exec(f"test -d {shlex.quote(str(path))}", timeout=10)
        if code != 0 and _rg.sandbox_refused(out):
            raise SandboxSilent(_refusal_line(out))
        return code == 0

    def _quiet_exec(self, cmd: str, timeout: int, say: str):
        """`_exec` with ``say`` on record instead of the command (it holds a service token, or a long script)."""
        pretty_log("Sandbox Exec", f"service supervisor: {say}", icon=Icons.TOOL_SHELL, durable_only=True)
        with self._quiet_probes():
            return self._exec(cmd, timeout=timeout)

    def _leftovers(self, entry, *, end: bool = False) -> Optional[dict]:
        """`registry_guard.leftovers` of a row's service: what it started that still runs (``end``: ended). None
        when that is not known. Only for a row of the container that exists now."""
        what = "end" if end else "look for"
        return _rg.leftovers(
            lambda cmd, timeout: self._quiet_exec(cmd, timeout, f"{what} processes left by '{entry.get('name')}'"),
            entry.get("pid"), entry.get("token"), end=end)

    def _without_log_writer(self, entries) -> set:
        """The pids of ``entries`` (rows that run) whose log writer has ended (§5BB): what such a service prints is
        lost, and many a program ends its work at the first line it cannot print."""
        try:
            with self._quiet_probes():
                return _rg.output_unread(self._exec, [e.get("pid") for e in entries if isinstance(e, dict)])
        except Exception:  # noqa: BLE001 — a word in a report
            logger.debug("services: log writers not asked", exc_info=True)
            return set()

    def _try_save(self, reg) -> str:
        """`_save`; what went wrong as text, "" when it was saved (§5BB: a full disk must not keep a service from
        being stopped, nor hide that it was)."""
        try:
            self._save(reg)
            return ""
        except (OSError, RuntimeError) as e:
            logger.warning("service registry not saved: %s", e)
            return f"{type(e).__name__}: {e}"

    def _pid_state(self, pid) -> Optional[bool]:
        """``True`` alive, ``False`` dead or not a valid target, ``None`` when
        the PROBE failed (infra fault / timeout) — §4GI, the jobs twin's
        three-valued probe, from the one module. Anything that would pop a
        row, re-issue a port or refuse a start on the answer treats ``None``
        as "unknown", which for those decisions means "assume alive"."""
        return _rg.pid_state(self._exec, pid)

    def _row_pid_state(self, entry) -> Optional[bool]:
        """`_pid_state` of a row's process; with its recorded start time a process that only got its number reads
        dead (§5BB). A row of an older agent has none and is judged by the number, as before."""
        began = _rg.valid_start(entry.get("pid_start"))
        if began:
            return _rg.pid_state(self._exec, entry.get("pid"), started=began)
        return self._pid_state(entry.get("pid"))

    def _pid_alive(self, pid) -> bool:
        """Strict liveness — UNKNOWN reads as not-alive. Only where that is
        the safe direction (confirming a kill landed)."""
        return self._pid_state(pid) is True

    def _dir_exists(self, path: str) -> bool:
        """Does ``path`` exist as a directory in the container? Only the
        probe's own "no" says missing; a failed probe (no output, an infra
        error, an exception) reads as EXISTS — never call a live service
        stale on an infra fault."""
        try:
            out, _ = self._exec(
                f"sh -c 'test -d {shlex.quote(str(path))} && echo yes || echo no'", timeout=10)
        except Exception:  # noqa: BLE001
            return True
        return str(out or "").strip().splitlines()[-1:] != ["no"]

    def _port_listening(self, port) -> bool:
        py = ("import socket,sys; s=socket.socket(); s.settimeout(1.5); "
              f"sys.exit(0 if s.connect_ex((\"127.0.0.1\",{int(port)}))==0 "
              "else 1)")
        _, code = self._exec(f"python3 -c {shlex.quote(py)}", timeout=15)
        return code == 0

    def _port_bindable(self, port) -> bool:
        """Can a service BIND 0.0.0.0:<port> in the container right now?
        The allocator's probe — distinct from ``_port_listening`` (which
        asks whether something answers): a service binds 0.0.0.0 (the HOST
        export), so this is exactly the question a failed
        "exited immediately: address already in use" would answer later,
        asked BEFORE the launch instead."""
        py = ("import socket,sys; s=socket.socket(); "
              "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); "
              f"s.bind((\"0.0.0.0\",{int(port)})); s.close(); sys.exit(0)")
        out, code = self._exec(f"python3 -c {shlex.quote(py)}", timeout=15)
        if code != 0 and _rg.sandbox_refused(out):
            raise SandboxSilent(_refusal_line(out))
        return code == 0

    def _listeners(self) -> list:
        """``[(port, pid|None), …]`` for every TCP listener in the container
        (``ss`` is baked into the sandbox image). Best-effort; [] on any
        failure."""
        out, code = self._exec(
            "sh -c 'ss -H -ltnp 2>/dev/null'", timeout=15)
        if code != 0 or not out:
            return []
        found = []
        for line in out.splitlines():
            cols = line.split()
            if len(cols) < 4:
                continue
            addr = cols[3]
            port_s = addr.rsplit(":", 1)[-1]
            if not port_s.isdigit():
                continue
            m = re.search(r"pid=(\d+)", line)
            found.append((int(port_s), int(m.group(1)) if m else None))
        return found

    def _proc_cmdline(self, pid) -> str:
        try:
            out, code = self._exec(
                f"sh -c 'tr \"\\0\" \" \" < /proc/{int(pid)}/cmdline'",
                timeout=10)
        except (TypeError, ValueError):
            return ""
        return out.strip() if code == 0 else ""

    def _proc_start(self, pid) -> str:
        """The kernel's start time of a process (see `registry_guard.valid_start`), '' when unknown."""
        out, code = self._exec(f"sh -c 'set -- $(sed \"s/^.*) //\" /proc/{int(pid)}/stat 2>/dev/null); echo ${{20:-}}'",
                               timeout=10)
        return _rg.valid_start((out or "").strip()) if code == 0 else ""

    def _proc_cwd(self, pid) -> str:
        try:
            out, code = self._exec(
                f"readlink /proc/{int(pid)}/cwd", timeout=10)
        except (TypeError, ValueError):
            return ""
        return out.strip() if code == 0 else ""

    def _proc_project_hint(self, pid) -> Optional[str]:
        """Project id inferred from an arbitrary pid's cwd/cmdline — the
        attribution for listeners that bypassed this supervisor."""
        m = _PROJ_HINT_RE.search(self._proc_cwd(pid) or "")
        if not m:
            m = _PROJ_HINT_RE.search(self._proc_cmdline(pid) or "")
        return m.group(1) if m else None

    def _max_services(self) -> int:
        """Effective concurrent-service cap: the published-port range size
        when one is configured (each host-visible service needs a published
        port — the two numbers were silently the same 5 before), else the
        MAX_SERVICES floor."""
        n = len(default_service_ports())
        return n if n > 0 else MAX_SERVICES

    def _container_generation(self) -> Optional[str]:
        """Id of the LIVE sandbox container, or None when unknown (no
        container yet / stub manager). Stamped on registry entries at start;
        a mismatch at liveness time means the recorded pid belonged to a
        PREVIOUS container generation — the process is gone, and any
        same-numbered pid in the new container is an UNRELATED process
        (review 2026-07-22: PID recycling across a container recreate made
        dead services read RUNNING and pointed stop() at innocents)."""
        # ⚠ id ALONE IS NOT A GENERATION. `close(remove=False)` +
        # `_try_resume_stopped` (docker.py) stop and restart the SAME
        # container — id unchanged — while resetting its pid counter. So a
        # service stamped before an agent restart passed the id==id check,
        # and `_pid_alive` on a RECYCLED pid read an innocent process as the
        # service (§4BW CRITICAL-1: dungeon-crawler pid 132 / jiu-jitsu pid
        # 1825 live on this box, dead but stamped current). `State.StartedAt`
        # changes on every (re)start, so it distinguishes the resume the id
        # cannot. A legacy id-only stamp then mismatches this id:StartedAt
        # form and `_entry_alive` reads it dead — the safe direction (never
        # signals a recycled pid), which is correct because a legacy-stamped
        # row only survives a restart that already killed its process.
        try:
            container = getattr(self.sandbox, "container", None)
            cid = getattr(container, "id", None)
            if not cid:
                return None
            started = ""
            try:
                attrs = getattr(container, "attrs", None) or {}
                started = (attrs.get("State", {}) or {}).get("StartedAt", "")
                if not started and hasattr(container, "reload"):
                    container.reload()
                    attrs = getattr(container, "attrs", None) or {}
                    started = (attrs.get("State", {}) or {}).get("StartedAt", "")
            except Exception:  # noqa: BLE001 — attrs/reload may be stubbed
                started = ""
            return f"{cid}:{started}" if started else str(cid)
        except Exception:  # noqa: BLE001 — a mock may refuse attributes
            return None

    def _entry_alive(self, entry) -> bool:
        """Entry-level liveness: same container generation AND pid alive.
        A stamped entry from a DIFFERENT generation is dead by definition —
        never trust (or signal) its pid number in the new container. Entries
        without a stamp (legacy) or an unknown current generation fall back
        to the plain pid check."""
        return self._entry_state(entry) is True

    def _identity_now(self) -> Optional[str]:
        """The CURRENT container identity, read only once a container EXISTS
        (§4XD M3). With no container object yet, the old check skipped the
        stamp and probed the bare pid through an exec that itself created
        (or resumed) the container — so a pid stamped in an old container
        read ALIVE as whatever process now has that number. The container is
        made to exist first (``ensure_running``, else one no-op exec), then
        its identity is read. None = still unknown."""
        if getattr(self.sandbox, "container", None) is None:
            try:
                _ens = getattr(self.sandbox, "ensure_running", None)
                if callable(_ens):
                    _ens()
                else:
                    self._exec("true", timeout=10)
            except Exception:  # noqa: BLE001 — unknown, never "same container"
                return None
        return self._container_generation()

    def _entry_verdict(self, entry, *, provision: bool = True) -> tuple:
        """``(identity, state)`` for one row — THE stamp check (§4XD M3).

        ``identity``: True = the row's stamp matches the container that
        exists now (or the row is a legacy unstamped one), False = the row
        belongs to another container generation, None = the current identity
        could not be read. ``state``: the three-valued liveness. A stamped row
        is never judged by its bare pid: the identity is read AFTER the
        container exists and again AFTER the pid probe — a container
        recreated in between makes the stamped process gone, whatever the
        probe saw.

        ``provision=False`` (§4XD r2: shutdown's count, the reaper sweep,
        ageing): a container that is not there AND running is never resumed
        or created to answer — every row reads unknown."""
        if not isinstance(entry, dict):
            return False, False
        if not provision and not self._container_running_now():
            return None, None
        stamped = entry.get("container_id")
        if not stamped:
            return True, self._row_pid_state(entry)             # legacy row
        g1 = self._identity_now()
        if not g1:
            return None, None
        if g1 != stamped:
            return False, False
        st = self._row_pid_state(entry)
        g2 = self._container_generation()
        if not g2:
            return None, None
        if g2 != g1:
            return False, False
        return True, st

    def _entry_state(self, entry, *, provision: bool = True) -> Optional[bool]:
        """Three-valued entry liveness (§4GI): ``False`` on a generation
        mismatch or a dead/invalid pid, ``None`` when the probe itself
        failed or the container identity is unknown, ``True`` when the pid
        is alive in THIS container. A row read dead gets ``dead_since`` (when
        the death became known) in place — persisted by `_note_states`."""
        st = self._entry_verdict(entry, provision=provision)[1]
        self._record_reading(entry, st)
        return st

    def _record_reading(self, entry, st) -> None:
        """§4XD r1: a reading is RECORDED where it is made — a row read dead
        gets ``dead_since`` (once), a row read ALIVE loses a stale one (m-1: a
        single false-dead reading used to stick and refuse a live service's
        token for good). Unknown changes nothing."""
        if not isinstance(entry, dict):
            return
        if st is False and not entry.get("dead_since"):
            entry["dead_since"] = time.time()
            self._note_states({"?": (entry, st)}, by_row=True)
        elif st is True and entry.get("dead_since"):
            self._note_states({"?": (dict(entry), st)}, by_row=True)
            entry.pop("dead_since", None)

    def _entry_alive_or_unknown(self, entry) -> bool:
        """Liveness for decisions where "unknown" must count as ALIVE —
        leasing its port to someone else, refusing to start a twin, counting
        the cap. An infra fault used to read as "dead" here, and a live
        service's port was re-issued (R3 review of the 2026-09-13 fixes).
        §4XE r4: a row this process is moving (kept stopped for the copy) is TAKEN — its port and its place under
        the cap."""
        if isinstance(entry, dict) and entry.get("moving") and self.is_moving(entry["moving"]):
            return True
        return self._entry_state(entry) is not False

    def _holder_pid(self, port) -> Optional[int]:
        """Pid LISTENING on <port> inside the container, found via `ss`
        (iproute2, baked into the sandbox image); None when unknown."""
        out, _ = self._exec(
            "sh -c \"ss -H -ltnp 'sport = :%d' 2>/dev/null | "
            "grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2\"" % int(port),
            timeout=10)
        holder = (out or "").strip()
        return int(holder) if holder.isdigit() else None

    def _listen_addrs(self, port) -> Optional[list]:
        """Local ADDRESSES listening on <port> in the container (``ss``), e.g.
        ``["127.0.0.1"]`` or ``["0.0.0.0"]``; None when the probe gave no
        answer. `_port_listening` connects to 127.0.0.1, which a loopback
        bind and a wildcard bind both answer — only the address tells a
        service the HOST can reach from one it cannot (§4KS)."""
        out, code = self._exec(
            "sh -c \"ss -H -ltn 'sport = :%d' 2>/dev/null\"" % int(port),
            timeout=10)
        if code != 0 or not (out or "").strip():
            return None
        addrs = []
        for line in out.splitlines():
            cols = line.split()
            if len(cols) < 4:
                continue
            local = cols[3]
            addr, _, port_s = local.rpartition(":")
            if not port_s.isdigit() or int(port_s) != int(port):
                continue
            addrs.append(addr.strip("[]") or "*")
        return addrs or None

    def _ports_held_by(self, pid) -> list:
        """TCP ports the service's process GROUP listens on (``ss -ltnp``),
        sorted; [] when unknown. The supervisor knew the app bound 8000 and
        reported only "nothing on 8100" (§4LR M2)."""
        try:
            out, code = self._exec(
                "sh -c \"ss -H -ltnp 2>/dev/null; echo ---; ps -o pid= -g %d 2>/dev/null\"" % int(pid),
                timeout=10)
        except Exception:  # noqa: BLE001
            return []
        if code != 0 or "---" not in (out or ""):
            return []
        listing, _, pids = out.partition("---")
        group = {int(x) for x in pids.split() if x.isdigit()} | {int(pid)}
        ports = set()
        for line in listing.splitlines():
            cols = line.split()
            if len(cols) < 4:
                continue
            owners = {int(m) for m in re.findall(r"pid=(\d+)", line)}
            if not owners & group:
                continue
            port_s = cols[3].rpartition(":")[2]
            if port_s.isdigit():
                ports.add(int(port_s))
        return sorted(ports)

    def _host_unreachable_bind(self, port) -> bool:
        """The app on a PUBLISHED port listens on loopback only, in bridge
        mode — the host cannot reach it. False whenever that cannot be
        established (host netns, unpublished port, probe silent)."""
        if self._binds_host_netns():
            return False
        if not is_published_port(port, published_ports=self._published_ports()):
            return False
        return loopback_only(self._listen_addrs(port))

    def _pid_ownership(self, target, owner) -> Optional[bool]:
        """Does <target> belong to <owner>'s process tree? True when it IS
        <owner>, or its process group / session leader is <owner> (setsid
        made the recorded service pid the leader of both — this also matches
        the historical mis-tracked `$!` orphan, whose real process kept the
        launcher's pgid). False on a POSITIVE mismatch. None when /proc gave
        no answer (process vanished mid-check, stub sandbox) — callers pick
        the safe direction for unknown. pgid/sid are fields 3/4 after the
        last ')' in /proc/<pid>/stat (comm may contain spaces/parens)."""
        try:
            target, owner = int(target), int(owner)
        except (TypeError, ValueError):
            return None
        if target == owner:
            return True
        out, code = self._exec(
            f"sh -c 'sed \"s/^.*) //\" /proc/{target}/stat 2>/dev/null "
            f"| cut -d\" \" -f3,4'", timeout=10)
        fields = (out or "").split()
        if code != 0 or len(fields) < 2:
            return None
        return str(owner) in fields[:2]

    def _log_tail(self, name: str, lines: int = 25) -> str:
        try:
            # ⚠ O_NOFOLLOW. `host_dir` is bind-mounted into the container
            # as `/workspace/.services`, so the model plants
            # `ln -s /Users/…/.ghost_api_key /workspace/.services/leak.log`
            # and `manage_services(action='logs', name='leak')` returned the
            # master key straight into its own context. A plain
            # `read_bytes()` follows the link; the name check above cannot
            # see it, because the NAME is perfectly valid.
            path = self.host_dir / f"{name}.log"
            raw = _read_bytes_nofollow(path, max_bytes=_LOG_TAIL_BYTES)
            if not raw:
                time.sleep(0.2)                    # its older part may be being cut off this moment
                raw = _read_bytes_nofollow(path, max_bytes=_LOG_TAIL_BYTES)
            text = raw.decode("utf-8", "replace")
            tail = "\n".join(text.splitlines()[-max(1, int(lines)):])
            mark = _read_bytes_nofollow(path, max_bytes=len(_LOG_DROPPED) + 20, from_start=True).decode("utf-8", "replace")
            if mark.startswith(_LOG_DROPPED) and not tail.startswith(_LOG_DROPPED):
                tail = mark.splitlines()[0] + "\n" + tail
            return tail
        except Exception:  # noqa: BLE001
            return "(no log output)"

    # -- validation ----------------------------------------------------------

    def _validate_key(self, key) -> Optional[str]:
        """Validate a bare service name OR a `project:service` key — BOTH
        halves. The project half becomes a path component in every derived
        filename, so it gets `_SAFE_PROJECT_ID_RE`; the service half gets
        the existing name rule."""
        raw = str(key or "")
        if ":" in raw:
            _kp, _kn = split_key(raw)
            if _kp and not _SAFE_PROJECT_ID_RE.match(str(_kp)):
                return ("Error: invalid project in service key — a project id "
                        "is lowercase letters/digits/dash/underscore, 1-64 "
                        f"chars (got {_kp!r}).")
            return self._validate_name(_kn)
        return self._validate_name(raw)

    @staticmethod
    def _validate_name(name) -> Optional[str]:
        if not name:                                                # §4PE (W8): missing ≠ invalid
            return ("Error: 'name' is required — give the service a name (1-32 chars, letters/"
                    "digits/dash/underscore, starting with a letter, e.g. name='dashboard').")
        if not _NAME_RE.match(str(name)):
            return ("Error: invalid service name — use 1-32 chars, letters/"
                    "digits/dash/underscore, starting with a letter "
                    "(e.g. 'dashboard').")
        return None

    @staticmethod
    def _validate_command(command) -> Optional[str]:
        if not command or not str(command).strip():
            return "Error: 'command' is required for start."
        if len(str(command)) > _MAX_CMD_CHARS:
            return f"Error: command too long (>{_MAX_CMD_CHARS} chars)."
        if _FORBIDDEN_CMD_RE.search(str(command)):
            return ("Error: this command references 127.0.0.1:8000/:8088 — "
                    "inside the sandbox those are NOT the agent API or the "
                    "upstream LLM (separate loopback), and standing in a "
                    "mock for them is forbidden. Host your service on "
                    f"another port (suggested: {SUGGESTED_PORTS}).")
        return None

    @staticmethod
    def _validate_port(port) -> Optional[str]:
        if port is None:
            return None
        try:
            port = int(port)
        except (TypeError, ValueError):
            return f"Error: port must be an integer, got {port!r}."
        if not (1024 <= port <= 65535):
            return f"Error: port {port} out of range (1024-65535)."
        if port in BLOCKED_PORTS:
            return (f"Error: port {port} is reserved (agent API / upstream "
                    f"LLM / NetMon / Tor). Use another port "
                    f"(suggested: {SUGGESTED_PORTS}).")
        return None

    # -- port leases ---------------------------------------------------------

    def _port_block_reason(self, port, reg, alive_map,
                           self_key=None) -> Optional[str]:
        """Why ``port`` cannot be granted right now, or None when it can.
        Checks live registry claims first (no container round-trip), then
        the container bind probe — which also catches UNREGISTERED holders,
        the class the old claim-check missed (solar-sim: an execute-leaked
        `python3 server.py &` held 8102 invisibly)."""
        port = int(port)
        for k, e in reg.items():
            if k == self_key or e.get("port") != port:
                continue
            if alive_map.get(k):
                proj = e.get("project_id")
                return (f"claimed by RUNNING service "
                        f"'{e.get('name') or k}'"
                        + (f" of project {proj}" if proj else ""))
        if not self._port_bindable(port):
            holder = self._holder_pid(port)
            if holder is not None:
                extra = ""
                cl = self._proc_cmdline(holder)
                if cl:
                    extra += f" `{cl[:60]}`"
                hint = self._proc_project_hint(holder)
                if hint:
                    extra += f" (project {hint})"
                return (f"held by an UNREGISTERED process — "
                        f"pid {holder}{extra}")
            return "not bindable (held by an unknown process)"
        return None

    def _allocate_port(self, reg, requested=None, self_key=None):
        """Grant a port lease: ``(port | None, notes)``.

        ``requested`` is a PREFERENCE — honored when grantable, otherwise
        the allocator falls through the published range and the notes say
        who was in the way (the report must explain a moved port, never
        silently relocate). §4XD M5 (operator): a DEAD entry holds NO
        lease — its port is as free as any other (the bind probe still
        decides). It used to be "deferred" as the dead row's restart
        contract, and once dead rows filled the range every new start was
        granted a port another row still claimed (8100/8101 double-leased).
        A restart of the dead row asks for its old port as a preference like
        any start, and is moved (and told) when it was taken. Holders are
        NEVER killed. Returns ``(None, notes)`` when nothing is grantable."""
        notes = []
        # §4XE r3 F2: a row being moved (stopped, between its stop and its start under the project) keeps its lease
        alive_map = {k: (True if (isinstance(e, dict) and e.get("moving") and self.is_moving(k))
                         else self._entry_alive_or_unknown(e)) for k, e in reg.items()
                     if k != self_key}
        if requested is not None:
            why = self._port_block_reason(requested, reg, alive_map,
                                          self_key)
            if why is None:
                return int(requested), notes
            notes.append(f"requested port {int(requested)} is "
                         f"unavailable: {why}")
        span = default_service_ports()
        for cand in span:
            if requested is not None and cand == int(requested):
                continue
            why = self._port_block_reason(cand, reg, alive_map, self_key)
            if why is None:
                notes.append(f"assigned free port {cand}"
                             + (" instead" if requested is not None else ""))
                return cand, notes
        _span_txt = (os.environ.get("GHOST_SANDBOX_SERVICE_PORTS",
                                    SUGGESTED_PORTS)
                     if span else "none configured")
        notes.append(
            f"no free port in the published range ({_span_txt}) — "
            f"stop a service (action='status' shows the port map) or widen "
            f"GHOST_SANDBOX_SERVICE_PORTS (needs a sandbox recreate, which "
            f"kills running services)")
        return None, notes

    # -- operations ----------------------------------------------------------

    def is_moving(self, key) -> bool:
        """§4XE r3: is ``key`` (old or new) being moved by a promotion in THIS process right now? A registry row
        still marked "moving" with no move in this process (the agent stopped mid-move) is read as what it is: a
        stopped row (no pid), restartable by `run restart`."""
        return str(key).lower() in self._moving_snapshot()

    def _moving_snapshot(self) -> set:
        """§4XE r4: the moving keys (lower case), copied under `_moving_lock`."""
        lk = getattr(self, "_moving_lock", None)
        if lk is None:
            return {x.lower() for x in (getattr(self, "_moving", None) or {})}
        with lk:
            return {x.lower() for x in self._moving}

    def _row_moving(self, key, entry) -> bool:
        """§4XE r4: the row ``key`` is being moved by THIS process now (kept stopped for the copy)."""
        return isinstance(entry, dict) and bool(entry.get("moving")) and self.is_moving(key)

    def _moving_refusal(self, name, project_id=None) -> Optional[str]:
        """§4XE r2 m2: the refusal for a key a promotion is moving right now (None otherwise, and always None for
        the move's own calls)."""
        if getattr(self._tl, "in_move", False):
            return None
        moving = self._moving_snapshot()
        if not moving:
            return None
        k = str(name) if ":" in str(name) else entry_key(project_id, name)
        if k.lower() in moving:
            return f"Error: service '{name}' is being moved to a project — try again shortly."
        return None

    def start(self, name: str, command: str, *, port=None,
              workdir: Optional[str] = None, project_id=None, _asked=None) -> str:
        """§4SK: a start that REPLACED a running service says so on every
        path, and the registry decides what happened. A row with a pid and a
        fresh token IS the service now — the note leads the result. No such
        row: the new command did not start, the old row is put back
        (stopped) so `restart` brings the old command back. An exception
        after the stop changes nothing in the registry (r4: a guessed
        restore orphaned a launched process and contradicted a saved row);
        the reply says what is known. The lock is held across the whole call
        (r4: a stop between the run and the verdict was undone).
        ``_asked``: (command, port) as originally asked — restart carries
        them, so a restart does not forget a moved port."""
        _mv = self._moving_refusal(name, project_id)
        if _mv:
            return _mv
        with self._lock:
            _mv = self._moving_refusal(name, project_id)     # §4XE r5: again under the lock (a raced move_stop)
            if _mv:
                return _mv
            _REPLACE_TLS.done = None
            self._stale_note = ""
            try:
                try:
                    out = self._start_impl(name, command, port=port, workdir=workdir,
                                           project_id=project_id, _asked=_asked)
                except SandboxSilent as e:       # raised only before anything is launched (§5BB)
                    out = ToolOutcome.failed(
                        f"Error: '{name}' was not started — the sandbox did not answer: {e} (Nothing was "
                        "launched.)", world_changed=False, reason_code="sandbox_no_answer")
                if self._stale_note:            # §4UY C13: say which stale server made room
                    from ..tools.outcome import with_text as _with_text
                    out = _with_text(out, self._stale_note + "\n" + str(out))
            except Exception as e:  # noqa: BLE001
                done = _replace_record()
                if not done:
                    raise
                return ToolOutcome.failed(
                    f"{done[0]} Then the start failed with {type(e).__name__}: {e} — the old service is "
                    "stopped; whether the new command is running is NOT known (status may read it DEAD "
                    "with no pid even if it runs — check with execute, e.g. `ps`, before a restart).",
                    world_changed=True, reason_code="service_replace_failed")
            finally:
                done = _replace_record()
                _REPLACE_TLS.done = None
            if not done:
                return out
            note, old_key, old_entry, new_key = done
            reg = self._load()
            cur = reg.get(new_key)
            if cur and cur.get("pid") and cur.get("token") != old_entry.get("token"):
                # the ONE place the note is written (r3: three in-line copies)
                text = note + "\n" + str(out)
                if isinstance(out, ToolOutcome):
                    return ToolOutcome(text, status=out.status, world_changed=True, reason_code=out.reason_code)
                return text
            if old_key not in reg:
                reg[old_key] = old_entry        # old pid → reads DEAD, truthfully
                self._save(reg)
        _, _nm = split_key(old_key)
        return ToolOutcome.failed(
            f"{note} The new command did NOT start: {str(out).strip()} "
            f"The old registration was kept (stopped): action='restart' name='{_nm}' "
            "runs the old command again.",
            world_changed=True,
            reason_code=getattr(out, "reason_code", None) or "service_replace_failed")

    def _start_impl(self, name: str, command: str, *, port=None,
                    workdir: Optional[str] = None, project_id=None, _asked=None) -> str:
        _asked_cmd = command
        try:
            _asked_port = int(port) if port is not None else None
        except (TypeError, ValueError):
            _asked_port = None
        _asked_fixed = bool(_asked and _asked[0])
        if _asked_fixed:                        # restart: the ORIGINAL ask, not the stored rewrite
            _asked_cmd, _asked_port = _asked[0], _asked[1]
        # Callers (restart, project tooling) may pass a scoped KEY as the
        # name — normalize to (project_id, display-name) first so validation
        # and file stems see the display name. An explicit key's project
        # WINS over the ambient bound project (review 2026-07-30: the
        # ambiguity error tells the model to "use the full key", so the
        # full key must not be silently re-scoped).
        if ":" in str(name or ""):
            _kp, _kn = split_key(name)
            # ⚠ VALIDATE BOTH HALVES. `_validate_name` below only ever saw
            # the RIGHT half, and `_file_stem` merely swaps ':' for '--', so
            # every `../` in the project half survived into the filename
            # stem — and `mkdir(parents=True)`, the `.cmd.sh` write and the
            # `.log`/`.pid` unlinks all followed it out of the sandbox.
            # Demonstrated §4DX round 2:
            #   name='../../victim/pwn:svc'
            #   -> wrote <sandbox>/.services/../../victim/pwn--svc.cmd.sh
            # i.e. arbitrary host directory creation plus a file containing
            # model-authored shell.
            if _kp and not _SAFE_PROJECT_ID_RE.match(str(_kp)):
                return ("Error: invalid project in service key — a project id "
                        "is lowercase letters/digits/dash/underscore, 1-64 "
                        "chars (got %r). Use 'project:service' with a real "
                        "project id, or just 'service'." % (_kp,))
            project_id = _kp or project_id
            name = _kn
        # port=0 (or 'none') opts out of the port lease entirely — the rare
        # non-listening worker. Detected before validation (0 is out of the
        # valid bind range by design).
        _portless = port is not None and \
            str(port).strip().lower() in ("0", "none", "no", "off")
        if _portless:
            port = None
        # An explicit RESERVED port is a preference like any other (§4LR
        # minor): the same port written in the command was re-leased, the
        # argument was refused — 3 live refusals, one the first step of an
        # aborted turn.
        _reserved_req = None
        try:
            if port is not None and int(port) in BLOCKED_PORTS:
                _reserved_req, port = int(port), None
        except (TypeError, ValueError):
            pass
        for err in (self._validate_name(name),
                    self._validate_command(command),
                    self._validate_port(port)):
            if err:
                return err
        name = str(name)
        project_id = str(project_id).strip() if project_id else None
        _root_file_server = False
        with self._lock:
            reg = self._load()
            # Scope-limited resolution: the bound project's spelling of this
            # name, or a legacy unscoped entry (adopted into the project
            # below) — NEVER another project's service (see
            # _resolve_for_start). Case-variants remain one service
            # (the req-43 'WebOS' vs 'webos' duplicate + port conflict).
            key = self._resolve_for_start(reg, name, project_id)
            if key is not None:
                _, name = split_key(key)
            entry = reg.get(key) if key else None
            _replaced_note = ""
            _replace = None
            _state = self._entry_state(entry) if entry else False
            if entry and _state is not False:
                # §4SK (req a60aa2de): a `webos` entry from an earlier day
                # — `cd /workspace/webos && python3 -m http.server`, the
                # directory since deleted, every request a 404 — answered a
                # start with a NEW command and port as "already running …
                # use it as it is"; the model navigated to it, tried to copy
                # its file into the missing directory, then did the stop and
                # the start it had been told to do: 4 turns. A start that
                # names a different command is a replace, done here in one
                # call; a service whose served directory is gone is dead
                # whatever its pid says.
                # UNKNOWN liveness (an infra fault, §4GI) is never replaced:
                # a kill that cannot be confirmed is a gamble — the note
                if _state is None:
                    return already_running_message(name, entry, command)
                _dir = served_dir(entry)
                _gone = bool(_dir) and not self._dir_exists(_dir)
                if same_command(entry, command, workdir=workdir, port=port) and not _gone:
                    return already_running_message(name, entry, command, served=_dir)
                # the stop waits for the checks that can still refuse (the
                # cap, the workdir): r2 — a refused workdir used to come back
                # "nothing was launched" with the old service already killed
                _replace = (key, entry, _dir,
                            ("its directory " + _dir + " no longer exists" if _gone
                             else "it ran a different command"))
                reg.pop(key, None)
            # Re-key a resolved LEGACY (unscoped) entry into the bound
            # project's scope: the replacement entry below records the
            # ownership the old one lacked.
            if key is not None and project_id and ":" not in key:
                reg.pop(key, None)
            key = entry_key(project_id, name)
            stem = _file_stem(key)
            _max = self._max_services()
            alive = sum(1 for k2, e2 in reg.items()
                        if k2 != key and self._entry_alive_or_unknown(e2))
            if alive >= _max:
                # §4UY C13: workspace servers never expired, so the cap (5, across every conversation) filled
                # with stale ones nobody used. At the cap, the OLDEST conversation server (no project: a
                # project's server is that project's app) that has run past STALE_SERVER_S is stopped to make
                # room — never a live-but-unknown one (an infra fault), never a project's.
                _reclaimed = self._reclaim_stale(reg, key)
                if _reclaimed:
                    alive -= 1
            if alive >= _max:
                # ft live 11-18 (w6_rest): the slots were other conversations' services, which this turn's
                # `status` does not list — "stop one first (action='status')" was a dead end. Name them and
                # give the routes that need no slot.
                _names = [str(e2.get("name") or k2.rsplit(":", 1)[-1]) for k2, e2 in reg.items()
                          if k2 != key and self._entry_alive_or_unknown(e2)][:_max]
                try:                                   # review r1: a member never sees others' service names
                    from ..utils.logging import requester_is_member as _member
                    if _member():
                        _names = ["…"]
                except Exception:  # noqa: BLE001
                    _names = ["…"]
                return (f"Error: {_max} services already running ({', '.join(_names)}) — the cap. Stop one you own "
                        f"(action='stop'); on the owner's own turn `run status all=true` lists every run with its id. "
                        f"Or test without a long-lived server: the framework's test client (Flask "
                        f"`app.test_client()`), or a bounded run in one execute "
                        f"(`timeout 20 python3 app.py & sleep 2; curl -s localhost:5000/; kill %1`).")

            # Resolve + VALIDATE the workdir BEFORE anything launches
            # (2026-07-12). The launch below runs `cd <wd> && setsid …` inside
            # an async subshell, where a cd failure is INVISIBLE: the service
            # log's redirection opens after the cd, so nothing is written
            # anywhere — the model saw only "not listening" and thrashed
            # through identical retries (observed live: workdir
            # '/projects/<id>' — a container-absolute path missing the
            # /workspace prefix — cost a 137s request 3 failed launches).
            # Default workdir: the bound project's workspace when it exists
            # (a project's service serves ITS output — `python3 -m
            # http.server` from /workspace would serve EVERY project's
            # files), else the sandbox root as before.
            if workdir is None and project_id:
                _proj_wd = f"{CONTAINER_WORKDIR}/projects/{project_id}"
                if self._is_dir(_proj_wd):
                    workdir = _proj_wd
            wd = str(workdir or CONTAINER_WORKDIR)
            if not wd.startswith("/"):
                # Relative paths are relative to /workspace by contract.
                wd = f"{CONTAINER_WORKDIR}/{wd}"
            # §4XO (probe D1): `cd <folder> && …` — the form this warning itself recommends — is not the root
            # r11: the target is RESOLVED against the workdir — only a folder strictly under it is exempt (`cd ..`,
            # `cd site/..`, `$PWD`, `-` and a second `cd` or php's own `-t` root are not)
            _cd = re.match(r"\s*cd\s+(['\"]?)([^\s'\";&|]+)\1\s*&&", str(command))
            _cd_sub = False
            if _cd and not re.search(r"[$`~]|^-", _cd.group(2)):
                _tgt = posixpath.normpath(posixpath.join(wd, _cd.group(2)))
                _root = CONTAINER_WORKDIR.rstrip("/")
                _rest = str(command)[_cd.end():]
                _cd_sub = (_tgt.startswith(_root + "/")
                           and not re.search(r"(?:^|[;&|])\s*cd\s", _rest)
                           and not re.search(r"\bphp\s+-S\b.*\s-t\s", _rest))
            _root_file_server = (
                wd.rstrip("/") == CONTAINER_WORKDIR.rstrip("/")
                and re.search(r"\bhttp\.server\b|\bphp\s+-S\b", str(command))
                and not re.search(r"--directory\b|(?<![\w-])-d\s", str(command))
                and not _cd_sub)
            if not self._is_dir(wd):
                _healed = None
                if not wd.startswith(CONTAINER_WORKDIR):
                    _cand = f"{CONTAINER_WORKDIR}{wd}"
                    if self._is_dir(_cand):
                        _healed = _cand
                if _healed:
                    logger.info("manage_services: healed workdir %s -> %s",
                                wd, _healed)
                    wd = _healed
                else:
                    return (f"Error: workdir {wd!r} does not exist in the "
                            f"sandbox. Paths are inside the container — use a "
                            f"path relative to {CONTAINER_WORKDIR} (e.g. "
                            f"'projects/<id>') or the full "
                            f"{CONTAINER_WORKDIR}/... path. Nothing was "
                            f"launched.")

            if _replace is not None:
                # §4SK: the replace's stop, after every check that can refuse
                # without touching the old service and before the port lease
                # (whose bind probe would read the old process's port as taken)
                _old_key, _old_entry, _dir, _why = _replace
                self._last_kill_survived = False
                self._last_kill_unknown = False
                self._kill_service(_old_entry, others=reg.values())
                if getattr(self, "_last_kill_unknown", False):
                    # §4XD r2 m-1: as restart — never launch over an instance whose state is unknown
                    reg[_old_key] = _old_entry
                    self._save(reg)
                    return ToolOutcome.failed(
                        f"Service '{name}' could NOT be replaced — its state is UNKNOWN (the sandbox "
                        f"container's identity could not be read), so its process could not be checked; "
                        f"nothing was signalled or launched and the registry entry is kept. Retry once the "
                        f"sandbox answers.", world_changed=False, reason_code="service_state_unknown")
                if getattr(self, "_last_kill_survived", False):
                    reg[_old_key] = _old_entry
                    self._save(reg)
                    return ToolOutcome.failed(
                        f"Service '{name}' could NOT be replaced — the running process "
                        f"(pid {_old_entry.get('pid')}) survived TERM+KILL and still holds its port. "
                        f"Retry, or check {CONTAINER_SERVICES_DIR}/{_file_stem(_old_key)}.log",
                        world_changed=False, reason_code="service_kill_survived")
                _old_port = _old_entry.get("port")
                _replaced_note = (f"Replaced the running '{name}' (pid {_old_entry.get('pid')}, "
                                  f"`{_norm_cmd(_old_entry.get('command'))[:160]}`"
                                  + (f" on port {_old_port}" if _old_port else "")
                                  + (f", serving {_dir}" if _dir else "")
                                  + f") — {_why}.")
                _REPLACE_TLS.done = (_replaced_note, _old_key, _old_entry, key)
                pretty_log("Service Replaced", f"{name}: {_why} — relaunching with the new command",
                           icon=Icons.RETRY)
            _left_note = ""
            if entry and _replace is None and _state is False and self._entry_verdict(entry)[0] is True:
                # §5BB: its main process had ended and workers of it live on — they may hold the port
                _was = self._leftovers(entry, end=True)
                if _was and _was["found"]:
                    _left_note = (f"{len(_was['found'])} process(es) left over from the last run of '{name}' were ended"
                                  if not _was["left"] else
                                  f"processes left over from the last run of '{name}' could not be ended: "
                                  + ", ".join(map(str, _was["left"])))
            # ── Port lease (2026-07-30, §4G) ──
            # Services exist to expose a project's output over HTTP
            # (operator definition), so EVERY start is granted a lease
            # unless explicitly opted out with port=0. The requested port
            # (argument, or a literal the command itself names) is a
            # PREFERENCE; the allocator grants it when free or falls
            # through the published range, explaining any move. An occupied
            # preferred port is no longer an error OR a doomed launch — the
            # service starts on the granted port, $PORT tells the app, and
            # a hardcoded literal is rewritten below.
            _alloc_notes: list = [_left_note] if _left_note else []
            if _reserved_req is not None:
                _alloc_notes.append(f"port {_reserved_req} is RESERVED (agent API / "
                                    f"LLM / Tor) — a free port is assigned instead")
            _blocked_cmd_port = None
            if not _portless:
                _requested = port
                if _requested is None:
                    _cmd_port = extract_command_port(command)
                    if _cmd_port is not None:
                        if self._validate_port(_cmd_port) is None:
                            _requested = _cmd_port
                            if not _asked_fixed and _asked_port is None:
                                _asked_port = _cmd_port      # r3: the port the command asked for
                            _alloc_notes.append(
                                f"no port argument — the command names "
                                f"port {_cmd_port}, using it as the "
                                f"preference")
                        else:
                            # The command hardcodes a RESERVED port (8080
                            # etc.) — allocate elsewhere and rewrite the
                            # literal below, or the app binds the reserved
                            # port anyway and only the late not-listening
                            # diagnostic would catch it (review 2026-07-30).
                            _blocked_cmd_port = _cmd_port
                            _alloc_notes.append(
                                f"the command names RESERVED port "
                                f"{_cmd_port} — a free port is assigned "
                                f"instead")
                port, _notes = self._allocate_port(
                    reg, requested=_requested, self_key=key)
                _alloc_notes.extend(_notes)
                if port is None:
                    return ("Error: could not grant a port for "
                            f"'{name}': " + "; ".join(_alloc_notes)
                            + "\n" + self._port_map_text(reg))
                _rewrite_from = None
                if _requested is not None and int(port) != int(_requested):
                    _rewrite_from = _requested
                elif _blocked_cmd_port is not None:
                    _rewrite_from = _blocked_cmd_port
                if _rewrite_from is not None:
                    _rewritten, _rw, _left = rewrite_command_port(
                        command, _rewrite_from, port)
                    _rw_note = _port_rewrite_note(_rewrite_from, port, _rw, _left)
                    command = _rewritten
                    if _rw_note:
                        _alloc_notes.append(_rw_note)
                try:
                    _loopback = bool(self._binds_host_netns())
                except Exception:  # noqa: BLE001
                    _loopback = False
                command, _dp_note = add_default_port(command, port, loopback=_loopback)
                if _dp_note:
                    _alloc_notes.append(_dp_note)

            # The command ships as a SCRIPT via the bind mount (no quoting
            # hazards), then launches detached: setsid gives it a fresh
            # process group (so stop can kill the whole tree) and the shell
            # exiting re-parents it to the container's PID 1 — out of reach
            # of execute()'s timeout.
            # Export the assigned port so the app can BIND it instead of
            # hardcoding one (2026-07-12). Without this an app that hardcodes,
            # say, 5055 while the manager probes 8100 looks "started but not
            # listening", and the agent thrashes reconciling the mismatch. A
            # well-behaved app does `port = int(os.environ.get("PORT", …))`.
            # Both PORT (the de-facto convention: Flask/Heroku/gunicorn/many
            # frameworks read it) and the explicit GHOST_SERVICE_PORT are set.
            self._mkdir_in_ws(self.host_dir)


            # Strip a redundant leading `cd X && ` when workdir already puts
            # us in X — the model habitually passes BOTH, and the inner
            # relative cd then fails FROM the workdir (X/X doesn't exist),
            # killing the service with a confusing log.
            _cmd_str = str(command).rstrip()
            _m = re.match(r"^\s*cd\s+([^\s;&|]+)\s*&&\s*(.+)$", _cmd_str,
                          re.DOTALL)
            if _m:
                _tgt = _m.group(1).strip("'\"").rstrip("/")
                _tgt_abs = (_tgt if _tgt.startswith("/")
                            else f"{CONTAINER_WORKDIR}/{_tgt}")
                if _tgt_abs == wd.rstrip("/") or \
                        wd.rstrip("/").endswith("/" + _tgt.lstrip("/")):
                    logger.info("manage_services: dropped redundant 'cd %s' "
                                "(workdir=%s already covers it)", _tgt, wd)
                    _cmd_str = _m.group(2).strip()
            # HOST bind address depends on the sandbox network mode — this is
            # a SECURITY boundary, not just a reachability one.
            #
            # * BRIDGE mode (macOS default): the container has its own netns
            #   behind docker NAT. docker publishes host 127.0.0.1:<port> ->
            #   container <port>, and a loopback-bound app never receives the
            #   forwarded packets — so it must bind 0.0.0.0. That is safe here
            #   because 0.0.0.0 inside a NAT-isolated container is NOT a LAN
            #   address; only the explicitly-published loopback mapping escapes.
            #
            # * HOST-netns mode (`--network host`, explicit since §4KF): the
            #   container SHARES the host's network stack. 0.0.0.0 there binds
            #   EVERY host interface, so the service — hosting UNTRUSTED,
            #   LLM-generated code with no auth of its own — becomes reachable
            #   LAN-wide. Bind loopback instead: the operator still reaches it
            #   at 127.0.0.1:<port> on the host (shared netns) and so does the
            #   in-sandbox browser, with zero LAN exposure. (binds_host_netns()
            #   was written for exactly this decision and had never been
            #   consulted — the mitigation was inert until now.)
            #
            # Frameworks that read HOST (uvicorn/gunicorn --host, `flask run`,
            # many Node servers) pick it up; the report + docs tell hand-rolled
            # apps to honour it. In bridge mode this is the code half of "host
            # something remotely-reachable" (`tailscale serve` on the host is
            # the other half); in host mode remote exposure is likewise an
            # explicit operator action, never an unauthenticated default.
            _env_prefix = ""
            if port is not None:
                try:
                    _host_netns = bool(self.sandbox.binds_host_netns())
                except Exception:  # noqa: BLE001 — stub/older manager → bridge
                    _host_netns = False
                _bind_host = "127.0.0.1" if _host_netns else "0.0.0.0"
                _env_prefix = ("export PYTHONUNBUFFERED=1\n"   # a log tail, not an empty buffer (§4LR)
                               f"export PORT={int(port)}\n"
                               f"export GHOST_SERVICE_PORT={int(port)}\n"
                               f"export HOST={_bind_host}\n"
                               f"export GHOST_SERVICE_HOST={_bind_host}\n")
            _pidfile_in = f"{CONTAINER_SERVICES_DIR}/{stem}.pid"
            # `exec` the command so the (setsid) shell BECOMES it — same pid,
            # still the session/group leader — so the pid we record IS the real
            # process (not a wrapper the shell forked and then exited from,
            # which left status() showing DEAD and stop() killing nothing). Only
            # for a single SIMPLE command; a compound one (`a && b`, pipes)
            # can't be exec'd, so it runs normally and the port-reclaim fallback
            # + group kill still cover it. Prefer `workdir=` over `cd x && …`.
            _run_line = (("exec " + _cmd_str)
                         if not re.search(r"[;&|\n]", _cmd_str) else _cmd_str)
            # Per-service credential (2026-07-30): a sandbox-hosted app is a
            # participant client of the agent (the chess coach calls
            # /api/game/move for its moves/coaching) but must NEVER hold the
            # master API key. The supervisor mints a token at start, the app
            # reads $GHOST_SERVICE_TOKEN, and the agent's game routes accept
            # it while the registry entry exists — stop() revokes it with
            # the entry. The auth rollout (2026-07-13) silently orphaned
            # this app class; discovered when the released chess coach
            # could no longer reach the agent at all.
            _svc_token = secrets.token_hex(16)
            # Writable per-service STATE dir (2026-07-30 "later 5"): a
            # RELEASED workspace is chmod'd read-only by design, but apps
            # have runtime state (saved games, uploads). State lives
            # OUTSIDE the artifact — .services/state/<stem>/, exported as
            # $GHOST_SERVICE_STATE_DIR — created before launch, KEPT across
            # stop/restart (a stopped game server's saves must survive),
            # purged only with the owning project's hard delete. Observed
            # live: the released chess coach 500'd on every move because it
            # wrote game_state.json into its now-immutable workspace.
            # A symlinked `state/` (or `state/<stem>`) would take this
            # mkdir — and everything the service then writes — out of the
            # sandbox. `_file_stem` guarantees a direct child, so resolving
            # and containing is enough.
            _state_dir = self.host_dir / "state" / stem
            _state_root = (self.host_dir / "state")
            try:
                # ⚠ The PARENT too: `mkdir(parents=True)` follows a
                # symlinked `state/` and creates the service's writable
                # directory outside the sandbox — the enabling half of the
                # purge_state escape.
                if _state_root.is_symlink():
                    return ("Error: services state dir is a symbolic link; "
                            "refusing to launch.")
                self._mkdir_in_ws(_state_root)
                if _state_root.resolve().parent != self.host_dir.resolve():
                    return ("Error: services state dir resolves outside the "
                            "services directory; refusing to launch.")
                if _state_dir.exists() and _state_dir.is_symlink():
                    return (f"Error: service state path {stem!r} is a symbolic "
                            "link; refusing to launch.")
                self._mkdir_in_ws(_state_dir)
                if not str(_state_dir.resolve()).startswith(
                        str(_state_root.resolve()) + os.sep):
                    return (f"Error: service state path {stem!r} resolves "
                            "outside the services directory; refusing.")
            except OSError as _e:
                return f"Error: could not prepare service state dir: {_e}"
            _state_dir_in = f"{CONTAINER_SERVICES_DIR}/state/{stem}"
            # ⚠ O_NOFOLLOW — the fourth instance of the fixed-name write
            # that §4DX fixed three of, in the file that change set was also
            # editing. A symlink planted at `<stem>.cmd.sh` redirected this
            # model-authored shell script onto any host file.
            try:
                _write_text_nofollow(
                    self.host_dir / f"{stem}.cmd.sh",
                    "#!/bin/sh\n" + _env_prefix
                    + f"export GHOST_SERVICE_TOKEN={_svc_token}\n"
                    + f"export GHOST_SERVICE_STATE_DIR={_state_dir_in}\n"
                    + f"export GHOST_SERVICE_NAME={shlex.quote(name)}\n"
                    # Record THIS shell's pid. Under `setsid` it is the
                    # session/group leader, so `kill -- -<pid>` reaps the
                    # whole tree. With the exec below, $$ IS the service
                    # process — the registry tracks the REAL pid, not the
                    # transient `$!` launcher that stop() used to miss,
                    # orphaning the service (2026-07-12).
                    # …with its start time (§5BB): together they name one process, the number alone is reused.
                    # Built-ins only: a sandbox full of processes can still start a service that takes their place
                    + "{ read -r _l < /proc/$$/stat; } 2>/dev/null; set -- ${_l##*) }\n"
                    + f"echo \"$$ ${{20:-}}\" > {_pidfile_in}; set --; unset _l\n"
                    + _run_line + "\n")
            except ValueError as _ve:
                # A refusal must come back as a tool RESULT, not an
                # exception: an exception is rendered to the model as "did
                # you forget a required argument?" and it retries the same
                # call until it burns its strikes.
                return f"Error: {_ve}"
            except OSError as _oe:
                return (f"Error: '{name}' was not started — its start script could not be written "
                        f"({_oe.strerror or _oe}). Nothing was launched. If the disk is full, free space first.")
            # §4RD: the stale log/pid go INSIDE the launch below, not from the
            # host. A host-side unlink right before the launch made the bind
            # mount show `.services` as missing to the container 1–5 times in
            # 20 (measured 2026-10-25): the log redirection failed with
            # "Directory nonexistent", nothing ran, and the service read as
            # "exited immediately" with "(no log output)" (req e2c7c7f4).
            # In the container: 0 failures in 50.

            # Persist the entry (with its credential) BEFORE the process
            # launches (2026-07-30 follow-up): a service's FIRST act may be
            # probing the agent with $GHOST_SERVICE_TOKEN, and validation
            # reads THIS registry — saving only after the launch + liveness
            # + port-probe sequence left a ~2-8s window in which the
            # service's own startup probe was 403'd. Observed live:
            # chess-coach-v2 resolves its base URL once at import, got
            # rejected in that window, and permanently fell back to the
            # wrong loopback address. pid=None marks it provisional (reads
            # as dead); every failure return below pops it again.
            reg[key] = {
                "name": name, "command": _cmd_str, "pid": None,
                "port": int(port) if port is not None else None,
                "portless": bool(_portless),
                "token": _svc_token,
                "workdir": wd, "started_at": time.time(),
                "project_id": project_id,
                # §4SK r2: the command and port as ASKED (before a taken port
                # was moved) — the same start again is the same service
                "asked": _norm_cmd(_asked_cmd), "asked_port": _asked_port,
                "container_id": self._container_generation(),
            }
            _err = self._try_save(reg)
            if _err:
                return (f"Error: '{name}' was not started — the service registry could not be saved ({_err}). "
                        "Nothing was launched. If the disk is full, free space first.")

            def _drop_row():
                reg.pop(key, None)
                self._try_save(reg)

            inner = (
                f"rm -f {CONTAINER_SERVICES_DIR}/{stem}.log {CONTAINER_SERVICES_DIR}/{stem}.pid; "
                f"cd {shlex.quote(wd)} && "
                f"setsid nohup perl -e {shlex.quote(_LOG_KEEPER_PL)} {SERVICE_LOG_MAX_BYTES} "
                f"sh {CONTAINER_SERVICES_DIR}/{stem}.cmd.sh "
                f">> {CONTAINER_SERVICES_DIR}/{stem}.log 2>&1 & echo $!"
            )
            _launch_say = f"launch '{key}': sh {CONTAINER_SERVICES_DIR}/{stem}.cmd.sh in {wd}"
            out, code = self._quiet_exec(f"sh -c {shlex.quote(inner)}", 30, _launch_say)
            if code == 0 and _launch_redirect_failed(out):
                # the exit code is `echo $!`'s — a redirection that failed in
                # the background shows only in the output (§4RD): once more
                time.sleep(0.5)
                out, code = self._quiet_exec(f"sh -c {shlex.quote(inner)}", 30, _launch_say)
                if code == 0 and _launch_redirect_failed(out):
                    _drop_row()
                    # nothing ran: a rejection, so the same start may be re-issued
                    return ToolOutcome.rejected(
                        f"Error: '{name}' was not started — the sandbox could not create its "
                        f"log file ({out.strip()[:200]}). Nothing is running. Tried twice; if the "
                        f"error names the path itself (e.g. 'Is a directory'), fix that path "
                        f"before starting again.", reason_code="service_launch_failed")
            if code != 0 and _rg.sandbox_refused(out):
                # §5BB: the sandbox answered for itself — the launch may have reached it all the same
                if self._leftovers(reg[key], end=True) is None:
                    reg[key]["launch_unknown"] = True
                    self._try_save(reg)
                    return ToolOutcome.failed(
                        f"Error: it is NOT known whether '{name}' was started — the sandbox did not answer: "
                        f"{_refusal_line(out)} Its registration is kept: once the sandbox works, action='stop' "
                        f"name='{name}' ends what may run, then start it again.",
                        world_changed=True, reason_code="service_state_unknown")
            if code != 0:
                _drop_row()
                # DECLARED failure: a process WAS spawned. Every other
                # `Error:` return in this class is a validation refusal that
                # launched nothing, so the wrapper can treat the rest as
                # rejections — which is what stops them arming the pre-flight
                # guard against the model's corrected re-issue.
                return ToolOutcome.failed(
                    f"Error: failed to launch '{name}' "
                    f"(exit {code}): {out.strip()[:400]}",
                    world_changed=True, reason_code="service_launch_failed")
            # Prefer the pid the script recorded (the real session leader,
            # written to <name>.pid as its first action). Poll briefly for the
            # bind-mounted file to appear.
            pid, pid_start = None, ""
            pid_path = self.host_dir / f"{stem}.pid"
            for _ in range(20):        # ~2s
                try:
                    # ⚠ O_NOFOLLOW + O_NONBLOCK. `read_text()` follows a
                    # symlink AND blocks forever on a FIFO — and this runs
                    # under `asyncio.to_thread`, so each hit permanently
                    # consumes an executor thread. `write_text_nofollow` 200
                    # lines up carries a comment about exactly this hazard;
                    # the read never got it.
                    # §4XC M2: and bounded — a 64 GB sparse .pid was read whole, 20×
                    _txt = _read_bytes_nofollow(pid_path, max_bytes=64, from_start=True).decode(
                        "utf-8", "replace").strip()
                    _parts = _txt.split()
                    if _parts and _parts[0].isdigit():
                        pid = int(_parts[0])
                        pid_start = _rg.valid_start(_parts[1]) if len(_parts) > 1 else ""
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(0.1)
            if pid is None:
                # Fallback: the transient launcher pid from `echo $!`.
                for tok in reversed(out.split()):
                    if tok.isdigit():
                        pid = int(tok)
                        break
            if pid is None:
                _drop_row()
                # DECLARED failure: a process WAS spawned. Every other
                # `Error:` return in this class is a validation refusal that
                # launched nothing, so the wrapper can treat the rest as
                # rejections — which is what stops them arming the pre-flight
                # guard against the model's corrected re-issue.
                return ToolOutcome.failed(
                    f"Error: could not determine '{name}' pid "
                    f"from launcher output: {out.strip()[:200]!r}",
                    world_changed=True, reason_code="service_pid_unknown")

            time.sleep(1.2)
            _pst = _rg.pid_state(self._exec, pid, started=pid_start) if pid_start else self._pid_state(pid)
            if _pst is None:
                # §4GI: the probe failed, not the service — keep the row (it
                # is reaped by a later confirmed probe) and say so.
                pretty_log(
                    "Service Probe Unclear",
                    f"could not confirm '{name}' (pid {pid}) after launch — "
                    "sandbox probe failed; the row is kept and re-checked on "
                    "the next status/stop.",
                    level="WARNING", icon=Icons.WARN)
            elif _pst is False:
                # §5BB: a program that puts itself into the background ends here while its server lives on, without
                # a row: nothing would ever stop it
                _was = self._leftovers(reg[key], end=True)
                _more = ""
                if _was and _was["found"]:
                    _more = (f"\nIt had left {len(_was['found'])} process(es) running in the background; they were "
                             + ("ended. " if not _was["left"] else f"told to end, still running: {', '.join(map(str, _was['left']))}. ")
                             + "A service must stay in the foreground: start it without its daemon/background option.")
                _drop_row()
                tail = self._log_tail(stem)
                # DECLARED failure: a process WAS spawned. Every other
                # `Error:` return in this class is a validation refusal that
                # launched nothing, so the wrapper can treat the rest as
                # rejections — which is what stops them arming the pre-flight
                # guard against the model's corrected re-issue.
                return ToolOutcome.failed(
                    f"Error: service '{name}' exited immediately.\n"
                    f"--- log tail ---\n{tail}{_more}",
                    world_changed=True, reason_code="service_exited_immediately")

            listening = None
            if port is not None:
                for _ in range(6):
                    if self._port_listening(port):
                        listening = True
                        break
                    time.sleep(1.0)
                else:
                    listening = False
                    if self._silent():
                        listening = None           # not asked, so not known (§5BB)

            # The TCP probe is container-wide — it can't tell WHO answered.
            # If the identified holder is positively foreign (not this pid,
            # not in its process group/session), the app failed to bind and
            # something else answers the port: say so instead of a false
            # "listening ✓" (review 2026-07-22). Unknown holders (probe gave
            # no pid) keep the old benefit of the doubt.
            foreign_holder = None
            if listening:
                _holder = self._holder_pid(port)
                if _holder is not None and \
                        self._pid_ownership(_holder, pid) is False:
                    foreign_holder = _holder

            reg[key] = {
                "name": name, "command": _cmd_str, "pid": pid, "pid_start": pid_start,
                "port": int(port) if port is not None else None,
                # Persisted opt-out (review 2026-07-30): port=None alone is
                # ambiguous — restart must know this worker CHOSE no port.
                "portless": bool(_portless),
                # The participant credential exported as $GHOST_SERVICE_TOKEN
                # — valid while this entry exists (see valid_service_token).
                "token": _svc_token,
                "workdir": wd, "started_at": time.time(),
                # Ownership (2026-07-30, §4G): the project this service
                # exposes — lifecycle coupling and the briefing read this
                # field; None for project-less utilities.
                "project_id": project_id,
                # Container generation stamp: a recreate invalidates every
                # pid; comparing this at liveness time stops recycled pids
                # from reading as RUNNING (review 2026-07-22).
                "container_id": self._container_generation(),
                # §4SK r2: as ASKED, before a taken port was moved
                "asked": _norm_cmd(_asked_cmd), "asked_port": _asked_port,
            }
            _err = self._try_save(reg)
            if _err:
                # §5BB: a process nothing records can be neither stopped nor found again
                self._kill_service(reg[key], others=[e for k2, e in reg.items() if k2 != key])
                _gone = not (self._last_kill_survived or self._last_kill_unknown)
                _drop_row()
                return ToolOutcome.failed(
                    f"Error: '{name}' was started, but its registration could not be saved ({_err}), so it was "
                    + ("stopped again" if _gone else f"told to stop — pid {pid} may still run")
                    + ". If the disk is full, free space first, then start it again.",
                    world_changed=not _gone, reason_code="service_registry_unsaved")

        # Process alive but the requested port never came up. This is the
        # "app crashed after startup / missing dependency / bound a DIFFERENT
        # port" case — and the cause is almost always sitting in the service
        # log (e.g. `ModuleNotFoundError: No module named 'chess'`). Surface it
        # NOW (2026-07-12): previously this returned a vague "NOT listening
        # yet" with no diagnostics, so the agent proceeded to browse the URL,
        # got ERR_CONNECTION_REFUSED, and only THEN discovered the missing
        # deps — a whole browse→fail→install→restart cycle for an error that
        # was already captured. Same log-tail treatment the immediate-exit
        # branch above already gives.
        # Port answers, but by a process that provably is NOT this service —
        # the classic "address already in use" shape: the app failed to bind
        # and whatever already held the port keeps answering. Without this
        # check the report said "listening ✓" and the agent verified the
        # WRONG process via the browser (review 2026-07-22).
        if port is not None and foreign_holder is not None:
            tail = self._log_tail(stem)
            return ToolOutcome.failed(
                f"Service '{name}' started (pid {pid}) BUT port {port} is "
                f"answered by a DIFFERENT process (pid {foreign_holder}), not "
                f"'{name}' — it most likely failed to bind (address already "
                f"in use). What answers on http://127.0.0.1:{port} is NOT "
                f"this service. Stop whatever holds the port (action='status' "
                f"to check registered services) or stop '{name}' and start "
                f"it on another port.\n--- {name} log tail ---\n{tail}",
                # the process exists, so something DID change
                world_changed=True, reason_code="service_port_hijacked")

        if port is not None and listening is False:
            tail = self._log_tail(stem)
            held = self._ports_held_by(pid)
            where = ""
            if held:
                where = (f" It IS listening on port {', '.join(map(str, held))} "
                         f"instead — the app ignores the lease; make it bind $PORT "
                         f"({port}) or name {port} in the command.")
                if set(held) & BLOCKED_PORTS:
                    # a RESERVED port (the agent's own API in host mode,
                    # Tor's): never left held by a service
                    _rp = ', '.join(str(x) for x in held if x in BLOCKED_PORTS)
                    if not self._kill_pgroup(pid):            # True = the tree is GONE
                        where += (f" Port {_rp} is RESERVED and the service could NOT be "
                                  f"stopped — action='stop' name='{name}' now.")
                    else:
                        where += f" Port {_rp} is RESERVED, so the service was STOPPED."
            return ToolOutcome.failed(
                f"Service '{name}' started (pid {pid}) but nothing is "
                f"listening on port {port} after ~6s.{where or ' It likely FAILED to bind (missing dependency, a crash on import, or the app binds a different port).'} "
                f"Check the log below BEFORE trying "
                f"to reach it:\n--- {name} log tail ---\n{tail}\n"
                f"Fix the cause (e.g. pip install the missing module, or point "
                f"the app at port {port}), then action='restart' name='{name}'.",
                world_changed=True, reason_code="service_failed_to_bind")

        _unconfirmed = (port is None or listening is None) and _pst is None               # §4PF (W9)
        lines = [(f"Service '{name}' started (pid {pid}) — liveness NOT confirmed: the sandbox probe failed; "
                  f"re-check with action='status' before relying on it" if _unconfirmed
                  else f"Service '{name}' RUNNING (pid {pid})")
                 + (f" — project {project_id}" if project_id else "")
                 + "."]
        for _n in _alloc_notes:
            lines.append(f"{_n}." if _n == _left_note else f"Port lease: {_n}.")
        if port is not None:
            lines.append(
                f"In-sandbox URL: http://127.0.0.1:{port} — the browser and "
                f"execute tools reach it there ({'listening ✓' if listening else 'NOT confirmed: the sandbox stopped answering'}). The port is "
                f"exported to the app as $PORT.")
            _pub = self._published_ports()
            if self._binds_host_netns():
                # host netns: a wildcard bind is EVERY host interface — the
                # LAN (§4LR M6: HOST=127.0.0.1 is only an env var)
                _addrs = self._listen_addrs(port) or []
                if any(a in ("0.0.0.0", "*", "::") for a in _addrs):
                    lines.append(
                        f"⚠ WARNING: '{name}' listens on ALL interfaces "
                        f"({', '.join(_addrs)}) and the sandbox shares the host "
                        f"network — it is reachable from the LAN. Bind 127.0.0.1 "
                        f"($HOST) and restart it.")
            if self._host_unreachable_bind(port):
                # §4KS: published, but bound to the container's loopback —
                # the remote-access hint here would be a false "reachable".
                lines.append(loopback_bind_warning(port))
            elif is_published_port(port, published_ports=_pub):
                lines.append(remote_access_hint(port))
            elif not self._binds_host_netns():
                # Bridge mode and an unpublished port: say so — silence here
                # read as "reachable" to the model AND the operator (2026-09-03).
                # …with the command and workdir as STORED in the row: a later
                # reader of this report (a restart in another session) has
                # neither.
                lines.append(unpublished_port_warning(
                    port, published_ports=_pub, command=_cmd_str, workdir=wd))
        if _root_file_server:
            # it publishes the WHOLE sandbox — other projects and
            # `.services/registry.json` with every service token (§4LR)
            lines.append(
                "⚠ WARNING: this file server is rooted at the sandbox root, so it "
                "publishes EVERYTHING there — other projects and the service "
                "registry (with service tokens). Stop it and start it again with "
                "--directory <folder> (or `cd <folder> && …`) unless the user wants that.")
        lines.append(
            f"Logs: action='logs' name='{name}' · stop: action='stop'. "
            f"It survives across turns until stopped (or the sandbox "
            f"container is recreated).")
        return "\n".join(lines)

    def _kill_pgroup(self, pid) -> bool:
        """TERM then KILL a supervised process's whole tree — group, session
        and ``/proc`` descendants — through the ONE dash-safe script in
        ``registry_guard`` (§4GI). The pid floor lives there too: a planted
        registry row naming pid 0/1 is REFUSED with a log line, where this
        method used to run ``kill -TERM -- -1 || kill -TERM 1`` — the ``--``
        form is a dash syntax error, so the fallback TERMed docker-init."""
        # ⚠ RETURN WHAT ACTUALLY HAPPENED (§4GK round 4). This discarded
        # `kill_tree`'s answer, so `_kill_service` could report a clean stop
        # over a process that survived TERM+KILL — pidfile unlinked, row
        # dropped, process still holding its port. The jobs sibling has
        # always re-probed; this one did not.
        _oc: dict = {}
        ok = _rg.kill_tree(
            self._exec, pid,
            log=lambda msg: pretty_log("Service Kill", msg,
                                       level="ERROR", icon=Icons.SHIELD),
            timeout=30, outcome=_oc)
        self._last_kill_infra = _oc.get("unknown")       # §4XD r3 m-6: nothing known, not "survived"
        return ok

    def _kill_port_holder(self, port, owner_pid=None) -> bool:
        """Kill whatever is LISTENING on <port> in the container — the safety
        net for an orphaned service whose tracked pid was wrong (the old `$!`
        bug), so the real process was left bound to the port. When
        ``owner_pid`` is given, a holder that PROVABLY belongs to a different
        process tree (not that pid, nor in its process group/session) is left
        alone — reclaim must never shoot a process this service doesn't own
        (review 2026-07-22: stop('dead-twin') used to kill whoever had since
        taken the port). Unknown ownership (holder vanished mid-check, stub
        exec) still reclaims: the historical mis-tracked orphan sits in the
        recorded pid's process group and DOES resolve, and a vanished holder
        makes the kill a no-op. Best-effort."""
        holder = self._holder_pid(port)
        if holder is None:
            return False
        if owner_pid is not None and \
                self._pid_ownership(holder, owner_pid) is False:
            logger.info(
                "manage_services: NOT reclaiming port %s — holder pid %s "
                "belongs to a different process tree than pid %s",
                port, holder, owner_pid)
            return False
        # §4GK round 6: the verdict travels here too. This threw it away and
        # returned True unconditionally, so a reclaim whose HOLDER survived
        # TERM+KILL still left `_last_kill_survived` False — `stop()` then
        # reported "stopped", dropped the row and unlinked the pidfile while
        # the port was still held. Round 5 fixed exactly this on the sibling
        # call site in the same function.
        if not self._kill_pgroup(holder):
            self._last_kill_survived = True
            return False
        return True

    def _last_use(self, key, entry) -> float:
        """When a service was last used: its start, a status/logs by name (`used_at`), or the last line its
        log got (a server logs the requests it serves) — whichever is newest."""
        times = []
        for f in ("started_at", "used_at"):
            try:
                times.append(float(entry.get(f) or 0))
            except (TypeError, ValueError):
                pass
        try:
            st = os.lstat(self.host_dir / f"{_file_stem(key)}.log")
            import stat as _stat
            if _stat.S_ISREG(st.st_mode):
                times.append(st.st_mtime)
        except OSError:
            pass
        return max(times or [0.0])

    def _touch(self, key) -> None:
        """Record a use of a service (status / logs by name) — the idle clock `_reclaim_stale` reads."""
        try:
            with self._lock:
                reg = self._load()
                if key in reg and not reg[key].get("dead_since"):   # §4XD r3 m-7: never on a dead row
                    reg[key]["used_at"] = time.time()
                    self._save(reg)
        except Exception:  # noqa: BLE001 — bookkeeping only
            logger.debug("services: use not recorded", exc_info=True)

    # -- dead rows (§4XD M2/M5) ---------------------------------------------
    #
    # A dead row is the stored command/port/workdir `restart` brings back. It
    # holds NO port lease (M5), its token authenticates only for
    # DEAD_TOKEN_GRACE_S after the death is known, and it is removed by
    # `forget` (the `run stop` of an ended server) or by maintenance once dead
    # for DEAD_ROW_MAX_AGE_S (`age_dead_entries`).

    def _died_at(self, key, entry) -> float:
        """Best-known time of death: the row's LAST SIGN OF LIFE — its start,
        a use, its log's last line, or the last time maintenance saw it alive.
        A lower bound on the death, so a row is never kept alive by not
        having been looked at."""
        try:
            ds = float(entry.get("dead_since") or 0)
            ua = float(entry.get("used_at") or 0)
        except (TypeError, ValueError):
            ds, ua = 0.0, 0.0
        if ds and ua > ds:
            entry = {**entry, "used_at": None}             # §4XD r3 m-7: a look after death is no life
        t = self._last_use(key, entry)
        try:
            t = max(t, float(entry.get("alive_seen_at") or 0))
        except (TypeError, ValueError):
            pass
        return t

    @staticmethod
    def _dead_reason(entry, ident) -> str:
        if ident is False:
            return "sandbox recreated"
        if not entry.get("pid"):
            return "launch never recorded a pid"
        return "process exited"

    def _verdicts(self, reg, *, provision: bool = True) -> Dict[str, tuple]:
        """``{key: (identity, state)}`` for every row (see `_entry_verdict`);
        a row read dead gets its ``dead_since`` in place."""
        out = {}
        for k, e in reg.items():
            if self._row_moving(k, e):
                out[k] = (True, None)          # §4XE r4: being moved — never read dead, never dated or aged
                continue
            ident, st = self._entry_verdict(e, provision=provision)
            self._record_reading(e, st)
            out[k] = (ident, st)
        return out

    def _note_states(self, observed, *, by_row: bool = False) -> None:
        """Persist what readings found (``{key: (row as read, state)}``):
        ``dead_since`` for a row read dead, its removal for a row read alive.
        A row is matched by token, pid AND container stamp (and by key unless
        ``by_row``) — a row restarted, or a provisional row (pid None) whose
        launch finished meanwhile, is a different row and is left alone.
        Never raises."""
        try:
            now = time.time()
            with self._lock:
                reg = self._load()
                dirty = False
                for k, (seen, st) in observed.items():
                    if not isinstance(seen, dict) or st is None:
                        continue
                    keys = [k] if not by_row else list(reg)
                    for k2 in keys:
                        e = reg.get(k2)
                        if not isinstance(e, dict) or any(
                                e.get(f) != seen.get(f) for f in ("token", "pid", "container_id")):
                            continue
                        if st is False and not e.get("dead_since"):
                            e["dead_since"] = seen.get("dead_since") or now
                            dirty = True
                        elif st is True and e.get("dead_since"):
                            e.pop("dead_since", None)
                            dirty = True
                if dirty:
                    self._save(reg)
        except Exception:  # noqa: BLE001 — bookkeeping only
            logger.debug("services: states not recorded", exc_info=True)

    def entry_states(self, *, provision: bool = True) -> Dict[str, Optional[bool]]:
        """``{key: True | False | None}`` — every row's liveness now (None =
        unknown: probe failed or container identity unreadable, counted as
        LIVE wherever a lease or a kept container depends on it). The boot
        line, the shutdown keep rule and `run`'s "outside run" count all read
        THIS, so they agree (§4XD)."""
        reg = self._load()
        v = self._verdicts(reg, provision=provision)
        self._note_states({k: (reg[k], st) for k, (_i, st) in v.items()})
        return {k: st for k, (_i, st) in v.items()}

    def live_count(self, budget_s: float = _LIVE_COUNT_BUDGET_S, skip_recorded_dead: bool = False) -> int:
        """Rows that are alive or unknown — the services a container stop
        would kill (§4XD: shutdown keeps the container for THESE only).

        §4XD r2: never resumes or creates the container (not running → every
        row unknown → counted), and HARD-bounded: the readings run on a
        worker thread and the count returns at ``budget_s`` whatever a probe
        is doing; rows not read by then count as live.

        ``skip_recorded_dead`` (§5AT, the workspace load): a row the reaper recorded dead is read again like
        any other (r3: a wrong record hid a live service) and does not count when it cannot be read now."""
        rows = list(self._load().values())
        doubt = [not (skip_recorded_dead and e.get("dead_since")) for e in rows]      # what "unknown" counts as
        if not rows:
            return 0
        read: list = []

        def work():
            with self._quiet_probes():
                for e in rows:
                    read.append(self._entry_state(e, provision=False))
        t = threading.Thread(target=work, daemon=True, name="ghost-svc-live-count")
        t.start()
        t.join(max(0.0, float(budget_s)))
        got = list(read)
        got += [None] * (len(rows) - len(got))
        return sum(1 for st, d in zip(got, doubt) if st or (st is None and d))

    def _container_running_now(self) -> bool:
        """Is the container object there AND running — read without
        `ensure_running` (§4XD r1 m-4: maintenance and the liveness sweep
        must never resume or provision a stale container)."""
        c = getattr(self.sandbox, "container", None)
        if c is None:
            return False
        try:
            if hasattr(c, "reload"):
                c.reload()
            st = getattr(c, "status", None)
        except Exception:  # noqa: BLE001
            return False
        return st is None or str(st) == "running"          # a stub without a status: running

    #: Rows the sweep has already reported without a log writer
    _mute_said: frozenset = frozenset()

    def record_liveness(self) -> Dict[str, Optional[bool]]:
        """The reaper's periodic reading of every row (§4XD r1 M-B): records
        deaths and recoveries for the token check, which reads only what is
        recorded. Nothing when the container is not running (it is never
        resumed for this). §4XD r2 m-3: the probes are quiet — one
        "Service Liveness" line per sweep, only when a row changed; a
        launching row (no pid yet) is not reported dead (r3 m-4). While the
        sandbox's Tor egress is down every exec is refused (and logged as an
        ERROR by the sandbox): nothing is probed, and one line says so per
        outage (r3 m-5)."""
        if not self._container_running_now():
            return {}
        reg0 = {k: e for k, e in self._load().items() if isinstance(e, dict)}
        if self._egress_down():
            if reg0 and not getattr(self, "_sweep_outage_logged", False):
                self._sweep_outage_logged = True
                pretty_log("Service Liveness",
                           f"{len(reg0)} row(s) unknown: sandbox egress unavailable — not probed "
                           f"until it is back", level="WARNING", icon=Icons.SANDBOX_BOX)
            return {k: None for k in reg0}
        self._sweep_outage_logged = False
        before = {k: bool(e.get("dead_since")) for k, e in reg0.items()}
        with self._quiet_probes():
            states = self.entry_states(provision=False)
            unread = self._without_log_writer([reg0[k] for k, st in states.items() if st is True and k in reg0])
        mute = {k for k, e in reg0.items() if e.get("pid") in unread}
        if mute - self._mute_said:
            pretty_log("Service Liveness", f"the log writer of {', '.join(sorted(mute))} is gone: what it prints is "
                       "lost until it is restarted", level="WARNING", icon=Icons.WARN)
        self._mute_said = mute
        died = sorted(k for k, st in states.items()
                      if st is False and not before.get(k) and (reg0.get(k) or {}).get("pid") is not None)
        back = sorted(k for k, st in states.items() if st is True and before.get(k))
        if died or back:
            pretty_log("Service Liveness",
                       (f"read dead: {', '.join(died)}" if died else "")
                       + ("; " if died and back else "")
                       + (f"alive again: {', '.join(back)}" if back else ""),
                       icon=Icons.SANDBOX_BOX)
        return states

    def _egress_down(self) -> bool:
        """The sandbox refuses every command right now (Tor egress configured
        and neither enforced nor blocked) — `egress_gate.network_refusal`."""
        try:
            from .egress_gate import network_refusal
            return network_refusal(self.sandbox) is not None
        except Exception:  # noqa: BLE001
            return False

    def _quiet_probes(self):
        """Within: this thread's supervisor execs write no durable line each
        (§4XD r2 m-3: the 5-minute sweep would add one per row per sweep)."""
        import contextlib
        tl = self.__dict__.setdefault("_tl", threading.local())

        @contextlib.contextmanager
        def cm():
            prev = getattr(tl, "quiet", False)
            tl.quiet = True
            try:
                yield
            finally:
                tl.quiet = prev
        return cm()

    def dead_entries(self) -> list:
        """Every row read DEAD now: ``[{key, name, project_id, port, command,
        died_at, dead_since, reason}]``. ``died_at`` is the best-known death
        (last sign of life), ``dead_since`` when the death became known,
        ``reason`` "sandbox recreated" / "process exited" / "launch never
        recorded a pid". Stable interface for `tools/runs.py` (§4XD)."""
        reg = self._load()
        v = self._verdicts(reg)
        self._note_states({k: (reg[k], st) for k, (_i, st) in v.items()})
        out = []
        for k, (ident, st) in v.items():
            if st is not False:
                continue
            e = reg[k]
            out.append({
                "key": k, "name": e.get("name") or split_key(k)[1],
                "project_id": e.get("project_id"), "port": e.get("port"),
                "command": e.get("command"), "died_at": self._died_at(k, e),
                "dead_since": e.get("dead_since"), "reason": self._dead_reason(e, ident),
            })
        return out

    def forget(self, key, token=None) -> bool:
        """Remove ONE dead row by its exact registry key — its token stops
        authenticating and its port is nobody's (§4XD M2; `run stop` of an
        ended server calls this). Refuses (False) a row that is alive or
        whose liveness is unknown, an unknown key, or an invalid key — and,
        given ``token``, a row whose token is another (a later start of the
        same name). The log and saved state are kept (as `stop` keeps them)."""
        if self._validate_key(key):
            return False
        key = str(key)
        with self._lock:
            reg = self._load()
            entry = reg.get(key)
            if not isinstance(entry, dict):
                return False
            if token is not None and entry.get("token") != token:
                return False
            if self._entry_state(entry) is not False:
                return False
            if self._entry_verdict(entry)[0] is True and (self._leftovers(entry, end=True) or {}).get("left"):
                return False                      # §5BB: workers of it run on and could not be ended
            reg.pop(key, None)
            self._save(reg)
        self._unlink_pidfile(_file_stem(key))
        pretty_log("Service Row Removed", f"{key} · port {entry.get('port')} · dead row forgotten",
                   icon=Icons.SANDBOX_BOX)
        return True

    def _move_target(self, old_key, new_project_id):
        """(new_key, old_stem, new_stem) of a move to another project, or None for an invalid key."""
        if self._validate_key(old_key):
            return None
        _, nm = split_key(old_key)
        new_key = entry_key(new_project_id, nm)
        if ":" not in new_key or self._validate_key(new_key) or new_key == str(old_key):
            return None
        return new_key, _file_stem(old_key), _file_stem(new_key)

    def _both_hold_data(self, old_stem, new_stem) -> bool:
        """Do the moved server's saved-state folder AND the target's hold data? (Never merged or overwritten.)"""
        hd = self.host_dir
        ws = hd.parent.resolve()
        return (self._state_has_data(ws, ws / hd.name / "state" / old_stem)
                and self._state_has_data(ws, ws / hd.name / "state" / new_stem))

    def _move_files(self, old_stem, new_stem) -> None:
        """A STOPPED service's log, pidfile and saved-state folder follow its key (through the pinned walk)."""
        from ..utils.host_paths import rename_under, rmtree_under
        hd = self.host_dir
        ws = hd.parent.resolve()
        st_src, st_dst = ws / hd.name / "state" / old_stem, ws / hd.name / "state" / new_stem
        if self._state_has_data(ws, st_src) and not self._state_has_data(ws, st_dst):
            try:
                rmtree_under(ws, st_dst)          # an EMPTY folder left at the target (a start creates one)
            except (OSError, ValueError, RuntimeError):
                pass
        for sub, ext in (("", ".log"), ("", ".pid"), ("state", "")):
            base = ws / hd.name / sub if sub else ws / hd.name
            try:
                # a dead service's old log/pidfile at the target is replaced; a state folder never is
                rename_under(ws, base / f"{old_stem}{ext}", base / f"{new_stem}{ext}", overwrite=not sub)
            except (OSError, ValueError, RuntimeError):
                pass                              # missing (no log yet / no state) or refused

    def rekey(self, old_key, new_project_id, token, *, workdir=None, command=None,
              snapshot: Optional[dict] = None) -> Optional[str]:
        """§4XD r2 M3 / r4: move ONE DEAD row to another project's key — its
        log, pidfile and saved-state folder move with it. Returns the new key,
        or None — nothing changed — for an invalid key, a row whose token is
        not ``token``, a row whose process runs or whose state is unknown (a
        running process keeps the paths it was started with: a LIVE server
        moves by `move_by_restart`), a new key that already exists, or two
        saved-state folders that both hold data.

        §4XE: ``workdir`` / ``command`` — where (and what) the moved row starts next time, when a promotion moved
        its files into the project's folder (a dead row's next `restart` runs its STORED command in its STORED
        workdir). Not given = kept. §4XE r2 m4: ``snapshot`` — an entry snapshot whose ``workdir`` and ``command``
        the moved row takes back exactly (a key it lacks is removed): putting a row back after a failed move."""
        t = self._move_target(old_key, new_project_id)
        if t is None:
            return None
        new_key, old_stem, new_stem = t
        with self._lock:
            reg = self._load()
            entry = reg.get(str(old_key))
            if not isinstance(entry, dict) or token is None or entry.get("token") != token:
                return None
            if self._name_taken(reg, old_key, new_project_id) is not None or self._entry_state(entry) is not False:
                return None
            if self._row_moving(str(old_key), entry) or self._both_hold_data(old_stem, new_stem):
                return None                      # (§4XE r4: a row this process is moving is not re-keyed under it)
            self._move_files(old_stem, new_stem)
            reg.pop(str(old_key), None)
            moved = dict(entry, project_id=str(new_project_id))
            if workdir:
                moved["workdir"] = str(workdir)
            if command:
                moved["command"] = str(command)
            moved.pop("moving", None)            # §4XE r4: a stale mark never travels with a re-keyed row
            if snapshot is not None:
                for _k in ("workdir", "command"):
                    if _k in snapshot:
                        moved[_k] = snapshot[_k]
                    else:
                        moved.pop(_k, None)
            reg[new_key] = moved
            self._save(reg)
        pretty_log("Service Row Moved", f"{old_key} → {new_key} · port {entry.get('port')} · dead row, files moved",
                   icon=Icons.SANDBOX_BOX)
        return new_key

    def _name_taken(self, reg, old_key, new_project_id) -> Optional[str]:
        """§4XD r5 M1: a row OTHER than the moved one that a start of its name in the project could resolve to —
        the exact key, a case variant (`p2:Web`; start resolves case-insensitively and would REPLACE it), or an
        unscoped legacy row of that name in any spelling (start adopts a dead one and deletes it). A superset of
        `_resolve_for_start`'s matches. Its key, or None."""
        _, nm = split_key(old_key)
        names = (entry_key(new_project_id, nm).lower(), str(nm).lower())
        return next((k for k in reg if k != str(old_key) and k.lower() in names), None)

    def move_by_restart(self, old_key, new_project_id, token, *, command=None, port=None,
                        workdir=None, asked=None, before_start=None, rollback: bool = False,
                        original=None) -> dict:
        """§4XD r4 (coordinator): a RUNNING server moves to a project by a
        restart — its state folder is in the running process's environment,
        so it cannot move under it. Stopped (verified), its files moved as a
        dead row's, then started under the project's key on the same port (a
        normal start: the result is the supervisor's own). The launch clears
        the log (``rm -f <stem>.log``, as every restart does): the moved log
        does not survive the new start — the saved state does.

        r5 m4: ``command``/``port``/``workdir``/``asked`` — what to start,
        passed in by `run` (rebuilt from the run's own command); the
        registry's copy (sandbox-writable) is used only when not given.
        §4XE r1 (operator: promotion copies, servers follow): ``before_start``
        — called once the old process is verifiably stopped and before the
        new one starts (a promotion copies the server's folder then: a
        consistent copy, nothing writes it meanwhile). ``rollback``: when it
        returns False or raises, or the start under the project fails, what
        that start launched is stopped and the ORIGINAL is started again
        under its old key (``original``: its command/port/workdir/asked from
        the run's own row — §4XE r2 m3; the registry copy only without it) —
        ``{"moved": False, "rolled_back": True, "restored": bool, "why",
        "text", "restore_text"}``. Without ``rollback`` a raising hook is
        logged and the start still runs.

        §4XE r2 m2: three parts — `move_stop` (under the lock), the hook
        (NOT under the lock: a long copy never makes other keys wait; the
        moving keys answer "being moved" meanwhile), `move_finish` (under
        the lock).

        Returns ``{"moved": bool, "why": str, "new_key", "text", "downtime_s",
        "raised"}``. Not moved (nothing touched): an invalid key, another
        token, a name the project already has in any spelling (r5 M1), an
        UNKNOWN state, both saved-state folders holding data; or the stop
        failed (the process runs as before). ``moved`` with ``text``: the
        start's result, possibly a failure; ``raised``: the start raised
        (r5 m1) — the row is registered DEAD under the project either way."""
        h = self.move_stop(old_key, new_project_id, token)
        if not h.get("ok"):
            return {"moved": False, "why": h.get("why", "not moved")}
        ready = True
        if before_start is not None:
            try:
                ready = before_start() is not False
            except Exception:  # noqa: BLE001
                ready = not rollback
                logger.warning("move_by_restart: the before-start step for %s raised", h["new_key"], exc_info=True)
        return self.move_finish(h, command=command, port=port, workdir=workdir, asked=asked, ready=ready,
                                rollback=rollback, original=original)

    def move_stop(self, old_key, new_project_id, token) -> dict:
        """§4XE r2 m2: the first part of a move — every check, then the verified stop (a dead row is only taken out
        of the registry), under the lock. ``{"ok": True, …handle}`` — the old and new keys are then MOVING until
        `move_finish` — or ``{"ok": False, "why"}`` with nothing touched."""
        t = self._move_target(old_key, new_project_id)
        if t is None:
            return {"ok": False, "why": "its key cannot be moved"}
        new_key, old_stem, new_stem = t
        with self._lock:
            reg = self._load()
            entry = reg.get(str(old_key))
            if not isinstance(entry, dict) or token is None or entry.get("token") != token:
                return {"ok": False, "why": "it is no longer this run's service"}
            taken = self._name_taken(reg, old_key, new_project_id)
            if taken is not None:
                return {"ok": False, "why": (
                    f"the project already has '{split_key(taken)[1]}'" if ":" in taken else
                    f"a service named '{taken}' already exists outside the project (legacy, unscoped)")}
            st = self._entry_state(entry)
            if st is None:
                return {"ok": False, "why": "its state is unknown (the sandbox did not answer) — not touched"}
            if self._both_hold_data(old_stem, new_stem):
                return {"ok": False, "why": "it and the project's service of that name both hold saved data"}
            t0 = time.time()
            if st is True:
                self._last_kill_survived = False
                self._last_kill_unknown = False
                out = self.stop(str(old_key))
                if (getattr(self, "_last_kill_survived", False) or getattr(self, "_last_kill_unknown", False)
                        or str(old_key) in self._load()):
                    return {"ok": False, "why": f"it could not be stopped for the move ({str(out)[:160]})"}
            else:
                reg.pop(str(old_key), None)
                self._save(reg)
            with self._moving_lock:
                self._moving[str(old_key)] = new_key
                self._moving[new_key] = str(old_key)
            # §4XE r3 F1/F2: the row STAYS for the copy — stopped (no pid), its port still leased, its token kept,
            # marked "moving": a probe reads "being moved" (never gone), no start is granted its port
            reg3 = self._load()
            reg3[str(old_key)] = dict(entry, pid=None, moving=new_key)
            self._save(reg3)
        return {"ok": True, "old_key": str(old_key), "new_key": new_key, "old_stem": old_stem,
                "new_stem": new_stem, "entry": entry, "t0": t0, "new_project_id": str(new_project_id)}

    def move_finish(self, h: dict, *, command=None, port=None, workdir=None, asked=None, ready: bool = True,
                    rollback: bool = False, original=None) -> dict:
        """§4XE r2 m2: the second part of a move (under the lock) — its files follow the key, it starts under the
        project; with ``rollback`` a start that failed (or ``ready=False``: its folder was not copied) restarts the
        ORIGINAL instead. The keys stop being MOVING."""
        old_key, new_key, entry = h["old_key"], h["new_key"], h["entry"]
        old_stem, new_stem, t0 = h["old_stem"], h["new_stem"], h["t0"]
        new_project_id = h["new_project_id"]
        with self._lock:
            self._tl.in_move = True
            try:
                self._drop_moving_row(old_key)
                _, nm = split_key(old_key)
                out, raised = None, ""
                if rollback and not ready:
                    return self._roll_back_move(old_key, new_key, old_stem, new_stem, entry, out, raised, ready,
                                                t0, original=original, files_moved=False)
                try:
                    self._move_files(old_stem, new_stem)
                    h["files_moved"] = True
                    if command is None:
                        command = entry.get("command") or ""
                        port = 0 if entry.get("portless") else entry.get("port")
                        workdir = entry.get("workdir")
                        asked = (entry.get("asked"), entry.get("asked_port")) if entry.get("asked") else None
                    out = self.start(nm, command, port=port, workdir=workdir, project_id=new_project_id,
                                     _asked=asked)
                except Exception as ex:  # noqa: BLE001 — stopped already: never leave it without a registration
                    raised = type(ex).__name__
                    logger.warning("move_by_restart: the start under %s raised", new_key, exc_info=True)
                # the start wrote `new_key` itself: every other spelling of the name was refused above (r5 M1)
                reg2 = self._load()
                cur = reg2.get(new_key)
                if raised and isinstance(cur, dict) and cur.get("token") != entry.get("token"):
                    # r6: the start saved its row (and maybe launched) BEFORE it raised — stop what it launched: by
                    # its pid after the stamp check (the registry is sandbox-writable), else by the holder of the
                    # port it was leased (no pid to check ownership against: the lease was this start's); then the
                    # DEAD row with the old token goes back, so `run restart` reaches it
                    try:
                        if cur.get("pid"):
                            _ident, _st = self._entry_verdict(cur, provision=False)
                            if _ident is True and _st is not False:
                                self._kill_pgroup(cur["pid"])
                        elif cur.get("port") is not None:
                            self._kill_port_holder(cur["port"])
                    except Exception:  # noqa: BLE001
                        logger.error("move_by_restart: what the raised start under %s launched could not be "
                                     "stopped", new_key, exc_info=True)
                    reg2.pop(new_key, None)
                    if rollback:
                        self._save(reg2)             # (what it launched is stopped; its row goes with the rollback)
                if rollback and (raised or self._start_failed(new_key, entry, out)):
                    return self._roll_back_move(old_key, new_key, old_stem, new_stem, entry, out, raised, ready,
                                                t0, original=original)
                if new_key not in reg2 and (raised or str(out).startswith("Error:")):
                    # its registration under the project (reads DEAD, the old token) — `run restart` brings it back
                    reg2[new_key] = dict(entry, project_id=str(new_project_id))
                    self._save(reg2)
                dt = time.time() - t0
            finally:
                self._tl.in_move = False
                with self._moving_lock:
                    self._moving.pop(old_key, None)
                    self._moving.pop(new_key, None)
        pretty_log("Service Row Moved", f"{old_key} → {new_key} · port {entry.get('port')} · restarted "
                   f"({dt:.1f} s)" + (f" · the start raised {raised}" if raised else ""), icon=Icons.SANDBOX_BOX)
        return {"moved": True, "why": "", "new_key": new_key, "text": out, "downtime_s": dt,
                "raised": raised}

    def _drop_moving_row(self, old_key) -> None:
        """§4XE r3: the stopped row kept for the copy goes — the start under the project (or the original's) takes
        its port now."""
        reg0 = self._load()
        if isinstance(reg0.get(str(old_key)), dict) and reg0[str(old_key)].get("moving"):
            reg0.pop(str(old_key), None)
            self._save(reg0)

    def move_abort(self, h: dict, *, original=None, why: str = "") -> dict:
        """§4XE r3 F4: a move that failed in the middle (an error after `move_stop`, inside or after `move_finish`):
        whatever the start under the project launched is stopped, the files go back if they moved, and the
        ORIGINAL starts again under its old key (as a rollback). The keys stop being MOVING. Never raises."""
        old_key, new_key = h["old_key"], h["new_key"]
        with self._lock:
            self._tl.in_move = True
            try:
                return self._roll_back_move(old_key, new_key, h["old_stem"], h["new_stem"], h["entry"], None,
                                            why or "an error", True, h["t0"], original=original,
                                            files_moved=bool(h.get("files_moved")))
            except Exception as ex:  # noqa: BLE001
                logger.error("move abort of %s failed", old_key, exc_info=True)
                return {"moved": False, "rolled_back": True, "restored": False, "why": why,
                        "restore_text": f"Error: the rollback raised {type(ex).__name__}"}
            finally:
                self._tl.in_move = False
                with self._moving_lock:
                    self._moving.pop(old_key, None)
                    self._moving.pop(new_key, None)

    def _start_failed(self, new_key, entry, out) -> bool:
        """§4XE r1: did the start under the project fail — an error and nothing of this start alive? (Alive but not
        listening yet is a slow server, not a failure: the caller reports it.)"""
        if not _start_outcome_failed(out):
            return False
        cur = self._load().get(new_key)
        if not isinstance(cur, dict) or cur.get("token") == entry.get("token"):
            return True
        return self._entry_state(cur, provision=False) is not True

    def _roll_back_move(self, old_key, new_key, old_stem, new_stem, entry, out, raised, ready, t0, *,
                        original=None, files_moved: bool = True) -> dict:
        """§4XE r1 (operator): the server did not start from the project's copy — stop what that start launched,
        bring its files back under the old key and start the ORIGINAL again (same command, folder, port)."""
        why = ("its folder could not be copied (it runs as before)" if not ready else
               f"the start from the project's copy raised {raised}" if raised else
               f"the start from the project's copy failed ({str(out)[:200]})")
        cur = self._load().get(new_key)
        if isinstance(cur, dict) and cur.get("token") != entry.get("token"):
            try:
                self.stop(new_key)
            except Exception:  # noqa: BLE001
                logger.warning("move rollback: stop of %s raised", new_key, exc_info=True)
            cur = self._load().get(new_key)
            if isinstance(cur, dict) and self._entry_state(cur, provision=False) is not False:
                self._drop_moving_row(old_key)   # §4XE r4: the server is the one under the project now
                return {"moved": False, "rolled_back": False, "restored": False, "new_key": new_key, "text": out,
                        "why": f"{why}; what it launched could not be stopped — the original was not restarted",
                        "downtime_s": time.time() - t0}
        reg = self._load()
        reg.pop(new_key, None)
        if isinstance(reg.get(str(old_key)), dict) and reg[str(old_key)].get("moving"):
            reg.pop(str(old_key), None)                      # r3: the stopped row kept for the copy
        self._save(reg)
        if files_moved:
            self._move_files(new_stem, old_stem)
        old_pid, nm = split_key(old_key)
        if original is not None:
            # §4XE r2 m3: the run's own guarded command/folder/port — never the registry's (sandbox-writable) copy
            o_cmd, o_port, o_wd, o_asked = (original.get("command") or "", original.get("port"),
                                            original.get("workdir"), original.get("asked"))
        else:
            o_cmd, o_port, o_wd = (entry.get("command") or "", 0 if entry.get("portless") else entry.get("port"),
                                   entry.get("workdir"))
            o_asked = (entry.get("asked"), entry.get("asked_port")) if entry.get("asked") else None
        try:
            back = self.start(nm, o_cmd, port=o_port, workdir=o_wd, project_id=old_pid, _asked=o_asked)
        except Exception as ex:  # noqa: BLE001
            back = f"Error: the restart raised {type(ex).__name__}"
        reg = self._load()
        if str(old_key) not in reg:                          # never left without a registration: DEAD, `run restart`
            reg[str(old_key)] = dict(entry)
            self._save(reg)
        restored = not _start_outcome_failed(back)          # §4XE r2 m1: its status, not only the "Error:" prefix
        pretty_log("Service Move Rolled Back", f"{new_key} → {old_key} · {why[:120]} · original "
                   + ("restarted" if restored else "NOT restarted"), icon=Icons.SANDBOX_BOX)
        return {"moved": False, "rolled_back": True, "restored": restored, "why": why, "text": out,
                "restore_text": back, "downtime_s": time.time() - t0}

    @staticmethod
    def _state_has_data(ws, path) -> bool:
        """Does a saved-state folder hold anything? Through the pinned walk (a link is never followed); missing →
        False; any error → True (fail closed: the caller then leaves the row where it is)."""
        from ..utils.host_paths import pinned_parent
        try:
            with pinned_parent(ws, path) as (dfd, name):
                try:
                    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dfd)
                except FileNotFoundError:
                    return False
                try:
                    return bool(os.listdir(fd))
                finally:
                    os.close(fd)
        except (OSError, ValueError, RuntimeError):
            return True

    def age_dead_entries(self, max_age_s: float = DEAD_ROW_MAX_AGE_S) -> list:
        """Maintenance (§4XD M2, operator): remove every row DEAD for more than
        ``max_age_s`` (best-known death, `_died_at`), one log line per removal
        (key, port, age). Rows read alive are stamped ``alive_seen_at`` — the
        next death is then dated from the last time it was seen running.
        Unknown rows are never touched. Returns the removed rows."""
        removed = []
        now = time.time()
        # §4XD r2 m-4: probe OUTSIDE the lock (a launch holds it for seconds), never resuming the container;
        # then, under the lock, act only on a row that is still the one read (token, pid, stamp)
        seen = self._load()
        with self._quiet_probes():
            v = self._verdicts(seen, provision=False)
        _same = ("token", "pid", "container_id")
        with self._lock:
            reg = self._load()
            dirty = False
            for k, (ident, st) in v.items():
                e, e0 = reg.get(k), seen.get(k)
                if not isinstance(e, dict) or not isinstance(e0, dict) \
                        or any(e.get(f) != e0.get(f) for f in _same):
                    continue                                  # restarted / removed meanwhile
                if st is True:
                    e["alive_seen_at"] = now
                    e.pop("dead_since", None)
                    dirty = True
                    continue
                if st is not False:
                    continue
                if not e.get("dead_since"):
                    e["dead_since"] = e0.get("dead_since") or now
                    dirty = True
                age = now - self._died_at(k, e)
                if age <= max_age_s:
                    continue
                if ident is True and (self._leftovers(e) or {}).get("found"):
                    continue                          # §5BB: workers of it still run; the row is what can stop them
                reg.pop(k, None)
                dirty = True
                removed.append({"key": k, "port": e.get("port"), "age_s": age,
                                "reason": self._dead_reason(e, ident)})
            if dirty:
                self._save(reg)
        for r in removed:
            self._unlink_pidfile(_file_stem(r["key"]))
            pretty_log("Service Row Aged",
                       f"removed dead row {r['key']} · port {r['port']} · dead {r['age_s'] / 86400:.1f} d "
                       f"({r['reason']})", icon=Icons.SANDBOX_BOX)
        return removed

    def token_usable(self, key, entry) -> bool:
        """May the row's token still authenticate? From RECORDED state only
        (§4XD r1 M-B: this runs on the event loop — no container work, never
        the supervisor lock): a launching row (pid None) or a row with no
        recorded death, yes; a dead row only within DEAD_TOKEN_GRACE_S of the
        death becoming known. Deaths are recorded by every liveness reading
        (status, reconcile, the reaper's sweep every LIVENESS_SWEEP_EVERY_S,
        maintenance); an alive reading clears them."""
        if not isinstance(entry, dict):
            return False
        ds = entry.get("dead_since")
        if "pid" in entry and entry["pid"] is None and entry.get("started_at"):
            # full suite 12-10: only a row the supervisor wrote as LAUNCHING (pid recorded None, started_at set)
            # is judged by the window — a row with no pid field at all records no death, like any other
            # §4XD r2 m-2: a launching row is valid for the launch window only; after it, a row that never
            # recorded a pid is judged like a dead one (its death known at the window's end at the latest)
            try:
                started = float(entry.get("started_at") or 0)
            except (TypeError, ValueError):
                started = 0.0
            if time.time() - started <= LAUNCH_TOKEN_WINDOW_S:
                return True
            ds = ds or (started + LAUNCH_TOKEN_WINDOW_S)
        if not ds:
            return True
        try:
            return time.time() - float(ds) <= DEAD_TOKEN_GRACE_S
        except (TypeError, ValueError):
            return False

    def _reclaim_stale(self, reg, keep_key) -> str:
        """§4UY C13: stop the longest-IDLE project-less service idle past STALE_SERVER_S (its row removed);
        returns its name, or "" when none qualifies. Only on the owner's own turn — a probe, an unattended
        run, a leaf or a member never stops anyone's server (review r1). Called with the lock held, `reg`
        loaded."""
        try:
            from ..core.request_scope import ORIGIN_OWNER, current_scope
            _scope = current_scope()
            if _scope is None or _scope.origin != ORIGIN_OWNER:
                return ""
        except Exception:  # noqa: BLE001 — unknown requester: reclaim nothing
            return ""
        now = time.time()
        stale = []
        for k2, e2 in reg.items():
            if k2 == keep_key or e2.get("project_id"):
                continue
            age = now - self._last_use(k2, e2)
            if age > STALE_SERVER_S and self._entry_alive(e2) is True:
                stale.append((age, k2))
        if not stale:
            return ""
        _age, k2 = max(stale)
        entry = reg.pop(k2)
        self._last_kill_survived = False
        self._last_kill_unknown = False
        self._kill_service(entry, others=reg.values())
        if getattr(self, "_last_kill_survived", False) or getattr(self, "_last_kill_unknown", False):
            reg[k2] = entry                     # §4XD r2 m-1: unknown is kept like a survivor
            return ""
        self._save(reg)
        name = str(entry.get("name") or k2)
        logger.info("services: reclaimed stale server %s (idle %.0f h) at the cap", name, _age / 3600)
        shown = name
        try:                                   # a member never sees others' service names (review r1, the cap)
            from ..utils.logging import requester_is_member as _member
            if _member():
                shown = "…"
        except Exception:  # noqa: BLE001
            shown = "…"
        self._stale_note = (f"[the service cap was full: '{shown}', a conversation's server unused for "
                            f"{int(_age // 3600)} h, was STOPPED to make room (restart it by name if it is "
                            f"still wanted)]")
        return name

    def _kill_service(self, entry, others=()) -> bool:
        """Kill one service's process tree and reclaim its port. Returns True
        if anything was actually alive/reclaimed. Also drops its pidfile.
        ``others`` are the OTHER registry entries: when one of them is alive
        and claims the same port, the port legitimately belongs to IT now and
        the reclaim is skipped outright — never TERM/KILL a process a
        different registry entry owns (review 2026-07-22)."""
        # ⚠ THE RESET BELONGS HERE, NOT IN EVERY CALLER (§4GQ round 8).
        # `_last_kill_survived` is written by `_kill_port_holder` DURING this
        # call and read below; every existing caller clears it first, which
        # means the honesty of the verdict depends on each of them
        # remembering. A caller that forgets inherits the previous service's
        # survival: its pidfile is kept and the operator is told a process
        # that died cleanly "did NOT stop". Same latch shape round 7 found in
        # `_cut_off`, one file over — and free to close at the callee.
        self._last_kill_survived = False
        pid = entry.get("pid")
        name = entry.get("name")
        port = entry.get("port")
        # unknown counts as alive here: the user asked to stop, the pid is
        # floor-checked inside the kill, and a survivor is worse than a
        # signal to a gone process
        # §4XD M3: only a row whose stamp matches the container that exists
        # NOW (identity read after it exists) is signalled — a pid from
        # another generation, or an unreadable identity, is never touched,
        # and neither is the port holder it would be judged against
        _ident, _st = self._entry_verdict(entry)
        # §4XD r1 m-3: an unreadable identity is UNKNOWN — nothing signalled,
        # and the callers keep the row and say so (never "already dead")
        self._last_kill_unknown = (bool(pid) or bool(entry.get("launch_unknown"))) and _ident is None
        self._last_kill_unknown_why = ("the sandbox container's identity could not be read, so its "
                                       "process could not be checked")
        was_alive = bool(pid) and _ident is True and _st is not False
        if was_alive and not _rg.valid_start(entry.get("pid_start")):
            # §5BB: a row of an older agent has no start time to tell a reused number by — the token does
            if (self._leftovers(entry) or {}).get("lead") == "other":
                was_alive = False
        survived = False
        self._last_left = {"ended": [], "alive": []}
        if was_alive:
            # `False` here means the tree is STILL RUNNING (or nothing could
            # be sent) — not "there was nothing to kill" (§4GK round 4).
            self._last_kill_infra = None
            survived = not self._kill_pgroup(pid)
            if survived and getattr(self, "_last_kill_infra", None):
                survived = False                       # §4XD r3 m-6: unknown, said as unknown
                self._last_kill_unknown = True
                self._last_kill_unknown_why = f"{self._last_kill_infra}"
        if _ident is True and not self._last_kill_unknown:
            # §5BB: its workers can outlive it, and the kill above has nothing to start from then
            _left = self._leftovers(entry, end=True)
            if _left:
                self._last_left = {"ended": [p for p in _left["found"] if p not in _left["left"]],
                                   "alive": _left["left"]}
                survived = survived or bool(_left["left"])
            elif entry.get("launch_unknown") and self._silent():
                self._last_kill_unknown = True
                self._last_kill_unknown_why = "the sandbox does not answer"
        reclaimed = False
        if port is not None and _ident is True and not self._last_kill_unknown and self._port_listening(port):
            _other_owns = any(
                isinstance(o, dict) and o is not entry
                and o.get("port") == port and self._entry_alive_or_unknown(o)
                for o in others)
            if not _other_owns:
                reclaimed = self._kill_port_holder(port, owner_pid=pid)
        # The pidfile decision reads the COMBINED verdict: round 7's first fix
        # made `_last_kill_survived` honest but left this branch on the local
        # `survived`, so a surviving PORT HOLDER still had its pidfile
        # unlinked — the record of a process that is still running.
        _survived_any = bool(survived) or bool(
            getattr(self, "_last_kill_survived", False))
        if name and not _survived_any and not self._last_kill_unknown:
            # The pidfile is the only record of a process that is still
            # running; deleting it after a failed kill orphans it for good.
            _stem = _file_stem(entry_key(entry.get("project_id"), name))
            self._unlink_pidfile(_stem)
        if _survived_any:
            pretty_log("Service Stop",
                       f"'{name or pid}' did NOT stop — its process survived "
                       "TERM+KILL; its pidfile is kept so it can be retried",
                       level="ERROR", icon=Icons.FAIL)
        # ⚠ THE BOOL STILL MEANS "DID ANYTHING HAPPEN" (§4GK round 5). Round
        # 4 made it return False on survival, which the callers could not
        # distinguish from "there was nothing alive to kill" — so `stop()`
        # reported a process that had just survived TERM+KILL as "was already
        # dead; removed", the most misleading answer available. Survival is a
        # THIRD state and travels on its own channel.
        # ⚠ DO NOT CLOBBER A SURVIVAL THE RECLAIM ALREADY RECORDED (§4GK
        # round 7). `_kill_port_holder` sets this True when the PORT HOLDER
        # outlives TERM+KILL, and this line overwrote it with the tracked
        # pid's answer alone — so round 6's fix was inert for every consumer.
        # Measured: a service whose tracked pid is dead but whose port is held
        # by a surviving orphan still answered "was already dead; removed",
        # dropped the row and unlinked the pidfile. Either survival is a
        # survival.
        self._last_kill_survived = _survived_any
        self._last_main_ended = not was_alive
        return was_alive or reclaimed or bool(self._last_left["ended"])

    # NB: an auto-reaper for dead registry entries (`_reap_dead`) used to sit
    # here, defined but never called. It was DELETED (review 2026-07-22)
    # rather than wired in: dead entries are load-bearing — restart-after-
    # death is the normal recovery flow and needs the stored command/port/
    # workdir — so auto-removing them on status() would break exactly that.
    # Cleanup stays explicit: per-name stop ("was already dead; removed") or
    # stop-all.

    @staticmethod
    def _resolve_name(reg: Dict[str, dict], name: str,
                      project_id=None) -> Optional[str]:
        """Registered key for ``name`` — project-aware (2026-07-30).

        Order: exact key (callers may hold a scoped key already) → exact
        within the bound project's scope → case-insensitive within scope →
        legacy exact/case-insensitive unscoped key → UNIQUE display-name
        match across all scopes (so "stop web" still works cross-project
        when only one 'web' exists). Ambiguity (the same display name in
        several projects, none of them bound) resolves to None — callers
        list the candidates via ``_matching_keys``.

        Case-insensitivity per req 43 (2026-07-17): 'WebOS' vs 'webos'
        spawned a duplicate service and an "Address already in use" kill
        dance — names differing only by case are one service."""
        name = str(name)
        # Key-shaped names (they carry a ':') address exactly; a PLAIN name
        # must try the bound project's scope FIRST — review 2026-07-30:
        # plain-exact-first let stop('web', project=A) kill a legacy
        # project-less 'web' while A's own 'aaa111:web' kept running.
        if ":" in name and name in reg:
            return name
        if project_id:
            scoped = f"{project_id}:{name}"
            if scoped in reg:
                return scoped
            hits = [k for k in reg if k.lower() == scoped.lower()]
            if len(hits) == 1:
                return hits[0]
        if name in reg:
            return name
        hits = [k for k in reg if k.lower() == name.lower()]
        if len(hits) == 1:
            return hits[0]
        hits = [k for k, e in reg.items()
                if str(e.get("name") or "").lower() == name.lower()]
        return hits[0] if len(hits) == 1 else None

    def _resolve_or_error(self, reg: Dict[str, dict], name: str,
                          project_id=None) -> tuple:
        """``(key, None)`` on resolution, ``(None, error_text)`` otherwise —
        the error DISTINGUISHES ambiguity (several projects own the name;
        candidates listed) from absence, for every verb. Review 2026-07-30:
        only stop() listed candidates; restart/status/logs answered "no
        service named 'web'" for an ambiguous name — actively false, and
        the model's natural next move was to re-create the service."""
        key = self._resolve_name(reg, name, project_id)
        if key is not None:
            return key, None
        _amb = self._matching_keys(reg, str(name))
        if len(_amb) > 1:
            _list = ", ".join(
                f"'{k}' (project {split_key(k)[0] or 'none'})"
                for k in _amb)
            return None, (f"Error: '{name}' is ambiguous — several projects "
                          f"have a service by that name: {_list}. Use the "
                          f"full key (e.g. name='{_amb[0]}').")
        return None, (f"Error: no service named '{name}' "
                      f"(action='status' with no name lists them).")

    @staticmethod
    def _matching_keys(reg: Dict[str, dict], name: str) -> list:
        """All keys whose display name (or key) matches ``name`` case-
        insensitively — for the ambiguity error listing."""
        name = str(name).lower()
        return sorted(k for k, e in reg.items()
                      if k.lower() == name
                      or str(e.get("name") or "").lower() == name)

    def _resolve_for_start(self, reg: Dict[str, dict], name: str,
                           project_id=None) -> Optional[str]:
        """Resolution for START only: scope-limited — the bound project's
        key, or a DEAD legacy unscoped key (the pre-§4G migration path:
        re-keyed into the project by start). NEVER another project's
        service (a global unique match here would let project A's
        `start web` silently replace project B's running 'web'), and
        never a LIVE legacy entry either — that is someone's running
        service, so the bound project creates its own scoped twin instead
        of being blocked by "already running" (review 2026-07-30)."""
        name = str(name)
        primary = entry_key(project_id, name)
        if primary in reg:
            return primary
        hits = [k for k in reg if k.lower() == primary.lower()]
        if len(hits) == 1:
            return hits[0]
        if project_id:
            legacy = name if name in reg else None
            if legacy is None:
                l_hits = [k for k in reg if k.lower() == name.lower()]
                legacy = l_hits[0] if len(l_hits) == 1 else None
            if legacy is not None and ":" not in legacy \
                    and self._entry_state(reg[legacy]) is False:
                return legacy
        return None

    def stop(self, name: str, project_id=None) -> str:
        # ⚠ VALIDATE BOTH HALVES. `":" not in name` skipped validation
        # ENTIRELY for a scoped key — the same escape hatch `start()` was
        # patched for, still open in stop/restart/logs. `logs()` then tailed
        # `<host_dir>/<stem>.log` derived from it. `_file_stem` now
        # sanitises the stem so a traversing key cannot reach the
        # filesystem either way; this refuses it up front instead of
        # silently rewriting it into a name that matches nothing.
        err = self._validate_key(name) or self._moving_refusal(name, project_id)
        if err:
            return err
        with self._lock:
            _mv = self._moving_refusal(name, project_id)     # §4XE r5: again under the lock (a raced move_stop)
            if _mv:
                return _mv
            reg = self._load()
            key, _err = self._resolve_or_error(reg, name, project_id)
            if _err:
                return _err
            entry = reg.pop(key, None)
            if entry is None:
                return (f"Error: no service named '{name}' "
                        f"(action='status' lists them).")
            _disp = entry.get("name") or key
            # reg no longer contains the popped entry — the remaining values
            # are exactly the services the reclaim must not harm.
            self._last_kill_survived = False
            was_alive = self._kill_service(entry, others=reg.values())
            _survived = bool(getattr(self, "_last_kill_survived", False))
            _unknown = bool(getattr(self, "_last_kill_unknown", False))
            if _survived or _unknown:
                # Put the row BACK: a process that survived the kill still
                # holds its port, and dropping its row leaves it orphaned
                # with nothing to retry from (§4GK round 5).
                reg[key] = entry
            _err = self._try_save(reg)
            _left = getattr(self, "_last_left", None) or {"ended": [], "alive": []}
        if _unknown:
            return ToolOutcome.failed(
                f"Service '{_disp}': its state is UNKNOWN — "
                f"{getattr(self, '_last_kill_unknown_why', '') or 'the sandbox did not answer'}; NOT stopped, "
                f"the registry entry is kept. Retry the stop once the sandbox answers.",
                world_changed=False, reason_code="service_state_unknown")
        if _survived:
            # a FAILURE, declared (§4LR minor: booked ok, it also reset the
            # pre-flight guard's world-changed state)
            return ToolOutcome.failed(
                f"Service '{_disp}' did NOT stop — its process survived "
                f"TERM+KILL and still holds its port"
                + (f" (still running: pid {', '.join(map(str, _left['alive']))})" if _left["alive"] else "")
                + f". The registry entry "
                f"is kept; retry the stop, or check the log at "
                f"{CONTAINER_SERVICES_DIR}/{_file_stem(key)}.log",
                world_changed=False, reason_code="service_kill_survived")
        state = "stopped" if was_alive else "was already dead; removed"
        if _left["ended"] and getattr(self, "_last_main_ended", False):
            state = (f"stopped: its main process had already ended, {len(_left['ended'])} process(es) it had started "
                     "still ran and were ended")
        # the service IS stopped; only the record of it is old (§5BB: a full disk made this an error)
        _note = (f" ⚠ The registry could not be saved ({_err}): it is still listed, as dead, until a later "
                 "action='stop' can remove it. If the disk is full, free space." if _err else "")
        return (f"Service '{_disp}' {state}. Log kept at "
                f"{CONTAINER_SERVICES_DIR}/{_file_stem(key)}.log{_note}")

    def stop_all(self, project_id=None, all_projects: bool = False):
        """Stop the services in scope and reclaim their ports.

        §4LR M4: this killed EVERY project's services from any project's turn
        and erased every row — a RELEASED app's stored command, port and
        token — so its later `restart` failed "no service named …". Now:
        with a bound project, only THAT project's services; without one,
        every service only when ``all_projects`` (the owner said "stop all
        services") — otherwise the project-less ones. A project's row is
        KEPT (dead rows are how `restart` recovers); only project-less rows
        are cleared."""
        with self._lock:
            reg = self._load()
            if not reg:
                return "No services registered — nothing to stop."

            def _in_scope(entry) -> bool:
                owner = entry.get("project_id")
                if project_id and not all_projects:
                    return owner == project_id
                return all_projects or not owner
            scope = {nm: e for nm, e in reg.items() if _in_scope(e)}
            # §4XE r4: a server being moved to a project is not stopped (its move finishes it, said below)
            _mv = sorted(nm for nm, e in scope.items() if self._row_moving(nm, e))
            for nm in _mv:
                scope.pop(nm, None)
            if not scope and _mv:
                return (f"Not stopped: {', '.join(_mv)} — being moved to a project; try again shortly.")
            if not scope:
                return ("No services in scope — nothing stopped. "
                        + (f"Project {project_id} has none; " if project_id else "")
                        + "pass all_projects=true only when the user asked to stop EVERY service.")
            killed, cleared, survivors, unknown = [], [], [], []
            for nm, entry in list(scope.items()):
                _others = [e for n2, e in reg.items() if n2 != nm]
                self._last_kill_survived = False
                _acted = self._kill_service(entry, others=_others)
                if getattr(self, "_last_kill_unknown", False):
                    unknown.append(nm)            # §4XD r1 m-3: kept, never "already dead"
                elif getattr(self, "_last_kill_survived", False):
                    survivors.append(nm)          # keeps its row below
                else:
                    (killed if _acted else cleared).append(nm)
            for nm in killed + cleared:
                if not reg.get(nm, {}).get("project_id"):
                    reg.pop(nm, None)             # project-less clutter only
            _err = self._try_save(reg)
        parts = [f"Stopped {len(killed)} running service(s)"
                 + (f" of project {project_id}" if project_id and not all_projects else "") + "."]
        if killed:
            parts.append(f"Killed (running/orphaned): {', '.join(killed)}.")
        if cleared:
            parts.append(f"Already dead: {', '.join(cleared)}.")
        if _err:
            parts.append(f"⚠ The registry could not be saved ({_err}): stopped ones may still be listed, as dead.")
        parts.append("Project services keep their entries — action='restart' brings one back.")
        if _mv:
            parts.append(f"Not stopped (being moved to a project — try again shortly): {', '.join(_mv)}.")
        if survivors:
            parts.append(
                f"⚠ Did NOT stop (survived TERM+KILL, still holding their "
                f"ports, rows kept): {', '.join(survivors)}.")
            return ToolOutcome.failed(" ".join(parts), world_changed=bool(killed),
                                      reason_code="service_kill_survived")
        if unknown:
            parts.append(f"⚠ State UNKNOWN (the sandbox container's identity could not be read — "
                         f"NOT stopped, rows kept): {', '.join(unknown)}.")
            return ToolOutcome.failed(" ".join(parts), world_changed=bool(killed),
                                      reason_code="service_state_unknown")
        return " ".join(parts)

    def restart(self, name: str, project_id=None, port=None) -> str:
        """Stop the service and relaunch it with its STORED command, port and
        workdir. It is not the way to move a service to a port of the
        caller's choosing: that is `stop` then `start` with the new port
        (and command). (The stored port is still only a preference — if
        something took it while the service was down, the allocator grants
        another and says so, as it does for any start.)

        ``port`` is only CHECKED: a port other than the stored one is refused
        before anything is stopped, with the two calls that do move it.
        §4KS (2026-09-30): told its port was unpublished, the model called
        restart to "move" the service and got the same port back, silently.
        (A restart that really moved the port was built and removed: the
        command rewrite it needs did the wrong thing in each of four review
        rounds.)"""
        # ⚠ VALIDATE BOTH HALVES. `":" not in name` skipped validation
        # ENTIRELY for a scoped key — the same escape hatch `start()` was
        # patched for, still open in stop/restart/logs. `logs()` then tailed
        # `<host_dir>/<stem>.log` derived from it. `_file_stem` now
        # sanitises the stem so a traversing key cannot reach the
        # filesystem either way; this refuses it up front instead of
        # silently rewriting it into a name that matches nothing.
        err = self._validate_key(name) or self._moving_refusal(name, project_id)
        if err:
            return err
        # Hold the (reentrant) lock across the whole stop→start pair: no
        # concurrent start of the same name can slip into the window, and a
        # failed relaunch can restore the registration atomically (review
        # 2026-07-22 — restart used to pop-and-save via stop() and then
        # re-validate in start(), so any relaunch failure ERASED the
        # service's command/port/workdir).
        with self._lock:
            reg = self._load()
            key, _err = self._resolve_or_error(reg, name, project_id)
            if _err:
                return _err if "ambiguous" in _err else (
                    f"Error: no service named '{name}' to restart "
                    f"(use action='start' with a command).")
            entry = dict(reg[key]) if key in reg else None
            if entry is None:
                return (f"Error: no service named '{name}' to restart "
                        f"(use action='start' with a command).")
            if (port is not None and str(port).strip() != ""
                    and not _same_port(port, entry)):
                # Everything `start` needs to bring it back elsewhere is
                # printed here: `stop` deletes the row that holds it (R5
                # review).
                _stored = ("no port" if entry.get("port") is None
                           else f"port {entry.get('port')}")
                _wd = str(entry.get("workdir") or "")
                return (f"Error: restart relaunches '{name}' as stored "
                        f"({_stored}); it cannot move it to {port!r}. To "
                        f"move it: action='stop' name='{key}', then "
                        f"action='start' name='{key}' port=<the new port>"
                        + (f" workdir='{_wd}'" if _wd else "")
                        + " command=<the stored command below — if it names "
                        "a port number itself, change that to the new port "
                        "(or make the app read $PORT): start does not "
                        "rewrite a command whose requested port was granted>."
                        f"\nStored command: {entry.get('command') or ''}"
                        "\nNothing was stopped.")
            # §4GK round 6: `stop()` now PUTS A SURVIVOR'S ROW BACK, so a
            # discarded return meant `start()` below found a live entry and
            # answered "already running … use action='restart'" — advice to do
            # the thing that had just failed. Say what happened instead.
            self._last_kill_survived = False
            self._last_kill_unknown = False
            _stop_out = self.stop(key)
            if getattr(self, "_last_kill_unknown", False):
                # §4XD r1 m-3: never launch a second instance over one whose state is unknown
                return (f"Error: cannot restart '{name}' — {_stop_out}")
            if getattr(self, "_last_kill_survived", False):
                return (f"Error: cannot restart '{name}' — its current process "
                        f"survived TERM+KILL and still holds its port, so a new "
                        f"one cannot take it. {_stop_out}")
            # The stored port is a PREFERENCE like any other: if something
            # took it while the service was down, the allocator moves the
            # restart to a free port and the report says so. A persisted
            # portless opt-out (port=0 at start) STAYS portless — review
            # 2026-07-30: port=None was ambiguous, so restart force-granted
            # a lease to workers that need none (and hard-failed when the
            # range was full).
            _new_port = 0 if entry.get("portless") else entry.get("port")
            out = self.start(key, entry.get("command") or "",
                             port=_new_port,
                             workdir=entry.get("workdir"),
                             project_id=entry.get("project_id"),
                             # r3: the original ask survives the restart
                             _asked=((entry.get("asked"), entry.get("asked_port"))
                                     if entry.get("asked") else None))
            if out.startswith("Error:"):
                reg2 = self._load()
                if key not in reg2:
                    reg2[key] = entry     # old pid/stamp → reads DEAD, truthfully
                    self._save(reg2)
                    from ..tools.outcome import append_note
                    out = append_note(out, (
                        f"\n(The registration for '{key}' was preserved — "
                        f"fix the cause, then action='restart' "
                        f"name='{key}' again.)"))
            return out

    def status(self, name: Optional[str] = None, project_id=None) -> str:
        reg = self._load()
        if name:
            key, _err = self._resolve_or_error(reg, name, project_id)
            if _err:
                return _err
            entries = {key: reg.get(key)}
        else:
            entries = reg
        if not entries:
            out = ("No services registered. Start one with action='start' "
                   "name='...' command='...' — omit 'port' to have a free "
                   "one assigned (exported to the app as $PORT).")
            _orph = self._orphans_text()
            return out + ("\n" + _orph if _orph else "")
        lines = []
        _dead = 0
        _seen: Dict[str, tuple] = {}
        for n, e in entries.items():
            _show_full = False
            if isinstance(e, dict) and e.get("moving") and self.is_moving(n):
                # §4XE r3 F1: stopped for a promotion's copy — neither dead nor gone, its port held
                lines.append(f"- {e.get('name') or n}: BEING MOVED to a project (port {e.get('port')} held) — "
                             f"try again shortly")
                continue
            _st = self._entry_state(e)
            _seen[n] = (e, _st)
            alive = _st is True
            if _st is False:
                _dead += 1
            state = ("RUNNING" if alive
                     else "UNKNOWN (sandbox probe failed — not dead)" if _st is None
                     else "DEAD (exited or container recreated)")
            if _st is False and isinstance(e, dict) and self._entry_verdict(e)[0] is True:
                _left = (self._leftovers(e) or {}).get("found")
                if _left:
                    state = (f"DEAD (its main process ended), but {len(_left)} process(es) it started still run "
                             f"({', '.join(map(str, _left[:8]))}) — action='stop' ends them")
            _disp = e.get("name") or n
            _proj = e.get("project_id")
            if alive and self._without_log_writer([e]):
                state = (f"RUNNING, but its log writer is gone (what it prints is lost, and it may answer with "
                         f"nothing) — action='restart' name='{_disp}' puts that right")
            part = (f"- {_disp}"
                    + (f" [project {_proj}]" if _proj else "")
                    + f": {state}, pid {e.get('pid')}")
            if e.get("port") is not None:
                if alive:
                    _lp = self._port_listening(e['port'])
                    part += (f", http://127.0.0.1:{e['port']} "
                             f"{'listening ✓' if _lp else 'NOT listening ✗'}")
                    if _lp and self._host_unreachable_bind(e['port']):
                        # Same story as the start report (§4KS).
                        part += (" · ⚠ bound to loopback only inside the sandbox: "
                                 "NOT reachable from the host (bind 0.0.0.0 — "
                                 "$HOST — and restart)")
                    elif _lp and is_published_port(
                            e['port'], published_ports=self._published_ports()):
                        part += (f" · remote: {REMOTE_SERVE_SCRIPT} "
                                 f"{e['port']}")
                    elif _lp and not self._binds_host_netns():
                        # Same story as the start report (2026-09-03).
                        part += (" · ⚠ in-sandbox only: port not published "
                                 "to the host (to move it: action='stop', "
                                 "then action='start' on one of "
                                 f"{SUGGESTED_PORTS} with the command and "
                                 "workdir shown here in full — if the command "
                                 f"itself names {e['port']}, change it there "
                                 "too, or make the app bind $PORT; a restart "
                                 "keeps the port)")
                        _show_full = True
                else:
                    # §4XD M5: a dead row holds no lease
                    part += (f", last port {e['port']} (not held — a restart asks for it "
                             f"and is moved if it was taken)")
            up = time.time() - float(e.get("started_at") or 0)
            if alive and up > 0:
                part += f", up {int(up // 60)}m"
            _cmd_full = str(e.get('command') or '')
            if _show_full:
                # the row `stop` is about to delete: print what `start` needs
                part += (f" · cmd: {_cmd_full}"
                         + (f" · workdir: {e.get('workdir')}"
                            if e.get("workdir") else ""))
            else:
                part += f" · cmd: {_cmd_full[:80]}"
            lines.append(part)
        if _dead and name is None:
            # not "stop-all clears them": that steered the model into erasing
            # released apps' rows (§4LR M4); a dead row holds no port
            lines.append(f"({_dead} dead — action='restart' brings one back "
                         f"(a taken port is reassigned automatically); "
                         f"action='stop' name=<service> removes one you no longer want; "
                         f"a row dead for more than {DEAD_ROW_MAX_AGE_S // 86400} days is "
                         f"removed by maintenance.)")
        self._note_states(_seen)                   # §4XD M2: a death seen here is known from now
        if name and len(_seen) == 1:
            # §4UY C13: a look by name is a use — AFTER the reading, so a row just read dead has its
            # `dead_since` and `_touch` leaves it alone (§4XD r3 m-7: a look at a dead row is no sign of
            # life; it would push back its 7-day removal)
            self._touch(next(iter(_seen)))
        out = "Services:\n" + "\n".join(lines)
        if name is None:
            _map = self._port_map_text(reg)
            if _map:
                out += "\n" + _map
            # Orphans surfaced on EVERY full status, not just the empty-
            # registry branch (review 2026-07-30).
            _orph = self._orphans_text()
            if _orph:
                out += "\n" + _orph
        return out

    def logs(self, name: str, lines: int = 60, project_id=None) -> str:
        # ⚠ VALIDATE BOTH HALVES. `":" not in name` skipped validation
        # ENTIRELY for a scoped key — the same escape hatch `start()` was
        # patched for, still open in stop/restart/logs. `logs()` then tailed
        # `<host_dir>/<stem>.log` derived from it. `_file_stem` now
        # sanitises the stem so a traversing key cannot reach the
        # filesystem either way; this refuses it up front instead of
        # silently rewriting it into a name that matches nothing.
        err = self._validate_key(name) or self._moving_refusal(name, project_id)
        if err:
            return err
        _reg = self._load()
        key, _err = self._resolve_or_error(_reg, name, project_id)
        if key is not None:
            stem = _file_stem(key)
            self._touch(key)                       # §4UY C13: a look by name is a use
        elif _err and "ambiguous" in _err:
            return _err
        elif (self.host_dir / f"{_file_stem(str(name))}.log").exists():
            stem = _file_stem(str(name))
        else:
            return f"Error: no service (or log) named '{name}' — action='status' with no name lists them."
        try:
            lines = max(1, min(int(lines), 400))
        except (TypeError, ValueError):
            lines = 60
        tail = self._log_tail(stem, lines=lines)
        note = ""
        try:
            size = os.lstat(self.host_dir / f"{stem}.log").st_size
            if size > SERVICE_LOG_MAX_BYTES * 1.05:
                note = (f"(this log has {size // 10**6} MB and no limit: the service was started by an older version. "
                        "action='restart' starts a new log that keeps its newest "
                        f"{SERVICE_LOG_MAX_BYTES // 10**6} MB)\n")
        except OSError:
            pass
        _row = _reg.get(key) if key is not None else None
        if isinstance(_row, dict) and self._entry_state(_row) is True and self._without_log_writer([_row]):
            note += ("(its log writer is gone: nothing it prints arrives here any more. "
                     f"action='restart' name='{name}' puts that right)\n")
        return (f"--- {name} log (last {lines} lines) ---\n{note}{tail}")

    def purge_state(self, name_or_key, project_id=None) -> bool:
        """Remove a service's writable state dir (``.services/state/<stem>``).

        Deliberately NOT part of stop/restart — a stopped service's state
        (saved games) must survive its next start. The one caller is the
        project HARD-DELETE path, whose contract is "no files left behind";
        archive keeps state exactly like it keeps the workspace. Accepts a
        registry key or display name; also works for already-deregistered
        services (stem derived from the raw key)."""
        # ⚠ VALIDATE. This is the one entry point that never did, and it is
        # the one that calls `rmtree` — on a key taken straight from the
        # model-writable registry.
        err = self._validate_key(name_or_key)
        if err:
            logger.warning("purge_state: %s", err)
            return False
        with self._lock:
            reg = self._load()
            key = self._resolve_name(reg, str(name_or_key), project_id) \
                or str(name_or_key)
        p = self.host_dir / "state" / _file_stem(key)
        # Defence in depth behind the sanitised stem: this call is an
        # `rmtree`, so it re-checks containment against the real root rather
        # than trusting the derivation. Belt and braces on the one operation
        # in this file that destroys data.
        # ⚠ THE ROOT MUST NOT BE RESOLVED THROUGH THE ATTACKER'S LINK.
        #
        # This read `_root = (host_dir / "state").resolve()`, which follows a
        # symlinked `state/` — so the containment test compared the victim
        # directory against ITSELF and passed unconditionally. `state ->
        # <HOST_TREE>` then let `purge_state("Agent")` rmtree
        # `<HOST_TREE>/Agent`, reachable from
        # `manage_projects(action='delete', hard=True)`. A guard that
        # derives its own boundary from attacker-controlled state is not a
        # guard.
        #
        # `host_dir` is already verified to be a real directory (it raises
        # otherwise), so the boundary is anchored THERE and `state` itself is
        # required to be a real subdirectory of it.
        try:
            _base = self.host_dir.resolve()
            _state = self.host_dir / "state"
            if _state.is_symlink():
                logger.warning("purge_state: refusing symlinked state dir %s",
                               _state)
                return False
            _root = _state.resolve()
            if _root.parent != _base:
                logger.warning("purge_state: state dir %s is outside %s",
                               _root, _base)
                return False
            if p.is_symlink() or not str(p.resolve()).startswith(
                    str(_root) + os.sep):
                logger.warning("purge_state: refusing out-of-root path %s", p)
                return False
        except (OSError, ValueError):
            return False
        try:
            # §4XC leftovers: the check above, then the delete, used to be two path walks — `state/` swapped for
            # a link in between moved the rmtree onto the host. Now every step is relative to an O_NOFOLLOW fd.
            from ..utils.host_paths import rmtree_under
            return rmtree_under(Path(self.sandbox.host_workspace), p)
        except Exception:  # noqa: BLE001 — best-effort cleanup
            pass
        return False

    # -- reconciliation (2026-07-30, §4G) ------------------------------------

    def reconcile(self) -> Dict[str, list]:
        """READ-ONLY join of the registry against the container's actual
        listeners. Returns ``{alive: [key…], dead: [key…], orphans:
        [{port, pid, cmdline, project_hint}…]}`` where orphans are
        listeners on watched ports (the published range + any registered
        port) that no RUNNING registered service accounts for — the class
        that held port 8102 invisibly in the solar-sim incident. Never
        starts or stops anything; the one write is ``dead_since`` on a row
        newly read dead (§4XD — when its death became known)."""
        reg = self._load()
        # §4XD: three buckets (unknown is not "dead" — the boot line, the
        # shutdown keep rule and `run`'s count read the same states)
        _v = self._verdicts(reg)
        self._note_states({k: (reg[k], st) for k, (_i, st) in _v.items()})
        states = {k: st for k, (_i, st) in _v.items()}
        watch = set(default_service_ports())
        watch.update(e.get("port") for e in reg.values()
                     if isinstance(e.get("port"), int))
        alive_ports = {reg[k].get("port") for k, st in states.items() if st is not False}
        orphans = []
        for p, pid in self._listeners():
            if p not in watch or p in alive_ports:
                continue
            o = {"port": p, "pid": pid, "cmdline": "", "project_hint": None}
            if pid:
                o["cmdline"] = self._proc_cmdline(pid)
                o["project_hint"] = self._proc_project_hint(pid)
            orphans.append(o)
        return {"alive": sorted(k for k, st in states.items() if st is True),
                "dead": sorted(k for k, st in states.items() if st is False),
                "unknown": sorted(k for k, st in states.items() if st is None),
                "orphans": orphans}

    def reconcile_summary(self) -> Optional[str]:
        """One-line boot/awareness summary of :meth:`reconcile`, or None
        when there is nothing worth a line (empty registry, no orphans).
        Deliberately READ-ONLY: services are never auto-restarted on agent
        boot — this line is how the agent KNOWS without acting."""
        try:
            r = self.reconcile()
        except Exception:  # noqa: BLE001 — awareness must never break boot
            return None
        _unk = r.get("unknown") or []
        if not r["alive"] and not r["dead"] and not _unk and not r["orphans"]:
            return None
        bits = []
        if r["alive"] or r["dead"] or _unk:
            bits.append(f"{len(r['alive'])} running, {len(r['dead'])} dead"
                        + (f", {len(_unk)} unanswered" if _unk else "")
                        + f" (dead rows kept for restart, removed after "
                          f"{DEAD_ROW_MAX_AGE_S // 86400} days)")
        for o in r["orphans"]:
            b = f"ORPHAN listener :{o['port']}"
            if o.get("pid"):
                b += f" pid {o['pid']}"
            if o.get("cmdline"):
                b += f" `{o['cmdline'][:40]}`"
            if o.get("project_hint"):
                b += f" (project {o['project_hint']})"
            bits.append(b)
        return "Services: " + "; ".join(bits)

    def _orphans_text(self) -> str:
        """Orphan-listener block for status output; '' when clean."""
        try:
            orphans = self.reconcile()["orphans"]
        except Exception:  # noqa: BLE001
            return ""
        if not orphans:
            return ""
        lines = ["Unregistered listeners (started OUTSIDE `run` — invisible to "
                 "lifecycle/stop; tell the owner, or stop the process with execute):"]
        for o in orphans:
            b = f"  :{o['port']}"
            if o.get("pid"):
                b += f" pid {o['pid']}"
            if o.get("cmdline"):
                b += f" `{o['cmdline'][:60]}`"
            if o.get("project_hint"):
                b += f" · project {o['project_hint']}"
            lines.append(b)
        return "\n".join(lines)

    def _port_map_text(self, reg=None) -> str:
        """The lease table, one line per published port: RUNNING owner,
        dead reservation, unregistered occupant, or free."""
        reg = self._load() if reg is None else reg
        span = default_service_ports()
        if not span:
            return "Port map: no published range configured."
        listeners = {}
        for p, pid in self._listeners():
            listeners.setdefault(p, pid)
        if not listeners:
            _why = self._silent()
            if _why:
                return f"Port map: not known — the sandbox did not answer: {_why}"
        lines = ["Port map (published range — host-reachable):"]
        for p in span:
            # Several entries can claim one port (an explicit request over
            # a dead reservation, noted at grant time) — the ALIVE claimant
            # is the truth; naming the dead one made the map lie about who
            # actually runs there (review 2026-07-30).
            claims = [(k, e) for k, e in reg.items() if e.get("port") == p]
            claim = None
            for k, e in claims:
                if self._entry_alive_or_unknown(e):
                    claim = (k, e)
                    break
            # §4XD M5: a dead row holds no lease — it is only NAMED as the
            # port's last user, the port itself reads free (or occupied)
            _last = next((e.get("name") or k for k, e in claims), None) if claim is None else None
            _last_txt = f" (last used by dead '{_last}')" if _last else ""
            if claim is not None:
                k, e = claim
                _proj = e.get("project_id")
                lines.append(f"  {p}: RUNNING '{e.get('name') or k}'"
                             + (f" · project {_proj}" if _proj else ""))
            elif p in listeners:
                pid = listeners[p]
                b = f"  {p}: OCCUPIED by unregistered"
                if pid:
                    b += f" pid {pid}"
                    cl = self._proc_cmdline(pid)
                    if cl:
                        b += f" `{cl[:50]}`"
                    hint = self._proc_project_hint(pid)
                    if hint:
                        b += f" · project {hint}"
                lines.append(b + _last_txt)
            else:
                lines.append(f"  {p}: free{_last_txt}")
        return "\n".join(lines)

    def adopt(self, name: str, port, *, project_id=None) -> str:
        """Register an EXISTING unregistered listener as a service — the
        recovery path for daemons that were started outside the supervisor
        (execute `… &` leaks). The process is not touched; it simply
        becomes visible to status/stop/lifecycle. Restart uses the captured
        cmdline, so it is best-effort for adopted entries."""
        for err in (self._validate_name(name), self._validate_port(port)):
            if err:
                return err
        if port is None:
            return "Error: 'port' is required for adopt."
        port = int(port)
        with self._lock:
            reg = self._load()
            holder = self._holder_pid(port)
            _why = self._silent() if holder is None else ""
            if _why:
                return ToolOutcome.failed(
                    f"Error: '{name}' was not adopted — the sandbox did not answer, so it is not known what listens "
                    f"on port {port}: {_why}",
                    world_changed=False, reason_code="sandbox_no_answer")
            if holder is None:
                return (f"Error: nothing is listening on port {port} — "
                        f"adopt attaches an existing unregistered listener "
                        f"to the registry (action='status' shows the port "
                        f"map).")
            for k2, e2 in reg.items():
                if e2.get("port") == port and self._entry_alive_or_unknown(e2):
                    return (f"Error: port {port} already belongs to "
                            f"registered service '{e2.get('name') or k2}'"
                            + (f" of project {e2['project_id']}"
                               if e2.get("project_id") else "") + ".")
            cl = self._proc_cmdline(holder)
            cwd = self._proc_cwd(holder)
            owner = (str(project_id).strip() if project_id
                     else self._proc_project_hint(holder))
            key = entry_key(owner, str(name))
            if key in reg and self._entry_alive_or_unknown(reg[key]):
                return (f"Error: service '{name}' is already registered and "
                        f"RUNNING — pick another name.")
            reg[key] = {
                "name": str(name),
                "command": cl or "(adopted — original command unknown)",
                "pid": holder, "pid_start": self._proc_start(holder), "port": port,
                "workdir": cwd or CONTAINER_WORKDIR,
                "started_at": time.time(),
                "project_id": owner,
                "container_id": self._container_generation(),
                "adopted": True,
            }
            self._save(reg)
        return (f"Adopted pid {holder} on port {port} as service '{name}'"
                + (f" (project {owner})" if owner else "")
                + f". It is now visible to status/stop/lifecycle; logs were "
                  f"not captured for its past output. Captured command: "
                  f"{(cl or '(unknown)')[:120]}")

    def active_ports(self) -> FrozenSet[int]:
        """Ports of REGISTERED services (alive or not — a service that just
        crashed shouldn't flip the browser guard mid-run). Used by the
        browser tool's SSRF allowlist; registry-driven, so only ports the
        agent itself opened via this supervisor are admitted."""
        out = set()
        for e in self._load().values():
            p = e.get("port")
            if isinstance(p, int) and 1024 <= p <= 65535 \
                    and p not in BLOCKED_PORTS:
                out.add(p)
        return frozenset(out)


def get_service_supervisor(sandbox_manager) -> Optional[ServiceSupervisor]:
    """Get-or-create the supervisor cached on the sandbox manager (its
    owner). None when no sandbox is attached."""
    if sandbox_manager is None:
        return None
    sup = getattr(sandbox_manager, "_service_supervisor", None)
    if sup is None:
        sup = ServiceSupervisor(sandbox_manager)
        try:
            sandbox_manager._service_supervisor = sup
        except Exception:  # noqa: BLE001 — a mock may refuse attributes
            pass
    return sup


def active_service_ports(sandbox_manager) -> FrozenSet[int]:
    """Registry-driven loopback-port allowlist for the browser SSRF guard.
    Never raises; no sandbox → empty."""
    try:
        sup = get_service_supervisor(sandbox_manager)
        return sup.active_ports() if sup is not None else frozenset()
    except Exception:  # noqa: BLE001
        return frozenset()


def sandbox_has_live_work(sandbox_mgr):
    """(keep_running, why): running background jobs or LIVE services in the
    sandbox container — the rule for leaving the container up when the agent
    stops (shutdown, §4MD M11) or re-execs (the memory watchdog). §4XD:
    services count by liveness (alive or unknown): a registry of dead rows
    kept the container up on every shutdown. An exception on one side counts
    nothing for that side."""
    if sandbox_mgr is None:
        return False, ""
    jobs, svcs = 0, 0
    try:
        from .jobs import get_job_supervisor
        jsup = get_job_supervisor(sandbox_mgr)
        _j = jsup.list_entries() if jsup else []
        jobs = len([e for e in (_j if isinstance(_j, list) else [])
                    if isinstance(e, dict) and str(e.get("state") or "") == "running"])
    except Exception:  # noqa: BLE001
        pass
    try:
        ssup = get_service_supervisor(sandbox_mgr)
        if ssup is not None:
            if callable(getattr(ssup, "live_count", None)):
                svcs = int(ssup.live_count())
            else:                                    # a supervisor without liveness: every row
                _s = ssup.list_entries()
                svcs = len([e for e in (_s if isinstance(_s, list) else []) if isinstance(e, dict)])
    except Exception:  # noqa: BLE001
        pass
    if jobs or svcs:
        return True, f"{jobs} running job(s), {svcs} live service(s)"
    return False, ""


def age_dead_services(sandbox_manager, max_age_s: float = DEAD_ROW_MAX_AGE_S) -> list:
    """The maintenance hook (§4XD M2): remove service rows dead for more than
    ``max_age_s``. Never raises; no sandbox or no registry → []."""
    try:
        sup = get_service_supervisor(sandbox_manager)
        if sup is None or not sup._registry_path.exists():
            return []
        if not sup._container_running_now():
            return []          # §4XD r1 m-4: never resume/provision a container to judge rows; the next pass will
        return sup.age_dead_entries(max_age_s)
    except Exception as e:  # noqa: BLE001 — maintenance never breaks on this
        logger.warning("dead service rows not aged: %s: %s", type(e).__name__, e)
        return []


def _lab_game_token(token) -> bool:
    """§5CK: a token of an app on the labs host (it reaches only ``/api/game/*``, through the lab's agent-api
    proxy). One per line in the file ``GHOST_GAME_TOKENS_FILE`` names; text after the token is a note. Read at
    every use, so taking a line out revokes it. No variable or no file → none."""
    path = os.environ.get("GHOST_GAME_TOKENS_FILE", "").strip()
    if not path:
        return False
    tok_b = str(token).encode("utf-8", "ignore")
    hit = False
    for line in Path(os.path.expanduser(path)).read_text(encoding="utf-8").splitlines():
        known = (line.split() or [""])[0]
        # a short word or a line of dashes is a typo or a comment, not a credential
        if re.fullmatch(r"(?=.*[A-Za-z0-9])[A-Za-z0-9_-]{32,}", known) and secrets.compare_digest(known.encode("utf-8", "ignore"), tok_b):
            hit = True
    return hit


def valid_service_token(sandbox_manager, token) -> bool:
    """True when ``token`` matches a REGISTERED service's minted
    ``$GHOST_SERVICE_TOKEN`` (2026-07-30). The registry is the root of
    trust, exactly like ``active_service_ports``: only the supervisor
    mints tokens, and stop()/forget()/ageing revoke by removing the entry.
    §4XD M2: a DEAD row's token authenticates only for DEAD_TOKEN_GRACE_S
    after the death became known (a service that just crashed mid-game
    keeps auth for its restart window, not for weeks). Constant-time
    comparison per candidate; iterates ALL entries (no early exit) so
    timing doesn't reveal which entry matched. Never raises; no sandbox →
    False."""
    try:
        if not token:
            return False
        try:
            if _lab_game_token(token):
                return True
        except (OSError, ValueError) as e:  # an unreadable file opens nothing, and closes nothing else
            logger.warning("game tokens file not read: %s", type(e).__name__)
        sup = get_service_supervisor(sandbox_manager)
        if sup is None:
            return False
        tok_b = str(token).encode("utf-8", "ignore")
        hit = None
        for e in sup.list_entries():
            t = e.get("token")
            if t and secrets.compare_digest(
                    str(t).encode("utf-8", "ignore"), tok_b):
                hit = e
        if hit is None:
            return False
        return bool(sup.token_usable(hit.get("key"), hit))
    except Exception:  # noqa: BLE001 — auth helper: fail closed
        return False


__all__ = [
    "BLOCKED_PORTS", "MAX_SERVICES", "SUGGESTED_PORTS",
    "CONTAINER_SERVICES_DIR", "SERVICES_DIRNAME",
    "ServiceSupervisor", "default_service_ports", "publishable_service_ports",
    "get_service_supervisor", "active_service_ports",
    "is_published_port", "remote_access_hint",
    "loopback_only", "loopback_bind_warning",
    "REMOTE_SCRIPT", "REMOTE_SERVE_SCRIPT", "REMOTE_UNSERVE_SCRIPT",
    "entry_key", "split_key", "extract_command_port",
    "substitute_command_port", "rewrite_command_port", "valid_service_token",
    "DEAD_ROW_MAX_AGE_S", "DEAD_TOKEN_GRACE_S", "age_dead_services", "sandbox_has_live_work",
]
