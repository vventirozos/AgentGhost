"""§4SX Phase B: the `lab` tool — disposable machines on the labs host.

Two places, never a routing flag (PLAN §4, UNIFIED §3.1): `execute` runs in
the agent's own workspace; `lab` runs the SYSTEM UNDER TEST on a machine of
the labs host (`ghost-labs`, `interface/ghost-labs/`). Machines vanish (TTL),
so recipes and results belong in the workspace (`lab get`).

Rules this module keeps (UNIFIED §11, §12, §13; PLAN §5):

* **Configuration only decides visibility.** `--labs-host` + a readable key
  file → advertised; otherwise hidden (registry). A host that is DOWN keeps
  the tool listed and answers ``labs_unreachable`` (a schema change would
  re-prefill the cached head).
* **No address is composed here.** The only host-derived URL is the
  configured API base; every member URL in a result comes from the labs API.
* **Results carry ``EXIT CODE: <n>``** beside the ``[lab/member exit=n]``
  header, because the outcome/claim parsers read that literal line. A timeout
  says TIMED OUT and has no exit code.
* **Output is capped here** (the tail of each stream), never exempted from the
  tool-output shield.
* **Time is clamped to the turn**: `exec` timeouts and the `create` readiness
  wait never outrun what the caller has left (`_time_left_s`): the request's
  deadline, an unattended step's cap, and — inside an autopilot leaf — the leaf
  turn's own deadline, which `core/coding_loop.run_leaf_turn` puts in
  `coding_executor.leaf_deadline_context` (§4UD F1: it was not there, so a leaf
  with 4 minutes left sent `timeout_s=900`; the command outlived the leaf and
  held the lab). Past it, `create` returns the lab as ``creating`` with "check
  with lab status".
* **Origin and owner come from the request scope** (§4SX B0): owner turns are
  ``owner``, probes ``probe``, unattended/leaf work ``autopilot``; the owner key
  is ``project:<id>`` when the request has a project, else
  ``conversation:<key>``. A member never reaches a lab.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .outcome import OutcomeStatus, ToolOutcome
from ..utils.logging import Icons, pretty_log

logger = logging.getLogger("GhostAgent")

#: the default key file (0600; copied from the labs host's /etc/ghost-labs/api_key)
DEFAULT_KEY_FILE = "~/Data/AI/.ghost_labs_key"
#: per-stream tail kept in a result (the service returns up to 256 KB). Both
#: streams together stay under the loop's context shield (16,000 chars), which
#: would otherwise summarise the result from its first 15,000 chars — the
#: stdout tail — and lose stderr and the exit line (review r2 MAJOR G)
OUT_CAP = 6 * 1024
#: exec default / ceiling (the service's own ceiling still applies)
#: the longest recipe `spec` shows (under the loop's 16,000-character tool-output shield)
SPEC_CAP = 14_000
EXEC_DEFAULT_S = 120
EXEC_MAX_S = 900
#: seconds kept back from the turn's remaining time for the reply (the loop's
#: own report reserve is about a minute)
TURN_RESERVE_S = 60.0
#: the longest one create waits for readiness inside a turn
CREATE_WAIT_MAX_S = 300.0
#: biggest file `put` sends (the service refuses above its own limit)
PUT_MAX_BYTES = 8 * 1024 * 1024

ACTIONS = ("templates", "create", "list", "status", "exec", "put", "get", "member", "logs",
           "http", "extend", "destroy", "spec", "cancel", "screenshot",
           # §4SX D3: kept machines (production) — the owner's; a probe only on a lab it made (host-side rule)
           "keep", "deploy", "backup", "backups", "restore", "app")
KEPT_ACTIONS = frozenset({"keep", "deploy", "backup", "backups", "restore", "app"})
#: §4XL: actions that are gone, and what does their job now (said to a caller that still asks for one — never
#: "unknown action"). The second-version route (a second kept lab, rehearsed on a twin, switched in, rolled back)
#: was removed with its host routes: nobody used it, and its rehearse rebuilt the live app's own containers.
REMOVED_ACTIONS = {
    "rehearse": "`lab deploy` builds the new version next to the running one and puts the previous one back "
                "if it does not come up; test a risky change on a disposable lab first",
    "switch": "`lab deploy` to the kept lab updates the app in place (the previous version is put back if the "
              "new one does not come up); `lab keep` on the same lab changes its settings",
    "rollback": "`lab deploy` the earlier folder again (a deploy that does not come up is put back by "
                "itself), and `lab restore` (params.backup_id) puts earlier data back",
}
#: the biggest deploy archive (the host's own file_max_bytes, raw bytes)
DEPLOY_MAX_BYTES = 20 * 1024 * 1024
#: never shipped to a lab (secrets in .env*, caches, VCS)
DEPLOY_EXCLUDE = (".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache")
#: §4UL review: credential files and folders — never shipped either, like .env*: not by params.dotfiles, not by a
#: `!` line in .deployignore, not by a folder `put`
DEPLOY_SECRETS = (".npmrc", ".netrc", ".git-credentials", ".pgpass", ".pypirc", ".ssh", ".aws", ".docker", ".gnupg",
                  ".kube", ".azure", ".config/gcloud", ".config/gh", "credentials.json", ".vault-token", ".s3cfg")
#: re-review: credential NAME patterns (any depth, case-insensitive): private keys and cloud credential files
DEPLOY_SECRET_GLOBS = ("id_rsa*", "id_ed25519*", "id_ecdsa*", "id_dsa*", "*.pem", "*.key", ".cargo/credentials*",
                       # §5BK: `prod.env` and `config/secrets.yml` went out, and a static site served them
                       "*.env", "secrets.yml", "secrets.yaml", "secrets.toml", "secrets.json")
#: §5BK: shipped (an app may need them), but NAMED in the result: a static site serves them to whoever asks
DEPLOY_NAMED_GLOBS = ("*.sql", "*.dump", "*.bak", "*.sqlite", "*.sqlite3", "*.db")


def _secret_path(rel: str, name: str) -> bool:
    """A credential file/folder (DEPLOY_SECRETS, DEPLOY_SECRET_GLOBS, .env*) at any depth, any letter case:
    `.docker/config.json` goes with `.docker`."""
    import fnmatch
    rel_l, name_l = rel.lower(), name.lower()
    if name_l.startswith(".env") or name_l in DEPLOY_SECRETS:
        return True
    if any(rel_l == s or rel_l.endswith("/" + s) for s in DEPLOY_SECRETS if "/" in s):
        return True
    for g in DEPLOY_SECRET_GLOBS:
        if "/" in g:
            if fnmatch.fnmatchcase(rel_l, g) or fnmatch.fnmatchcase(rel_l, "*/" + g):
                return True
        elif fnmatch.fnmatchcase(name_l, g):
            return True
    return False
#: §4UL: what a DEPLOY leaves out on top of DEPLOY_EXCLUDE (a folder `put` ships them): dotfiles and dot-folders
#: (unless params.dotfiles or a `!` line in .deployignore), the agent's own working files at the folder's top, and
#: OS litter anywhere. `.well-known` is the one dot-folder a site serves on purpose.
DEPLOY_ARTEFACTS_TOP = ("PROJECT_MAP.md", "PROJECT_CHANGES.md", "WORK_LOG.md", "work_log.md", "browser_runner.py", "verify*.png",
                        "verify*.jpg", "final-check*.png", "final_check*.png", "final-check*.jpg", "screenshot*.png",
                        "*.work_log", "deploy-check*.png")
DEPLOY_LITTER = (".DS_Store", "Thumbs.db", "desktop.ini")
DEPLOY_DOT_ALLOWED = (".well-known",)
DEPLOYIGNORE = ".deployignore"
APP_OPS = ("start", "stop", "restart")
#: req a3514318: the refusal for a keep with no app.cmd — with the recipe that works for a static site
_KEEP_NEEDS_CMD = (
    "keep needs params.app.cmd — the process labs starts in the app's workdir (/app, where `deploy` unpacks "
    "the folder), probes on app.port and restarts (e.g. \"gunicorn -b 0.0.0.0:$PORT app:app\", \"npm start\"). "
    "A STATIC site (HTML/JS/CSS): create a `static-site` lab — keep {app: {name}} fills the rest. "
    "A `web` lab's nginx serves /srv/www, holds port 80 and is not an app: deploy does not change what it serves")
#: §4UL (2c): what a repeated keep may change on a kept app (the host's APP_UPDATABLE)
_APP_UPDATABLE = ("cmd", "health", "port", "workdir", "build", "subdir")


#: §4XQ-1: the folder a static-site lab's nginx serves (its image's /etc/nginx/conf.d/default.conf `root /app`)
STATIC_SITE_ROOT = "/app"


def _site_member_and_url(det: Dict[str, Any]) -> Tuple[str, str]:
    """(member name, its first published url) of a lab's detail — ("", "") when it has no member."""
    for m in (det or {}).get("members") or []:
        if not isinstance(m, dict) or not m.get("name"):
            continue
        url = next((str(p.get("url")) for p in (m.get("ports") or []) if isinstance(p, dict) and p.get("url")), "")
        return str(m["name"]), url
    return "", ""


def _is_disposable(det: Dict[str, Any]) -> bool:
    """Only an explicit `disposable` (a detail without the field — an older host, a kept lab's fake — is not)."""
    return isinstance(det, dict) and str(det.get("lifetime") or "") == "disposable"


def _owned_by_project(det: Dict[str, Any]) -> bool:
    return str((det or {}).get("owner") or "").startswith("project:")


def _not_served_note(det: Dict[str, Any], path: str) -> str:
    """§4XQ-1 (req 14ebc765: a folder put to /workspace/site, then /usr/share/nginx/html — nginx served its
    placeholder both times): a put into a static-site lab outside the folder it serves is said to be unserved."""
    if str((det or {}).get("template") or "") != "static-site":
        return ""
    pth = "/" + str(path or "").strip("/")
    if pth == STATIC_SITE_ROOT or pth.startswith(STATIC_SITE_ROOT + "/") or pth.startswith("/etc/"):
        return ""                         # review r1 n7: a config put (/etc/nginx/…) is meant not to be served
    return (f"\nNOTE: this static-site lab's nginx serves {STATIC_SITE_ROOT} only — {pth} is not served. Put the "
            f"folder to path={STATIC_SITE_ROOT}, or `lab deploy` it (params.folder).")


def _with_put_notes(det: Optional[Dict[str, Any]], path: Any, out, body: Any = None):
    """A successful put, with what the model must know about it: outside a static-site lab's root (§4XQ-1), or — the
    host says so — into a kept app's code without being published (§5BK)."""
    if getattr(getattr(out, "status", None), "value", None) != "ok":
        return out
    note = _not_served_note(det or {}, path)
    if isinstance(body, dict) and body.get("published") is False:
        note += ("\nNOT PUBLISHED: this is the code of a kept app — the running app may still use the old file, and the next "
                 "deploy removes it. `lab deploy` (params.folder) with the change in the folder publishes it.")
    if not note:
        return out
    from .outcome import with_text as _with_text
    return _with_text(out, str(out) + note)


#: §4XO (req e0d3c676): a `static-site` lab's server is the image's nginx — on port 8080, serving /app, where
#: `deploy` unpacks. A keep that set its own cmd (`python3 -m http.server 8080`, which cannot take nginx's port) and
#: workdir (/srv/site) shipped the game where nothing serves it; nginx kept answering every probe with the image's
#: placeholder, so keep, deploy and the model's HEAD check all read OK.
_STATIC_SITE = {"member": "site", "port": 8080, "workdir": "/app"}


def _static_site_override(template, app) -> str:
    """The refusal for a keep that overrides a static-site lab's own server, else ''."""
    if str(template or "") != "static-site" or not isinstance(app, dict):
        return ""
    own = []
    if str(app.get("cmd") or "").strip():
        own.append("cmd")
    if app.get("workdir") not in (None, "") and os.path.normpath("/" + str(app["workdir"]).strip("/")) != "/app":
        own.append("workdir")
    if app.get("port") not in (None, "") and _norm_cfg("port", app["port"]) != _STATIC_SITE["port"]:
        own.append("port")
    if app.get("member") not in (None, "") and str(app["member"]) != _STATIC_SITE["member"]:
        own.append("member")
    if not own:
        return ""
    return (f"a static-site lab serves itself: its nginx already runs on port 8080 and serves /app, where `deploy` "
            f"unpacks the folder — leave out {', '.join('params.app.' + k for k in own)} and keep it with "
            f"params.app {{name}} only (the template fills member, port, cmd and health). A server of your own "
            f"cannot take port 8080, and a workdir other than /app is never served. For a server that needs its "
            f"own process, create a python-app or node-app lab instead")


def _static_site_broken(template, have) -> str:
    """§4XO: why a KEPT static-site app does not serve its deploys ('' when it does): its workdir is not /app (deploy
    unpacks there, nginx serves /app), its cmd does not run the image's nginx, or its member is not `site`."""
    if str(template or "") != "static-site" or not isinstance(have, dict):
        return ""
    why = []
    if os.path.normpath("/" + str(have.get("workdir") or "/app").strip("/")) != "/app":
        why.append(f"its code goes to {have.get('workdir')}, which nothing serves (nginx serves /app)")
    if "nginx" not in str(have.get("cmd") or ""):
        why.append("its cmd is a server of its own, which cannot take nginx's port 8080")
    if _norm_cfg("port", have.get("port") or 8080) != _STATIC_SITE["port"]:
        why.append(f"its port is {have.get('port')}, not nginx's 8080")
    if str(have.get("member") or "site") != "site":
        why.append(f"its member is {have.get('member')!r}, not site")
    return "; ".join(why)


def _static_site_cmd_only(have) -> bool:
    """r8 m3: the kept app's workdir and member are right; only its cmd is not the image's nginx."""
    return (os.path.normpath("/" + str((have or {}).get("workdir") or "/app").strip("/")) == "/app"
            and str((have or {}).get("member") or "site") == "site")


async def _static_site_cmd_fix(context, origin, have) -> Optional[Dict[str, Any]]:
    """The template's nginx cmd, port and health as a config update; None when the template list did not answer
    (try again), {} when it has no usable static-site template (cannot be fixed in place)."""
    try:
        st, tl = await _call(context, "GET", "/v1/templates", origin=origin, timeout=15)
    except (LabsNoAnswer, LabsUnreachable):
        return None                                   # r10: no answer → try again (None); no usable template → {}
    if st != 200 or not isinstance(tl, dict):
        return None
    tpl = next((t.get("app") for t in (tl.get("templates") or []) if isinstance(t, dict)
                and t.get("name") == "static-site" and isinstance(t.get("app"), dict)), None)
    if not tpl or "nginx" not in str(tpl.get("cmd") or ""):
        return {}
    # r9: the port and a health path nginx answers come back too (nginx on 8000 / a /health it lacks never passes)
    want = {"cmd": tpl["cmd"], "port": _STATIC_SITE["port"], "health": tpl.get("health") or {"http": "/"}}
    return {k: v for k, v in want.items() if _norm_cfg(k, v) != _norm_cfg(k, (have or {}).get(k))}


def _static_site_replace_text(lab_id, have, why) -> str:
    name = str((have or {}).get("name") or "the app")
    return (f"LAB ERROR (serves_other): {lab_id} was kept with a server of its own — {why}. A kept app's workdir "
            f"cannot be moved onto /app (it always exists in this image), so this lab cannot be repaired in place — "
            f"replace it: `lab create template=static-site` (a new lab), then `lab destroy lab_id={lab_id}` (this "
            f"also drops its /data; a static site has none), then `lab keep` the NEW lab with params.app "
            f"{{\"name\": \"{name}\"}} only, and `lab deploy` the folder to it. Check its URL serves the page "
            f"you deployed.")


def _served_other_page(local_html: bytes, served_head: str) -> bool:
    """§4XO: True when the page the app serves at / is plainly NOT the index.html just deployed (its first
    512 non-space characters differ). Unknown → False."""
    import re as _re
    def _n(t: str) -> str:
        return _re.sub(r"\s+", "", t)[:512]               # whitespace between tags is not the page
    mine = _n(local_html.decode("utf-8", "replace"))
    got = _n(str(served_head or ""))
    if not mine or not got:
        return False
    return not (got.startswith(mine[:min(len(mine), len(got))]) or mine.startswith(got))


def _norm_cfg(k: str, v: Any) -> Any:
    """A kept app's config value as the host stores it (so an unchanged keep is not sent as a change)."""
    if k == "port":
        try:
            return int(v)
        except (TypeError, ValueError):
            return v
    if k == "subdir":
        return str(v or "").strip().strip("/")
    if k == "build":
        t = "" if v is False else str(v).strip() if v is not None else None
        return None if t is None or t.lower() == "auto" else "" if t.lower() in ("", "none", "off", "false") else t
    if k == "health":
        return v if isinstance(v, dict) else {"http": "/", "tcp": True} if v is None else v
    if k == "workdir":
        return str(v or "/app")
    return v
MEMBER_OPS = ("stop", "start", "restart", "kill", "pause", "unpause", "isolate", "rejoin")
_LAB_ID_RE = re.compile(r"^lab_[0-9a-f]{8}$")
#: a member name — the service's own NAME_RE (ghost_labs/templates.py). It goes
#: into URL paths, so anything else is refused here (review CRIT: `../app/stop#`
#: reached the owner-only app routes).
_MEMBER_RE = re.compile(r"^[a-z][a-z0-9-]{0,30}$")
#: actions that only READ (a status question while work is live may run them)
READ_ACTIONS = frozenset({"templates", "list", "status", "logs", "http", "spec", "backups"})
#: §4UU-4: the templates the labs host ships (interface/ghost-labs/templates/*.yaml — a test keeps the two equal).
#: An enum in the tool schema: the model guessed `ubuntu` / `nginx` from the prose list.
LAB_TEMPLATES = ("python-app", "node-app", "static-site", "pg-single", "python-pg", "web", "blank-dev",
                 "mysql-single", "patroni-3")
#: §4XV (req 6d582401): how a client logs in, per database template — shown by `create` and `status`. No
#: answer said it (`lab templates` gives the login, not the socket), and `psql -h localhost` (a password over TCP) failed
#: where a bare `psql` (the socket, trust) works. tests/test_4xv_lab_connect.py checks it against the shipped files.
LAB_CONNECT = {
    "pg-single": "`lab exec` member pg1, plain `psql` (no -h: the local socket, superuser postgres, no password); "
                 "over TCP (-h, localhost too): user postgres, password lab (as created)",
    "python-pg": "`lab exec` member db, plain `psql` (no -h: the local socket, superuser postgres, no password); "
                 "the app member has DATABASE_URL set; over TCP (-h, localhost too): user postgres, password lab "
                 "(as created)",
    "patroni-3": "`lab exec` member pg1, pg2 or pg3, plain `psql` (no -h: the local socket, superuser postgres, no "
                 "password); over TCP: user postgres, password lab (as created); only the leader takes writes "
                 "(`patronictl -c /etc/patroni.yml list`)",
    "mysql-single": "`lab exec` member db1, `mysql -h127.0.0.1 -uroot -plab`",
}
_MEMBER_ACTIONS = frozenset({"exec", "put", "get", "member", "logs", "http", "screenshot"})
#: §4UD F9 — what each action touches (the calls of a batch run in the written order whatever they touch, §5AU):
#: actions on ONE APP's lineage — its data volume, its serving version, its stable address.
LINEAGE_ACTIONS = frozenset((KEPT_ACTIONS - READ_ACTIONS) | {"destroy"})
#: actions that move workspace files
FILE_ACTIONS = frozenset({"put", "get", "deploy", "screenshot"})
#: … and of those, the ones that WRITE into the workspace (core/agent.py drops its cached workspace listing after one)
#: (§5BK: a `put` into a kept app's code may copy the file into the project's folder)
WORKSPACE_WRITE_ACTIONS = frozenset({"get", "put", "screenshot"})
#: every action is in at least one class; a new action in ACTIONS with no class fails tests/test_4ud_labs.py
ORDER_CLASSES = {"read": READ_ACTIONS, "lineage": LINEAGE_ACTIONS, "files": FILE_ACTIONS,
                 "lab": frozenset({"create", "exec", "member", "extend", "cancel"})}


#: §4UY P5 (req eb25d165): WHAT each action does to a KEPT lab's live site — ONE table over every action, read by
#: the ONE gate (`_question_wall`). A new action that is in neither set fails at import.
#:   publish — changes what the live site SERVES: its files (`put`, `deploy`), its data (`restore`), or makes
#:             the lab the live site / changes the kept app (`keep`);
#:   other   — reads, disposable-lab work, and operations that change no served content (`app` start/stop,
#:             `backup`, `exec`, `member`, `destroy` … — each keeps its own walls).
PUBLISH_ACTIONS = frozenset({"put", "deploy", "restore", "keep"})
NOT_PUBLISH_ACTIONS = frozenset({"templates", "create", "list", "status", "exec", "get", "member", "logs", "http",
                                 "extend", "destroy", "spec", "cancel", "screenshot", "backup",
                                 "backups", "app"})
if (PUBLISH_ACTIONS | NOT_PUBLISH_ACTIONS) != set(ACTIONS) or (PUBLISH_ACTIONS & NOT_PUBLISH_ACTIONS):
    raise RuntimeError("lab: every action must be in exactly one of PUBLISH_ACTIONS / NOT_PUBLISH_ACTIONS")
#: … and of the publish actions, the one that also serves disposable labs: walled only when its lab is KEPT
_PUBLISH_IF_KEPT = frozenset({"put"})


def is_read_call(args: Any) -> bool:
    """True for a `lab` call that only reads (by its action)."""
    if isinstance(args, str):
        try:
            args = json.loads(args, strict=False)
        except ValueError:
            return False
    return isinstance(args, dict) and str(args.get("action") or "").strip().lower() in READ_ACTIONS


# ------------------------------------------------------------------ configuration

def labs_settings(context) -> Tuple[str, str]:
    """(host, key_file) from the agent's args — '' when unset."""
    args = getattr(context, "args", None)
    host, key_file = getattr(args, "labs_host", ""), getattr(args, "labs_key_file", "")
    # only real strings configure it (a MagicMock args / a None is "unset")
    host = host.strip() if isinstance(host, str) else ""
    key_file = key_file.strip() if isinstance(key_file, str) else ""
    return host, key_file


def _read_key(key_file: str) -> str:
    try:
        return Path(os.path.expanduser(key_file)).read_text().strip()
    except Exception:  # noqa: BLE001
        return ""


def labs_configured(context) -> bool:
    """True when the host is set AND the key file holds a key. Configuration
    only — never reachability (UNIFIED §11)."""
    host, key_file = labs_settings(context)
    return bool(host and key_file and _read_key(key_file))


def _base_url(host: str) -> str:
    """`http://` + the configured host, when the setting has no scheme of its own. Nothing is repaired here: what
    this returns is judged by `key_refusal`, which accepts one exact shape and refuses everything else."""
    h = host.strip().rstrip("/")
    low = h.lower()
    for scheme in ("http://", "https://"):      # the scheme compares case-insensitively (`HTTP://100.64.0.5:8700`)
        if low.startswith(scheme):
            return scheme + h[len(scheme):]
    return f"http://{h}"


def host_part(host: str) -> str:
    """The bare host (no scheme, no userinfo, no port) of the configured labs host — for messages and the
    workspace wall. Userinfo is dropped, never shown (a setting like `user:pw@host` is refused by the key rule)."""
    h = re.sub(r"^https?://", "", str(host or "").strip(), flags=re.I).split("/", 1)[0].rsplit("@", 1)[-1]
    if h.startswith("["):
        return h[1:].split("]", 1)[0]
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


# ------------------------------------------------------------------ the workspace cannot reach it

_ANY_LAB_ID_RE = re.compile(r"\blab_[0-9a-f]{8}\b")
#: a command that tries to reach another machine
_NET_TRY_RE = re.compile(r"\b(?:ssh|scp|rsync|curl|wget|ping|nc|ncat|telnet|psql|mysql|redis-cli|http[s]?://)\b|://",
                         re.IGNORECASE)


def _haystack(kwargs: Any) -> str:
    try:
        return json.dumps(kwargs, default=str, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        return str(kwargs)


def _is_ip(h: str) -> bool:
    import ipaddress
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        return False


def lab_reach_refusal(context, kwargs: Any, tool: str) -> Optional[ToolOutcome]:
    """UNIFIED §12 finding 8a: `execute` / `browser` naming the configured labs
    host is refused — the workspace and the browser have no route to it, and
    the key is not theirs. None = go ahead."""
    host, _ = labs_settings(context)
    hp = host_part(host)
    if not hp:
        return None
    h = re.escape(hp)
    if _is_ip(hp):
        pat = rf"(?<![\w.:-]){h}(?![\w-]|\.\w)"
    else:
        # a NAME is a word too (a host called "study" in a study title): only a network
        # shape counts — //name, @name, name:port (review MAJOR 4)
        pat = rf"(?:(?://|@){h}(?![\w-]|\.\w)|(?<![\w.-]){h}:\d)"
    if not re.search(pat, _haystack(kwargs), re.IGNORECASE):
        return None
    return ToolOutcome(
        f"Not run: this {tool} call names the labs host ({hp}). The workspace and the browser cannot reach "
        "it (and must not hold its key). To run something on a lab machine use the `lab` tool: "
        "`lab exec` for commands, `lab http` for a member's web port, `lab put`/`lab get` for files.",
        status=OutcomeStatus.REJECTED, reason_code="lab_host_from_workspace", world_changed=False)


def with_lab_id_note(kwargs: Any, result: Any) -> Any:
    """A workspace command that names a lab id ran in the WORKSPACE, not on the
    lab — its result says so (once), keeping the result's outcome."""
    hay = _haystack(kwargs)
    ids = sorted(set(_ANY_LAB_ID_RE.findall(hay)))
    # only a command that tries to REACH it (a file named after a lab —
    # results/lab_x.json — is the recommended workflow), and never on a
    # refusal: nothing ran (review r3 minor 7)
    if not ids or not _NET_TRY_RE.search(hay) or getattr(result, "status", None) is OutcomeStatus.REJECTED:
        return result
    # (no failure words: the note rides on SUCCESSFUL execute output, which
    # the loop scans for them — "cannot" made every exit-0 a same-error
    # strike, review r2 MAJOR A)
    note = (f"\n[note: {', '.join(ids[:3])} is a lab machine on the labs host; this ran in the workspace, "
            "which has no route to it. Use `lab exec lab_id=… member=…` to run there.]")
    if isinstance(result, ToolOutcome):
        return ToolOutcome(str(result) + note, status=result.status, world_changed=result.world_changed,
                           reason_code=result.reason_code, declared=result.declared,
                           call_args=result.call_args, duration_s=result.duration_s)
    return result if not isinstance(result, str) else result + note


# ------------------------------------------------------------------ who is asking

def _caller(context) -> Tuple[Optional[str], str, str]:
    """(origin header, owner key, refusal). A member gets a refusal."""
    try:
        from ..core.request_scope import current_scope
        sc = current_scope(context)
    except Exception:  # noqa: BLE001
        sc = None
    origin = getattr(sc, "origin", "") if sc is not None else ""
    if origin == "member":
        return None, "", "labs are the owner's machines — not available on this channel"
    hdr = {"owner": "owner", "probe": "probe"}.get(origin, "autopilot")
    if sc is None:
        hdr = "autopilot"          # no request scope = background work (fail closed)
    pid = getattr(context, "current_project_id", None)
    conv = str(getattr(context, "conversation_key", "") or "")
    if isinstance(pid, str) and pid:
        owner = f"project:{pid}"
    elif conv:
        owner = f"conversation:{conv}"
    else:
        owner = ""
    return hdr, owner, ""


def _time_left_s() -> Optional[float]:
    """What the caller still has, in seconds; None = no bound. The least of: the request's deadline in force, and
    the monotonic deadline in `coding_executor.leaf_deadline_context` — an unattended step's cap, and inside an
    autopilot leaf the leaf turn's own deadline (`run_leaf_turn` sets it: §4UD F1)."""
    try:
        from ..core import coding_executor as ce
        from ..utils import logging as _glog
        # the deadline IN FORCE (a lab run earns no extension), else the
        # ceiling the coding executor uses
        rid = str(_glog.request_id_context.get() or "")
        left = _glog.request_remaining_s(rid) if rid else None
        if left is None:
            left = ce._request_left_s()
        outer = float(ce.leaf_deadline_context.get() or 0.0)
        if outer > 0:
            lo = outer - time.monotonic()
            left = lo if left is None else min(left, lo)
        return left
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ HTTP

class LabsUnreachable(Exception):
    """Nothing reached the labs host (connect failed): nothing ran there."""


class LabsNoAnswer(Exception):
    """The request was sent and no answer came (read timeout, dropped
    connection): what it did there is unknown."""


class LabsKeyRefused(LabsUnreachable):
    """§4UD F14: nothing was sent — the labs key may only go DIRECTLY to a local address."""


#: the ONE shape a labs URL may have: http(s)://HOST[:PORT][/path] — HOST a dotted quad, a bracketed IPv6 literal or
#: a bare name; no userinfo, nothing else in the authority
_KEY_URL_RE = re.compile(r"^https?://(?P<host>\[[0-9a-f:.]+\]|[a-z0-9.-]+)(?::(?P<port>[0-9]{1,5}))?(?:/[^\s]*)?$", re.I)


def key_refusal(url: str, tor_proxy: Optional[str] = None) -> str:
    """Why the labs key must not be sent to ``url`` ('' = it may). The key goes out only on a DIRECT connection,
    to a URL of ONE exact shape — ``http(s)://HOST[:PORT]/…`` — whose HOST is (a) an IP literal in its canonical
    spelling that `egress_guard.host_is_local(credential=True)` accepts, or (b) `localhost` or a bare name (no dot) the operator
    listed in GHOST_LAN_HOSTS (§4XC r1: an unlisted bare name may be a top-level domain the search domain fails to qualify). Everything else is refused: the rule is
    closed, it names what may pass.
    History (§4UD F14): `host.tailnet-example.ts.net` went through the Tor proxy with the key in plain http; the
    Tor classifier let `http://134744072` and `http://0x08080808` through (r2); "not globally routable" let 6to4
    forms of a public address through (r3); a lenient URL parser read `HTTP:/10.0.0.1` and `http:10.0.0.1` as a
    host named "http", sent `user:pw@host`, and link-local was allowed (part-2 review). ``tor_proxy`` is unused."""
    import ipaddress
    m = _KEY_URL_RE.match(str(url or ""))
    if not m:
        return "it is not of the form host[:port] or http://host[:port] (no user:password@, nothing else)"
    host = m.group("host").lower()
    if m.group("port") is not None and not 0 < int(m.group("port")) < 65536:
        return f"port {m.group('port')} is not a port"
    literal = host[1:-1] if host.startswith("[") else host
    from ..utils.egress_guard import host_is_local
    try:
        ip = ipaddress.ip_address(literal)
    except ValueError:
        ip = None
    if ip is not None:
        # the text must be the address's own canonical spelling (what `ipaddress` prints), IPv6 in brackets
        if str(ip) != literal or (ip.version == 6) != host.startswith("["):
            return f"{host!r} is not a plain IP address"
        if host_is_local(literal, credential=True):     # §4XC: the ONE classifier, credential policy
            return ""
        return ("it is not a loopback, private (10/8, 172.16/12, 192.168/16), tailnet (100.64/10) or unique-local "
                "(fc00::/7) address")
    if not host.startswith("[") and host_is_local(host, credential=True):
        return ""                       # localhost / an operator-listed bare name (§4XC: the classifier's credential rule)
    return ("it is not a local address: only a loopback / tailnet / private IP literal (like 100.64.0.5 or "
            "[fd7a::5]), localhost, or a bare name (no dots) listed in GHOST_LAN_HOSTS is accepted — a dotted "
            "name, an unlisted bare name (it may be a top-level domain), an integer or hex address could resolve "
            "to a public host")


async def _call(context, method: str, path: str, *, origin: str, json_body=None, params=None,
                timeout: float = 30.0) -> Tuple[int, Any]:
    host, key_file = labs_settings(context)
    key = _read_key(key_file)
    url = _base_url(host) + path
    # §4UD F14, at the sink: every labs request carries the key, so none is built for an address the key may not
    # go to — and the client below never gets a proxy
    why = key_refusal(url, getattr(context, "tor_proxy", None))
    if why:
        config_refusal(context)                 # one loud line per process (r3 m4), never one per call
        raise LabsKeyRefused(f"NOT SENT: the labs key goes only directly to a local address, and for "
                             f"{host_part(host)} {why}. Configure the labs host by its tailnet IP")
    import httpx
    headers = {"X-Labs-Key": key, "X-Labs-Origin": origin}
    try:
        # trust_env=False: no proxy from HTTP(S)_PROXY / ALL_PROXY in the agent's environment either
        from ..utils.egress_guard import async_client as _egress_async_client
        async with _egress_async_client(proxy=None, trust_env=False, timeout=timeout, follow_redirects=False) as client:
            r = await client.request(method, url, headers=headers, json=json_body, params=params)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError, httpx.UnsupportedProtocol) as e:
        raise LabsUnreachable(f"{type(e).__name__}: {e}"[:200]) from e
    except (httpx.TimeoutException, httpx.TransportError, OSError) as e:
        raise LabsNoAnswer(f"{type(e).__name__}: {e}"[:200]) from e
    try:
        body = r.json()
    except ValueError:
        body = {"error": "internal", "message": (r.text or "")[:300]}
    return r.status_code, body


# ------------------------------------------------------------------ rendering

def _cap(text: str, what: str) -> str:
    text = text or ""
    if len(text) <= OUT_CAP:
        return text
    more = ("`lab exec` with grep or tail reads the rest on the member" if what == "logs" else
            "to read all of it, send the output to a file on the member and read that in parts")
    return f"[{what} truncated: {len(text)} chars, the last {OUT_CAP} kept — {more}]\n" + text[-OUT_CAP:]


def _cap_head(text: str, what: str) -> str:
    """The START of a page (§5BK): "is my app up, does it show X?" is answered by its title and headings, and the
    tail that `_cap` keeps lost both."""
    text = text or ""
    if len(text) <= OUT_CAP:
        return text
    return (text[:OUT_CAP] + f"\n[{what} cut: the first {OUT_CAP} of at least {len(text)} chars are shown — `lab exec` "
            "with `curl … | grep` on the member finds text further down]")


#: §5BK: a member that is not running, in plain words (the host's `state` beside its `not_ready`)
_MEMBER_DOWN = {"paused": "\nThe member is paused: nothing was done. `lab member op=unpause` wakes it, then try again.",
                "exited": "\nThe member is stopped: nothing was done. `lab member op=start` starts it, then try again.",
                "stopped": "\nThe member is stopped: nothing was done. `lab member op=start` starts it, then try again."}


class LabReply(ToolOutcome):
    """A labs-host refusal with the fields a reader needs AS DATA (§4UD F15: `core.lab_waits` used to parse
    ``needed_mb`` back out of the result text). A plain ToolOutcome everywhere else."""
    __slots__ = ("needed_mb",)


def _service_reply(status: int, reply: Any, context=None, lab_id: str = "") -> ToolOutcome:
    """The ToolOutcome for a non-2xx answer of the labs service (a renderer:
    the status code decides; nothing here reads prose)."""
    body = reply if isinstance(reply, dict) else {}
    code = str(body.get("error") or f"http_{status}")
    msg = str(body.get("message") or "")
    if not msg and body.get("detail") is not None:          # FastAPI's own 404/422
        msg = json.dumps(body["detail"], ensure_ascii=False)[:400]
    hint = str(body.get("hint") or "")
    extra = ""
    if body.get("touched") is False and not body.get("restored_before"):
        msg += " — nothing in /data was changed" + ("; the app runs as before" if body.get("restarted") else "")
    elif body.get("restored_before") or body.get("pre_restore_by_member"):
        msg += (" — UNDO: restore the pre-restore snapshots (pre_restore_by_member) one by one, the app member "
                "last; the app is held until you start it")
    if body.get("restore_incomplete"):
        # §4UL round 5: a member whose /data was cleared and not refilled stays down (a /data marker the image honours)
        msg += (" — HELD: `app start` alone will not start it; restore a good backup (that releases it), or "
                "`app start` with params.reinit: true — postgres then starts on whatever /data holds now (an empty "
                "database only if the restore never got the files in)")
    for k in ("members", "live_labs", "templates", "needed_mb", "available_mb", "state", "field",
              # re-review: a failed restore names its step, the member and the snapshots to go back to
              "step", "failed_member", "pre_restore", "pre_restore_all", "restored_before", "pre_restore_by_member",
              "restore_incomplete", "hold_reason"):
        if body.get(k) not in (None, "", [], {}):
            extra += f"\n{k}: {json.dumps(body[k], ensure_ascii=False)[:400]}"
    if code == "unknown_lab" and lab_id and context is not None:
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        row = inv.get(lab_id) if inv else None
        if row and row.get("destroyed_at") and str(row.get("destroyed_by") or "").startswith("host_changed"):
            # review 11-05 r12 F2: CLOSED here, never destroyed — it may still run on the host it was made on
            extra = (f"\nIts record here was closed {time.strftime('%Y-%m-%d %H:%M', time.localtime(row['destroyed_at']))}: "
                     f"it was made on labs host {row.get('host_id') or 'another host'}, which this agent no longer "
                     "uses (nothing was deleted there).")
        elif row and row.get("destroyed_at") and row.get("destroyed_by") not in _QUIET_DESTROYERS:
            extra = (f"\nIt was destroyed {time.strftime('%Y-%m-%d %H:%M', time.localtime(row['destroyed_at']))}"
                     f" by {row.get('destroyed_by') or 'someone'}.")
        elif row and row.get("host_id") and row["host_id"] != _LAST_HOST_ID.get("id"):
            # review 11-05 M3: a lab made on ANOTHER labs host is not "gone" because this one does not know it
            now_id = _LAST_HOST_ID.get("id")
            extra = (f"\nThis labs host does not know it: it was made on labs host {row['host_id']}, and the "
                     f"configured host is {now_id}. It may still be running there; this agent cannot reach it."
                     if now_id else
                     f"\nThe labs host does not know it. It was made on labs host {row['host_id']}: if that is "
                     "the configured host, it expired (TTL); if not, it may still be running there.")
        elif row and row.get("leftovers") and not row.get("destroyed_at"):
            extra = (f"\nIt was destroyed, but the labs host still holds {row['leftovers']} — `lab destroy {lab_id}` "
                     "checks again once the operator cleared them.")
        elif row:
            extra = "\nIt is gone from the labs host (labs expire after their TTL)."
        extra += " Create a new lab (from the recipe, if one is saved) instead of retrying this id."
    if code == "not_ready" and str(body.get("state") or "") in _MEMBER_DOWN:
        extra += _MEMBER_DOWN[str(body["state"])]
    text = f"LAB ERROR ({code}): {msg}{extra}" + (f"\nHINT: {hint}" if hint else "")
    # §4XL: the host's new refusals change nothing there either — a second kept lab of an app (`app_exists`), a
    # MySQL/Patroni lab asked to be kept (`not_keepable`), a removed route (`removed`, HTTP 410)
    rejected = status in (400, 401, 403, 404, 410) or code in ("owner_only", "bad_request", "app_exists",
                                                               "not_keepable", "removed")
    # a lab that is still starting / busy is IN FLUX: booked as possibly
    # changing, so the pre-flight repeat guard never freezes a poll on it
    # (review r2 MAJOR E)
    out = LabReply(text, status=OutcomeStatus.REJECTED if rejected else OutcomeStatus.FAILED,
                   reason_code=f"lab_{code}",
                   world_changed=True if (code in _IN_FLUX or (code == "not_ready"
                                                               and str(body.get("state") or "") in _COMING_UP))
                   else False)
    try:
        out.needed_mb = max(0, int(body.get("needed_mb") or 0))
    except (TypeError, ValueError):
        out.needed_mb = 0
    return out


#: service error codes that mean "not yet" rather than "this fails": `busy`
#: always; `not_ready` only while the lab or member is still coming up — for an
#: EXITED member it persists until someone starts it (review r3 minor 3)
_IN_FLUX = frozenset({"busy"})
_COMING_UP = frozenset({"creating", "created", "starting", "restarting"})


#: labs hosts whose key refusal was already said (once per process and host)
_KEY_REFUSAL_SAID: set = set()


def config_refusal(context) -> str:
    """'' when the configured labs host may get the key; else WHY not — a CONFIGURATION error, the same for every
    call until the operator changes `--labs-host` (§4UD r3 m4: it was treated as "the host did not answer": the leaf
    sweep retried it every 300 s for ever, two WARNINGs per lab per tick). Said loudly ONCE per process; the rule is
    named, never the key."""
    host, _ = labs_settings(context)
    if not host:
        return ""
    why = key_refusal(_base_url(host) + "/")
    if why and host not in _KEY_REFUSAL_SAID:
        _KEY_REFUSAL_SAID.add(host)
        pretty_log("Labs", f"labs host {host_part(host)} REFUSED by the key rule: {why}. Nothing is sent to it — "
                           "`lab`/`run` on labs answer with this refusal and the leaf sweeps do not ask. Set "
                           "--labs-host to its tailnet IP (or a bare local name).", level="WARNING", icon=Icons.WARN)
    return why


def _unreachable(context, detail: str) -> ToolOutcome:
    host, _ = labs_settings(context)
    why = config_refusal(context)
    if why:
        # not "did not answer": nothing was sent, and no retry will change it (REJECTED, from the configuration
        # itself — never read back out of the exception's text)
        return ToolOutcome(
            f"LAB ERROR (labs_key_refused): nothing was sent to the labs host {host_part(host)} — {why}. The labs "
            "key is only sent directly to a loopback / private / tailnet IP address or a bare local name.\n"
            "HINT: this is a configuration error of the agent (its labs host setting). Do not retry; tell the "
            "user the labs host must be configured by its tailnet IP.",
            status=OutcomeStatus.REJECTED, reason_code="lab_labs_key_refused", world_changed=False)
    return ToolOutcome(
        f"LAB ERROR (labs_unreachable): the labs host {host} did not answer ({detail}).\n"
        "HINT: nothing ran there. Do not retry the same call in a loop and do not fall back to the workspace: "
        "tell the user the labs host is unreachable, or try once more later.",
        status=OutcomeStatus.FAILED, reason_code="lab_labs_unreachable", world_changed=False)


def _no_answer(context, action: str, detail: str) -> ToolOutcome:
    host, _ = labs_settings(context)
    what = {"create": "the lab may have been created — run `lab list` before creating another",
            "exec": "the command may have run (or may still be running) — check its effect before running it again",
            "destroy": "the lab may be gone — check with `lab list`",
            "get": "nothing was written to the workspace — try the get again"}.get(
        action, "it may or may not have happened — check with `lab status` / `lab list`")
    # a READ that got no answer changed nothing and may simply be retried:
    # FAILED (UNRESOLVED reads as "still running, do not re-dispatch")
    # (`get` too: the workspace file is written only after an answer — r3)
    _nothing = action in READ_ACTIONS or action == "get"
    status = OutcomeStatus.FAILED if _nothing else OutcomeStatus.UNRESOLVED
    return ToolOutcome(
        f"LAB ERROR (no_answer): the labs host {host} took the request but sent no answer ({detail}).\n"
        f"HINT: {what}.", status=status, reason_code="lab_no_answer",
        world_changed=False if _nothing else None)


def _when(ts, now: Optional[float] = None) -> str:
    """A local time for a result: ``HH:MM`` when it is today, ``YYYY-MM-DD HH:MM`` on any other day (§4UD F16: an
    expiry up to 72 h away, a rollback window and 30 days of backups all printed as a bare ``HH:MM``)."""
    try:
        t = time.localtime(float(ts))
    except (TypeError, ValueError, OverflowError, OSError):
        return "?"
    today = time.localtime(time.time() if now is None else float(now))
    same_day = (t.tm_year, t.tm_yday) == (today.tm_year, today.tm_yday)
    return time.strftime("%H:%M" if same_day else "%Y-%m-%d %H:%M", t)


def tcp_example(address) -> str:
    """How to reach a kept TCP app's `host:port` (`_app_view` here, `_app_url` in tools/runs.py). Any app with no
    HTTP health is one, so the login is said of a pg-single only: the one shipped template whose published port is
    postgres. Run with no terminal, psql cannot ask for the password."""
    host, _, port = str(address).rpartition(":")
    return (f"e.g. psql -h {host} -p {port}; for a kept pg-single: "
            f"`PGPASSWORD=lab psql -h {host} -p {port} -U postgres`, the password as created")


def _port_shown(d: Dict[str, Any], m: Dict[str, Any], p: Dict[str, Any]) -> Any:
    """Where a member's published port is reached. The labs host gives every port an https url; a kept TCP app's own
    port is raw TCP, and its `address` (host:port, sent instead of a url) says so."""
    a = d.get("app") if isinstance(d.get("app"), dict) else {}
    if (a.get("address") and not a.get("url") and a.get("member") == m.get("name")
            and str(a.get("port")) == str(p.get("container"))
            and str(a["address"]).rpartition(":")[2] == str(p.get("host"))):
        return f"TCP {a['address']}"
    return p.get("url") or p.get("host")


def _connect_line(d: Dict[str, Any]) -> str:
    """The database login of a shipped template ("" for any other lab, members the owner composed included)."""
    how = LAB_CONNECT.get(str(d.get("template") or ""))
    return f"\n  connect: {how}" if how else ""


def _render_lab(d: Dict[str, Any]) -> str:
    lines = [f"{d.get('lab_id')} {d.get('template') or 'members'} — {d.get('state')}"
             + (f", {d.get('lifetime')}" if d.get("lifetime") else "")
             + (f", expires {_when(d['expires_at'])}" if d.get("expires_at") else "")
             + (f", {d.get('ram_mb')} MB" if d.get("ram_mb") else "")]
    if d.get("label") or d.get("purpose"):
        lines.append(f"  label: {d.get('label') or ''}  purpose: {d.get('purpose') or ''}".rstrip())
    if d.get("owner"):
        lines.append(f"  owner: {d['owner']}  origin: {d.get('origin') or ''}")
    for m in d.get("members") or []:
        ports = ", ".join(f"{p.get('container')}→{_port_shown(d, m, p)}" for p in (m.get("ports") or []))
        lines.append(f"  member {m.get('name')}: {m.get('status')} ip {m.get('ip')} image {m.get('image')}"
                     + (" ISOLATED" if m.get("isolated") else "") + (f"  ports: {ports}" if ports else ""))
    if isinstance(d.get("app"), dict):
        lines.append("  " + _app_status_line(d["app"]))
    if d.get("readiness"):
        lines.append(f"  readiness: {json.dumps(d['readiness'])[:300]}")
    if d.get("evicted"):
        ev = [f"{e.get('lab_id')} of {e.get('owner') or '?'}" if isinstance(e, dict) else str(e)
              for e in d["evicted"]]
        lines.append(f"  (to make room the labs host destroyed: {', '.join(ev)})")
    return "\n".join(lines)


# ------------------------------------------------------------------ sandbox files

def shown_path(context, p: Path) -> str:
    """The workspace spelling of a resolved path (`/workspace/<rel>`), as the replies show it (review r14/r15: a
    `put sandbox_path=/etc/passwd` reads `<project>/etc/passwd` — the reply must not echo `/etc/passwd`)."""
    try:
        rel = Path(p).relative_to(Path(context.sandbox_dir).resolve()).as_posix()
        return "/workspace" + ("/" + rel if rel and rel != "." else "")
    except (ValueError, TypeError, AttributeError):
        return str(p)


def _sandbox_path(context, rel: str, write: bool = False) -> Tuple[Optional[Path], str]:
    """(resolved path inside the workspace, error). An unattended build (``confine_writes_to_project``) reads and
    writes only inside its own project folder, as `file_system` does (review 11-05 r12 F6: `/workspace/projects/<other>`
    reached another project's files, a `get` overwrote them and a `put` sent its .env to a lab). ``write``: a RELEASED
    project's folder is refused like a `file_system` write."""
    from .file_system import project_scoped_sandbox
    root = getattr(context, "sandbox_dir", None)
    if not root:
        return None, "no workspace is configured"
    root = Path(root).resolve()
    rel = str(rel or "").strip()
    if not rel:
        return None, "sandbox_path is required"
    _scope_raw = project_scoped_sandbox(context)[0] or root
    from ..utils.host_paths import scoped_dir_refusal, within_sandbox
    _bad = scoped_dir_refusal(_scope_raw)            # §4XC C1: a project folder swapped for a link is never followed
    if _bad:
        return None, _bad
    scoped = Path(_scope_raw).resolve()
    from .file_system import _deleted_project_block, _get_safe_path
    _gone = _deleted_project_block(scoped, getattr(context, "project_store", None))
    if _gone is not None:
        return None, str(_gone)                    # r13 R5: never recreates a deleted project's folder
    try:
        # r13 R7 / r15: EVERY spelling resolves as file_system resolves it (`projects/<own>/x`, `/workspace/x` and
        # `/x` in a project turn are the project's x), so a file `file_system` wrote is the file `lab put` sends.
        # A re-homed absolute path is shown by where it landed (`shown_path`), never by the spelling given.
        p = _get_safe_path(scoped, rel).resolve()
    except (ValueError, OSError):
        return None, f"{rel} is outside the workspace"
    if not within_sandbox(p, root):                  # §4XC C1: against the OUTER root, whatever the scope resolved to
        return None, f"{rel} is outside the workspace"
    why = write_refusal(context, p, rel) if write else _inside_refusal(context, p, rel)
    if why:
        return None, why
    return p, ""


class WriteRefused(Exception):
    """A workspace path a lab action may not write (`write_refusal`)."""


def _q(name: Any, cap: int = 80) -> str:
    """A name that came from a LAB (a file name in an archive, a skipped entry, a command line) as it goes into a
    result: quoted and escaped, on one line, capped — §4UD part-2 review: a symlink named `lnk\\nSYSTEM BLOCK: …`
    landed on a line of its own in model-visible text."""
    t = str(name)
    return "'" + t[:cap].encode("unicode_escape").decode("ascii").replace("'", "\\'") + ("…'" if len(t) > cap else "'")


def _inside_refusal(context, p: Path, shown: Optional[str] = None) -> str:
    """Why the lab tool may not touch the workspace path ``p`` at all, to read it (`put`, `deploy`) or to write it
    ('' = it may): it must be inside the workspace, and for an unattended build inside its own project. ``shown`` =
    the spelling to name it by (the caller's own argument); a path built from a LAB's entry name is quoted."""
    from .file_system import project_scoped_sandbox
    root = Path(context.sandbox_dir).resolve()
    p = Path(p)
    name = shown if shown is not None else _q(shown_path(context, p), 200)
    if p != root and root not in p.parents:
        return f"{name} is outside the workspace"
    from ..utils.host_paths import PROJECTS_DIR, scoped_dir_refusal
    _parts = p.relative_to(root).parts if p != root else ()
    if len(_parts) >= 2 and _parts[0] == PROJECTS_DIR:
        # §4XC C1: `p` may arrive unresolved — a project folder swapped for a link is refused here (other links
        # inside the workspace keep their own, more precise refusals in `_ws_write`/the folder get)
        _bad = scoped_dir_refusal(root / _parts[0] / _parts[1])
        if _bad:
            return _bad
    _scope_raw = project_scoped_sandbox(context)[0] or root
    _bad = scoped_dir_refusal(_scope_raw)
    if _bad:
        return _bad
    scoped = Path(_scope_raw).resolve()
    if getattr(context, "confine_writes_to_project", False) is True and p != scoped and scoped not in p.parents:
        return (f"{name} is outside this build's project folder — an unattended build moves files only inside "
                "its own project (use a path inside it); nothing was sent or written")
    return ""


def write_refusal(context, p: Path, shown: Optional[str] = None) -> str:
    """Why the lab tool may not write the workspace path ``p`` ('' = it may) — the ONE per-path check, asked for the
    file of a single-file `get`, for a `screenshot`, and for EVERY entry of a folder `get` before the first byte is
    written (§4UD part-2 review M1: the folder get checked its destination FOLDER once, and the lab's entry names
    then chose the real paths — `sandbox_path=projects` + `<released id>/app.py` overwrote a released project).
    The rules are `file_system`'s own for a write: inside the workspace; an unattended build only inside its
    project; never into a RELEASED project (`_released_write_block`); never under a `.git` directory, any case
    (its inline rule in `tool_file_system`, compared with the same `_fold`)."""
    from .file_system import _fold, _released_write_block, project_scoped_sandbox
    why = _inside_refusal(context, p, shown)
    if why:
        return why
    root = Path(context.sandbox_dir).resolve()
    p = Path(p)
    scoped = Path(project_scoped_sandbox(context)[0] or root).resolve()
    if any(_fold(part) == ".git" for part in p.relative_to(root).parts):
        return (f"{_q(shown_path(context, p), 200)} is inside a `.git` directory — repository internals are never written "
                "by hand (use `execute` to run git)")
    try:
        rb = _released_write_block(getattr(context, "project_store", None), scoped, str(p))
    except Exception:  # noqa: BLE001
        rb = None
    return str(rb) if rb else ""


async def _ws_write(context, p: Path, data: bytes, note: bool = True) -> None:
    """THE write of a lab action into the workspace: `write_refusal`, then every component opened O_NOFOLLOW from
    the workspace root (a link planted meanwhile is replaced, never followed). Raises WriteRefused / OSError /
    ValueError. No other code in this module writes a workspace file (pinned by an AST walk)."""
    why = write_refusal(context, p)
    if why:
        raise WriteRefused(why)
    from .file_system import note_project_write_hook, prepare_project_write_hook, write_bytes_nofollow_rel
    root = Path(context.sandbox_dir).resolve()
    if note:                                    # (a folder `get` prepares and notes its batch once)
        prepare_project_write_hook(root, p)     # §4UM round 3: a lab get / screenshot into a project is a change
    await asyncio.to_thread(write_bytes_nofollow_rel, root, str(Path(p).relative_to(root)), data)
    if note:
        note_project_write_hook(root, p)


def _ws_mkdir(context, p: Path) -> None:
    """THE directory creation of a lab action in the workspace (an empty folder of a folder `get`): the same check,
    then each component made and opened O_NOFOLLOW|O_DIRECTORY from the workspace root."""
    why = write_refusal(context, p)
    if why:
        raise WriteRefused(why)
    root = Path(context.sandbox_dir).resolve()
    from .file_system import prepare_project_write_hook
    prepare_project_write_hook(root, p)         # §4UM round 3: the folder a `get` fills is diffed at the end
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(root), flags)
    try:
        for part in Path(p).relative_to(root).parts:
            try:
                os.mkdir(part, 0o755, dir_fd=fd)
            except FileExistsError:
                pass
            nfd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = nfd
    finally:
        os.close(fd)


#: transcripts older than this are removed (once per process per memory dir)
TRANSCRIPT_KEEP_S = 90 * 86400
_PRUNED: set = set()


def _prune_transcripts(root: Path) -> None:
    if str(root) in _PRUNED:
        return
    _PRUNED.add(str(root))
    cutoff = time.time() - TRANSCRIPT_KEEP_S
    for f in root.glob("*/*.jsonl"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def _transcript(context, owner: str, lab_id: str, row: Dict[str, Any]) -> None:
    """A kept exec transcript (the later `lab` task gate reads these)."""
    md = getattr(context, "memory_dir", None)
    if not md:
        return
    try:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", owner or "unowned")[:80]
        d = Path(md) / "lab_transcripts" / safe
        d.mkdir(parents=True, exist_ok=True)
        _prune_transcripts(Path(md) / "lab_transcripts")
        with (d / f"{lab_id}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), **row}, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        logger.debug("lab transcript not written", exc_info=True)


# ------------------------------------------------------------------ misplaced and unknown inputs (§5BK)

#: the inputs of `params`, per action (a key given beside `params` instead of in it is moved there)
PARAM_KEYS = {"keep": ("app", "data", "secrets", "cron", "backup", "lan"),
              "deploy": ("folder", "subdir", "dotfiles", "requirements", "build", "data_seed"),
              "restore": ("backup_id",), "app": ("reinit",), "backup": (), "backups": (),
              "create": ("mem_mb", "ports", "cap_add", "cpus", "egress", "members")}
#: the settings of `params.app` a keep sends
APP_KEYS = ("name", "member", "port", "cmd", "health", "workdir", "build", "subdir")
#: keys with an answer of their own further on (a refusal, or a note of the deploy)
_ANSWERED_KEYS = {"keep": ("lineage", "secret_values"), "deploy": ("app", "files", "paths", "file")}


def _is_project_folder(context, path: str) -> bool:
    """Does ``path`` name an existing folder of the workspace, as a deploy's folder may be spelled? An absolute path
    outside /workspace is a path on the MEMBER (`/app`), never a folder here."""
    path = path.strip()
    if path.startswith("/") and not path.startswith("/workspace"):
        return False
    folder, err = _sandbox_path(context, path)
    return not err and folder.is_dir()


def settle_params(action: str, params: Any, top: Dict[str, Any], extra: Dict[str, Any],
                  is_folder=lambda _path: False) -> Tuple[Any, str]:
    """(params, note): the inputs of a call where the action reads them. ``top`` = the schema's own arguments,
    ``extra`` = arguments the schema does not have. Seen: `lab deploy folder="dist"` shipped the WHOLE project and
    answered OK, and `keep` dropped params.lan and params.app.env in silence. A value inside ``params`` wins; what no
    one reads is named in the result. A ``params`` that is no object is left to the action's own refusal.
    ``is_folder(path)``: is this a folder of the project (then a deploy's `path=` / `workdir=` means params.folder)."""
    p, err = _params_of({"params": params})
    if err or p is None:
        return params, ""
    given = params
    p, extra = dict(p), {k: v for k, v in extra.items() if not str(k).startswith("_") and v is not None}
    ignored = []
    for k in PARAM_KEYS.get(action, ()):
        if k in extra and p.setdefault(k, extra[k]) == extra[k]:
            extra.pop(k)                                         # (another value than in ``params``: named below)
    if action == "deploy":
        for k in ("sandbox_path", "path", "workdir"):
            for where, v in (("", top.get(k)), ("params.", p.pop(k, None))):
                if not str(v or "").strip():
                    continue
                if not p.get("folder") and ((k == "sandbox_path" and not where) or is_folder(str(v))):
                    p["folder"] = v
                elif v != p.get("folder"):
                    ignored.append(where + k)
    if action == "keep" and isinstance(p.get("app", {}), dict):
        app = dict(p.get("app") or {})
        for k in APP_KEYS:
            for src in (p, extra):
                if k in src:
                    app.setdefault(k, src.pop(k))
            if top.get(k) not in (None, ""):
                app.setdefault(k, top[k])
        if "lan" in app:
            p.setdefault("lan", app.pop("lan"))
        if str(app.get("port", "")).strip() in ("0", "0.0"):
            app.pop("port")                                  # 0 = not given, as `http` reads it
        ignored += [f"params.app.{k}" for k in app if k not in APP_KEYS]
        p["app"] = {k: v for k, v in app.items() if k in APP_KEYS}
    if action in PARAM_KEYS and action != "create":          # (create's own params are the template's: the host answers)
        ignored += [f"params.{k}" for k in p if k not in PARAM_KEYS[action] + _ANSWERED_KEYS.get(action, ())]
    ignored += [str(k) for k in extra]
    note = ""
    if ignored:
        note = f"\nIGNORED, no input of `lab {action}`: {', '.join(_q(k, 40) for k in ignored[:8])}."
        if "params.app.env" in ignored:
            note += " A setting goes into the cmd (`MODE=demo python3 app.py`), a secret's NAME into params.secrets."
    return (p if action in PARAM_KEYS and (p or given is not None) else given), note


# ------------------------------------------------------------------ the tool

async def tool_lab(context, action: str = "", lab_id: str = "", template: str = "", params: Any = None,
                   label: str = "", purpose: str = "", member: str = "", cmd: str = "",
                   timeout_s: Any = None, workdir: str = "", stdin: Optional[str] = None,
                   path: str = "", sandbox_path: str = "", op: str = "", port: Any = None,
                   method: str = "GET", tail: Any = None, ttl_idle_s: Any = None,
                   all_owners: bool = False, **kwargs) -> str:
    action = str(action or "").strip().lower()
    if action in REMOVED_ACTIONS:
        return ToolOutcome(f"LAB ERROR (removed): `lab {action}` is gone — {REMOVED_ACTIONS[action]}. Nothing was "
                           "sent.", status=OutcomeStatus.REJECTED, reason_code="lab_removed", world_changed=False)
    if action not in ACTIONS:
        _sql = ("" if not ({"query", "sql", "connection_string"} & set(kwargs)) else
                ". There is no local database: SQL runs on a lab machine — `lab create template=pg-single`, then "
                "`lab exec lab_id=<id> member=pg1 cmd=\"psql -U postgres -v ON_ERROR_STOP=1\" stdin=\"<the SQL>\"`"
                if labs_configured(context) else
                ". There is no local database, and no labs host is configured on this agent — SQL cannot run here.")
        return ToolOutcome(f"LAB ERROR (bad_request): action must be one of {', '.join(ACTIONS)}{_sql}",
                           status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
    if not labs_configured(context):
        return ToolOutcome("LAB ERROR (not_configured): no labs host is configured on this agent.",
                           status=OutcomeStatus.REJECTED, reason_code="lab_not_configured", world_changed=False)
    origin, owner, refusal = _caller(context)
    if refusal:
        return ToolOutcome(f"LAB ERROR (not_allowed): {refusal}.", status=OutcomeStatus.REJECTED,
                           reason_code="lab_not_allowed", world_changed=False)
    params, _ignored = settle_params(action, params, {"sandbox_path": sandbox_path, "member": member, "port": port,
                                                      "cmd": cmd, "workdir": workdir, "path": path}, kwargs,
                                     lambda f: _is_project_folder(context, f))
    lab_id = str(lab_id or "").strip()
    _qwall = await _question_wall(context, action, origin, lab_id)       # §4UY P5: before any argument error
    if _qwall is not None:
        return _qwall
    if action not in ("templates", "create", "list") and not _LAB_ID_RE.match(lab_id):
        # req 6043a546: name the project's own live lab, and for a deploy say EVERY missing piece at once (the
        # model spent two calls finding lab_id, then params.folder)
        # review: named only for actions that cannot harm it — a `destroy` told "live on lab_x" would take
        # production and its data down on the obvious retry
        live = _project_live_lab(context) if action in _LIVE_HINT_ACTIONS else ""
        msg = (f"`{action}` needs lab_id (like lab_3f2a9c01) — "
               + (f"this project is live on {live} (its KEPT production lab)." if live
                  else "`lab list` shows yours."))
        if action == "deploy":
            p0, _e = _params_of({"params": params})
            more = [_e] if _e else _deploy_param_problems(context, p0 or {})
            if more:
                msg += " Also: " + "; ".join(more) + "."
        return ToolOutcome(f"LAB ERROR (bad_request): {msg}", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    member = str(member or "").strip()
    member_note = ""
    if action in _MEMBER_ACTIONS and not _MEMBER_RE.match(member):
        # req c9ea6238: name THIS lab's members (and the kept app's) instead of a generic `db`
        # only when member is MISSING: a malformed one never makes the agent call the host (r1 CRIT pin)
        det = await _lab_detail(context, origin, lab_id) if origin == "owner" and not member else None
        names = [str(m.get("name")) for m in (det or {}).get("members") or [] if isinstance(m, dict) and m.get("name")]
        app = (det or {}).get("app") if isinstance((det or {}).get("app"), dict) else {}
        # §4UU-4: a READ that names no member goes to the one obvious member — the kept app's, or the lab's only
        # one (`lab http` without member failed 6× in 5 owner turns on different days; the hint did not carry over)
        _default = _default_read_member(action, names, app)
        if _default and _MEMBER_RE.match(_default):
            member = _default
            member_note = (f"\n(member `{member}` was used — " + ("the kept app's member" if str(app.get("member") or "")
                                                                == member else "this lab's only member") + ")")
    if action in _MEMBER_ACTIONS and not _MEMBER_RE.match(member):
        hint = (f"{lab_id}'s members: {', '.join(names[:8])}" if names else "a member name like `db`")
        if app.get("member"):
            hint += f" (the kept app runs on `{app['member']}`)"
        return ToolOutcome(f"LAB ERROR (bad_request): `{action}` needs member — {hint}"
                           + ("." if names else " (`lab status` lists them)."), status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    if action in ("put", "get") and origin == "owner" and str(path or "").strip() \
            and not str(path).strip().startswith("/"):
        # req c9ea6238: a relative member path for a kept lab — say where the app's files are (two exec calls
        # went into finding /app)
        det = await _lab_detail(context, origin, lab_id)
        app = (det or {}).get("app") if isinstance((det or {}).get("app"), dict) else {}
        if app and str(app.get("member") or "") == member:
            wd = "/" + str(app.get("workdir") or "/app").strip("/")
            rel = str(path).strip()
            while rel.startswith("./"):
                rel = rel[2:]
            sub = str(app.get("subdir") or "").strip().strip("/")
            if sub and rel.startswith(sub + "/"):
                rel = rel[len(sub) + 1:]          # review: deploy ships folder/<subdir> INTO the workdir
            # review: translate only a plain relative path; ~, .., drive letters and backslashes get no guess
            plain = rel and rel not in (".",) and not rel.startswith(("~", "..")) and "\\" not in rel and ":" not in rel
            where = f"the kept app serves from {wd} on `{member}`"
            return ToolOutcome(f"LAB ERROR (bad_request): path must be absolute (a path on the member) — {where}"
                               + (f", so {rel} is {wd.rstrip('/')}/{rel}." if plain else ".")
                               # §4XL U1: the refusal taught the hand-copy route only (five single-file puts and
                               # a copy into /data on 12-04, with no deploy since 11-14)
                               + " To publish a whole new version use `lab deploy` (params.folder) instead of "
                                 "putting files one by one; nothing needs copying into /data.",
                               status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
    if origin == "autopilot":
        # §4SX D4 review r2 #1: unattended work (a leaf runs model output over build input) touches only labs of
        # ITS OWN owner — the host gets no owner, so it cannot tell
        if action == "list" and _truthy(all_owners):
            return ToolOutcome("LAB ERROR (not_allowed): unattended work lists only its own labs (no all_owners).",
                               status=OutcomeStatus.REJECTED, reason_code="lab_not_allowed", world_changed=False)
        if not owner and action in ("create", "list"):
            # review r3 #2: no owner means no filter on the host — unattended work with no project sees/makes nothing
            return ToolOutcome("LAB ERROR (not_allowed): unattended work with no project uses no lab. The state of the "
                               "owner's kept apps: `run status`.",
                               status=OutcomeStatus.REJECTED, reason_code="lab_not_allowed", world_changed=False)
        if action in KEPT_ACTIONS:                 # production: refused before any host call
            return ToolOutcome(f"LAB ERROR (not_allowed): {_kept_refusal(origin, context)}.",
                               status=OutcomeStatus.REJECTED, reason_code="lab_not_allowed", world_changed=False)
        if action not in ("templates", "create", "list"):
            why = await _autopilot_owner_refusal(context, lab_id, owner, action)
            if why:
                return ToolOutcome(f"LAB ERROR (not_allowed): {why}", status=OutcomeStatus.REJECTED,
                                   reason_code="lab_not_allowed", world_changed=False)
    if origin == "probe" and action == "list" and (_truthy(all_owners) or not owner):
        # review 11-05 r12 F4 / r13 R1: no owner filter on the host = every owner's labs — a probe lists only its own
        return ToolOutcome("LAB ERROR (not_allowed): a probe lists only its own labs (no all_owners; with no project "
                           "and no conversation it lists none — the labs it made are named in its create results).",
                           status=OutcomeStatus.REJECTED, reason_code="lab_not_allowed", world_changed=False)
    if origin == "probe" and action not in ("templates", "create", "list") and (
            action not in KEPT_ACTIONS or (lab_id and not _kept_refusal(origin, context))):
        # (a kept action outside a probe project is refused by the action itself, before any host call)
        # review 11-05 m6: the "own labs only" rule covered destroy (and the kept actions: probe projects only,
        # refused before any call) — every other action on a lab (exec, put, get, member kill/isolate, extend…)
        # is held to it too
        why = await _autopilot_owner_refusal(context, lab_id, owner, action, who="probe")
        if why:
            return ToolOutcome(f"LAB ERROR (not_allowed): {why}", status=OutcomeStatus.REJECTED,
                               reason_code="lab_not_allowed", world_changed=False)
    try:
        out = await _dispatch(context, action, origin, owner, lab_id=lab_id, template=template, params=params,
                              label=label, purpose=purpose, member=member, cmd=cmd, timeout_s=timeout_s,
                              workdir=workdir, stdin=stdin, path=path, sandbox_path=sandbox_path, op=op,
                              port=port, method=method, tail=tail, ttl_idle_s=ttl_idle_s,
                              all_owners=_truthy(all_owners))
    except LabsUnreachable as e:
        out = _unreachable(context, str(e))
    except LabsNoAnswer as e:
        out = _no_answer(context, action, str(e))
    except _NoTurnTime:                          # review r2 #9: never a raw crash
        out = ToolOutcome(f"LAB ERROR (no_time): `lab {action}` can take minutes and this turn has too little time "
                          "left — nothing was sent; do it in a new turn.", status=OutcomeStatus.REJECTED,
                          reason_code="lab_no_time", world_changed=False)
    if origin == "autopilot":
        _note_lab_wait(out, action)
        out = _lab_wait_steer(out, action)
    out = _gone_is_the_answer(context, out, action, lab_id, owner or origin)   # the name a destroy is recorded under
    if member_note and isinstance(out, str) and not str(out).lstrip().startswith("LAB ERROR"):
        # appended, never prepended: the head of a lab result is what the failure / no-answer readers match
        from .outcome import with_text as _with_text
        out = _with_text(out, str(out) + member_note)
    if _ignored and isinstance(out, ToolOutcome):
        from .outcome import with_text as _with_text
        out = _with_text(out, str(out) + _ignored)
    return out


async def _autopilot_owner_refusal(context, lab_id: str, owner: str, action: str = "", who: str = "autopilot") -> str:
    """'' when the lab is the caller's own (its host detail, or — gone from the host — its inventory row).
    ``who``="autopilot": a KEPT (production) lab is refused for everything but `status` even when it is the
    project's own (review 11-05 m5: exec/put/get/logs/http on production reached the host, and get/logs/http were
    guarded on neither side). ``who``="probe": the probe tier touches only labs it made (review 11-05 m6)."""
    reads_status = who == "autopilot" and action == "status"
    if not owner and who == "autopilot" and not reads_status:
        return "unattended work with no project touches no lab"
    try:
        st, d = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=who)
    except (LabsUnreachable, LabsNoAnswer) as e:
        # fail CLOSED (review 11-05 r12 F1: "" let the action go — a host that timed out once answers the next call,
        # and an autopilot destroy / a get on production then went through unchecked)
        return (f"the labs host did not answer the ownership check of {lab_id} ({e}) — nothing was sent; "
                "try again")
    if who == "probe" and st == 200 and isinstance(d, dict) and str(d.get("origin") or "") != "probe":
        # r13 R2: a probe that switched into an OWNER's project has that project's owner key — the key alone made
        # the owner's labs "its own" (destroy, exec, get from kept). A probe's lab is one the host says a probe made
        return f"{lab_id} was not made by a probe — a probe touches only labs it made."
    if (reads_status and st == 200 and isinstance(d, dict) and str(d.get("lifetime") or "") == "kept"
            and _kept_app_of_owner(context, str(d.get("owner") or ""))):
        return ""                  # §5BK: "every morning, is my shop up?" — the STATE of the owner's apps, read only
    if not owner and who == "autopilot":
        return "unattended work with no project reads only the state of the owner's kept apps"
    if not owner:
        # a probe with no project and no conversation (probes carry no conversation key): the labs it made have no
        # owner and origin probe on the host — those, and only those (review 11-05 r12 F7)
        if (st == 200 and isinstance(d, dict) and not str(d.get("owner") or "")
                and str(d.get("origin") or "") == "probe"):
            return ""
        if st == 404:
            return ""                              # unknown: the action's own 404 answers
        return f"{lab_id} is not a lab this probe made — a probe touches only labs it made."
    if st not in (200, 404):
        # review 11-05 m9: not an ownership answer — say what happened, never "belongs to someone else"
        return f"the labs host answered HTTP {st} to the ownership check of {lab_id} — nothing was sent; try again"
    theirs = str(d.get("owner") or "") if st == 200 and isinstance(d, dict) else ""
    if (who == "autopilot" and st == 200 and isinstance(d, dict) and str(d.get("lifetime") or "") == "kept"
            and kept_touch_refusal("autopilot", action)):
        return f"{lab_id} is KEPT (production) — {kept_touch_refusal('autopilot', action)}."
    if st == 404:
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        row = inv.get(lab_id) if inv is not None else None
        theirs = str((row or {}).get("owner") or "")
        if who == "probe" and row and str(row.get("origin") or "") != "probe":
            return f"{lab_id} was not made by a probe — a probe touches only labs it made."
        if not theirs:
            return ""                              # unknown everywhere: the action's own 404 answers
        if (action == "destroy" and row.get("destroyed_at")
                and not str(row.get("destroyed_by") or "").startswith("host_changed")):
            # §4XM-d (seen live): a `destroy` of a lab the host no longer has and this agent's record says was
            # destroyed — the project's own delete had just removed it, and "belongs to …" booked the turn
            # "refused". Nothing is left to protect or to act on: the destroy answers "already gone", naming
            # no one. Every other action, a row still open (leftovers too), and a host_changed close keep the wall
            return ""
    if theirs != owner:
        if who == "probe":
            return f"{lab_id} belongs to {theirs or 'someone else'} — a probe touches only labs it made."
        return (f"{lab_id} belongs to {theirs or 'someone else'} — unattended work uses only its own "
                f"project's labs ({owner})" + ("." if reads_status else "; create one."))
    return ""


def _kept_app_of_owner(context, lab_owner: str) -> bool:
    """Is ``lab_owner`` a project of THIS agent (the labs host is shared), and the request not a member's?"""
    from ..utils.logging import requester_is_member
    from .runs import _is_own_project
    return not requester_is_member() and _is_own_project(context, lab_owner)


#: what unattended work may ask of a KEPT (production) machine: its status, nothing else
AUTOPILOT_KEPT_READS = frozenset({"status", "url"})


def kept_touch_refusal(origin: str, action: str) -> str:
    """§4UD F12 — the ONE answer to "may this caller do ``action`` on a kept (production) machine or its app?",
    asked by `lab <action>` and by `run <action>` of an `app` run ('' = yes). Unattended work reads a kept app's
    STATUS only (docs/features/labs.html: "Autopilot … read status only"): where it runs, its state, its address.
    Its logs, files and pages are content of a production machine, and commands and changes are the owner's.
    `lab logs` refused them while `run logs` of the same app answered. The owner is never refused here; a probe's
    limits (its own probe labs) are `_kept_refusal`'s and the host's."""
    if origin != "autopilot" or action in AUTOPILOT_KEPT_READS:
        return ""
    return ("unattended work reads a production machine's status only (`lab status`, `run status`/`run url`): it "
            "never runs commands on it, reads its logs, files or pages, or changes it; use a disposable lab of "
            "the project")


#: §4XL L2: what an unattended build is told when the labs host cannot make its lab right now
LAB_WAIT_STEER = ("\nThis is the labs host, not your task: do NOT close the task as FAILED and do not work around "
                  "it. Stop here and leave the task open — it goes back to the queue and starts again by itself "
                  "when the labs host has room.")


def _gone_is_the_answer(context, out, action: str, lab_id, caller: str = ""):
    """§4XM-d: `lab status` / `lab destroy` on a lab this agent's own record says WAS DESTROYED is answered, not
    failed. Seen live: a turn that created, used and destroyed a lab, then asked its status to confirm it was
    gone, was booked "failed"; a `lab destroy` sent beside the project delete that had already removed the lab
    booked a successful turn "refused". Decided from the inventory ROW, never from the reply's wording:
      · the host said unknown_lab AND the row is closed (`destroyed_at`), and not by a `host_changed` close
        (that lab may still run on the host that made it). A closed row has nothing left on the host: a row is
        closed only after the host answered 200 with no leftovers, or unknown_lab (a `leftovers` text on a
        closed row is the stale note of leftovers since cleared — `mark_leftovers` writes open rows only);
      · `destroy`: whoever closed it, nothing is left to destroy — the answer names no one;
      · `status`: only when it was destroyed under the CALLER's own name (its owner key; its origin if it has
        none). A lab that expired, was evicted, or that another owner removed is one the caller expected to
        find: that stays the error it was.
    A row still open (the host reaped the lab unseen), an id with no row, and every other action stay errors."""
    try:
        if action not in ("status", "destroy") or str(getattr(out, "reason_code", "") or "") != "lab_unknown_lab":
            return out
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        row = inv.get(lab_id) if inv is not None and lab_id else None
        if not row or not row.get("destroyed_at"):
            return out
        by = str(row.get("destroyed_by") or "")
        if by.startswith("host_changed"):
            return out
        at = time.strftime("%Y-%m-%d %H:%M", time.localtime(row["destroyed_at"]))
        if action == "destroy":
            text = (f"{lab_id} is GONE — nothing to destroy: the labs host has no such lab, and its record "
                    f"here was closed {at}.")
        elif by and by == str(caller or ""):
            text = f"{lab_id} is GONE — it no longer exists: it was destroyed {at} by {by}."
        else:
            return out
        return ToolOutcome(text, status=OutcomeStatus.OK, world_changed=False)
    except Exception:  # noqa: BLE001
        logger.debug("gone-lab answer skipped", exc_info=True)
    return out


def _lab_wait_steer(out, action: str):
    """§4XL L2: a refused `lab create` whose code is a lab wait (`lab_waits.REASON_TO_WAIT`) says so to the build,
    appended (the head of a lab result is what the failure readers match). The turn that then ends with its task
    open is put back with a hold (`project_turns._lab_wait`); FAILED is never retried unattended."""
    try:
        from ..core.lab_waits import BUILD_KEY, REASON_TO_WAIT
        if (action == "create" and BUILD_KEY.get()
                and str(getattr(out, "reason_code", "") or "") in REASON_TO_WAIT):
            from .outcome import with_text as _with_text
            return _with_text(out, str(out) + LAB_WAIT_STEER)
    except Exception:  # noqa: BLE001
        logger.debug("lab wait steer skipped", exc_info=True)
    return out


def _note_lab_wait(out, action: str) -> None:
    """§4SX D4: tell ``core.lab_waits`` what a build's lab call got (keyed by the build running in this context)."""
    try:
        from ..core.lab_waits import BUILD_KEY, note_outcome
        note_outcome(BUILD_KEY.get(), str(getattr(out, "reason_code", "") or ""),
                     # a PARTIAL create MADE the lab too (still starting, or a member not ready yet: §4UD F-A)
                     getattr(out, "status", None) in ((OutcomeStatus.OK, OutcomeStatus.PARTIAL) if action == "create"
                                                      else (OutcomeStatus.OK,)), action=action,
                     needed_mb=int(getattr(out, "needed_mb", 0) or 0))
    except Exception:  # noqa: BLE001
        logger.debug("lab wait note skipped", exc_info=True)


#: an autopilot leaf's lab idles out after this (unless the leaf asked otherwise) — review r4 #3; r5 #6: longer
#: than a leaf turn (core/coding_loop LEAF_TIMEOUT_S) so a long compile never loses the lab mid-turn
LEAF_LAB_IDLE_S = 7200
_LEAF_TAG_RE = re.compile(r"\s*#leaf-[0-9a-f]{10}$")


def _recipe_without_leaf(body):
    """review r5 #4: a leaf lab's recipe drops the leaf's tag and short idle TTL — a lab recreated from it is the
    owner's, not that leaf's."""
    try:
        cr = body.get("create") if isinstance(body, dict) else None
        if isinstance(cr, dict) and _LEAF_TAG_RE.search(str(cr.get("purpose") or "")):
            cr = dict(cr)
            cr["purpose"] = _LEAF_TAG_RE.sub("", str(cr.get("purpose") or ""))
            if cr.get("ttl_idle_s") == LEAF_LAB_IDLE_S:
                cr.pop("ttl_idle_s", None)
            return {**body, "create": cr}
    except Exception:  # noqa: BLE001
        pass
    return body


def leaf_tag(leaf_id: str) -> str:
    """The tag a leaf's lab carries in its host-side purpose ('' without a leaf)."""
    return f"#leaf-{hashlib.sha1(str(leaf_id).encode()).hexdigest()[:10]}" if leaf_id else ""


#: is the labs host in a "no answer to the leaf sweep" stretch? Set ONLY by `leaf_outage`, which the sweep calls
#: once per pass with what that whole pass got (r3 m3: it was reset only by an answered leaf-lab DELETE, so it could
#: stick on — and the next outage then logged nothing).
_LEAF_OUTAGE = {"on": False}


def leaf_outage(now_silent: bool, what: str = "", answered: bool = True) -> None:
    """One line when an outage starts, one when it ends. ``now_silent`` False = the pass got an answer from the labs
    host (any call), or had nothing to ask — ``answered`` False then: the flag is cleared WITHOUT saying "answers
    again" (nothing was asked, so nothing answered)."""
    if not now_silent and not answered:
        _LEAF_OUTAGE["on"] = False
        return
    if now_silent and not _LEAF_OUTAGE["on"]:
        _LEAF_OUTAGE["on"] = True
        pretty_log("Labs", f"labs host not answering — leaf lab(s) not destroyed yet ({what[:80]}); asked again by "
                           "the leaf sweep, this line is not repeated", level="WARNING", icon=Icons.WARN)
    elif not now_silent and _LEAF_OUTAGE["on"]:
        _LEAF_OUTAGE["on"] = False
        pretty_log("Labs", "labs host answers again — leaf labs are being cleaned up", icon=Icons.LAB_DESTROY)


async def destroy_leaf_labs(context, owner: str, leaf_id: str, report: Optional[Dict[str, int]] = None) -> List[str]:
    """§4SX D4: destroy the disposable labs THIS leaf (``leaf_id``, recorded on the inventory row at create) made
    and left up — never another leaf's or turn's (review r2 #5). Returns the ids destroyed. A host that does not
    answer leaves them to the host's idle TTL (said in the log)."""
    from ..memory.lab_inventory import inventory_for
    if not labs_configured(context) or not leaf_id:
        return []
    if config_refusal(context):
        return []          # a labs host the key rule refuses: nothing is sent (said once, in config_refusal)
    inv = inventory_for(context)
    rows = [r for r in (inv.rows(owner, live_only=True) if inv else [])
            if r.get("origin") == "autopilot" and str(r.get("leaf") or "") == str(leaf_id)]
    # review r4 #3: a create the host made but never answered has no inventory row — its host purpose has the tag
    # UNTRACKED means the inventory has NO row for the lab at all — live or closed, whatever its leaf tag (§4UD r3: a
    # lab whose tag was cleared because the owner uses it still carries the tag on the HOST; it was found again
    # here as "untracked" and destroyed after the owner's 30-minute grace)
    tag = leaf_tag(leaf_id)
    known = {str(r["lab_id"]) for r in (inv.rows(owner) if inv else [])}
    try:
        st, b = await _call(context, "GET", "/v1/labs", origin="autopilot", params={"owner": owner}, timeout=20)
        if report is not None:
            report["answered"] = report.get("answered", 0) + 1       # ANY answered call ends an outage (r3 m3)
        for x in ((b.get("labs") or []) if st == 200 and isinstance(b, dict) else []):
            if (isinstance(x, dict) and str(x.get("owner") or "") == owner and str(x.get("lab_id") or "") not in known
                    and str(x.get("origin") or "") == "autopilot"           # review r5 #3: never the owner's copy
                    and str(x.get("lifetime") or "disposable") != "kept"
                    and str(x.get("purpose") or "").endswith(tag)):
                rows.append({"lab_id": str(x["lab_id"]), "untracked": True})
    except (LabsUnreachable, LabsNoAnswer) as e:
        logger.info("leaf %s: labs host not listed (%s) — an untracked lab idles out on the host", leaf_id, e)
    gone: List[str] = []
    swept = report is not None                  # the periodic sweep: it says an outage once, for the whole pass
    report = report if report is not None else {}
    for r in rows:
        lid = r["lab_id"]
        try:
            st, body = await _call(context, "DELETE", f"/v1/labs/{lid}", origin="autopilot", timeout=60)
        except (LabsUnreachable, LabsNoAnswer) as e:
            # the row stays live and leaf-tagged: the leaf sweep asks again. Said ONCE per outage (§4UD r2: it
            # was a WARNING per lab per five-minute pass for as long as the host was down)
            report["no_answer"] = report.get("no_answer", 0) + 1
            report.setdefault("what", f"{lid}: {e}")
            if swept:
                logger.info("leaf lab %s not destroyed: no answer (%s)", lid, e)
            else:                               # the leaf's own end: one event, said where it happened
                pretty_log("Labs", f"leaf lab {lid} NOT destroyed: no answer ({str(e)[:80]}) — asked again by the "
                                   "leaf sweep", level="WARNING", icon=Icons.WARN)
            continue
        report["answered"] = report.get("answered", 0) + 1
        left = body.get("leftovers") if isinstance(body, dict) else None
        if r.get("untracked"):
            if st in (200, 204) or left or (st == 404 and isinstance(body, dict)
                                            and body.get("error") == "unknown_lab"):     # review r6: already gone
                gone.append(lid)
            else:                                 # review r5 #5
                logger.warning("leaf lab %s (untracked) not destroyed: %s %s", lid, st, str(body)[:200])
            continue
        if left:                                  # §4SX D2 r5: the row stays live, the leftovers named
            inv.mark_leftovers(lid, ", ".join(map(str, left)))
            logger.warning("leaf lab %s destroyed with leftovers: %s", lid, left)
        elif st in (200, 204) or (st == 404 and isinstance(body, dict) and body.get("error") == "unknown_lab"):
            if st == 404 and await lab_on_other_host(context, lid):
                # review 11-05 r12 F3: made on ANOTHER labs host — not listed is not gone (the M2/M3 rule); the row
                # stays live for project teardown, and the boot reaper does not replay it as destroyed
                logger.warning("leaf lab %s was made on another labs host — not marked destroyed", lid)
                continue
            inv.record_destroy(lid, by="leaf_end")
            gone.append(lid)
        elif isinstance(body, dict) and body.get("error") in ("owner_active", "owner_only"):
            # §4UD r2/r3 — TERMINAL: the owner is using this lab (`owner_active`) or KEPT it (`owner_only` — the
            # error code, not any 403), so it is the owner's now. The leaf tag goes (no leaf
            # sweep and no boot pass asks again); the row stays live for `lab list` and the project's teardown, and
            # the host's idle TTL ends the lab, each use moving it. (Retrying destroyed it 30 min after the owner's
            # last call.)
            inv.clear_leaf(lid)
            pretty_log("Labs", f"leaf lab {lid} is in use or kept by the owner — it is the owner's now: not destroyed, not "
                               "asked again (the labs host's idle TTL ends it)", icon=Icons.LAB_CREATE)
        else:
            # §4UD F1: any other refusal (busy, …) is said to the operator and NOT forgotten — the row stays live
            # and leaf-tagged, and the periodic pass (core/leaf_reaper.sweep_ended_leaves) asks again
            _code = str(body.get("error") or st) if isinstance(body, dict) else str(st)
            pretty_log("Labs", f"leaf lab {lid} NOT destroyed: the labs host refused ({_code}) — retried by the "
                               "leaf sweep", level="WARNING", icon=Icons.WARN)
    if gone:
        pretty_log("Labs", f"leaf ended: destroyed its lab(s) {', '.join(gone)}", icon=Icons.LAB_DESTROY)
    return gone


async def _end_app_runs(context, lab_owner: str, origin: str) -> None:
    """A kept lab went: its `app` runs are re-probed (a version left elsewhere keeps the row; none → `lost`)."""
    try:
        from ..memory.run_registry import registry_for
        from .runs import _probed
        reg = registry_for(context)
        for row in (reg.rows(lab_owner, live_only=True) if reg is not None and lab_owner else []):
            if row["backend"] == "labs_app":
                await _probed(context, reg, row, origin)
    except Exception:  # noqa: BLE001
        logger.warning("app runs not re-probed after a kept lab destroy", exc_info=True)


#: the actions whose missing-lab_id error may name the project's live (KEPT) lab: deploying to it or reading it.
#: Never destroy/extend/exec/member/keep/restore — the hint must not invite a change to production.
_LIVE_HINT_ACTIONS = frozenset({"deploy", "status", "logs", "backups"})

#: keys a model invents for a per-file deploy (req 6043a546: params.files) — deploy has no file list
_DEPLOY_FILE_LIST_KEYS = ("files", "paths", "file")


def _project_live_lab(context) -> str:
    """The lab the current project went live on (``ProjectStore.live_info``), or "" — named in an error that lacks
    lab_id so the fix is one call, not a `lab list` round trip."""
    try:
        pid = getattr(context, "current_project_id", None)
        store = getattr(context, "project_store", None)
        info = store.live_info(pid) if isinstance(pid, str) and pid and store is not None else None
        lid = str((info or {}).get("lab_id") or "")
        if not _LAB_ID_RE.match(lid):
            return ""
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        row = inv.get(lid) if inv else None
        return "" if row and row.get("destroyed_at") else lid   # review: metadata.live outlives a torn-down lab
    except Exception:  # noqa: BLE001 — a hint only; a store without live_info names none
        return ""


def _deploy_param_problems(context, p: Dict[str, Any]) -> List[str]:
    """What is wrong with a deploy's params, one sentence each (req 6043a546)."""
    out = []
    pid = getattr(context, "current_project_id", None)
    if not str(p.get("folder") or "").strip() and not (isinstance(pid, str) and pid):
        # §4XO (step 3): inside a project a deploy without params.folder ships the project's own folder
        out.append("deploy needs params.folder — the workspace folder holding the app")
    keys = [k for k in _DEPLOY_FILE_LIST_KEYS if k in p]
    if keys:
        out.append(f"params.{keys[0]} is not a deploy option — deploy ships the whole folder, there is no file list "
                   "(params.subdir ships one subfolder such as dist)")
    return out


def _params_of(a) -> Tuple[Optional[Dict[str, Any]], str]:
    p = a.get("params")
    if isinstance(p, str):
        try:
            p = json.loads(p) if p.strip() else {}
        except ValueError:
            return None, "params must be a JSON object"
    if p is None:
        p = {}
    if not isinstance(p, dict):
        return None, "params must be an object"
    return p, ""


#: the host's secret-name rule (ghost_labs.kept.SECRET_NAME_RE)
_SECRET_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def _kept_refusal(origin: str, context=None) -> str:
    """§4SX D3: kept machines are production — autopilot/unattended work never touches them (the host refuses too).
    A probe only inside a project a probe created (code r1 #1: in the owner's project it could stage a version in
    the owner's lineage)."""
    if origin == "owner":
        return ""
    if origin == "probe":
        return "" if _probe_project(context) else ("a probe uses kept machines only in a project a probe created "
                                                   "(probe_created)")
    return "kept machines (production) are the owner's — not available to unattended work"


def _probe_project(context) -> bool:
    try:
        pid = getattr(context, "current_project_id", None)
        if not (isinstance(pid, str) and pid):
            return False
        store = getattr(context, "project_store", None)
        proj = store.get_project(pid) if store is not None else None
        return bool(((proj or {}).get("metadata") or {}).get("probe_created"))
    except Exception:  # noqa: BLE001
        return False


def _read_inside(context, path: Path, max_bytes: int) -> bytes:
    """The bytes of a workspace file, opened component by component from the workspace root with O_NOFOLLOW
    (review 11-05 CRIT: a check-then-`read_bytes` followed a link swapped in between). OSError/ValueError when any
    component is a link or the file is not a regular file."""
    from .file_system import read_bytes_nofollow_fd
    root = Path(context.sandbox_dir).resolve()
    dfd = _open_inside(root, path.parent)
    try:
        return read_bytes_nofollow_fd(path.name, dir_fd=dfd, max_bytes=max_bytes)
    finally:
        os.close(dfd)


def _open_inside(base: Path, root: Path) -> int:
    """An fd on ``root`` opened component by component from ``base`` with O_NOFOLLOW|O_DIRECTORY (code r1 #4: a
    parent swapped for a symlink after the path was resolved cannot redirect the walk outside the workspace)."""
    rel = root.relative_to(base)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(base), flags)
    try:
        for part in rel.parts:
            nfd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = nfd
    except BaseException:
        os.close(fd)
        raise
    return fd


class _DeployFilter:
    """§4UL: what a deploy leaves out. ``.deployignore`` (at the deployed folder's top) is gitignore-like: one glob
    per line, ``#`` comments, a trailing ``/`` = folders only, a leading ``/`` = the top only, ``!`` re-includes
    (also a dotfile). The last matching line wins; DEPLOY_EXCLUDE and ``.env*`` never go, whatever it says."""

    def __init__(self, dotfiles: bool = False, ignore_text: str = ""):
        self.dotfiles = dotfiles
        self.rules: List[Tuple[bool, bool, bool, str]] = []      # (negate, dir_only, anchored, glob)
        self.left_out: List[str] = []
        #: round 3: credential files/folders the walk dropped (never shipped) — named to the model, which may have
        #: meant to serve one (a public certificate) and can `put` it
        self.secret_out: List[str] = []
        self.load(ignore_text)

    def load(self, ignore_text: str) -> None:
        self.rules = []
        for ln in (ignore_text or "").splitlines()[:500]:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            neg = ln.startswith("!")
            ln = ln[1:] if neg else ln
            dir_only = ln.endswith("/")
            # re-review: anchored is read from the line AS WRITTEN — `/build/` is the top folder only, `build/` any
            # folder named build (stripping the slashes first made `/build/` match app/build too)
            body = ln.rstrip("/")
            anchored = body.startswith("/") or "/" in body
            ln = body.strip("/")
            if ln:
                self.rules.append((neg, dir_only, anchored, ln))

    def skip(self, rel: str, name: str, is_dir: bool) -> bool:
        import fnmatch
        top = "/" not in rel
        out = False
        if name in DEPLOY_LITTER or (top and name == DEPLOYIGNORE):
            out = True
        elif top and not is_dir and any(fnmatch.fnmatchcase(name, g) for g in DEPLOY_ARTEFACTS_TOP):
            out = True
        elif name.startswith(".") and not self.dotfiles and name not in DEPLOY_DOT_ALLOWED:
            out = True
        for neg, dir_only, anchored, g in self.rules:
            if dir_only and not is_dir:
                continue
            hit = _glob_path(rel, g) if anchored else fnmatch.fnmatchcase(name, g)
            if hit:
                out = not neg
        if out:
            self.left_out.append(rel + ("/" if is_dir else ""))
        return out


def _glob_path(rel: str, g: str) -> bool:
    """An anchored .deployignore glob, gitignore-like: `*`, `?` and `[..]` never cross a `/` (fnmatch's do: `/docs/*.md`
    left out docs/sub/x.md too — §4UL review); `**` spans any number of folders."""
    import fnmatch
    rp, gp = rel.split("/"), g.split("/")        # walk paths are POSIX (os.path.join on macOS/Linux)

    def m(i: int, j: int) -> bool:
        if j == len(gp):
            return i == len(rp)
        if gp[j] == "**":
            return any(m(k, j + 1) for k in range(i, len(rp) + 1))
        return i < len(rp) and fnmatch.fnmatchcase(rp[i], gp[j]) and m(i + 1, j + 1)
    return m(0, 0)


def _read_deployignore(root: Path, top: Optional[int]) -> str:
    """The folder's own .deployignore (never through a symlink; at most 64 KB)."""
    try:
        if top is not None:
            fd = os.open(DEPLOYIGNORE, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
                         dir_fd=top)
        else:
            fd = os.open(str(Path(root) / DEPLOYIGNORE),
                         os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return ""
    try:
        import stat as _stat
        from .file_system import _block_if_regular
        if not _stat.S_ISREG(_block_if_regular(fd).st_mode):     # a FIFO stays non-blocking and is refused
            return ""
        with os.fdopen(os.dup(fd), "rb") as fh:
            return fh.read(65536).decode("utf-8", "replace")
    except OSError:
        return ""
    finally:
        os.close(fd)


def tar_folder(root: Path, base: Optional[Path] = None, max_entries: Optional[int] = None,
               with_dirs: bool = False, deploy: Optional["_DeployFilter"] = None) -> Tuple[bytes, List[str], str]:
    """(tar.gz bytes, skipped, error) of a workspace folder for `lab deploy` (§4SX D3 r1 M9). Walks with dir fds and
    never follows a symlink (the workspace is writable by sandboxed code: a link swapped in mid-walk cannot make the
    agent read a host file); symlinks, devices and fifos are skipped and listed; DEPLOY_EXCLUDE and `.env*` never go.
    ``base`` (the workspace root): the folder is opened from it component by component (code r1 #4).
    ``deploy``: a deploy's filter (§4UL) — it reads the folder's .deployignore and lists what it left out."""
    import io
    buf = io.BytesIO()
    skipped: List[str] = []
    total = 0
    top = _open_inside(Path(base), Path(root)) if base is not None else None
    try:
        if deploy is not None:
            deploy.load(_read_deployignore(root, top))
        return _tar_walk(buf, skipped, total, root, top, max_entries, with_dirs, deploy)
    finally:
        if top is not None:
            os.close(top)


def _tar_walk(buf, skipped, total, root, top, max_entries: Optional[int] = None,
              with_dirs: bool = False, deploy: Optional[_DeployFilter] = None) -> Tuple[bytes, List[str], str]:
    import io
    import stat as _stat
    from .file_system import _block_if_regular
    import tarfile
    from ..utils.host_paths import walk_fd                       # §4XC r2 D: never os.fwalk (plain-open subfolders)
    walk = (walk_fd(".", top) if top is not None else walk_fd(str(root), None))
    start = "." if top is not None else str(root)
    n_files = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for dirpath, dirnames, filenames, dfd in walk:
            rel_dir = os.path.relpath(dirpath, start)
            keep_dirs = []
            for d in dirnames:
                if d in DEPLOY_EXCLUDE:
                    continue
                if _secret_path(os.path.normpath(os.path.join(rel_dir, d)), d):
                    if deploy is not None:
                        deploy.secret_out.append(os.path.normpath(os.path.join(rel_dir, d)) + "/")
                    continue
                if deploy is not None and deploy.skip(os.path.normpath(os.path.join(rel_dir, d)), d, True):
                    continue
                try:
                    st = os.stat(d, dir_fd=dfd, follow_symlinks=False)
                except OSError:
                    skipped.append(os.path.normpath(os.path.join(rel_dir, d)))   # gone mid-walk
                    continue
                if not _stat.S_ISDIR(st.st_mode):
                    skipped.append(os.path.normpath(os.path.join(rel_dir, d)))   # a symlinked dir
                    continue
                keep_dirs.append(d)
                if with_dirs:
                    # a folder `put` carries the folders themselves too, so an EMPTY one arrives (a deploy archive
                    # does not: its layout is the host's)
                    di = tarfile.TarInfo(os.path.normpath(os.path.join(rel_dir, d)))
                    di.type, di.mode, di.mtime = tarfile.DIRTYPE, 0o755, int(st.st_mtime)
                    tar.addfile(di)
                    # a folder is an ENTRY to the host's limit too (part-2 r2 N4: 1995 files + 10 folders passed
                    # here and were refused there)
                    n_files += 1
                    if max_entries is not None and n_files > max_entries:
                        return b"", skipped, f"the folder has more than {max_entries} files and folders"
            dirnames[:] = keep_dirs
            for f in filenames:
                rel = os.path.normpath(os.path.join(rel_dir, f))
                if f in DEPLOY_EXCLUDE:
                    continue
                if _secret_path(rel, f):
                    if deploy is not None:
                        deploy.secret_out.append(rel)
                    continue
                if deploy is not None and deploy.skip(rel, f, False):
                    continue
                try:
                    # O_NONBLOCK: a file swapped for a FIFO cannot hang the open (code r1 #5); fstat decides
                    fd = os.open(f, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
                                 dir_fd=dfd)
                except OSError:
                    skipped.append(rel)
                    continue
                try:
                    st = os.fstat(fd)
                    if not _stat.S_ISREG(st.st_mode):
                        skipped.append(rel)
                        continue
                    # §4SD (review r16): O_NONBLOCK was for the open only — a buffered read on the virtiofs mount that
                    # hits EAGAIN returns a SHORT file (a truncated deploy reported as success) or None
                    _block_if_regular(fd, st)
                    with os.fdopen(os.dup(fd), "rb") as fh:
                        data = fh.read(DEPLOY_MAX_BYTES + 1)
                except OSError:
                    skipped.append(rel)
                    continue
                finally:
                    os.close(fd)
                total += len(data)
                if total > DEPLOY_MAX_BYTES:
                    return b"", skipped, f"the folder is over {DEPLOY_MAX_BYTES // (1024 * 1024)} MB"
                n_files += 1
                if max_entries is not None and n_files > max_entries:
                    return b"", skipped, (f"the folder has more than {max_entries} "
                                          + ("files and folders" if with_dirs else "files"))
                ti = tarfile.TarInfo(rel)
                # §4UL review MAJOR 3: modes normalised — readable by everyone (a 0600 file from the workspace
                # answered 403 from the site's nginx); executable stays executable
                ti.size, ti.mode, ti.mtime = len(data), (0o755 if st.st_mode & 0o111 else 0o644), int(st.st_mtime)
                tar.addfile(ti, io.BytesIO(data))
    out = buf.getvalue()
    if len(out) > DEPLOY_MAX_BYTES:
        return b"", skipped, f"the archive is over {DEPLOY_MAX_BYTES // (1024 * 1024)} MB"
    return out, skipped, ""


def _long_timeout() -> Optional[float]:
    """deploy/keep/restore/backup install, copy and probe for minutes: the turn's time left less 15 s, at most 900 s;
    None when less than 60 s would be left (code r1 #11: the call must not outlive the turn)."""
    left = _time_left_s()
    if left is None:
        return 600.0
    t = min(900.0, left - 15.0)
    return t if t >= 60.0 else None


class _NoTurnTime(Exception):
    pass


async def _long_call(context, method: str, path: str, origin: str, json_body=None):
    """One long kept call, bounded IN TOTAL (httpx's timeout is per phase). A total timeout is a no-answer."""
    t = _long_timeout()
    if t is None:
        raise _NoTurnTime()
    try:
        return await asyncio.wait_for(_call(context, method, path, origin=origin, json_body=json_body, timeout=t),
                                      t + 10.0)
    except asyncio.TimeoutError as e:
        raise LabsNoAnswer(f"no answer within {t + 10:.0f} s") from e


def _app_view(a: Dict[str, Any]) -> str:
    a = a if isinstance(a, dict) else {}
    bits = [f"app {a.get('name')} {a.get('state')}"]
    if a.get("url"):
        bits.append(str(a["url"]))
    elif a.get("address"):
        # §4UL: a database (TCP health) is published as raw TCP — a host:port for psql & co, not a web URL
        bits.append(f"TCP {a['address']} (not a web URL: {tcp_example(a['address'])})")
    if a.get("lan_url"):
        bits.append(f"on the home network: {a['lan_url']}")
    if a.get("last_error") and a.get("state") != "up":
        bits.append(f"last error: {str(a['last_error'])[:200]}")
    if a.get("held"):
        # §4UL round 6: why it is held lives in its own field (last_error may be any later note)
        hr = str(a.get("hold_reason") or "")
        # round 7: the LAST 400 characters — a hold reason grows by appending, the newest failure is at the end
        bits.append("HELD" + (f": {'…' + hr[-400:] if len(hr) > 400 else hr}" if hr else "")
                    + (f" (restore incomplete: {', '.join(map(str, a['restore_incomplete']))} — restore a good "
                       "backup, or `app start` with params.reinit: true)" if a.get("restore_incomplete")
                       else " (check /data, then `app start`)"))
    return " — ".join(bits)


def _app_status_line(a: Dict[str, Any]) -> str:
    """The app line of a KEPT lab's `lab status` (§4UD F8: the status showed nothing of the app, and every
    no-answer hint after keep/deploy sends the model there). The lab's own detail only: whether THIS version
    serves (its data is mounted) and where the app listens. A lab kept before §4XL as a second, STAGED version
    can no longer be switched in: it is said so."""
    bits = [_app_view(a),
            "this version SERVES (the data is mounted here)" if a.get("mounted")
            else "this version is STAGED — not serving, no data mounted; a second version can no longer be "
                 "switched in: `lab deploy` to the lab that serves, and `lab destroy` this one"]
    if a.get("member") or a.get("port"):
        bits.append(f"member {a.get('member')} port {a.get('port')}")
    if a.get("restarts"):
        bits.append(f"{a['restarts']} restart(s)")
    if a.get("name"):
        bits.append(f"`run status name={a['name']}` shows the version that serves now")
    return "; ".join(bits)


#: §4UU-4: member actions that only READ — a missing member may default to the obvious one
_DEFAULTABLE_MEMBER_ACTIONS = frozenset({"http", "screenshot", "logs"})


def _default_read_member(action: str, names: list, app: dict) -> str:
    """The member a READ action without one goes to: the kept app's member when the lab has a kept app (and that
    member exists), else the lab's ONLY member; "" otherwise — never a guess among several, never for an action
    that changes anything (exec / put / get / member ops name their member)."""
    if action not in _DEFAULTABLE_MEMBER_ACTIONS:
        return ""
    names = [str(n) for n in (names or []) if n]
    app_member = str((app or {}).get("member") or "")
    if app_member and app_member in names:
        return app_member
    return names[0] if len(names) == 1 else ""


async def _lab_detail(context, origin: str, lab_id: str) -> Optional[Dict[str, Any]]:
    """The host's view of one lab (members, kept app) for an error hint, or None. Never raises; short timeout."""
    if not _LAB_ID_RE.match(str(lab_id or "")):
        return None
    try:
        st, det = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin, timeout=10)
    except Exception:  # noqa: BLE001 — a hint only
        return None
    return det if st == 200 and isinstance(det, dict) else None


async def _default_port(context, origin: str, lab_id: str, member: str) -> int:
    """§4UI-labs: the port `http`/`screenshot` use when none is given — the kept app's port on its member, else
    the member's first published port, else 80 (a python-app lab's kept site answers on 8080; probing 80 first
    cost a refused call in the retest). Never raises (80)."""
    try:
        st, det = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin)
        if st != 200 or not isinstance(det, dict):
            return 80
        app = det.get("app") if isinstance(det.get("app"), dict) else {}
        if app.get("port") and str(app.get("member") or "") == str(member or ""):
            return int(app["port"])
        for m in det.get("members") or []:
            if isinstance(m, dict) and str(m.get("name") or "") == str(member or "") and m.get("ports"):
                p0 = m["ports"][0]
                return int(p0.get("container") if isinstance(p0, dict) else p0)
    except Exception:  # noqa: BLE001
        pass
    return 80


def _probe_view(p) -> str:
    if not isinstance(p, dict):
        return ""
    if p.get("ok") is True:
        return "probe OK"
    if p.get("ok") is None:
        return str(p.get("note") or "probe not run")
    return f"probe FAILED {str(p.get('why') or p.get('error') or p.get('detail') or '')[:200]}".rstrip()


async def _record_app_run(context, origin: str, det: Dict[str, Any]) -> str:
    """`lab keep` → ONE `app` run row per (lineage, app) (§4SX D3 r1 M7). Returns a note."""
    from ..memory.run_registry import registry_for
    a = det.get("app") if isinstance(det.get("app"), dict) else {}
    lab_owner = str(det.get("owner") or "")
    reg = registry_for(context)
    if reg is None or not a.get("name") or not lab_owner:
        return " (the run registry could not record it — `run` will not know this app)"
    ref = f"{a.get('lineage') or det.get('lineage')}/{a['name']}"
    have = reg.live_by_name(lab_owner, str(a["name"]))
    if have is not None and have["backend"] == "labs_app" and have["backend_ref"] == ref:
        return f" (the run {a['name']} now also covers this version)"
    rid = reg.add(name=str(a["name"]), place=str(det.get("lab_id")), lifetime="app", command=str(a.get("cmd") or ""),
                  port=a.get("port"), owner=lab_owner, origin=origin, backend="labs_app", backend_ref=ref)
    return (f" — `run status name={a['name']}` / `run stop|start|restart name={a['name']}` manage it" if rid
            else " (the run registry could not record it — `run` will not know this app)")


#: how long `keep` waits for what it started (live 12-17: the socket was there after 1.7 s; the host itself looks
#: at a starting app every 5 s)
KEEP_WAIT_MAX_S = 30.0


async def _wait_kept(context, origin: str, lab_id: str, det: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], bool]:
    """`keep` recreates every member and answers at once: a `psql` sent then found no socket. Waits for an app that is
    `starting`, and for the readiness command of each member that has one — the app's own member only while the app is
    `up` (an app with no code yet, or one that crashed, is shown as it is); any other member's always (python-pg's db).
    Bounded in total, each call included. Returns (the newest detail, what is still coming up, True = the lab is gone)."""
    from ..utils.aio import wait_for
    left = _time_left_s()
    t_end = time.monotonic() + (KEEP_WAIT_MAX_S if left is None else min(KEEP_WAIT_MAX_S, left - TURN_RESERVE_S))

    async def ask(method: str, path: str, cap: float, body=None) -> Tuple[int, Any]:
        t = min(cap, t_end - time.monotonic())
        if t <= 0:
            return 0, {}
        try:
            return await wait_for(_call(context, method, path, origin=origin, json_body=body, timeout=t), t)
        except (LabsUnreachable, LabsNoAnswer, asyncio.TimeoutError):
            return 0, {}

    passed: set = set()
    while True:
        app = det.get("app") if isinstance(det.get("app"), dict) else {}
        state, waiting = str(app.get("state") or ""), []
        if state == "starting":
            waiting.append(f"app {app.get('name')}")
        for m in det.get("members") or []:
            name, cmd = (str(m.get("name") or ""), str(m.get("ready_cmd") or "").strip()) if isinstance(m, dict) else ("", "")
            if not name or not cmd or name in passed or (name == str(app.get("member") or "") and state != "up"):
                continue
            st, r = await ask("POST", f"/v1/labs/{lab_id}/exec", 15.0, {"member": name, "cmd": cmd, "timeout_s": 10})
            if st == 200 and isinstance(r, dict) and r.get("exit_code") == 0:
                passed.add(name)
            else:
                waiting.append(f"member {name} (ready when `{cmd}` exits 0 there)")
        if not waiting or time.monotonic() + 1 >= t_end:
            return det, waiting, False
        await asyncio.sleep(1)
        st, d = await ask("GET", f"/v1/labs/{lab_id}", 10.0)
        if st == 404 and isinstance(d, dict) and d.get("error") == "unknown_lab":
            return det, waiting, True
        if st == 200 and isinstance(d, dict) and isinstance(d.get("app"), dict):
            det = d


def _secret_how(app: Any, name: str = "API_KEY") -> str:
    """How a secret gets its real value (§5BK: "the operator sets it" named no way)."""
    return (f"the owner sets a value in a terminal with the labs client: `lab secret {app or 'APP'} {name}` (it asks for "
            "the value and restarts the app)")


def _not_changed_by_keep(p: Dict[str, Any], app: Dict[str, Any], have: Dict[str, Any]) -> str:
    """What a REPEATED keep asked for and cannot change (§5BK: a new cron got "already KEPT with this config")."""
    new = [n for n in (p.get("secrets") or []) if n not in (have.get("secrets") or [])]
    out = [k for k in ("cron", "backup", "data") if k in p and p[k] != have.get(k)
           and not (k == "backup" and isinstance(have.get(k), dict) and p[k] == have[k].get("cmd"))
           and (p[k] or have.get(k))]
    if "lan" in p and _truthy(p["lan"]) != bool(have.get("lan")):
        out.append("lan")
    if app.get("member") and have.get("member") and app["member"] != have["member"]:
        out.append("app.member")
    text = (f" NOT changed: {', '.join(out)} — set only by the first keep of a lab; a new value needs a new lab, and "
            "destroying this one removes the app's data and address: tell the owner before that." if out else "")
    return text + (f" NOT added: secret {', '.join(map(str, new))} — {_secret_how(have.get('name'), new[0])}." if new else "")


async def _kept_action(context, action: str, origin: str, owner: str, a) -> ToolOutcome:
    why = _kept_refusal(origin, context)
    if why:
        return ToolOutcome(f"LAB ERROR (not_allowed): {why}.", status=OutcomeStatus.REJECTED,
                           reason_code="lab_not_allowed", world_changed=False)
    lab_id = a["lab_id"]
    p, err = _params_of(a)
    if err:
        return ToolOutcome(f"LAB ERROR (bad_request): {err}", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)

    def bad(msg):
        return ToolOutcome(f"LAB ERROR (bad_request): {msg}", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)

    def no_answer(what, e):
        return ToolOutcome(f"LAB ERROR (no_answer): the labs host did not answer the {what} ({e}) — its outcome is "
                           f"UNKNOWN; check with `lab status lab_id={lab_id}` (it shows the app: its state, and "
                           "whether this version serves) before retrying.",
                           status=OutcomeStatus.UNRESOLVED, reason_code="lab_no_answer", world_changed=None)

    if action in ("keep", "deploy", "restore", "backup") \
            and _long_timeout() is None:
        return ToolOutcome(f"LAB ERROR (no_time): `lab {action}` can take minutes and this turn has under 75 s "
                           "left — nothing was sent; do it in a new turn.", status=OutcomeStatus.REJECTED,
                           reason_code="lab_no_time", world_changed=False)

    if action == "backups":
        st, body = await _call(context, "GET", f"/v1/labs/{lab_id}/backups", origin=origin)
        if st != 200:
            return _service_reply(st, body, context, lab_id)
        rows = body.get("backups") or []
        out = [f"{lab_id}: {len(rows)} backup(s) of this app (every version)"]
        out += [f"- {b.get('backup_id')} {b.get('kind')} {b.get('member')} {_when(b.get('ts'))}"
                + (f" {b.get('bytes')} bytes" if b.get("bytes") else "") for b in rows[-30:]]
        return ToolOutcome("\n".join(out), status=OutcomeStatus.OK, world_changed=False)

    if action == "keep":
        app = p.get("app")
        if not isinstance(app, dict) or not app.get("name"):
            return bad("keep needs params.app {name, member, port, cmd} (optional health, workdir, build, subdir; "
                       "a template with app defaults — static-site, node-app, pg-single, python-app, python-pg — "
                       "fills member/port/cmd it knows)")
        if "lineage" in p:
            return bad("lineage is set by the system (the lab's project) — leave it out")
        if "secret_values" in p:
            return bad("secret values are never passed through the model — name them in params.secrets; "
                       + _secret_how(app.get("name")))
        if "secrets" in p and not (isinstance(p["secrets"], list)
                                   and all(isinstance(n, str) and _SECRET_NAME_RE.match(n) for n in p["secrets"])):
            return bad("params.secrets is a list of NAMES (like [\"API_KEY\"]) — never values; "
                       + _secret_how(app.get("name")))
        try:
            st, det = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin)
        except LabsNoAnswer as e:                    # code r1 #13: nothing was sent yet
            return ToolOutcome(f"LAB ERROR (no_answer): the labs host did not answer ({e}) — nothing was changed; "
                               "try again shortly.", status=OutcomeStatus.UNRESOLVED, reason_code="lab_no_answer",
                               world_changed=False)
        if st != 200:
            return _service_reply(st, det, context, lab_id)
        # (a probe keeps only a lab of the probe project it is in — review r2 #10: `tool_lab`'s probe wall has
        # already refused any lab whose owner is not this request's project, so no second test of it here; the
        # battery mutant on that test could not be killed)
        if str(det.get("lifetime") or "") == "kept" and isinstance(det.get("app"), dict):
            # code r1 #3: kept already (an earlier keep the agent never heard back from) — make sure `run` knows it
            note = await _record_app_run(context, str(det.get("origin") or origin), det)
            _no_expiry(context, lab_id)
            have = det["app"]
            if str(app.get("name")) != str(have.get("name")):
                return bad(f"{lab_id} is already KEPT as app {have.get('name')!r} — an app's name does not change; "
                           "create a new lab for another app")
            # §4UL (2c): a keep repeated with a changed run config UPDATES the kept app (and restarts it)
            # (build/subdir: an app kept before §4UL has none stored = the defaults; the rest: only what the host shows)
            _own = _static_site_override(det.get("template"), app)
            if _own:
                return bad(_own)
            change = {k: app[k] for k in _APP_UPDATABLE
                      if k in app and (k in have or k in ("build", "subdir"))
                      and _norm_cfg(k, app[k]) != _norm_cfg(k, have.get(k))}
            _broken = _static_site_broken(det.get("template"), have)
            if _broken:
                # §4XO (lab_d0ff41eb): kept earlier with a server of its own. r8 m3: only the cmd wrong (workdir /app,
                # member site) → the template's cmd is put back in place; else its workdir cannot be moved onto /app
                # (the image's /app always exists — the host refuses), so it is replaced (r8 m2: whatever this keep
                # asked for — any other update leaves it serving the placeholder)
                _inplace = _static_site_cmd_only(have)
                _fix = await _static_site_cmd_fix(context, origin, have) if _inplace else {}
                if _inplace and _fix is None:
                    # r9 minor: the template list did not answer — not a reason to replace a lab that can be fixed
                    return ToolOutcome(f"LAB ERROR (no_answer): {lab_id} needs the static-site template's nginx cmd "
                                       f"back, and the labs host did not list its templates — nothing was changed; "
                                       f"keep it again shortly with params.app {{name}} only.",
                                       status=OutcomeStatus.UNRESOLVED, reason_code="lab_no_answer",
                                       world_changed=False)
                if not _fix:
                    return ToolOutcome(_static_site_replace_text(lab_id, have, _broken),
                                       status=OutcomeStatus.FAILED, reason_code="lab_serves_other",
                                       world_changed=False)
                change = {**change, **_fix}
            _fixed = _not_changed_by_keep(p, app, have)
            if not change:
                return ToolOutcome(f"{lab_id} is already KEPT with this config: {_app_view(have)}{note}. "
                                   f"`lab deploy` ships new code.{_fixed}", status=OutcomeStatus.OK, world_changed=False)
            try:
                st, out = await _long_call(context, "PUT", f"/v1/labs/{lab_id}/app/config", origin, change)
            except LabsNoAnswer as e:
                return no_answer("app config update", e)
            if st != 200:
                return _service_reply(st, out, context, lab_id)
            probe = out.get("probe")
            ok = not isinstance(probe, dict) or probe.get("ok") is not False
            return ToolOutcome(("" if ok else "LAB ERROR (app_not_up): ")
                               + f"{lab_id} was already KEPT — its config is updated "
                               f"({', '.join(map(str, out.get('changed') or sorted(change)))}): "
                               f"{_app_view(out.get('app'))}; {_probe_view(probe)}{note}"
                               + (f". Note: {str(out['note'])[:300]}" if out.get("note") else "") + _fixed,
                               status=OutcomeStatus.OK if ok else OutcomeStatus.FAILED,
                               reason_code=None if ok else "lab_app_not_up", world_changed=True)
        lab_owner = str(det.get("owner") or "")
        if not lab_owner.startswith("project:"):
            # §4XQ-1 (req 14ebc765: "belongs to conversation:session:…" was read as ANOTHER session's lab and told
            # the owner so): say what the lab is and what it can do instead
            _whose = ("this conversation's temporary lab" if lab_owner.startswith("conversation:")
                      else f"a lab of {lab_owner}" if lab_owner else "a lab of no project")
            return bad(f"{lab_id} is {_whose} — only a project's lab can be kept (switch to the project and create "
                       "the lab there). A temporary static-site lab needs no keep: `lab deploy` (params.folder) "
                       f"copies the folder into the {STATIC_SITE_ROOT} its nginx serves")
        _own = _static_site_override(det.get("template"), app)
        if _own:
            return bad(_own)
        tpl_app: Dict[str, Any] = {}
        if not (str(app.get("cmd") or "").strip() and app.get("member") and app.get("port")) and det.get("template"):
            # §4UL: the lab's template may say how its app runs (the host fills what is left out)
            try:
                _st, _tl = await _call(context, "GET", "/v1/templates", origin=origin, timeout=15)
            except (LabsNoAnswer, LabsUnreachable):
                _st, _tl = 0, {}
            for t in (_tl.get("templates") or []) if _st == 200 and isinstance(_tl, dict) else []:
                if isinstance(t, dict) and t.get("name") == det.get("template") and isinstance(t.get("app"), dict):
                    tpl_app = t["app"]
        if not (app.get("member") or tpl_app.get("member")) or not (app.get("port") or tpl_app.get("port")):
            return bad("keep needs params.app member and port (this lab's template does not name them)")
        if not str(app.get("cmd") or tpl_app.get("cmd") or "").strip():
            # req a3514318: a kept app with no cmd is never up — labs starts, watches and restarts the
            # cmd's process; the template's own server (the `web` lab's nginx on /srv/www) is not the app,
            # and deploy unpacks into the app's workdir (/app), which that server does not serve. (After the
            # already-kept branch: a lab kept before this check is still adopted — review m1; after the
            # project-owner refusal, which decides first — review r2.)
            return bad(_KEEP_NEEDS_CMD)
        from ..memory.run_registry import registry_for
        reg = registry_for(context)
        clash = reg.live_by_name(lab_owner, str(app["name"])) if reg is not None else None
        if clash is not None and clash["backend"] != "labs_app":
            return bad(f"a run named {app['name']!r} is already {clash['state']} in this project — stop it or "
                       "name the app differently")
        body = {"app": {k: app[k] for k in ("name", "member", "port", "cmd", "health", "workdir", "build", "subdir")
                        if k in app},
                "lineage": lab_owner.split(":", 1)[1]}             # design r1 H1: never the model's
        for k in ("data", "secrets", "cron", "backup"):
            if k in p:
                body[k] = p[k]
        if "lan" in p:
            body["lan"] = _truthy(p["lan"])
        _lost = False
        try:
            st, det2 = await _long_call(context, "POST", f"/v1/labs/{lab_id}/keep", origin, body)
        except LabsNoAnswer as e:
            # code r1 #3: the keep may have landed — look, and record the app if it did
            try:
                st3, det3 = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin)
            except (LabsNoAnswer, LabsUnreachable):
                st3, det3 = 0, {}
            if st3 == 200 and str(det3.get("lifetime") or "") == "kept" and isinstance(det3.get("app"), dict):
                st, det2, _lost = 200, det3, True
            else:
                return no_answer("keep", e)
        if st != 200:
            return _service_reply(st, det2, context, lab_id)
        note = await _record_app_run(context, origin, det2)
        _no_expiry(context, lab_id)                # §4UD F10: a kept machine has none
        _kept_note = det2.get("note")              # the keep's own answer (the wait's reads replace `det2`)
        _app0 = det2.get("app") if isinstance(det2.get("app"), dict) else {}
        pretty_log("Lab Kept", f"{lab_id} app {_app0.get('name')} ({_app0.get('state')}) by {origin}",
                   icon=Icons.LAB_CREATE)         # before the wait: a turn cancelled in it has kept the lab all the same
        det2, _waiting, _gone = await _wait_kept(context, origin, lab_id, det2)
        if _gone:
            return ToolOutcome(f"LAB ERROR (unknown_lab): {lab_id} was kept, and disappeared from the labs host while "
                               "its app was coming up — it was destroyed. `lab list` shows what is there.",
                               status=OutcomeStatus.FAILED, reason_code="lab_unknown_lab", world_changed=True)
        a2 = det2.get("app") if isinstance(det2.get("app"), dict) else {}
        sec = list(a2.get("secrets") or [])
        return ToolOutcome(f"{lab_id} is now KEPT (production, no expiry): {_app_view(a2)}{note}."
                           + (f" Still coming up: {', '.join(_waiting)} — a command sent there now may fail to connect."
                              if _waiting else "")
                           + (" The labs host did not answer the keep itself, which may still be at work: look with "
                              "`lab status` before using it." if _lost and a2.get("state") != "up" else "")
                           + (" This is a second, STAGED version: it can no longer be switched in — `lab deploy` "
                              "to the lab that serves, and `lab destroy` this one."
                              if a2.get("state") == "staged" else " Next: `lab deploy` the app's folder.")
                           + (f" Secrets {', '.join(sec)} hold generated values; {_secret_how(a2.get('name'), sec[0])}."
                              if sec else "")
                           + (f" Note: {str(_kept_note)[:300]}" if _kept_note else ""),
                           status=OutcomeStatus.OK, world_changed=True)

    if action == "deploy":
        folder = str(p.get("folder") or "").strip()
        _pid_now = getattr(context, "current_project_id", None)
        if not folder and isinstance(_pid_now, str) and _pid_now:
            # §4XO (step 3, voxel deploy): "deploy with only the lab_id — the app's folder should be the project by
            # default" was refused with "the project's own folder is '.'" — a project's deploy ships its own folder
            folder = "."
        if not folder:
            return bad("; ".join(_deploy_param_problems(context, p)))
        _file_keys = sorted(k for k in _DEPLOY_FILE_LIST_KEYS if k in p)
        _root0, err = _sandbox_path(context, folder)
        if err:
            return bad(err)
        if not _root0.is_dir():
            return bad(f"{shown_path(context, _root0)} is not a folder in the workspace")
        _app_p = p.get("app") if isinstance(p.get("app"), dict) else {}
        subdir = p.get("subdir", _app_p.get("subdir"))
        _st, _det = 0, None                      # §4XQ-1: None = the lab was not read here
        if subdir is None:
            # §4UL: the subfolder the app was kept with (a site's dist/) — the host keeps it, the agent ships it
            try:
                _st, _det = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin, timeout=15)
            except LabsNoAnswer as e:
                # §5BK: the app's own subfolder (dist/) is not known — the whole source folder went out as "OK"
                return ToolOutcome(f"LAB ERROR (no_answer): the labs host did not say how {lab_id} is kept ({e}) — "
                                   "nothing was sent; try again shortly.", status=OutcomeStatus.UNRESOLVED,
                                   reason_code="lab_no_answer", world_changed=False)
            if _st >= 500 or _st == 200 and not isinstance(_det, dict):
                return _service_reply(_st, _det, context, lab_id)     # (a 404 / 403: the deploy below gets it too)
            if _st == 200 and isinstance(_det.get("app"), dict):
                subdir = _det["app"].get("subdir")
        subdir = str(subdir or "").strip().strip("/")
        if subdir in (".", "./"):
            subdir = ""                          # §4XO (step 3): "." is the whole folder, not a hidden subfolder
        if subdir and (subdir.startswith(".") or "/." in subdir or "\\" in subdir):
            return bad("subdir must be a folder inside params.folder, like dist")
        root, err = _sandbox_path(context, f"{folder.rstrip('/')}/{subdir}" if subdir else folder)
        if err:
            return bad(err)
        if not root.is_dir():
            return bad(f"{shown_path(context, root)} is not a folder in the workspace"
                       + (" (the app's subdir: build it first, or pass params.subdir \"\" to ship the whole folder)"
                          if subdir else ""))
        if _det is not None:                     # review r1 m3: the subdir read above answered (any status)
            _dst, _ddet = _st, _det
        else:
            try:                                 # §4XQ-1: a temporary lab has no app to deploy to
                _dst, _ddet = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin, timeout=15)
            except (LabsNoAnswer, LabsUnreachable):
                _dst, _ddet = 0, {}
        if _dst == 200 and _is_disposable(_ddet):
            if str(_ddet.get("template") or "") != "static-site":
                return bad(f"{lab_id} is temporary and not a static site: it takes no deploy"
                           + (" — `lab keep` (params.app {name, member, port, cmd}) first"
                              if _owned_by_project(_ddet) else
                              " and cannot be kept (only a project's lab can) — `lab put` the folder to a member, "
                              f"then {_run_start(lab_id, '<member>')}"))
            _mem, _url = _site_member_and_url(_ddet)
            if not _mem:
                return bad(f"{lab_id} has no member to serve the folder")
            # review r1 m2: the deploy's own filter (.deployignore, dotfiles) — the put walk alone ignored them
            _tflt = _DeployFilter(dotfiles=bool(_truthy(p.get("dotfiles"))))
            _sent: List[str] = []
            out = await _put_tree(context, origin, lab_id, {"member": _mem, "path": STATIC_SITE_ROOT}, root, _tflt, _sent)
            if getattr(getattr(out, "status", None), "value", None) != "ok":
                return out
            _old = await _drop_old_files(context, origin, lab_id, _mem, _sent)
            return ToolOutcome(f"DEPLOYED to temporary lab {lab_id}: {str(out)}\n"
                               f"Served by nginx from {STATIC_SITE_ROOT}"
                               + (f" at {_url}" if _url else "")
                               + (f" until {_when(_ddet['expires_at'])}" if _ddet.get("expires_at") else "")
                               + (f". Left out: {', '.join(_q(x) for x in _tflt.left_out[:12])}"     # review r2 n6
                                  + (f" (+{len(_tflt.left_out) - 12} more)" if len(_tflt.left_out) > 12 else "")
                                  + " (dotfiles, agent files; .deployignore / params.dotfiles change it)"
                                  if _tflt.left_out else "")
                               + _old + _named_files(_sent)
                               + ". Check it with `lab http` before you say it serves."
                               # live 12-15: the reply offered to "keep it as a proper app" — not for this lab
                               + ("" if _owned_by_project(_ddet) else " It stays temporary: only a project's lab "
                                  "can be kept, so do not offer to keep it."),
                               status=OutcomeStatus.OK, world_changed=True)
        flt = _DeployFilter(dotfiles=bool(_truthy(p.get("dotfiles"))))
        try:
            data, skipped, err = await asyncio.to_thread(tar_folder, root, Path(context.sandbox_dir).resolve(),
                                                         None, False, flt)
        except OSError as e:                    # code r1 #5: the folder changed under the walk
            return bad(f"{folder} could not be read ({type(e).__name__}: {e}) — try again")
        if err:
            return bad(f"{folder}: {err} — deploy only what the app needs (a .deployignore at its top leaves "
                       "more out)")
        body = {"archive_b64": base64.b64encode(data).decode()}
        _names, _digest = await asyncio.to_thread(_archive_facts, data)
        if isinstance(p.get("requirements"), dict):
            body["requirements"] = {k: [str(x) for x in (p["requirements"].get(k) or [])] for k in ("pip", "apt")}
        if "build" in p:
            # §4UL: the per-deploy build (default: requirements.txt into the folder; npm ci + npm run build)
            body.setdefault("requirements", {})["build"] = "none" if p["build"] in (None, False, "") else str(p["build"])
        if isinstance(p.get("data_seed"), list):
            body["data_seed"] = [str(x) for x in p["data_seed"]]
        _SHIPPED.pop(lab_id, None)            # until this one is known to be up, no version is on record as live
        # … and until the host answers, not from which folder the app runs (unless it is the same one again)
        _given = subdir if "subdir" in p or "subdir" in _app_p else None
        _spec = _deploy_spec(context, _root0, p, _given)
        _put_back = _open_deploy_record(context, lab_id, _spec)
        try:
            st, out = await _long_call(context, "POST", f"/v1/labs/{lab_id}/deploy", origin, body)
        except LabsNoAnswer as e:
            return no_answer("deploy", e)
        except (LabsUnreachable, _NoTurnTime):
            _put_back()                       # nothing was sent
            raise
        if st != 200:
            # `internal` may come from before or after the swap of the code; every other refusal comes before it
            if isinstance(out, dict) and str(out.get("error") or "internal") != "internal":
                _put_back()
            return _service_reply(st, out, context, lab_id)
        if not out.get("rolled_back"):
            _note_deploy_spec(context, lab_id, _spec)     # this folder is the app's code now, up or not (held, crashed)
        elif not out.get("rollback_error"):
            _put_back()
        probe = out.get("probe")
        shipped = f"{folder.rstrip('/')}/{subdir}" if subdir else folder
        tail = ((f". Note: deploy ships the whole folder ({shipped}) — params.{', params.'.join(_file_keys)} is "
                 "not a deploy option and was ignored" if _file_keys else "")
                + (f". Skipped (links/devices): {', '.join(_q(x) for x in skipped[:10])}" if skipped else "")
                + (f". Left out: {', '.join(_q(x) for x in flt.left_out[:12])}"
                   + (f" (+{len(flt.left_out) - 12} more)" if len(flt.left_out) > 12 else "")
                   + " (dotfiles, agent files; .deployignore / params.dotfiles change it)" if flt.left_out else "")
                + (f". Left out (credential pattern, never shipped): {', '.join(_q(x) for x in flt.secret_out[:12])}"
                   + (f" (+{len(flt.secret_out) - 12} more)" if len(flt.secret_out) > 12 else "")
                   + " — a secret file the app reads goes under /data (`lab put`); a public one needs another name"
                   if flt.secret_out else "")
                + _named_files(_names)
                + (f". Note: {str(out['note'])[:300]}" if out.get("note") else "")
                + (f". Note: {str(out['built_not_saved'])[:200]}" if out.get("built_not_saved") else "")
                + (f". WARNING: {str(out['hook_error'])[:300]}" if out.get("hook_error") else "")
                + (f". Note: {str(out['pre_deploy_note'])[:200]}" if out.get("pre_deploy_note") else "")
                + ". Only /data survives a deploy and is backed up — the app folder is replaced each time")
        if out.get("rolled_back"):
            back = isinstance(probe, dict) and probe.get("ok") is True
            return ToolOutcome(f"LAB ERROR (rolled_back): {lab_id}: the new version of {shipped} did not come up — "
                               f"{str(out['rolled_back'])[:300]} — so it was rolled back: "
                               + ("the previous version serves again (probe OK)" if back and not out.get("rollback_error")
                                  else f"and the previous version did NOT come back either: "
                                       f"{str(out.get('rollback_error') or _probe_view(probe))[:300]}")
                               + (f". Data: {str(out['data_note'])[:300]}" if out.get("data_note") else "")
                               + (f". {str(probe.get('pip_note'))[:200]}" if isinstance(probe, dict)
                                  and probe.get("pip_note") else "")
                               + f". {_app_view(out.get('app'))}. Read `lab logs lab_id={lab_id}` for the failed "
                               "start, fix it and deploy again" + tail,
                               status=OutcomeStatus.FAILED, reason_code="lab_rolled_back", world_changed=True)
        if out.get("held"):
            return ToolOutcome(f"{lab_id}: deployed {shipped} ({len(data)} bytes) — {str(out['held'])[:400]}"
                               + (f". Held because: {str(out['hold_reason'])[:300]}" if out.get("hold_reason") else "")
                               + tail, status=OutcomeStatus.PARTIAL, reason_code="lab_app_held", world_changed=True)
        _a2 = out.get("app") if isinstance(out.get("app"), dict) else {}
        _staged = _a2.get("state") == "staged" or _a2.get("mounted") is False
        ok = not isinstance(probe, dict) or probe.get("ok") is not False
        built = str(probe.get("build_log") or "").strip() if isinstance(probe, dict) else ""
        if ok and not out.get("still_starting"):
            # §4XO (req e0d3c676): checked BEFORE the push is noted — a deploy nobody serves is not "live". Only a
            # static site: it serves its index.html as is (an app may render or build its own page at /)
            try:
                _sd, _dd = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin, timeout=15)
            except (LabsNoAnswer, LabsUnreachable):
                _sd, _dd = 0, {}
            if _sd == 200 and isinstance(_dd, dict) and _dd.get("template") == "static-site":
                _other = await _deploy_serves_other(context, origin, lab_id, root, _a2)
                if _other:
                    _what = (f"{lab_id}: deployed {shipped} ({len(data)} bytes), but the app's / is NOT this "
                             f"folder's index.html — {_other}")
                    _br = _static_site_broken("static-site", _dd.get("app"))
                    _fixable = _br and _static_site_cmd_only(_dd.get("app"))
                    return ToolOutcome((f"LAB ERROR (serves_other): {_what}. {lab_id}'s kept app does not serve its "
                                        f"deploys — {_br}. Keep it again with params.app {{\"name\": "
                                        f"\"{(_dd.get('app') or {}).get('name')}\"}} only: that puts the template's "
                                        f"own server settings back (its folder is right), then check the URL"
                                        if _fixable else
                                        _static_site_replace_text(lab_id, _dd.get("app"), _br)
                                        + f" (deploy: {_what})" if _br else
                                        f"LAB ERROR (serves_other): {_what}. The health check passed on that other "
                                        f"page: read `lab logs lab_id={lab_id}` and `lab status`")
                                       + tail, status=OutcomeStatus.FAILED, reason_code="lab_serves_other",
                                       world_changed=True)
        if out.get("still_starting") or not isinstance(probe, dict) or probe.get("ok") is not False:
            # §4UM: the version that serves now is this folder (a legacy STAGED second version never serves:
            # nothing is marked live for it)
            await _note_project_push(context, origin, lab_id, _root0, how="deploy", staged=_staged)
            if _digest:
                _SHIPPED[lab_id] = _digest
        if out.get("still_starting"):
            return ToolOutcome(f"{lab_id}: deployed {shipped} ({len(data)} bytes) — still starting (the host keeps "
                               f"checking): {_probe_view(probe)}. `lab status lab_id={lab_id}` shows when it is up"
                               + tail, status=OutcomeStatus.PARTIAL, reason_code="lab_app_starting",
                               world_changed=True)
        return ToolOutcome(("" if ok else "LAB ERROR (app_not_up): ")
                           + f"{lab_id}: deployed {shipped} ({len(data)} bytes) — {_app_view(out.get('app'))}; "
                           f"{_probe_view(probe)}"
                           + (f". Build: …{built[-300:]}" if built and not ok else "")
                           + tail,
                           status=OutcomeStatus.OK if ok else OutcomeStatus.FAILED,
                           reason_code=None if ok else "lab_app_not_up", world_changed=True)

    if action in ("backup", "restore"):
        if action == "restore":
            bid = str(p.get("backup_id") or "").strip()
            if not bid:
                return bad("restore needs params.backup_id (`lab backups` lists them)")
            path, body = "restore", {"backup_id": bid}
        else:
            path, body = "backups", None
        try:
            st, out = await _long_call(context, "POST", f"/v1/labs/{lab_id}/{path}", origin, body)
        except LabsNoAnswer as e:
            return no_answer(action, e)
        if st != 200:
            return _service_reply(st, out, context, lab_id)
        if action == "backup":
            mems = [m for m in (out.get("members") or []) if isinstance(m, dict)]
            return ToolOutcome(f"{lab_id}: backup {out.get('backup_id')} ({out.get('kind')}, {out.get('bytes')} bytes)"
                               + (" — every member: " + ", ".join(f"{m.get('member')} {m.get('backup_id')}"
                                                                    for m in mems) if len(mems) > 1 else "")
                               + (f". WARNING: {str(out['hook_error'])[:300]}" if out.get("hook_error") else ""),
                               status=OutcomeStatus.OK, world_changed=True)
        per = out.get("pre_restore_by_member") if isinstance(out.get("pre_restore_by_member"), dict) else {}
        pre1 = (out.get('pre_restore') or {}).get('backup_id') if isinstance(out.get('pre_restore'), dict) \
            else out.get('pre_restore')
        # round-3 MINOR 1: a set restore names each member's pre-restore snapshot and how to undo it
        snaps = (" (pre-restore snapshots, one per member: "
                 + ", ".join(f"{m} {b}" for m, b in per.items())
                 + " — each was taken alone, so to undo, restore EACH of those ids, the app member's last)"
                 if len(per) > 1 else f" (a pre-restore backup {pre1} was taken)")
        return ToolOutcome(f"{lab_id}: restored {out.get('restored')}"
                           + (f" with the backups taken with it ({', '.join(map(str, out['restored_set']))}; "
                              "the app member last)" if len(out.get("restored_set") or []) > 1 else "")
                           + snaps
                           + (f". {str(out['hook_note'])[:300]}" if out.get("hook_note") else "")
                           + (f". WARNING: {str(out['hook_error'])[:300]}" if out.get("hook_error") else "")
                           + f" — {_app_view(out.get('app'))}; {_probe_view(out.get('probe'))}",
                           status=OutcomeStatus.OK, world_changed=True)

    # app start|stop|restart
    op = str(a.get("op") or "").strip().lower()
    if op not in APP_OPS:
        return bad(f"app needs op one of {', '.join(APP_OPS)} — the app's state is in `lab status` "
                   f"(lab_id) or `run status` (name)")
    # §4UL round 5: reinit accepts /data after a restore that did not complete (an empty database is initialised)
    reinit = op != "stop" and _truthy((p or {}).get("reinit"))
    try:
        st, out = await _call(context, "POST", f"/v1/labs/{lab_id}/app/{op}", origin=origin, timeout=120,
                              params={"reinit": "true"} if reinit else None)
    except LabsNoAnswer as e:
        return no_answer(f"app {op}", e)
    if st != 200:
        return _service_reply(st, out, context, lab_id)
    ok = op == "stop" or not isinstance(out.get("probe"), dict) or out["probe"].get("ok") is not False
    return ToolOutcome(("" if ok else "LAB ERROR (app_not_up): ")
                       + f"{lab_id}: app {op} — {_app_view(out.get('app'))}; {_probe_view(out.get('probe'))}",
                       status=OutcomeStatus.OK if ok else OutcomeStatus.FAILED,
                       reason_code=None if ok else "lab_app_not_up", world_changed=True)


def _archive_facts(data: bytes) -> Tuple[List[str], str]:
    """(file names, digest of the content) of a deploy archive; ([], "") when it cannot be read back."""
    import gzip
    import io
    import tarfile
    try:
        raw = gzip.decompress(data)                      # the gzip header carries the time: hash what is inside
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            return [m.name for m in tar.getmembers() if m.isfile()], hashlib.sha256(raw).hexdigest()
    except (OSError, EOFError, tarfile.TarError):
        return [], ""


def _named_files(names: List[str]) -> str:
    """§5BK: files that were shipped and are worth a second look, named ('' = none)."""
    import fnmatch
    hit = [n for n in names if any(fnmatch.fnmatchcase(n.rsplit("/", 1)[-1].lower(), g) for g in DEPLOY_NAMED_GLOBS)]
    return (f". Shipped too: {', '.join(_q(n) for n in hit[:6])}" + (f" (+{len(hit) - 6} more)" if len(hit) > 6 else "")
            + " — a site serves such files to whoever asks; a line in .deployignore keeps one out") if hit else ""


async def _drop_old_files(context, origin: str, lab_id: str, member: str, names: List[str]) -> str:
    """A deploy REPLACES the site: files of an earlier one that are not in ``names`` are removed (§5BK: a page taken out
    of the folder was still served). Runs after the new files are there, so the site is never empty."""
    if not names:
        return ""                              # what was sent is not known: nothing is removed on a guess
    cmd = (f"cd {STATIC_SITE_ROOT} && export LC_ALL=C && t=$(mktemp -d) && tr '\\n' '\\0' | sort -z > $t/new && "
           "[ -s $t/new ] && find . \\( -type f -o -type l \\) -print0 | sort -z | comm -z -23 - $t/new > $t/old && "
           "xargs -0 -r rm -f -- < $t/old && tr '\\0' '\\n' < $t/old && find . -mindepth 1 -type d -empty -delete && "
           "rm -rf $t")
    try:
        st, r = await _call(context, "POST", f"/v1/labs/{lab_id}/exec", origin=origin, timeout=60,
                            json_body={"member": member, "cmd": cmd, "timeout_s": 30,
                                       "stdin": "".join(f"./{n}\n" for n in names)})
    except (LabsUnreachable, LabsNoAnswer):
        st, r = 0, {}
    if st != 200 or not isinstance(r, dict) or r.get("exit_code") != 0:
        return ". Files of an earlier deploy that are no longer in the folder may still be served"
    gone = [x[2:] for x in str(r.get("stdout") or "").splitlines() if x.startswith("./")]
    return f". Removed from the site (not in the folder any more): {', '.join(_q(x) for x in gone[:8])}" + (
        f" (+{len(gone) - 8} more)" if len(gone) > 8 else "") if gone else ""


# ------------------------------------------------------------------ a change to a kept app is a deploy (§5BK)

#: {lab_id: digest of the archive its last good deploy shipped} — this process only: a second `lab put` of the same
#: batch finds its change already live and does not deploy again
_SHIPPED: Dict[str, str] = {}


def _deploy_spec(context, folder: Path, p: Dict[str, Any], subdir: Optional[str]) -> Optional[Dict[str, Any]]:
    """What the next `lab put` into the app repeats of this deploy: its folder and options. ``subdir`` = the one the
    call gave (None = the app's own, which the host keeps)."""
    try:
        rel = Path(folder).resolve().relative_to(Path(context.sandbox_dir).resolve()).as_posix()
    except (ValueError, OSError):
        return None
    # (the pip/apt packages stay in the machine, and data_seed is for the first deploy: neither is repeated)
    return {"folder": rel, "params": {**({} if subdir is None else {"subdir": subdir}),
                                      **{k: p[k] for k in ("dotfiles", "build") if k in p}}}


def _note_deploy_spec(context, lab_id: str, spec: Optional[Dict[str, Any]]) -> None:
    from ..memory.lab_inventory import inventory_for
    inv = inventory_for(context)
    if inv is not None and spec:
        inv.note_deploy(lab_id, spec)


def _open_deploy_record(context, lab_id: str, spec: Optional[Dict[str, Any]]):
    """Before a deploy is sent: another folder than the recorded one takes the record away — with no answer, which of
    the two the app runs is not known, and the next put must not ship the old one. Returns the way back."""
    from ..memory.lab_inventory import inventory_for
    inv = inventory_for(context)
    old = inv.deploy_spec(lab_id) if inv is not None else None
    if not old or old == spec:
        return lambda: None
    inv.forget_deploy(lab_id)
    return lambda: inv.note_deploy(lab_id, old)


def _deploy_leaves_out(root: Path, rel: str, dotfiles: bool) -> bool:
    """Would a deploy of ``root`` leave the file ``rel`` out (a credential name, a dotfile, .deployignore …)?"""
    flt = _DeployFilter(dotfiles=dotfiles, ignore_text=_read_deployignore(root, None))
    parts = rel.split("/")
    for i, name in enumerate(parts):
        sub = "/".join(parts[:i + 1])
        if name in DEPLOY_EXCLUDE or name == ".deps" or _secret_path(sub, name) or flt.skip(sub, name, i < len(parts) - 1):
            return True
    return False


async def _member_sha(context, origin: str, lab_id: str, member: str, path: str) -> str:
    """The sha256 of a file on a member, 'missing' when it is not there, '' when it could not be read."""
    import shlex
    q = shlex.quote(path)
    try:
        st, r = await _call(context, "POST", f"/v1/labs/{lab_id}/exec", origin=origin, timeout=40,
                            json_body={"member": member, "cmd": f"if [ -f {q} ]; then sha256sum < {q}; else echo missing; fi",
                                       "timeout_s": 20})
    except (LabsUnreachable, LabsNoAnswer):
        return ""
    m = re.match(r"^(missing|[0-9a-f]{64})\b", str(r.get("stdout") or "").strip()) if st == 200 and isinstance(r, dict) else None
    return m.group(1) if m else ""


def _is_app_code(det: Any, member: str, path: str) -> bool:
    """Does a put to ``path`` on ``member`` go into the code of a KEPT app (what a deploy replaces)? A kept database
    is a service: nothing is ever deployed to it."""
    if not isinstance(det, dict) or str(det.get("lifetime") or "") != "kept" or not isinstance(det.get("app"), dict):
        return False
    app = det["app"]
    return (not app.get("service") and str(det.get("template") or "") != "pg-single"
            and str(app.get("member") or "") == member and _in_app_workdir(path, app.get("workdir")))


def _seeded_path(det: Dict[str, Any], src: Path, path: str) -> str:
    """Where on /data a put into the app's code really goes, when the app keeps that file there (params.data_seed: the
    code has a link to it, and a deploy never replaces what it points to). '' = it is ordinary code."""
    app = det["app"]
    workdir = os.path.normpath("/" + str(app.get("workdir") or "/app").strip("/"))
    rel = os.path.relpath(os.path.normpath("/" + str(path).lstrip("/")), workdir)
    if src.is_file() and (rel == "." or str(path).endswith("/")):
        rel = os.path.normpath(f"{rel}/{src.name}")
    for seed in app.get("data_seed") or []:
        if rel == seed or rel.startswith(f"{seed}/"):
            return f"/data/{rel}"
    return ""


async def _publish_put(context, origin: str, owner: str, lab_id: str, a: Dict[str, Any], src: Path,
                       det: Dict[str, Any]) -> ToolOutcome:
    """`lab put` into the code of a kept app (§5BK, the owner's decision: a kept app changes only by a full deploy, so
    nothing is lost at the next one and "live" is true). Seen: the put answered OK and the project was recorded as
    live, while the running process served the old version.

        the deploy folder of the last deploy …        | the put
        whatever it has: a file the app keeps on /data | a plain put there (`_seeded_path`, before this)
        has the change already (it IS the file sent)   | a deploy of that folder; the file is checked on the app
        lacks the file                                 | the file is copied into it, then the deploy
        has ANOTHER version of the file                | nothing sent: which one is right is not known here
        is not known / is in another project           | nothing sent: the one call that publishes
        never ships such a file (.env, a dotfile …)    | nothing sent: where it belongs
        was shipped a moment ago, with the change      | nothing to do: already live"""
    app = det["app"]

    def refuse(why: str, what_next: str) -> ToolOutcome:
        return ToolOutcome(f"LAB ERROR (not_published): NOTHING was sent, the app is unchanged. {lab_id} is a KEPT app, and "
                           f"its code changes only by a full deploy: {why}. {what_next}",
                           status=OutcomeStatus.REJECTED, reason_code="lab_not_published", world_changed=False)

    why = _kept_refusal(origin, context)
    if why:
        return ToolOutcome(f"LAB ERROR (not_allowed): {why}.", status=OutcomeStatus.REJECTED,
                           reason_code="lab_not_allowed", world_changed=False)
    from .file_system import project_scoped_sandbox
    ws = Path(context.sandbox_dir).resolve()
    scope = Path(project_scoped_sandbox(context)[0] or ws).resolve()
    workdir = os.path.normpath("/" + str(app.get("workdir") or "/app").strip("/"))
    raw = str(a["path"] or "")
    rel = os.path.relpath(os.path.normpath("/" + raw.lstrip("/")), workdir)
    rel = "" if rel == "." else rel

    def deploy_call(folder: Path, params: Optional[Dict[str, Any]] = None) -> str:
        shown = "." if folder == scope else folder.relative_to(scope).as_posix()
        return (f"`lab deploy lab_id={lab_id} params="
                f"{json.dumps({'folder': shown, **(params or {})}, ensure_ascii=False)}`")

    from ..memory.lab_inventory import inventory_for
    inv = inventory_for(context)
    spec = inv.deploy_spec(lab_id) if inv is not None else None
    if not spec:
        # the folder that would hold this file at this place, else the project's own
        guess, tail = src, [x for x in (str(app.get("subdir") or "").strip("/") + "/" + rel).split("/") if x]
        while tail and guess != scope and guess.name == tail[-1]:
            guess, tail = guess.parent, tail[:-1]
        folder = guess if not tail and guess.is_dir() and (guess == scope or scope in guess.parents) else scope
        return refuse("the folder of its last deploy is not on record here",
                      f"With the change in the folder that holds the WHOLE app, this publishes it: {deploy_call(folder)} "
                      "(check the folder first: a deploy replaces all of the app's code).")
    params = dict(spec.get("params") or {})
    base = (ws / str(spec.get("folder") or ".")).resolve()
    if base != scope and scope not in base.parents:
        return refuse(f"it is deployed from {shown_path(context, base)}, outside the folder this conversation works in",
                      "Switch to its project (`manage_projects action=switch`), make the change there, then `lab deploy`.")
    subdir = str(params.get("subdir", app.get("subdir")) or "").strip().strip("/")
    root = (base / subdir).resolve() if subdir not in ("", ".") else base
    if any(d != ws and ws not in d.parents for d in (base, root)):       # §4XC C1: a folder swapped for a link is not followed
        return refuse("the folder it is deployed from is a link that leads out of the workspace",
                      "Make it a real folder that holds the whole app, then `lab deploy` (params.folder).")
    if not root.is_dir():
        return refuse(f"the folder it is deployed from, {shown_path(context, root)}, is gone",
                      "Deploy the folder that holds the whole app: `lab deploy` (params.folder).")
    target = root / rel if rel else root
    if src.is_file() and (not rel or raw.endswith("/") or target.is_dir()):
        target, rel = target / src.name, f"{rel}/{src.name}".lstrip("/")
    call = deploy_call(base, params)
    if target != src and target.is_symlink():
        return refuse(f"{shown_path(context, target)} is a link", f"Make it a real file; then {call} publishes it.")
    if rel and _deploy_leaves_out(root, rel, bool(_truthy(params.get("dotfiles")))):
        secret = any(_secret_path("/".join(rel.split("/")[:i + 1]), x) for i, x in enumerate(rel.split("/")))
        return refuse(f"a deploy never ships {rel}" if secret else f"a deploy of this folder leaves {rel} out",
                      f"A file the app only reads goes under /data (`lab put path=/data/{src.name}`; it survives every "
                      "deploy)" + ("; a secret can also be named in params.secrets of the first keep." if secret else
                                   f". If the app needs it in its code: a line `!{rel}` in .deployignore, then {call}."))
    copied = ""
    if src.is_dir():
        if src != target:
            return refuse(f"{shown_path(context, src)} is not the folder it is deployed from ({shown_path(context, target)})",
                          (f"If it holds the WHOLE app: {deploy_call(src)}." if not rel and (src == scope or scope in src.parents)
                           else f"Put the change into {shown_path(context, target)}; then {call} publishes it."))
        data = b""
    else:
        try:
            data = _read_inside(context, src, PUT_MAX_BYTES + 1)
        except (OSError, ValueError):
            return refuse(f"no file {shown_path(context, src)} in the workspace (or it is a link)", "Name the changed file.")
        if len(data) > PUT_MAX_BYTES:
            return refuse(f"{shown_path(context, src)} is over {PUT_MAX_BYTES} bytes, the most one `lab put` sends",
                          f"{call} ships it." if src == target else
                          f"Copy it to {shown_path(context, target)}; then {call} ships it.")
        if src != target:
            try:
                same = _read_inside(context, target, PUT_MAX_BYTES + 1) == data
            except FileNotFoundError:
                same = None
            except (OSError, ValueError):
                same = False
            if same is False:
                return refuse(f"the app is deployed from {shown_path(context, root)}, and {shown_path(context, target)} there "
                              f"is not the file you sent ({shown_path(context, src)})",
                              f"Make the change in {shown_path(context, target)}; then {call} publishes it.")
            if same is None:
                if _long_timeout() is None:
                    raise _NoTurnTime()
                try:
                    await _ws_write(context, target, data)
                except (WriteRefused, OSError, ValueError) as e:
                    return refuse(f"the file could not be copied to {shown_path(context, target)} ({e})",
                                  f"Put it there; then {call} publishes it.")
                copied = f" The file was copied to {shown_path(context, target)}, so the next deploy has it too."
    want = hashlib.sha256(data).hexdigest() if not src.is_dir() else ""
    on_app = f"{workdir.rstrip('/')}/{rel}"
    member = str(app["member"])
    if want and _SHIPPED.get(lab_id) and app.get("state") == "up":
        try:
            now, _s, _e = await asyncio.to_thread(tar_folder, root, ws, None, False,
                                                  _DeployFilter(dotfiles=bool(_truthy(params.get("dotfiles")))))
        except OSError:
            now = b""
        if (now and (await asyncio.to_thread(_archive_facts, now))[1] == _SHIPPED[lab_id]
                and await _member_sha(context, origin, lab_id, member, on_app) == want):
            return ToolOutcome(f"{on_app} is ALREADY LIVE: the last deploy of {lab_id} shipped it, and the folder has not "
                               f"changed since. {_app_view(app)}", status=OutcomeStatus.OK, world_changed=False)
    spelled = "." if base == scope else base.relative_to(scope).as_posix()
    out = await _kept_action(context, "deploy", origin, owner, {"lab_id": lab_id, "params": {**params, "folder": spelled}})
    from .outcome import with_text as _with_text
    if out.status is OutcomeStatus.OK and want and await _member_sha(context, origin, lab_id, member, on_app) not in ("", want):
        return ToolOutcome(f"{out}\nBUT {on_app} on the app is not the file you sent: the app's build writes it. Change its "
                           f"source, then {call}.{copied}", status=OutcomeStatus.PARTIAL,
                           reason_code="lab_not_published", world_changed=True)
    fate = (f"shipped the whole folder {shown_path(context, root)}." if out.status in (OutcomeStatus.OK, OutcomeStatus.PARTIAL)
            else "was run as one; the change is NOT live." if out.status in (OutcomeStatus.FAILED, OutcomeStatus.REJECTED)
            else f"was run as one; whether the change is live is NOT KNOWN: `lab status lab_id={lab_id}` shows the app"
                 + (f", and `lab exec lab_id={lab_id} member={member} cmd=\"sha256sum {on_app}\"` its file (yours is "
                    f"{want[:12]}…)." if want else "."))
    return _with_text(out, f"{out}\n(A kept app changes only by a full deploy, so this `lab put` {fate}{copied})")


async def _deploy_serves_other(context, origin, lab_id, root: Path, app) -> str:
    """§4XO (req e0d3c676): after a deploy whose probe passed, GET / from the app and compare it with the
    folder's index.html. A short description of what answers when it is plainly another page; '' when it matches,
    when there is no index.html, or when the check cannot run (never a refusal on a missing answer)."""
    try:
        if not isinstance(app, dict) or not app.get("member") or not app.get("port"):
            return ""
        from ..utils.host_paths import read_capped
        try:                                              # the pinned walk from the sandbox (§4XC): no link followed
            local = await asyncio.to_thread(read_capped, Path(root) / "index.html", 65536,
                                            root=Path(context.sandbox_dir).resolve())
        except (OSError, ValueError):
            return ""
        st, body = await _call(context, "POST", f"/v1/labs/{lab_id}/http", origin=origin, timeout=20,
                               json_body={"member": str(app["member"]), "port": int(app["port"]), "path": "/",
                                          "method": "GET"})
        if st != 200 or not isinstance(body, dict) or body.get("status") != 200:
            return ""
        head = str(body.get("body_head") or "")
        if not _served_other_page(local, head):
            return ""
        return f"it answers {' '.join(head.split())[:120]!r}"
    except Exception:  # noqa: BLE001
        return ""


#: §4UM: kept labs seen by `_note_project_push` — {lab_id: (owner, app url, app member, app workdir)}; a kept lab
#: stays kept and its owner never changes, so one look per lab per process
_KEPT_LAB_SEEN: Dict[str, Tuple[str, str, str, str]] = {}


def _asked_only_a_question(context) -> bool:
    """§4UY P5: is this the OWNER's own interactive turn, and did they only ASK in it? Not a probe, a scheduled or
    background run, a sub-agent or a project task's turn (those keep their own walls, unchanged). The predicate
    is `provenance.question_only_request`: structure only — every sentence of the request's message(s) ends
    with a question mark."""
    try:
        from .projects import _owner_turn_now
        if not _owner_turn_now():
            return False
        from ..utils.logging import request_id_context
        from ..utils.provenance import question_only_request
        return question_only_request(str(request_id_context.get() or ""))
    except Exception:  # noqa: BLE001 — unknown is not "a question": the rule does not apply
        return False


async def _question_wall(context, action: str, origin: str, lab_id: str) -> Optional[ToolOutcome]:
    """§4UY P5 (req eb25d165): THE question wall of the `lab` tool — None when the call may run, else the refusal
    (a `WHO_MAY_ACT_REASONS` code). §4UK: no confirmation — a refusal and a steer; the user's instruction (their
    next message, or one sent while this request runs) is what deploys.

        the request                              | a publish action (`PUBLISH_ACTIONS`)
        the owner's turn, an instruction in it   | runs (as before)
        the owner's turn, only questions         | deploy / restore / keep: REFUSED, nothing sent
                                                 | put: refused when its lab is KEPT; a disposable lab: runs;
                                                 |   the host cannot say (no usable answer): refused, and says so
        any other origin or kind of turn         | this wall does not apply (its own walls do)"""
    if action not in PUBLISH_ACTIONS or origin != "owner" or not _asked_only_a_question(context):
        return None
    unsure = False
    if action in _PUBLISH_IF_KEPT:
        if not _LAB_ID_RE.match(lab_id):
            return None                          # no lab named: the argument error follows, nothing is sent
        if lab_id not in _KEPT_LAB_SEEN:
            try:
                st, det = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin, timeout=10)
            except Exception:  # noqa: BLE001 — the host did not answer: unsure
                st, det = 0, None
            if st == 404 or (st == 200 and isinstance(det, dict) and str(det.get("lifetime") or "") != "kept"):
                return None                      # no such lab (the action says so) / a disposable machine
            unsure = not (st == 200 and isinstance(det, dict))
    pretty_log("Lab Question Wall", f"`lab {action}`{f' {lab_id}' if lab_id else ''} refused — the user only "
               "asked a question in this request", icon=Icons.SHIELD, level="WARNING")
    what = (f"`lab {action}` could not be checked against the labs host, and it would change a live "
            "site if its lab is kept" if unsure else f"`lab {action}` changes the live site")
    return ToolOutcome(f"LAB ERROR (not_allowed): NOT done: the user asked a QUESTION in this request, they did not "
                       f"ask for a change to the live site — {what}, so nothing was sent. Answer the question from "
                       "what you can read (files, `lab status` / `http` / `logs`). If something should go live, "
                       "say in the reply what you would deploy (which files, to which lab); edits already made in "
                       "the workspace are NOT live — say that too. The user deploys by asking for it: an "
                       "instruction from them runs this at once.",
                       status=OutcomeStatus.REJECTED, reason_code="question_not_instruction", world_changed=False)


def _in_app_workdir(path: str, workdir: str) -> bool:
    p = os.path.normpath("/" + str(path or "").lstrip("/"))
    w = os.path.normpath("/" + str(workdir or "/app").lstrip("/"))
    return p == w or p.startswith(w.rstrip("/") + "/")


async def _note_project_push(context, origin: str, lab_id: str, src: Optional[Path], *, how: str = "deploy",
                             staged: bool = False) -> None:
    """§4UM: a deploy into a KEPT lab owned by ``project:<id>`` is the project going live — the project's change log
    records it (``note_change_push``): which changes are live now, and where.

        deploy of                              | what it marks
        a folder inside the project            | every change made before it (the version is built from the
                                               |   project, whatever folder or build output it ships)
        a folder outside the project           | no change; the deploy entry and the URL only
        a STAGED version (``staged``)          | nothing: a legacy second version never serves (§4XL)

    §5BK: a `lab put` is never recorded here — into a kept app's code it ends as a deploy, and anywhere else nothing
    goes live. Probes and simulated turns record nothing. Never raises — the push itself already succeeded."""
    try:
        if origin not in ("owner", "autopilot") or staged:
            return
        if getattr(context, "simulated", False):
            # §4WF review 2: a task turn of the owner's own request is simulated too — its files are in the
            # owner's change entry, so its deploy belongs there as well
            from .projects import _owner_task_turn
            if not _owner_task_turn(context):
                return
        store = getattr(context, "project_store", None)
        if store is None:
            return
        seen = _KEPT_LAB_SEEN.get(lab_id)
        if seen is None:
            st, det = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin, timeout=15)
            if st != 200 or not isinstance(det, dict) or str(det.get("lifetime") or "") != "kept":
                return
            app = det.get("app") if isinstance(det.get("app"), dict) else {}
            seen = (str(det.get("owner") or ""), str(app.get("url") or ""), str(app.get("member") or ""),
                    str(app.get("workdir") or "/app"))
            if seen[0].startswith("project:"):
                _KEPT_LAB_SEEN[lab_id] = seen
        owner, url = seen[:2]
        if not owner.startswith("project:"):
            return
        pid = owner.split(":", 1)[1]
        from ..memory.projects import note_change_push
        files: Optional[List[str]] = []
        ws = store._default_workspace(pid) if hasattr(store, "_default_workspace") else ""
        if ws and src is not None:
            try:
                Path(src).resolve().relative_to(Path(ws).resolve())
                files = None
            except (ValueError, OSError):
                pass
        note_change_push(store, pid, files, url=url, lab_id=lab_id, app="", how=how)
        pretty_log("Project Live", f"{pid} {how} → {lab_id} ({'whole version' if files is None else 'from outside'})",
                   icon=Icons.LAB_CREATE)
    except Exception:  # noqa: BLE001
        logger.debug("project push not noted for %s", lab_id, exc_info=True)


def _no_expiry(context, lab_id: str) -> None:
    from ..memory.lab_inventory import inventory_for
    inv = inventory_for(context)
    if inv is not None:
        inv.set_expiry(lab_id, None)


#: the longest a disposable lab can live on any labs host class (its `ttl.project.max_s`): the local record's hard
#: expiry when the host does not say one (a host from before §4UD)
LAB_HARD_MAX_S = 259200


def _hard_expiry(d: Dict[str, Any]) -> Optional[float]:
    """When the lab in a host answer ``d`` is gone AT THE LATEST (None = kept: no expiry). §4UD F10."""
    if str(d.get("lifetime") or "") == "kept":
        return None
    try:
        if d.get("max_expires_at"):
            return float(d["max_expires_at"])
        return float(d.get("created_at") or time.time()) + LAB_HARD_MAX_S
    except (TypeError, ValueError):
        return time.time() + LAB_HARD_MAX_S


def ttl_arg(v) -> Tuple[Optional[int], str]:
    """(seconds, error) of a ``ttl_idle_s`` argument. §4UD G3: junk became 0 here and the host then spoke of a
    range — the refusal names the value given. None/"" = not given."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None, ""
    try:
        if isinstance(v, bool) or (isinstance(v, float) and v != int(v)):
            raise ValueError
        n = int(str(v).strip()) if isinstance(v, str) else int(v)
    except (TypeError, ValueError):
        return None, f"ttl_idle_s must be a whole number of seconds (like 7200), not {str(v)[:40]!r}"
    if n < 1:
        return None, f"ttl_idle_s must be at least 1 second, not {n}"
    return n, ""


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _int(v, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


_SECONDS_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(s|sec|m|min|h)?$", re.I)


def timeout_arg(v) -> Tuple[int, str, str]:
    """(seconds, note, error) of an exec's ``timeout_s`` (§5BK: "10m" became 120 and 1800 became 900 in silence)."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return EXEC_DEFAULT_S, "", ""
    m = None if isinstance(v, bool) else _SECONDS_RE.match(str(v).strip())
    n = float(m.group(1)) * {"m": 60, "h": 3600}.get((m.group(2) or "s")[0].lower(), 1) if m else 0
    if n < 1:
        return 0, "", f"timeout_s must be seconds (1 to {EXEC_MAX_S}, like 600), not {str(v)[:40]!r}"
    if n > EXEC_MAX_S:
        return EXEC_MAX_S, (f" (timeout cut to {EXEC_MAX_S} s, the most one exec may take: `run start lifetime=job` runs "
                            "longer)"), ""
    return int(n), "", ""


def _int_error(name: str, v, lo: int, hi: int) -> str:
    """Why a number argument cannot be used ('' = it can, or it was left out)."""
    if v in (None, "") or (not isinstance(v, bool) and re.match(r"^\d+(\.0+)?$", str(v).strip())
                           and lo <= float(v) <= hi):
        return ""
    return f"{name} must be a whole number from {lo} to {hi}, not {str(v)[:40]!r}"


async def _dispatch(context, action: str, origin: str, owner: str, **a) -> str:
    lab_id = a["lab_id"]
    if action == "templates":
        st, body = await _call(context, "GET", "/v1/templates", origin=origin)
        if st != 200:
            return _service_reply(st, body)
        out = ["Lab templates (create with action=create template=<name>):"]
        for t in body.get("templates") or []:
            mems = ", ".join(f"{m.get('name')}({m.get('image')})" for m in t.get("members") or [])
            out.append(f"- {t.get('name')}: {t.get('description') or ''} — members {mems}; "
                       f"{t.get('total_mem_mb')} MB; egress {t.get('egress')}"
                       + (f"; ports {t.get('ports')}" if t.get("ports") else "")
                       + (f"; params {json.dumps(t.get('params'))}" if t.get("params") else "")
                       + (f"; keep fills app {json.dumps({k: v for k, v in t['app'].items() if k != 'cmd'})}"
                          + (" + its cmd" if t["app"].get("cmd") else "")
                          if isinstance(t.get("app"), dict) and t["app"] else ""))
        if body.get("images"):
            out.append(f"Images (the owner's params.members): {', '.join(map(str, body['images']))}")
        return ToolOutcome("\n".join(out), status=OutcomeStatus.OK, world_changed=False)

    if action == "create":
        return await _create(context, origin, owner, a)

    if action in KEPT_ACTIONS:
        return await _kept_action(context, action, origin, owner, a)

    if action == "list":
        params = None if (a["all_owners"] or not owner) else {"owner": owner}
        t_asked = time.time()
        st, body = await _call(context, "GET", "/v1/labs", origin=origin, params=params)
        if st != 200:
            return _service_reply(st, body)
        labs = body.get("labs") or []
        if origin == "probe":
            # r14: a probe that switched into an owner's project has that project's key — it lists only labs a probe
            # made (the host marks each lab's origin)
            labs = [l for l in labs if str(l.get("origin") or "") == "probe"]
        out = [f"Labs{'' if params is None else ' of ' + owner}: {len(labs)}"]
        out += [_render_lab(l) for l in labs]
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        if inv is not None and owner and params is not None:
            live = {l.get("lab_id") for l in labs}
            host_id = await _host_id(context, origin)
            for r in inv.rows(owner):
                if origin == "probe" and str(r.get("origin") or "") != "probe":
                    continue
                if r["lab_id"] in live or r["created_at"] >= t_asked:   # (made after the host was asked)
                    continue
                if not r.get("destroyed_at") and r.get("leftovers"):
                    # destroyed, but the host still holds parts of it: never retired here (§4SX D2 r5)
                    _on = (f" (on labs host {r['host_id']})" if r.get("host_id") and host_id
                           and r["host_id"] != host_id else "")
                    out.append(f"{r['lab_id']} ({r['template']}) — destroyed, but the labs host{_on} still holds "
                               f"{r['leftovers']}; "
                               + ("the operator must clear them on that host" if _on else
                                  f"`lab destroy {r['lab_id']}` checks again once the operator cleared them"))
                    continue
                if not r.get("destroyed_at") and r.get("host_id") and r["host_id"] != host_id:
                    # made on ANOTHER labs host, or this host's identity is unknown right now: "not listed" is not
                    # "gone" — never retired here (review 11-05 M2: retiring it hid it from project teardown, and a
                    # failed /v1/health retired it as "expired")
                    out.append(f"{r['lab_id']} ({r['template']}) — not on this labs host's list: it was made on "
                               f"labs host {r['host_id']}, and the configured host is "
                               f"{host_id or 'not answering /v1/health right now'}. It may still run there; "
                               "this agent cannot reach it")
                    continue
                if r.get("destroyed_at") and (r.get("destroyed_by") in _QUIET_DESTROYERS
                                              or str(r.get("destroyed_by") or "").startswith("host_changed")
                                              or time.time() - float(r["destroyed_at"]) > RECENT_DESTROY_S):
                    continue        # already reported (r2 minor 2: not on every later list)
                if r.get("destroyed_at") and r.get("destroyed_by") and r["destroyed_by"] != owner:
                    out.append(f"{r['lab_id']} ({r['template']}) — destroyed {_when(r['destroyed_at'])} "
                               f"by {r['destroyed_by']}")
                elif not r.get("destroyed_at"):
                    out.append(await _settle_unlisted(context, origin, inv, r))
        _apps = ""
        if params is not None and not any(str(l.get("lifetime") or "") == "kept" for l in labs):
            from ..memory.run_registry import registry_for
            from .runs import apps_elsewhere_line
            _apps = await apps_elsewhere_line(context, registry_for(context), owner, origin)
        return ToolOutcome("\n".join(out) + _apps, status=OutcomeStatus.OK, world_changed=False)

    if action == "status":
        st, body = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin)
        return _service_reply(st, body, context, lab_id) if st != 200 else ToolOutcome(
            _render_lab(body) + _connect_line(body), status=OutcomeStatus.OK, world_changed=False)

    if action == "exec":
        return await _exec(context, origin, owner, a)

    if action == "cancel":
        return await _cancel(context, origin, a)

    if action == "put":
        src, err = _sandbox_path(context, a["sandbox_path"])
        if err:
            return ToolOutcome(f"LAB ERROR (bad_request): {err}", status=OutcomeStatus.REJECTED,
                               reason_code="lab_bad_request", world_changed=False)
        data, _seed_note = b"", ""
        if not src.is_dir():
            try:
                # read through dir fds with O_NOFOLLOW (review 11-05 CRIT: a link swapped in after the path check made
                # `put` send a host file — e.g. the labs key — to a lab, where `lab exec cat` showed it)
                data = _read_inside(context, src, PUT_MAX_BYTES + 1)
            except (OSError, ValueError):
                return ToolOutcome(f"LAB ERROR (bad_request): no file {shown_path(context, src)} in the workspace "
                                   "(or it is a link — `put` sends regular files only)",
                                   status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
        det = None
        try:
            _pst, _pdet = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin, timeout=15)
        except LabsNoAnswer as e:
            # §5BK: whether this is a kept app's code is not known — nothing is sent on a guess
            return ToolOutcome(f"LAB ERROR (no_answer): the labs host did not say what {lab_id} is ({e}) — nothing was "
                               "sent; try again shortly.", status=OutcomeStatus.UNRESOLVED,
                               reason_code="lab_no_answer", world_changed=False)
        if _pst >= 500:
            return _service_reply(_pst, _pdet, context, lab_id)
        if _pst == 200 and isinstance(_pdet, dict):
            det = _pdet
        if _is_app_code(det, a["member"], a["path"]):
            _on_data = _seeded_path(det, src, a["path"])
            if not _on_data:
                return await _publish_put(context, origin, owner, lab_id, a, src, det)
            _seed_note = (f"\n(The app keeps this on /data: {a['path']} is a link there, so it was put to {_on_data}. It is "
                          "live data: no deploy is needed, and none replaces it.)")
            a = {**a, "path": _on_data}
        if src.is_dir():
            out = await _put_tree(context, origin, lab_id, a, src, det=det)      # §4UD F-C: a folder
            from .outcome import with_text as _with_text
            return _with_text(out, f"{out}{_seed_note}") if _seed_note and out.status is OutcomeStatus.OK else out
        if len(data) > PUT_MAX_BYTES:                            # (after the kept app's code: there a deploy ships it)
            return ToolOutcome(f"LAB ERROR (bad_request): {shown_path(context, src)} is over {PUT_MAX_BYTES} bytes, the "
                               "most one `lab put` sends", status=OutcomeStatus.REJECTED,
                               reason_code="lab_bad_request", world_changed=False)
        if str(a["path"]).endswith("/") and "put_into_folder" not in await host_features(context, origin):
            # an older labs host DELETES the folder and leaves a file in its place
            return ToolOutcome(f"LAB ERROR (bad_request): name the file on the member: path={a['path']}{src.name} — "
                               "nothing was sent.", status=OutcomeStatus.REJECTED,
                               reason_code="lab_bad_request", world_changed=False)
        st, body = await _call(context, "PUT", f"/v1/labs/{lab_id}/files", origin=origin, timeout=120,
                               json_body={"member": a["member"], "path": a["path"], "name": src.name,
                                          "content_b64": base64.b64encode(data).decode()})
        if st != 200:
            return _service_reply(st, body, context, lab_id)
        _landed = str(body.get("path") or a["path"])        # the host says where: inside a folder, with the name
        return _with_put_notes(det, _landed, ToolOutcome(
            f"[{lab_id}/{a['member']}] put {shown_path(context, src)} → {_landed} ({body.get('bytes')} bytes){_seed_note}",
            status=OutcomeStatus.OK, world_changed=True), body)

    if action == "get":
        dst, err = _sandbox_path(context, a["sandbox_path"], write=True)
        if err:
            return ToolOutcome(f"LAB ERROR (bad_request): {err}", status=OutcomeStatus.REJECTED,
                               reason_code="lab_bad_request", world_changed=False)
        st, body = await _call(context, "GET", f"/v1/labs/{lab_id}/files", origin=origin, timeout=120,
                               params={"member": a["member"], "path": a["path"]})
        if st == 400 and isinstance(body, dict) and body.get("kind") == "directory":
            return await _get_tree(context, origin, lab_id, a, dst)        # §4UD F-C: the path is a folder
        if st != 200:
            return _service_reply(st, body, context, lab_id)
        if dst.is_dir():
            # (asked after the host's answer since §4UD F-C: a folder on the member goes INTO this folder)
            return ToolOutcome(f"LAB ERROR (bad_request): {shown_path(context, dst)} is a folder and {a['path']} is "
                               "a file — name the file to write; nothing was written",
                               status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
        try:
            data = base64.b64decode(str(body.get("content_b64") or ""))
        except ValueError:
            return ToolOutcome("LAB ERROR (internal): the labs host sent an unreadable file",
                               status=OutcomeStatus.FAILED, reason_code="lab_internal", world_changed=False)
        existed = os.path.lexists(dst)
        try:
            # every component opened O_NOFOLLOW from the workspace root (review 11-05 CRIT: the host call waits up
            # to 120 s between the path check and this write; a link planted in that window wrote lab bytes onto
            # the Mac). A planted link is replaced by the real file, never followed.
            await _ws_write(context, dst, data)
        except WriteRefused as e:
            return ToolOutcome(f"LAB ERROR (bad_request): {e} — nothing was written", status=OutcomeStatus.REJECTED,
                               reason_code="lab_bad_request", world_changed=False)
        except (OSError, ValueError) as e:
            return ToolOutcome(f"LAB ERROR (bad_request): could not write {shown_path(context, dst)} in the workspace "
                               f"({type(e).__name__}: {e})", status=OutcomeStatus.FAILED,
                               reason_code="lab_bad_request", world_changed=False)
        return ToolOutcome(f"[{lab_id}/{a['member']}] got {a['path']} → {shown_path(context, dst)} ({len(data)} bytes, "
                           + ("REPLACED the file that was there" if existed else "now in the workspace") + ")",
                           status=OutcomeStatus.OK, world_changed=True)

    if action == "member":
        o = str(a["op"] or "").strip().lower()
        if o not in MEMBER_OPS:
            return ToolOutcome(f"LAB ERROR (bad_request): op must be one of {', '.join(MEMBER_OPS)}",
                               status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
        st, body = await _call(context, "POST", f"/v1/labs/{lab_id}/members/{a['member']}/{o}",
                               origin=origin, timeout=60)
        if st != 200:
            return _service_reply(st, body, context, lab_id)
        return ToolOutcome(f"[{lab_id}/{a['member']}] {o}: now {body.get('status')}"
                           + (" (isolated from the lab network)" if body.get("isolated") else ""),
                           status=OutcomeStatus.OK, world_changed=True)

    if action in ("logs", "http", "screenshot"):
        _bad = (_int_error("tail", a["tail"], 1, 10**9) if action == "logs" else
                _int_error("port", None if a["port"] in (0, "0") else a["port"], 1, 65535))
        if _bad:
            return ToolOutcome(f"LAB ERROR (bad_request): {_bad}", status=OutcomeStatus.REJECTED,
                               reason_code="lab_bad_request", world_changed=False)

    if action == "screenshot":
        return await _screenshot(context, origin, lab_id, a)

    if action == "logs":
        st, body = await _call(context, "GET", f"/v1/labs/{lab_id}/logs", origin=origin,
                               params={"member": a["member"], "tail": _int(a["tail"], 200, 1, 2000)})
        if st != 200:
            return _service_reply(st, body, context, lab_id)
        return ToolOutcome(f"[{lab_id}/{a['member']} logs]\n" + _cap(str(body.get("logs") or ""), "logs")
                           + ("\n[the labs host kept only the end of a very large log — `lab exec` with tail/grep "
                              "reads the rest on the member]" if body.get("truncated") else ""),
                           status=OutcomeStatus.OK, world_changed=False)

    if action == "http":
        _port = a["port"] if a["port"] not in (None, "", 0, "0") else await _default_port(context, origin, lab_id, a["member"])
        st, body = await _call(context, "POST", f"/v1/labs/{lab_id}/http", origin=origin, timeout=40,
                               json_body={"member": a["member"], "port": _int(_port, 80, 1, 65535),
                                          "path": a["path"] or "/", "method": str(a["method"] or "GET").upper()})
        if st != 200:
            return _service_reply(st, body, context, lab_id)
        if body.get("status") is None:
            return ToolOutcome(f"[{lab_id}/{body.get('member')}:{body.get('port')}{body.get('path')}] "
                               f"no answer yet: {body.get('error')}" + http_no_answer_hint(body),
                               status=OutcomeStatus.FAILED, reason_code="lab_http_no_answer",
                               # a booting app is IN FLUX (a repeat may answer). A listener bound to loopback is
                               # not: the same call fails the same way until the command changes (§4UD r2)
                               world_changed=not body.get("loopback_only"))
        return ToolOutcome(f"[{lab_id}/{body.get('member')}:{body.get('port')}{body.get('path')}] "
                           f"HTTP {body.get('status')}\n" + _cap_head(str(body.get("body_head") or ""), "page")
                           + (f"\n[the answer was cut after {body.get('deadline_s') or 15:g} s — a stream or a slow "
                              "page: this is what had arrived]" if body.get("truncated") else ""),
                           status=OutcomeStatus.OK, world_changed=False)

    if action == "extend":
        if a["ttl_idle_s"] in (None, ""):
            return ToolOutcome("LAB ERROR (bad_request): extend needs ttl_idle_s (seconds)",
                               status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
        _ttl, _terr = ttl_arg(a["ttl_idle_s"])
        if _terr:
            return ToolOutcome(f"LAB ERROR (bad_request): {_terr}", status=OutcomeStatus.REJECTED,
                               reason_code="lab_bad_request", world_changed=False)
        st, body = await _call(context, "POST", f"/v1/labs/{lab_id}/extend", origin=origin,
                               json_body={"ttl_idle_s": _ttl})
        if st != 200:
            return _service_reply(st, body, context, lab_id)
        return ToolOutcome(f"{lab_id}: extended — now expires {_when(body.get('expires_at'))}"
                           + _clamp_note(body),
                           status=OutcomeStatus.OK, world_changed=True)

    if action == "destroy":
        from ..memory.lab_inventory import inventory_for
        _inv0 = inventory_for(context)
        _row0 = _inv0.get(lab_id) if _inv0 is not None else None
        try:
            st, d = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin)
        except LabsNoAnswer as e:            # nothing was deleted yet
            # review 11-05 m7: no DELETE was sent — say so (the generic no-answer text says "may have happened")
            return ToolOutcome(f"LAB ERROR (no_answer): the labs host did not answer the status check before the "
                               f"destroy ({e}); NOTHING was deleted — {lab_id} is as it was. Try again.",
                               status=OutcomeStatus.FAILED, reason_code="lab_no_answer", world_changed=False)
        if (st == 404 and _row0 and not _row0.get("destroyed_at") and not _row0.get("leftovers")
                and _row0.get("host_id") and isinstance(d, dict) and d.get("error") == "unknown_lab"):
            _hnow = await _host_id(context, origin)
            if _hnow and _row0["host_id"] != _hnow:
                if origin != "owner":
                    return _service_reply(st, d, context, lab_id)
                # review 11-05 M2/M3: made on ANOTHER labs host — `lab list` and project teardown keep such a row live
                # (not listed is not gone); only the owner's own destroy closes the record, and it says what it did
                _inv0.record_destroy(lab_id, by="host_changed (closed by the owner)")
                return ToolOutcome(f"{lab_id} was made on labs host {_row0['host_id']}; the configured host is "
                                   f"{_hnow} and does not know it. Its record here is CLOSED (nothing was deleted on "
                                   f"{_row0['host_id']} — if it still runs there, it must be cleared on that host).",
                                   status=OutcomeStatus.OK, world_changed=True)
        if (st == 404 and _row0 and _row0.get("leftovers") and not _row0.get("destroyed_at")
                and (origin != "probe" or _row0.get("owner") == owner)):
            # §4SX D2 r5: destroyed earlier with leftovers — only the DELETE asks the host about them again
            if _row0.get("host_id"):
                _hnow = await _host_id(context, origin)
                if _row0["host_id"] != _hnow:
                    # r6: another host's 404 says nothing about leftovers on the host that made it
                    return ToolOutcome(f"{lab_id} was made on labs host {_row0['host_id']} (the configured host is "
                                       f"{_hnow or 'not answering'}); its leftovers ({_row0['leftovers']}) are "
                                       "there — the operator must clear them on that host.",
                                       status=OutcomeStatus.FAILED, reason_code="lab_leftovers", world_changed=False)
            st2, b2 = await _call(context, "DELETE", f"/v1/labs/{lab_id}", origin=origin, timeout=120)
            left2 = b2.get("leftovers") if isinstance(b2, dict) else None
            if st2 == 200 and left2:
                _inv0.mark_leftovers(lab_id, ", ".join(map(str, left2)))
                return ToolOutcome(f"{lab_id}: the labs host still holds {', '.join(map(str, left2))[:300]} — the "
                                   "operator must clear them on the labs host.", status=OutcomeStatus.FAILED,
                                   reason_code="lab_leftovers", world_changed=False)
            if st2 == 200 or (st2 == 404 and isinstance(b2, dict) and b2.get("error") == "unknown_lab"):
                _inv0.record_destroy(lab_id, by=owner or origin)
                return ToolOutcome(f"{lab_id}: its leftovers are cleared — the lab is fully gone.",
                                   status=OutcomeStatus.OK, world_changed=True)
            return _service_reply(st2, b2, context, lab_id)
        if st != 200:
            return _service_reply(st, d, context, lab_id)
        theirs = str(d.get("owner") or "")
        if origin == "probe" and (theirs != owner or str(d.get("origin") or "") != "probe"):
            # r2 minor 7: the service guards only autopilot; a probe never
            # destroys a lab it did not make
            return ToolOutcome(f"LAB ERROR (not_allowed): {lab_id} belongs to {theirs or 'another owner'}; "
                               "a probe destroys only its own labs.", status=OutcomeStatus.REJECTED,
                               reason_code="lab_not_allowed", world_changed=False)
        params, data_note = {}, ""
        if str(d.get("lifetime") or "") == "kept":
            # code r1 #7: a kept lab is destroyed only with include_kept; its data goes only with the LAST version of
            # the lineage (design D6 H3 — another version may serve from the same data)
            if _kept_refusal(origin, context):
                return ToolOutcome(f"LAB ERROR (not_allowed): {lab_id} is KEPT (production): "
                                   f"{_kept_refusal(origin, context)}.", status=OutcomeStatus.REJECTED,
                                   reason_code="lab_not_allowed", world_changed=False)
            params, data_note = await kept_destroy_params(context, origin, lab_id, str(d.get("lineage") or ""))
        st, body = await _call(context, "DELETE", f"/v1/labs/{lab_id}", origin=origin, params=params or None,
                               timeout=120)
        if st != 200:
            return _service_reply(st, body, context, lab_id)
        if params.get("drop_data") and isinstance(body, dict):
            data_note = " " + kept_data_note(body)
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        left = body.get("leftovers") if isinstance(body, dict) else None
        if left:
            # the host could not remove everything: the lab stays on record, so a project delete still sees it
            if inv is not None:
                inv.mark_leftovers(lab_id, ", ".join(map(str, left)))
            if str(d.get("lifetime") or "") == "kept":
                # review 11-05 m9: its containers are gone even with leftovers — the app runs on it ended too
                await _end_app_runs(context, str(d.get("owner") or ""), origin)
            return ToolOutcome(f"{lab_id} destroyed, but the labs host could not remove: {', '.join(map(str, left))[:300]}"
                               " — the operator must clear them on the labs host.", status=OutcomeStatus.FAILED,
                               reason_code="lab_leftovers", world_changed=True)
        if inv is not None:
            inv.record_destroy(lab_id, by=owner or origin)
        if str(d.get("lifetime") or "") == "kept":
            await _end_app_runs(context, str(d.get("owner") or ""), origin)
        pretty_log("Lab Destroyed", f"{lab_id} ({d.get('template')}) by {origin} {owner or ''}".rstrip(),
                   icon=Icons.LAB_DESTROY)
        note = f" It belonged to {theirs}." if theirs and theirs != owner else ""
        return ToolOutcome(f"{lab_id} destroyed ({d.get('template')}).{note}{data_note}", status=OutcomeStatus.OK,
                           world_changed=True)

    if action == "spec":
        st, body = await _call(context, "GET", f"/v1/labs/{lab_id}/spec", origin=origin)
        if st != 200:
            return _service_reply(st, body, context, lab_id)
        # §5BK: never cut — a recipe without its beginning is no JSON, and the text says "save it"
        recipe = json.dumps(_recipe_without_leaf(body), indent=1)
        if len(recipe) > SPEC_CAP:
            recipe = json.dumps(_recipe_without_leaf(body), separators=(",", ":"))
        if len(recipe) > SPEC_CAP:
            return ToolOutcome(f"LAB ERROR (too_long): the recipe of {lab_id} is {len(recipe)} characters, too long to "
                               "show whole, and a cut one cannot recreate the lab. Keep the inputs of its `lab create` "
                               "in the workspace instead.", status=OutcomeStatus.FAILED,
                               reason_code="lab_spec_too_long", world_changed=False)
        return ToolOutcome("The lab's recipe (save it in the workspace to recreate the lab later):\n" + recipe,
                           status=OutcomeStatus.OK, world_changed=False)
    raise AssertionError(action)


def members_not_ready(d: Dict[str, Any]) -> str:
    """The lines a create adds for members whose readiness check had not passed when the host's wait ended
    ('' = none, or a host that sends no per-member ``ready``)."""
    out = []
    for m in (d.get("members") or []) if isinstance(d, dict) else []:
        # three cases: true = ready; false = its check RAN and failed; null (the key is there, the value is not) =
        # its check never ran before the host's wait ended. A member with no `ready` key declares no check.
        if isinstance(m, dict) and "ready" in m and m.get("ready") is not True:
            cmd = str(m.get("ready_cmd") or "").strip()
            out.append((f"Member {m.get('name')} is NOT READY yet: its service did not accept work when the labs "
                        "host checked it." if m.get("ready") is False else
                        f"Member {m.get('name')} was NOT CHECKED: the labs host's wait ended before its readiness "
                        "check ran, so whether it accepts work is not known.") + " Before using it, look once"
                       + (f" with `lab exec lab_id={d.get('lab_id')} member={m.get('name')} cmd=\"{cmd}\"` (exit 0 = "
                          "ready)" if cmd else f" at `lab logs lab_id={d.get('lab_id')} member={m.get('name')}`")
                       + "; a command sent now may fail to connect.")
    return "\n".join(out)


def _clamp_note(body: Dict[str, Any]) -> str:
    """What create and extend say when the host cut the idle TTL to the lab's maximum (one wording, §4UD G3)."""
    c = body.get("clamped_to_s") if isinstance(body, dict) else None
    return f" (the idle TTL asked for is above this lab's maximum: capped at {c} s)" if c else ""


def http_no_answer_hint(body: Dict[str, Any]) -> str:
    """The line under a "no answer yet" (§4UD G3). The host says ``loopback_only`` when something inside the member
    accepts on 127.0.0.1:<port> while the member's lab address refuses."""
    port = body.get("port")
    if body.get("loopback_only"):
        return (f"\nA process inside the member DOES listen on 127.0.0.1:{port}, but not on the member's lab address "
                f"— it is bound to loopback only. Start it on 0.0.0.0:{port} (flask: `--host 0.0.0.0`; gunicorn: "
                f"`-b 0.0.0.0:{port}`); waiting will not change this.")
    return (f"\nIf it is still starting, look ONCE more after reading its output (`lab logs` / `run logs`). A server "
            f"must listen on 0.0.0.0:{port} — one bound to 127.0.0.1 never answers here.")


#: inventory marks the tool itself wrote after reporting the row once
_QUIET_DESTROYERS = frozenset({"expired", "host_changed"})
#: a lab destroyed by ANOTHER owner key is named in lists for this long
RECENT_DESTROY_S = 24 * 3600


async def _settle_unlisted(context, origin: str, inv, r) -> str:
    """The `lab list` line for a live local row of THIS labs host that the host's list leaves out — asked, not
    assumed (review 11-05 M2: it was retired as "expired" unseen, so leftovers of a lab the host's reaper destroyed
    were never asked about, and project teardown's leftovers pass never ran for it). The row is retired only when the
    host says the lab is gone with nothing left."""
    lid, tpl = r["lab_id"], r.get("template") or ""
    try:
        st, b = await _call(context, "GET", f"/v1/labs/{lid}", origin=origin, timeout=20)
        if st == 200:
            return f"{lid} ({tpl}) — left out of the list, but the labs host still has it ({(b or {}).get('state')})"
        if not (st == 404 and isinstance(b, dict) and b.get("error") == "unknown_lab"):
            return f"{lid} ({tpl}) — left out of the list; the labs host answered HTTP {st} about it (not retired)"
        # no row on the host: a DELETE only reports what is left of it (the host removes nothing it has no row for)
        st, b = await _call(context, "DELETE", f"/v1/labs/{lid}", origin=origin, timeout=60)
    except (LabsUnreachable, LabsNoAnswer) as e:
        return f"{lid} ({tpl}) — left out of the list; the labs host did not answer about it ({e}; not retired)"
    b = b if isinstance(b, dict) else {}
    if st == 200 and b.get("leftovers"):
        inv.mark_leftovers(lid, ", ".join(map(str, b["leftovers"])))
        return (f"{lid} ({tpl}) — destroyed, but the labs host still holds {', '.join(map(str, b['leftovers']))}; "
                f"`lab destroy {lid}` checks again once the operator cleared them")
    if st == 200 or (st == 404 and b.get("error") == "unknown_lab"):
        inv.record_destroy(lid, by="expired")
        return f"{lid} ({tpl}) — gone from the labs host (expired or removed)"
    return f"{lid} ({tpl}) — left out of the list; the labs host answered HTTP {st} about it (not retired)"


async def unlisted_records(context, origin: str = "autopilot", known_host_ok: bool = False) -> Dict[str, Any]:
    """§4WY: READ ONLY — the labs host's own list (every owner) beside the live inventory rows it does not list.
    ``{"asked": bool, "host_labs": int|None, "unlisted": [rows]}``. Not unlisted: a row the host lists, a row made
    after the list was asked, a row with leftovers, a row of ANOTHER labs host (review 11-05 M2: "not listed" is
    not "gone" there) — or with NO host id (a create whose /v1/health failed: it may be another host's; r1 m3).
    ``known_host_ok``: use the host id this process last read (the boot line's) instead of asking /v1/health,
    which takes ~2 s on the labs host (it checks docker, Tor and the firewall; live 12-08) — the health check's
    budget. A stale id only makes rows read as another host's, which are skipped. Two GETs (/v1/health, /v1/labs); never raises."""
    res: Dict[str, Any] = {"asked": False, "host_labs": None, "unlisted": []}
    try:
        if not labs_configured(context):
            return res
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        if inv is None:
            return res
        host_id = (_LAST_HOST_ID.get("id") if known_host_ok else "") or await _host_id(context, origin)
        if not host_id:
            return res
        t_asked = time.time()
        st, body = await _call(context, "GET", "/v1/labs", origin=origin, timeout=20)
        if st != 200 or not isinstance(body, dict) or not isinstance(body.get("labs"), list):
            return res
        listed = {str(l.get("lab_id")) for l in body["labs"] if isinstance(l, dict)}
        res["asked"], res["host_labs"] = True, len(listed)
        res["unlisted"] = [r for r in inv.rows(live_only=True, strict=True)
                           if not (r["lab_id"] in listed or float(r["created_at"]) >= t_asked or r.get("leftovers")
                                   or r.get("host_id") != host_id)]
    except Exception as e:  # noqa: BLE001
        logger.warning("labs host list not read: %s: %s", type(e).__name__, e)
        res["asked"] = False
    return res


async def reconcile_inventory(context, origin: str = "autopilot") -> Dict[str, Any]:
    """§4WY (operator 12-08: the health check said "6 live labs" over 1 on the labs host): close the records of labs
    THIS labs host no longer has, for EVERY owner. `lab list` settles only the lister's own rows, so a lab made by
    a conversation that never listed again stayed "live" in the records for ever (5 of 6 on 12-08). Runs at boot
    and in the 6-hourly store maintenance — never in the health check, which repairs nothing (§4SY).

    Each unlisted row (`unlisted_records`) goes through `_settle_unlisted`: the host is asked about that lab, and
    the row is retired only when the host says it is gone with nothing left.
    Returns ``{"asked", "host_labs", "retired": [ids], "still_open": [ids]}``. Never raises."""
    seen = await unlisted_records(context, origin)
    res: Dict[str, Any] = {"asked": seen["asked"], "host_labs": seen["host_labs"], "retired": [], "still_open": []}
    try:
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        for r in seen["unlisted"]:
            await _settle_unlisted(context, origin, inv, r)
            after = inv.get(r["lab_id"]) or {}
            (res["retired"] if after.get("destroyed_at") else res["still_open"]).append(r["lab_id"])
        if res["retired"]:
            pretty_log("Labs", f"closed {len(res['retired'])} record(s) of labs the labs host no longer has: "
                               + ", ".join(res["retired"]), icon=Icons.LAB_DESTROY)
    except Exception as e:  # noqa: BLE001 — a records pass never breaks its caller
        logger.warning("labs reconcile skipped: %s: %s", type(e).__name__, e)
    return res


async def kept_destroy_params(context, origin: str, lab_id: str, lineage: str,
                              gone: Any = ()) -> Tuple[Dict[str, str], str]:
    """(query params, note) for the DELETE of a KEPT lab — the ONE place that decides about its data (§4UD F13; it
    was written twice, here and in project teardown, and both decided from a list read BEFORE the delete, so a
    keep landing in between lost the shared volume).

    The HOST decides: it is asked to drop the data (``drop_data=1``) and keeps the volumes itself, under its app
    lock, while another kept version of the app exists; its answer says what it did (`kept_data_note`). That holds
    for a host that names ``drop_data_guard`` in /v1/health. A host from before that removes the volumes whatever
    else exists, so for it — and when /v1/health does not answer — the old check stays: drop_data only when the
    host's list shows no other kept lab of the lineage (``gone``: labs this caller already destroyed in the same
    pass — a project teardown — which no longer hold the lineage, whatever a list says)."""
    _gone = {str(g) for g in (gone or ())}
    params = {"include_kept": "1"}
    if "drop_data_guard" in await host_features(context, origin):
        params["drop_data"] = "1"
        return params, ""
    try:
        st_all, b_all = await _call(context, "GET", "/v1/labs", origin=origin)
        others = ([str(x.get("lab_id")) for x in (b_all.get("labs") or []) if isinstance(x, dict)
                   and str(x.get("lab_id")) != lab_id and str(x.get("lifetime") or "") == "kept"
                   and str(x.get("lab_id")) not in _gone
                   and lineage and str(x.get("lineage") or "") == lineage]
                  if st_all == 200 and isinstance(b_all, dict) else None)
    except (LabsUnreachable, LabsNoAnswer):
        others = None
    if others == []:
        params["drop_data"] = "1"
        return params, ""
    return params, (" Its data volume is KEPT: " + (f"{', '.join(others)} of the same app share it."
                                                    if others else "could not check for other versions."))


def kept_data_note(body: Dict[str, Any]) -> str:
    """What the host did with a kept lab's data, from its DELETE answer."""
    gone = body.get("data_volumes_removed") or []
    if gone:
        return (f"Its data went with it ({len(gone)} volume(s); final backup {body.get('final_backup')})."
                + (f" WARNING: {str(body['hook_error'])[:300]}" if body.get("hook_error") else ""))
    return f"Its data was KEPT ({body.get('note') or 'no data volume was removed'})."


async def host_features(context, origin: str) -> frozenset:
    """What the configured labs host says it does by itself (/v1/health ``features``); empty for a host from
    before the field, or when it does not answer. Asked each time: the host can be replaced under a running agent."""
    try:
        hs, h = await _call(context, "GET", "/v1/health", origin=origin, timeout=10)
    except (LabsUnreachable, LabsNoAnswer):
        return frozenset()
    f = h.get("features") if hs == 200 and isinstance(h, dict) else None
    return frozenset(str(x) for x in f) if isinstance(f, (list, tuple)) else frozenset()


async def lab_on_other_host(context, lab_id: str, origin: str = "autopilot") -> str:
    """The labs host id a local row says ``lab_id`` was made on, when that is NOT the configured host. "" = this
    host / no row / no host id on the row. When this host's id is not known yet it is asked (/v1/health); if it does
    not answer, a row WITH a host id counts as other (never "destroyed" on a guess).
    Review 11-05 M3: a 404 from the configured host is not "destroyed" for a lab made elsewhere."""
    try:
        from ..memory.lab_inventory import inventory_for
        inv = inventory_for(context)
        row = inv.get(lab_id) if inv else None
    except Exception:  # noqa: BLE001
        return ""
    hid = str((row or {}).get("host_id") or "")
    if not hid:
        return ""
    now_id = _LAST_HOST_ID.get("id") or await _host_id(context, origin)
    return hid if hid != now_id else ""


def other_host_phrase(other: str) -> str:
    """How a lab made on labs host ``other`` is described when the configured host does not know it (r12: when the
    configured host's own id is unknown, "which this agent cannot reach" may be false — ``other`` can be it)."""
    if _LAST_HOST_ID.get("id"):
        return f"labs host {other}, which this agent cannot reach"
    return (f"labs host {other}; the configured labs host did not say who it is (/v1/health), so it may or may not "
            "be that host — check `lab list` again")


#: the id the configured labs host last gave on /v1/health (read by the `unknown_lab` wording; "" = not known yet)
_LAST_HOST_ID: Dict[str, str] = {}


async def _host_id(context, origin: str) -> str:
    try:
        hs, h = await _call(context, "GET", "/v1/health", origin=origin, timeout=10)
    except (LabsUnreachable, LabsNoAnswer):
        return ""
    hid = str(h.get("host_id") or "") if hs == 200 and isinstance(h, dict) else ""
    if hid:
        _LAST_HOST_ID["id"] = hid
    return hid


#: §4UL: what an OWNER's create may compose beyond a template (the host's OVERRIDE_KEYS, plus `members`)
#: §5BK: what `lab keep` needs, per shipped template (one sentence said "{name} makes it permanent" of every lab: false
#: for a mysql lab, refused for a python app). tests/test_5bk_labs_tool.py checks it against the template files.
KEEP_NEEDS_CMD = ("python-app", "python-pg")
KEEP_NAME_ONLY = ("node-app", "pg-single")
NOT_KEEPABLE = ("mysql-single", "patroni-3", "web")


def _keep_hint(template: str) -> str:
    """The "next step" of a project's new lab."""
    if template in NOT_KEEPABLE:
        return "This lab is temporary: a lab of this template cannot be kept."
    if template == "pg-single":
        return ("To make this database permanent: `lab keep` (params.app {name}) BEFORE loading data; it needs no deploy.")
    app = ("{name}" if template in KEEP_NAME_ONLY else "{name, cmd}, e.g. cmd \"python3 app.py\"" if template in KEEP_NEEDS_CMD
           else "{name, member, port, cmd}")
    return f"To publish an app: `lab keep` (params.app {app}) makes it permanent, then `lab deploy`."


_COMPOSE_KEYS = ("mem_mb", "ports", "cap_add", "cpus", "egress")


async def _create(context, origin: str, owner: str, a: Dict[str, Any]) -> str:
    template = str(a["template"] or "").strip()
    params = a["params"]
    if isinstance(params, str):
        try:
            params = json.loads(params) if params.strip() else {}
        except ValueError:
            params = ValueError       # unreadable: refused below, never sent as {}
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return ToolOutcome("LAB ERROR (bad_request): params must be an object — the template's own params "
                           "(`lab templates` lists them), and for the owner mem_mb / ports / cap_add / cpus / egress "
                           "/ members", status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
    params = dict(params)
    members = params.pop("members", None)
    overrides = {k: params.pop(k) for k in _COMPOSE_KEYS if k in params}
    if (members is not None or overrides) and origin != "owner":
        return ToolOutcome("LAB ERROR (owner_only): a custom lab composition (members, mem_mb, ports, cap_add, cpus, "
                           "egress) is made in the owner's own turns — create from a template as it is.",
                           status=OutcomeStatus.REJECTED, reason_code="lab_owner_only", world_changed=False)
    if members is not None:
        if template:
            return ToolOutcome("LAB ERROR (bad_request): give template OR params.members, not both (to change a "
                               "template's members use params mem_mb / ports / cap_add / cpus / egress).",
                               status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
        if set(overrides) - {"egress"}:
            return ToolOutcome("LAB ERROR (bad_request): with params.members, give mem_mb / ports / cap_add / cpus "
                               "inside each member (only egress is the lab's).", status=OutcomeStatus.REJECTED,
                               reason_code="lab_bad_request", world_changed=False)
        if not isinstance(members, list) or not members:
            return ToolOutcome("LAB ERROR (bad_request): params.members is a list like [{\"name\": \"app\", "
                               "\"image\": \"ghost-lab/node-app:1\", \"mem_mb\": 512, \"ports\": [8080]}] "
                               "(`lab templates` lists the images)", status=OutcomeStatus.REJECTED,
                               reason_code="lab_bad_request", world_changed=False)
    elif not template:
        return ToolOutcome("LAB ERROR (bad_request): create needs template — `lab templates` lists them.",
                           status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
    body: Dict[str, Any] = {"label": a["label"] or "", "purpose": a["purpose"] or "", "owner": owner, "wait": False}
    if members is not None:
        body.update(members=members, egress=overrides.get("egress", "tor"))
        if isinstance(params.get("readiness"), dict):
            body["readiness"] = params.pop("readiness")
        template = "custom"
    else:
        body.update(template=template, params=params)
        if overrides:
            body["overrides"] = overrides
    _ttl, _terr = ttl_arg(a["ttl_idle_s"])
    if _terr:
        return ToolOutcome(f"LAB ERROR (bad_request): {_terr}", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    if _ttl is not None:
        body["ttl_idle_s"] = _ttl
    from ..core.lab_waits import LEAF_ID as _LEAF
    _tag = leaf_tag(_LEAF.get()) if origin == "autopilot" else ""
    if _tag:
        # review r4 #3: a leaf's lab carries the leaf's tag on the HOST, so the leaf's end finds it even when the
        # create was never answered (no inventory row); and it idles out in LEAF_LAB_IDLE_S, not 12 h
        body["purpose"] = f"{str(body['purpose'])[:100]} {_tag}".strip()
        _own_ttl = "ttl_idle_s" not in body
        body.setdefault("ttl_idle_s", LEAF_LAB_IDLE_S)
    else:
        _own_ttl = False
    left = _time_left_s()
    post_t = 150.0 if left is None else max(10.0, min(150.0, left - TURN_RESERVE_S))
    st, d = await _call(context, "POST", "/v1/labs", origin=origin, json_body=body, timeout=post_t)
    if (st not in (200, 201) and _own_ttl and isinstance(d, dict) and d.get("error") == "bad_request"
            and str(d.get("field") or "") == "ttl_idle_s"):
        # review r6: the host's TTL class is shorter than the leaf default (an operator setting) — the TTL was
        # the system's, not the model's: the host's own default it is
        body.pop("ttl_idle_s", None)
        st, d = await _call(context, "POST", "/v1/labs", origin=origin, json_body=body, timeout=post_t)
    if st not in (200, 201):
        return _service_reply(st, d)
    lab_id = str(d.get("lab_id") or "")
    _first = d                                   # the create's own answer (the readiness polls replace `d`)
    host_id = await _host_id(context, origin)
    from ..memory.lab_inventory import inventory_for
    inv = inventory_for(context)
    if inv is not None:
        from ..core.lab_waits import LEAF_ID
        inv.record_create(lab_id, owner=owner, origin=origin, template=template, label=a["label"] or "",
                          purpose=a["purpose"] or "", host_id=host_id, leaf=LEAF_ID.get(),
                          expires_hard=_hard_expiry(d))
        for e in (d.get("evicted") or []):
            # review 11-05 P-m5: an evicted (autopilot) lab is destroyed — its row says so, and by whom
            eid = str(e.get("lab_id") if isinstance(e, dict) else e or "")
            if eid and inv.get(eid) and not inv.get(eid).get("destroyed_at"):
                inv.record_destroy(eid, by="the labs host (evicted to make room for the owner's lab)")
    pretty_log("Lab Created", f"{lab_id} {template} by {origin} {owner or ''}".rstrip(), icon=Icons.LAB_CREATE)
    # readiness: poll, never past the turn's remaining time
    left = _time_left_s()
    budget = CREATE_WAIT_MAX_S if left is None else min(CREATE_WAIT_MAX_S, left - TURN_RESERVE_S)
    t_end = time.monotonic() + max(0.0, budget)
    import asyncio
    while str(d.get("state")) == "creating" and time.monotonic() < t_end:
        await asyncio.sleep(3)
        try:
            st2, d2 = await _call(context, "GET", f"/v1/labs/{lab_id}", origin=origin, timeout=15)
        except (LabsUnreachable, LabsNoAnswer):
            break
        if st2 == 200:
            d = d2
        elif st2 == 404 and isinstance(d2, dict) and d2.get("error") == "unknown_lab":
            # review 11-05 m9: gone WHILE STARTING is a failed build (or an owner create pre-empted it), not a TTL
            _left, _known = None, False
            try:                                   # r12: what a failed build left is asked, as `_settle_unlisted` does
                _sd, _bd = await _call(context, "DELETE", f"/v1/labs/{lab_id}", origin=origin, timeout=30)
                _bd = _bd if isinstance(_bd, dict) else {}
                _left = _bd.get("leftovers") if _sd == 200 else None
                # r13 R6: the record closes only on the host's answer (200 / unknown_lab), never on a guess
                _known = _sd == 200 or (_sd == 404 and _bd.get("error") == "unknown_lab")
            except (LabsUnreachable, LabsNoAnswer):
                pass
            if inv is not None:
                if _left:                          # the row stays LIVE with its leftovers named (§4SX D2 r5)
                    inv.mark_leftovers(lab_id, ", ".join(map(str, _left)))
                elif _known:
                    inv.record_destroy(lab_id, by="create_failed")
            return ToolOutcome(f"LAB ERROR (create_failed): {lab_id} disappeared from the labs host while it was "
                               "starting — its build failed or it was removed. Create a new lab (and read `lab "
                               "templates` if the template may be wrong)."
                               + (f" The labs host still holds {', '.join(map(str, _left))} of it." if _left else
                                  " Nothing of it is left." if _known else
                                  f" The labs host did not say what is left of it — `lab destroy {lab_id}` asks again."),
                               status=OutcomeStatus.FAILED, reason_code="lab_create_failed", world_changed=True)
    state = str(d.get("state"))
    text = _render_lab(d) + _connect_line(d) + (("\n " + _clamp_note(_first).strip()) if _clamp_note(_first) else "")
    if state == "creating":
        text += "\nStill starting — check with `lab status` before using it (the turn's time is limited)."
        return ToolOutcome(text, status=OutcomeStatus.PARTIAL, world_changed=True)
    if state != "ready":
        return ToolOutcome(text + f"\nThe lab is {state}: read `lab logs` for a member, then destroy it.",
                           status=OutcomeStatus.FAILED, reason_code="lab_not_ready", world_changed=True)
    late = members_not_ready(d)
    if late:
        # §4UD F-A: the lab is up, but a member's own service did not accept work when the host's wait ended (the
        # first `psql` right after a create failed on the socket). Said plainly, with the member's own check to run
        # — ONE look, no polling here.
        return ToolOutcome(text + "\n" + late, status=OutcomeStatus.PARTIAL, reason_code="lab_member_not_ready",
                           world_changed=True)
    # §4XO (repeat run, req f265e975): after create the model went straight to `deploy` and got LAB ERROR
    # (not_kept); `keep` already said "Next: `lab deploy`", create said nothing of the order
    if str(d.get("lifetime") or "") == "disposable":
        # §4XQ-1 (req 14ebc765): `keep` is refused for a lab no project owns — the old text sent a conversation's
        # lab down that road every time
        if str(d.get("template") or "") == "static-site":
            text += (f"\nNext: `lab deploy` (params.folder) copies a folder into {STATIC_SITE_ROOT}, which this "
                     "lab's nginx serves at the url above"
                     + ("; `lab keep` (params.app {name}) first makes it a permanent app of the project."
                        if _owned_by_project(d) else " — it stays temporary (only a project's lab can be kept)."))
        elif _owned_by_project(d):
            text += "\n" + _keep_hint(str(d.get("template") or ""))
        else:
            text += ("\nThis temporary lab takes no deploy and cannot be kept (only a project's lab can): "
                     f"`lab put` files to a member. A server: {_run_start(lab_id, _site_member_and_url(d)[0] or '<member>')}.")
    return ToolOutcome(text, status=OutcomeStatus.OK, world_changed=True)


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
#: the labs host refuses a bigger picture itself
SHOT_MAX_BYTES = 2 * 1024 * 1024


async def _screenshot(context, origin: str, lab_id: str, a: Dict[str, Any]) -> ToolOutcome:
    """`lab screenshot lab_id member [port] [path] sandbox_path=<file>.png` (§4UD F-D): the labs host renders the
    member's page in a headless browser on the lab network; the PNG is saved into the workspace by the write path
    of `lab get`, and the result names the file. The model has NOT seen the picture: the result says to look at it
    with the vision tool, as every other tool that makes an image does.

        state                                         | answer
        the page rendered                             | OK: the workspace path, bytes, the page's HTTP status
        the page did not answer the host's probe      | OK, and it says so: the picture shows the browser's error page
        sandbox_path missing / a folder / not *.png   | REJECTED before any host call
        outside the workspace, a released project,
          an unattended build outside its project     | REJECTED by `_sandbox_path` (as `get`)
        the answer is not a PNG, or over 2 MB         | FAILED, nothing written
        a redirect, a bad path, busy, unknown lab     | the host's refusal (`_service_reply`)
        a KEPT lab, unattended work                   | REJECTED before any host call (status only)
        the write fails                               | FAILED, says why"""
    dst, err = _sandbox_path(context, a["sandbox_path"], write=True)
    if not err and dst.is_dir():
        err = f"{shown_path(context, dst)} is a folder — name the .png file to write"
    if not err and dst.suffix.lower() != ".png":
        err = f"sandbox_path must be a .png file (the screenshot is a PNG), not {dst.name!r}"
    if err:
        return ToolOutcome(f"LAB ERROR (bad_request): {err}", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    port = _int(a["port"] if a["port"] not in (None, "", 0, "0") else
                await _default_port(context, origin, a["lab_id"], a["member"]), 80, 1, 65535)
    st, body = await _call(context, "POST", f"/v1/labs/{lab_id}/screenshot", origin=origin, timeout=120,
                           json_body={"member": a["member"], "port": port, "path": a["path"] or "/"})
    if st != 200:
        return _service_reply(st, body, context, lab_id)
    body = body if isinstance(body, dict) else {}
    try:
        png = base64.b64decode(str(body.get("png_b64") or ""), validate=True)
    except ValueError:
        png = b""
    if not png.startswith(_PNG_MAGIC) or len(png) > SHOT_MAX_BYTES:
        return ToolOutcome("LAB ERROR (internal): the labs host sent no usable picture "
                           f"({len(png)} bytes, {'a PNG' if png.startswith(_PNG_MAGIC) else 'not a PNG'}) — nothing "
                           "was written.", status=OutcomeStatus.FAILED, reason_code="lab_internal", world_changed=False)
    existed = os.path.lexists(dst)
    try:
        await _ws_write(context, dst, png)
    except WriteRefused as e:
        return ToolOutcome(f"LAB ERROR (bad_request): {e} — nothing was written", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    except (OSError, ValueError) as e:
        return ToolOutcome(f"LAB ERROR (bad_request): could not write {shown_path(context, dst)} in the workspace "
                           f"({type(e).__name__}: {e})", status=OutcomeStatus.FAILED,
                           reason_code="lab_bad_request", world_changed=False)
    shown = shown_path(context, dst)
    page = body.get("status")
    return ToolOutcome(
        f"[{lab_id}/{a['member']}:{port}{a['path'] or '/'}] screenshot → {shown} ({len(png)} bytes"
        + (", REPLACED the file that was there" if existed else "") + "; "
        + (f"the page answered HTTP {page}" if page is not None else
           "the page did NOT answer the labs host's own request — the picture is most likely the browser's error page")
        + f").\nYou have NOT seen this picture. To say what it shows, look at it first: vision_analysis "
          f"action=describe_picture target=\"{shown}\" (or verify_ui with one question).",
        status=OutcomeStatus.OK, world_changed=True)


#: §4UD F-C: the most files one folder `put`/`get` moves (the labs host's own TREE_MAX_ENTRIES)
TREE_MAX_ENTRIES = 2000
_NO_TREE = ("this labs host moves single files only (an older build) — pack the folder yourself (`tar czf` in the "
            "workspace, `lab put` the archive, `lab exec … tar xzf`), or the reverse for a get")


async def _put_tree(context, origin: str, lab_id: str, a: Dict[str, Any], src: Path,
                    deploy: Optional["_DeployFilter"] = None, sent: Optional[List[str]] = None,
                    det: Optional[Dict[str, Any]] = None) -> ToolOutcome:
    """`lab put` of a workspace FOLDER (§4UD F-C): packed by `tar_folder` — the deploy walk: dir fds, no symlink
    followed, links/devices/fifos skipped and named, `.env*` and DEPLOY_EXCLUDE never sent — and unpacked by the
    host under ``path``, which checks every entry again.

        the workspace folder                       | answer
        regular files and directories              | sent; the result counts the files
        contains links, devices, fifos             | those are skipped and named; the rest is sent
        `.env*`, .git, node_modules, caches        | never sent (the deploy rule)
        over 20 MB, or more than 2000 files+folders | REJECTED, nothing sent
        an unattended build, a folder outside its
          project / a released project             | REJECTED by `_sandbox_path`, as for a file
        the code of a KEPT app                     | never here: `_publish_put`
        a KEPT lab                                 | the owner only (the host's rule for put; unattended work is
                                                   |   refused before any call)
        an older labs host (no /tree)              | REJECTED: how to do it with one archive file"""
    try:
        data, skipped, err = await asyncio.to_thread(tar_folder, src, Path(context.sandbox_dir).resolve(),
                                                     TREE_MAX_ENTRIES, True, deploy)
    except OSError as e:
        return ToolOutcome(f"LAB ERROR (bad_request): {shown_path(context, src)} could not be read "
                           f"({type(e).__name__}: {e}) — try again", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    if err:
        return ToolOutcome(f"LAB ERROR (bad_request): {shown_path(context, src)}: {err} — nothing was sent",
                           status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
    st, body = await _call(context, "PUT", f"/v1/labs/{lab_id}/tree", origin=origin, timeout=180,
                           json_body={"member": a["member"], "path": a["path"],
                                      "archive_b64": base64.b64encode(data).decode()})
    body = body if isinstance(body, dict) else {}
    if st == 404 and "error" not in body:
        return ToolOutcome(f"LAB ERROR (not_supported): {_NO_TREE}.", status=OutcomeStatus.REJECTED,
                           reason_code="lab_not_supported", world_changed=False)
    if st != 200:
        return _service_reply(st, body, context, lab_id)
    if sent is not None:
        sent.extend((await asyncio.to_thread(_archive_facts, data))[0])
    return _with_put_notes(det, a["path"], ToolOutcome(f"[{lab_id}/{a['member']}] put folder {shown_path(context, src)}/ → {a['path']}/ "
                       f"({body.get('entries')} entries, {body.get('bytes')} bytes)"
                       + (f". Skipped (links/devices): {', '.join(_q(x) for x in skipped[:10])}" if skipped else "")
                       + ". Not sent, by rule: .env*, .git, node_modules, virtualenvs, caches, credential files.",
                       status=OutcomeStatus.OK, world_changed=True), body)


def tar_bytes_bounded(data: bytes, limit: int) -> bytes:
    """The archive as plain tar bytes, DECOMPRESSED under a byte bound (§4UD part-2 review m8): the size checks of the
    entries read tar HEADERS, and `tarfile` inflates whatever precedes them — 300 KB of gzip unpacked 300 MB before
    the first check. At most ``limit`` + 1 bytes are ever produced here. ValueError when it is more, or unreadable."""
    import zlib
    if data[:2] != b"\x1f\x8b":
        if len(data) > limit:
            raise ValueError(f"the archive is over {limit} bytes")
        return data
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = d.decompress(data, limit + 1)
    except zlib.error as e:
        raise ValueError(f"the archive cannot be unpacked ({e})") from e
    if len(out) > limit or d.unconsumed_tail:
        raise ValueError(f"the archive unpacks to more than {limit} bytes")
    if not d.eof or d.unused_data.strip(b"\0"):
        # part-2 r2 N3: a gzip cut short gave the files before the cut with no error, and only the first of
        # several gzip streams was read — both are refused here (zero padding after the stream is accepted)
        raise ValueError("the archive is cut short or holds more than one gzip stream")
    return out


def _tree_limit() -> int:
    """Plain tar bytes a folder may come to: its files (DEPLOY_MAX_BYTES) plus a header and padding per entry."""
    return DEPLOY_MAX_BYTES + 2048 * (TREE_MAX_ENTRIES + 2)


def tree_entries(data: bytes) -> Tuple[List[Tuple[str, bytes]], List[str], str]:
    """([(relative path, bytes)], [empty-or-not directory paths], error) of a folder archive from a lab, checked
    BEFORE anything is written — the archive is lab content, and this is the agent's own wall (the labs host filters
    its answer too). One bad entry refuses the whole archive:

    * a name that is absolute, has `..`, a NUL or a backslash, or is empty;
    * anything but a regular file or a directory (symlink, HARD link, device, fifo);
    * two entries whose names are the same after NFKC + case folding (the workspace disk is case-insensitive:
      `A` and `a` are one file), or a file that is also the folder of another entry (`x` and `x/evil`);
    * more than TREE_MAX_ENTRIES entries, or files over DEPLOY_MAX_BYTES together."""
    import io
    import tarfile
    from pathlib import PurePosixPath
    from .file_system import _fold
    files: List[Tuple[str, bytes]] = []
    dirs: List[str] = []
    kinds: Dict[str, str] = {}             # folded path -> "file" | "dir"
    spelled: Dict[str, str] = {}           # folded path (and every folder above it) -> the spelling first seen
    total = n = 0
    try:
        plain = tar_bytes_bounded(data, _tree_limit())
        with tarfile.open(fileobj=io.BytesIO(plain), mode="r:") as tar:
            for ti in tar:
                n += 1
                if n > TREE_MAX_ENTRIES:
                    return [], [], f"the folder has more than {TREE_MAX_ENTRIES} entries"
                raw = str(ti.name or "")
                parts = [p for p in PurePosixPath(raw).parts if p not in (".", "")]
                if raw.startswith("/") or "\x00" in raw or "\\" in raw or not parts or ".." in parts:
                    return [], [], f"entry {_q(raw)} is not a relative path inside the folder"
                if not (ti.isdir() or ti.isfile()):
                    return [], [], f"entry {_q(raw)} is a link or a device"
                rel = "/".join(parts)
                key = "/".join(_fold(p) for p in parts)
                kind = "dir" if ti.isdir() else "file"
                for i in range(1, len(parts) + 1):                   # one spelling per folded path, folders too
                    _pk, _sp = "/".join(_fold(p) for p in parts[:i]), "/".join(parts[:i])
                    if spelled.setdefault(_pk, _sp) != _sp:
                        return [], [], (f"entry {_q(raw)} and {_q(spelled[_pk])} differ only by case or Unicode form "
                                        "— they are ONE path in the workspace")
                if kinds.get(key) == "file" or (kind == "file" and key in kinds):
                    return [], [], f"entry {_q(raw)} is listed twice in the archive"
                for i in range(1, len(parts)):                       # no entry may sit UNDER a file of the archive
                    if kinds.get("/".join(_fold(p) for p in parts[:i])) == "file":
                        return [], [], f"entry {_q(raw)} is inside {_q('/'.join(parts[:i]))}, which the archive also has as a file"
                if kind == "file" and any(k.startswith(key + "/") for k in kinds):
                    return [], [], f"entry {_q(raw)} is a file, and the archive also has entries inside it"
                kinds[key] = kind
                if kind == "dir":
                    dirs.append(rel)
                    continue
                total += int(ti.size)
                if total > DEPLOY_MAX_BYTES:
                    return [], [], f"the folder is over {DEPLOY_MAX_BYTES // (1024 * 1024)} MB"
                files.append((rel, tar.extractfile(ti).read()))
    except (tarfile.TarError, OSError, EOFError, ValueError) as e:
        return [], [], f"the labs host sent an archive that cannot be used ({type(e).__name__}: {str(e)[:120]})"
    return files, dirs, ""


def _tree_place_refusal(context, dst: Path, rel: str, is_dir: bool) -> str:
    """Why the entry ``rel`` of a folder `get` may not land under ``dst`` ('' = it may): `write_refusal` of its FINAL
    path, and nothing in the way — a workspace FILE (or a link) where one of its folders must be is never removed to
    make room, and a folder where the file goes is not replaced."""
    final = dst.joinpath(*rel.split("/"))
    why = write_refusal(context, final)
    if why:
        return why
    walk = dst
    for part in rel.split("/")[:-1]:
        walk = walk / part
        if os.path.lexists(walk) and (walk.is_symlink() or not walk.is_dir()):
            return (f"{_q(shown_path(context, walk), 200)} is a file (or a link) in the workspace and the folder needs a "
                    "directory there — it is not replaced; move it away or name another folder")
    if os.path.lexists(final):
        if final.is_symlink() and is_dir:
            return f"{_q(shown_path(context, final), 200)} is a link in the workspace — a folder is not put through it"
        if not is_dir and final.is_dir() and not final.is_symlink():
            return f"{_q(shown_path(context, final), 200)} is a folder in the workspace and the lab's entry is a file"
        if is_dir and not final.is_dir():
            return f"{_q(shown_path(context, final), 200)} is a file in the workspace and the lab's entry is a folder"
    return ""


async def _get_tree(context, origin: str, lab_id: str, a: Dict[str, Any], dst: Path) -> ToolOutcome:
    """`lab get` of a member's FOLDER into the workspace folder ``sandbox_path`` (§4UD F-C).

        the member's folder / the archive          | answer
        regular files and directories              | every file written and every (empty) folder made under
                                                   |   sandbox_path; the result counts what is on disk
        links, devices, fifos, odd names on the
          member                                   | left out by the host and named (quoted) in the result
        an entry with an absolute name, `..`, a
          backslash, a link/device, a name that
          collides with another after case folding,
          or a file that another entry sits under  | REJECTED, NOTHING written (`tree_entries`)
        an entry whose final path may not be
          written (released project, `.git`, outside
          a build's project) or that needs a
          workspace file/link moved out of its way | REJECTED, NOTHING written — every entry is checked first
        over 20 MB or 2000 entries (unpacked bytes
          are bounded before the archive is read)  | REJECTED (host and agent)
        sandbox_path is an existing FILE           | REJECTED before the folder is fetched
        a write that fails part-way                | FAILED: how many were written, which one failed
        a KEPT lab                                 | the owner only; unattended work is refused before any call
        an older labs host                         | never reaches here (it answers a plain "not a regular file")"""
    if os.path.lexists(dst) and (dst.is_symlink() or not dst.is_dir()):
        return ToolOutcome(f"LAB ERROR (bad_request): {a['path']} is a folder and {shown_path(context, dst)} is a "
                           "file — name a folder to put it in; nothing was written", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    st, body = await _call(context, "GET", f"/v1/labs/{lab_id}/tree", origin=origin, timeout=180,
                           params={"member": a["member"], "path": a["path"]})
    body = body if isinstance(body, dict) else {}
    if st == 404 and "error" not in body:
        return ToolOutcome(f"LAB ERROR (not_supported): {_NO_TREE}.", status=OutcomeStatus.REJECTED,
                           reason_code="lab_not_supported", world_changed=False)
    if st != 200:
        return _service_reply(st, body, context, lab_id)
    try:
        data = base64.b64decode(str(body.get("archive_b64") or ""), validate=True)
    except ValueError:
        data = b""

    def unpack_and_check():
        # off the event loop (part-2 r2 N5: 0.7 s for 1950 entries ran on it); the request's context goes along
        fs, ds, bad = tree_entries(data) if data else ([], [], "the labs host sent no archive")
        if bad:
            return fs, ds, bad, ""
        # EVERY entry's own final path, before the first write (M1): one hit refuses the whole archive
        for rel, is_dir in [(d, True) for d in ds] + [(f, False) for f, _ in fs]:
            why = _tree_place_refusal(context, dst, rel, is_dir)
            if why:
                return fs, ds, "", f"entry {_q(rel)}: {why}"
        return fs, ds, "", write_refusal(context, dst)

    files, dirs, err, refused = await asyncio.to_thread(unpack_and_check)
    if refused:
        return ToolOutcome(f"LAB ERROR (bad_request): {refused} — nothing of the folder was written.",
                           status=OutcomeStatus.REJECTED, reason_code="lab_bad_request", world_changed=False)
    if err:
        return ToolOutcome(f"LAB ERROR (bad_archive): {err} — nothing was written to the workspace.",
                           status=OutcomeStatus.FAILED, reason_code="lab_bad_archive", world_changed=False)
    done = 0
    try:
        _ws_mkdir(context, dst)
        for rel in dirs:
            _ws_mkdir(context, dst.joinpath(*rel.split("/")))
    except (WriteRefused, OSError, ValueError) as e:
        return ToolOutcome(f"LAB ERROR (write_failed): could not make a folder under {shown_path(context, dst)} "
                           f"({type(e).__name__}: {e}) — no file was written.", status=OutcomeStatus.FAILED,
                           reason_code="lab_write_failed", world_changed=None)
    from .file_system import note_project_writes_hook, prepare_project_write_hook
    _paths = [dst.joinpath(*rel.split("/")) for rel, _ in files]
    _root = Path(context.sandbox_dir).resolve()
    if _paths:
        prepare_project_write_hook(_root, _paths[0])    # §4UM round 4: the batch — snapshot once, note once
    _written: list = []
    try:
        for (rel, blob), _p in zip(files, _paths):
            try:
                await _ws_write(context, _p, blob, note=False)
                _written.append(_p)
                done += 1
            except (WriteRefused, OSError, ValueError) as e:
                if _p.exists():                 # round 5: a file cut off mid-write changed the folder too
                    _written.append(_p)
                return ToolOutcome(f"LAB ERROR (write_failed): wrote {done} of {len(files)} file(s) under "
                                   f"{shown_path(context, dst)}, then could not write {_q(rel)} ({type(e).__name__}: {e}).",
                                   status=OutcomeStatus.FAILED, reason_code="lab_write_failed", world_changed=True)
    finally:
        note_project_writes_hook(_root, _written)
    skipped = [str(x) for x in (body.get("skipped") or [])]
    more = body.get("skipped_total")
    return ToolOutcome(f"[{lab_id}/{a['member']}] got folder {a['path']}/ → {shown_path(context, dst)}/ "
                       f"({done} file(s), {len(dirs)} folder(s), {sum(len(b) for _, b in files)} bytes; files of the "
                       "same name were replaced)"
                       + (f". Left out by the labs host (links, devices, odd names): {', '.join(_q(x) for x in skipped[:10])}"
                          + (f" … {more} in all" if isinstance(more, int) and more > 10 else "") if skipped else ""),
                       status=OutcomeStatus.OK, world_changed=True)


def _exec_tag(origin: str) -> str:
    """The tag an unattended build's foreground command carries on the labs host: the leaf's own (`leaf_tag`), so
    that leaf — and no other unattended caller — may cancel it. '' for the owner (who may cancel anything on the
    lab) and for unattended work outside a leaf (which may cancel nothing): only a leaf's turn has a leaf id."""
    try:
        from ..core.lab_waits import LEAF_ID
        return leaf_tag(LEAF_ID.get())
    except Exception:  # noqa: BLE001
        return ""


#: what the labs host says became of a command it was asked to end → the words for it ('' = a host from before the
#: field, or no confirmation in time: never "killed" on a guess)
_CANCEL_OUTCOME = {"killed": "killed",
                   "ended": "it had already ended by itself",
                   "not_killed": "NOT killed: the kill could not be delivered (a paused or broken member?) — it may "
                                 "still be running; `lab member op=restart` ends everything on that member",
                   "": "asked to end; not confirmed yet"}
#: every head the exec path writes after `[<lab>/<member> ` — core/strikes._LAB_EXEC_HEAD_RE must know each one (a
#: head it does not know turns a stored exec result into prose: §4UD part-2 review M3, CANCELLED was missing there)
EXEC_HEADS = ("exit=", "TIMED OUT", "no exit code", "CANCELLED")


async def _cancel(context, origin: str, a: Dict[str, Any]) -> ToolOutcome:
    """`lab cancel lab_id=… [member=…]` (§4UD F-B): end the foreground command(s) running on the lab.

        caller                         | lab                    | answer
        owner                          | any it may touch       | every running command (of `member`, if given) ends
        the leaf that started it       | its project's, not kept| its own commands end (the host matches the leaf's tag)
        another leaf / other unattended| —                      | REJECTED (here when it has no leaf; else the host's 403)
        unattended                     | KEPT                   | REJECTED before any host call (`_autopilot_owner_refusal`)
        a probe                        | a probe's lab          | the probe's own commands
        anyone                         | nothing is running     | OK, "nothing is running", nothing changed
        anyone                         | an older labs host     | REJECTED: that host has no cancel
    """
    lab_id, member = a["lab_id"], str(a["member"] or "").strip()
    if member and not _MEMBER_RE.match(member):
        return ToolOutcome("LAB ERROR (bad_request): member is a member name like `db` (or leave it out to cancel "
                           "every command running on the lab)", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    tag = _exec_tag(origin)
    if origin == "autopilot" and not tag:
        return ToolOutcome("LAB ERROR (not_allowed): unattended work cancels only a command its own build started — "
                           "this request is not a build.", status=OutcomeStatus.REJECTED,
                           reason_code="lab_not_allowed", world_changed=False)
    body: Dict[str, Any] = {}
    if member:
        body["member"] = member
    if tag:
        body["tag"] = tag
    st, r = await _call(context, "POST", f"/v1/labs/{lab_id}/exec/cancel", origin=origin, json_body=body, timeout=30)
    r = r if isinstance(r, dict) else {}
    if st == 404 and "error" not in r:
        return ToolOutcome("LAB ERROR (not_supported): this labs host has no `cancel` (an older build) — the "
                           "command ends at its own timeout, or with `lab member op=restart` / `lab destroy`.",
                           status=OutcomeStatus.REJECTED, reason_code="lab_not_supported", world_changed=False)
    if st != 200:
        return _service_reply(st, r, context, lab_id)
    done = [x for x in (r.get("cancelled") or []) if isinstance(x, dict)]
    where = f"{lab_id}" + (f"/{member}" if member else "")
    if not done:
        return ToolOutcome(f"[{where}] nothing is running — no foreground command to cancel (a `run` job or server "
                           "is stopped with `run stop`).", status=OutcomeStatus.OK, world_changed=False)
    pretty_log("Lab Exec", f"{where} cancel of {len(done)} command(s) by {origin}", icon=Icons.LAB_EXEC)
    lines = [f"- {x.get('member')}: {_q(x.get('cmd') or '', 120)} (ran {x.get('running_s')} s) — "
             + _CANCEL_OUTCOME.get(str(x.get("outcome") or ""), _CANCEL_OUTCOME[""]) for x in done]
    killed = sum(1 for x in done if x.get("outcome") == "killed")
    stuck = [x for x in done if x.get("outcome") == "not_killed"]
    head = (f"[{where}] asked {len(done)} running command(s) to end: {killed} confirmed killed (whole process group)"
            + (f", {len(stuck)} could NOT be killed and may still run" if stuck else "") + ".")
    return ToolOutcome(head + " A killed command's own `lab exec` call answers CANCELLED; what it had done by then "
                       "stays done.\n" + "\n".join(lines),
                       status=OutcomeStatus.FAILED if stuck and not killed else OutcomeStatus.OK,
                       reason_code="lab_cancel_not_killed" if stuck and not killed else None, world_changed=True)


def _run_start(lab_id: str, member: str) -> str:
    """The call that keeps a server running on a lab, whole (§5BK: every text said "start it with `lab exec`")."""
    return f"`run start name=web where={lab_id}/{member} lifetime=server port=8080 command=\"…\"`"


async def _exec(context, origin: str, owner: str, a: Dict[str, Any]) -> str:
    lab_id, member, cmd = a["lab_id"], str(a["member"] or ""), str(a["cmd"] or "")
    if not member or not cmd:
        return ToolOutcome("LAB ERROR (bad_request): exec needs member and cmd", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    want, clamped, _terr = timeout_arg(a["timeout_s"])
    if _terr:
        return ToolOutcome(f"LAB ERROR (bad_request): {_terr}", status=OutcomeStatus.REJECTED,
                           reason_code="lab_bad_request", world_changed=False)
    left = _time_left_s()
    if left is not None:
        room = int(left - TURN_RESERVE_S)
        if room < 5:
            return ToolOutcome("LAB ERROR (no_time): this turn has no time left to run a command; "
                               "say what remains to be done instead.", status=OutcomeStatus.REJECTED,
                               reason_code="lab_no_time", world_changed=False)
        if room < want:
            want, clamped = room, f" (timeout cut to {room} s: the turn's remaining time)"
    body: Dict[str, Any] = {"member": member, "cmd": cmd, "timeout_s": want}
    _tag = _exec_tag(origin)
    if _tag:
        body["tag"] = _tag                      # §4UD F-B: who may `lab cancel` it besides the owner
    if a["workdir"]:
        body["workdir"] = str(a["workdir"])
    if a["stdin"] is not None:
        body["stdin"] = str(a["stdin"])
    st, r = await _call(context, "POST", f"/v1/labs/{lab_id}/exec", origin=origin, json_body=body,
                        timeout=want + 30)
    if st != 200:
        return _service_reply(st, r, context, lab_id)
    dur = r.get("duration_s")
    out, err = str(r.get("stdout") or ""), str(r.get("stderr") or "")
    _transcript(context, owner, lab_id, {"member": member, "cmd": cmd[:2000], "exit_code": r.get("exit_code"),
                                         "timed_out": bool(r.get("timed_out")), "duration_s": dur,
                                         "stdout_tail": out[-2000:], "stderr_tail": err[-2000:]})
    pretty_log("Lab Exec", f"{lab_id}/{member} exit={r.get('exit_code')} {dur}s: {cmd[:80]}", icon=Icons.LAB_EXEC)
    trunc = " (the labs host also cut this stream)"
    body_txt = (("STDOUT:\n" + _cap(out, "stdout") + (trunc if r.get("stdout_truncated") else "") + "\n") if out else "") \
        + (("STDERR:\n" + _cap(err, "stderr") + (trunc if r.get("stderr_truncated") else "") + "\n") if err else "")
    if r.get("cancelled") or r.get("timed_out"):
        # §4UD F-B: ended by `lab cancel`, or by the deadline — no exit code, not a result. ONE sentence about the
        # kill, chosen by `killed` (part-2 r2 N2: "NOT KILLED … may STILL be running" was followed by "the command
        # was killed / ended")
        why = "by `lab cancel`" if r.get("cancelled") else f"by its {want} s deadline"
        word = "CANCELLED" if r.get("cancelled") else "TIMED OUT"
        if r.get("killed") is False:
            fate = (f"NOT KILLED: it was asked to end {why}, but the labs host could not confirm that it ended — it "
                    "may STILL be running on the member (`lab cancel` again, or `lab member op=restart`, ends it).")
        else:
            fate = f"{word}: the command was ended {why}."
        if r.get("timed_out") and not r.get("cancelled"):
            fate += (f" For something that keeps running (a server): {_run_start(lab_id, member)}; for a command of "
                     "over 15 minutes the same with lifetime=job and no port (45 min at most).")
        head = f"[{lab_id}/{member} {EXEC_HEADS[3]} after {dur} s]" if r.get("cancelled") else \
            f"[{lab_id}/{member} {EXEC_HEADS[1]} after {want} s]"
        return ToolOutcome(f"{head}{clamped}\n{fate} It has no exit code, and what it had done by then "
                           f"stays done.\n{body_txt}",
                           status=OutcomeStatus.FAILED,
                           reason_code="lab_cancelled" if r.get("cancelled") else "lab_timed_out", world_changed=True)
    code = r.get("exit_code")
    if not isinstance(code, int):
        return ToolOutcome(f"[{lab_id}/{member} {EXEC_HEADS[2]} {dur}s]{clamped}\n"
                           f"The labs host reported no exit code for this command.\n{body_txt}",
                           status=OutcomeStatus.UNRESOLVED, reason_code="lab_no_exit_code", world_changed=True)
    head = f"[{lab_id}/{member} {EXEC_HEADS[0]}{code} {dur}s]{clamped}\nEXIT CODE: {code}\n"
    if code == 0 and re.search(r"(?<!&)&\s*$", cmd):
        # §5BK (seen): `python3 app.py &` answered exit 0, and the server dropped every request
        body_txt += (f"NOTE: a process left behind with `&` loses its output and may answer nothing. A server: "
                     f"{_run_start(lab_id, member)}.\n")
    # a failing command is booked like `execute`'s: not known to have changed
    # anything, so the repeat guard can see the same failure twice (r3 minor 2)
    return ToolOutcome(head + body_txt, status=OutcomeStatus.OK if code == 0 else OutcomeStatus.FAILED,
                       reason_code=None if code == 0 else "lab_exit_nonzero",
                       world_changed=True if code == 0 else None)


#: the model-facing schema — small (tools render before the system prompt)
LAB_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "lab",
        "description": (
            "Disposable MACHINES on the labs host for the system under test: databases, clusters, servers, root, "
            "ports, network faults. Build in the workspace, RUN here; labs expire: save recipes and results "
            "(`spec`, `get`). The workspace and the browser cannot reach a lab: use exec/http. `templates` "
            "→ `create` (python-pg = app + postgres) → `exec` (`cancel` stops one) → `destroy`. exec is for commands that END; a server, or "
            "a job over 15 min: the `run` tool, where=<lab_id>/<member>. The OWNER may compose: "
            "params mem_mb / ports / cap_add / cpus / egress (a value, or {member: value}), or params.members "
            "[{name, image, mem_mb, ports}] with no template. A PROJECT's lab can be KEPT as production (owner "
            "origin only): `keep` params {app: {name, member, port, cmd, health {http: path|null, tcp}, workdir, "
            "build, subdir}, secrets: [NAMES] (the owner sets the values), lan: true (home network too), cron, backup}; "
            "templates fill what they know; static-site, node-app, pg-single: {name} only. Then `deploy` params "
            "{\"folder\": \"site\", \"subdir\": \"dist\"} (default the project's folder) → a stable tailnet URL "
            "(TCP apps: host:port). Update a kept app ONLY by `deploy` to its lab (a `put` into its code runs one); one "
            "kept lab per app; of databases only pg-single. The app gets $PORT and DATA_DIR=/data: ONLY /data survives "
            "a deploy and is backed up (postgres is stopped for the copy; with postgres a hook's restore_cmd never "
            "runs); params.data_seed moves listed paths there on the first deploy. Deploy ships the folder minus "
            "dotfiles, credentials, agent files and .deployignore's (params.dotfiles: true ships dotfiles), then "
            "builds: requirements.txt → pip into .deps (python3 -I/-E ignore it), package.json → npm ci + npm run build "
            "(params.build: a command, or \"none\"); params.requirements {pip, apt} for the machine. A version that "
            "does not come up is rolled back automatically. A repeated keep changes app fields. "
            "`backup`/`backups`/`restore` (params.backup_id); `app` op=start|stop|restart (after a failed restore: "
            "restore a good backup, or params.reinit: true = use /data as it is)."),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(ACTIONS)},
                "lab_id": {"type": "string", "description": "lab_xxxxxxxx (all actions but templates/create/list)"},
                "template": {"type": "string", "enum": list(LAB_TEMPLATES),
                             "description": "create: the machine template"},
                "params": {"type": "object", "description": "create: the template's params (`templates` lists "
                           "them) — the owner also mem_mb/ports/cap_add/cpus/egress/members; "
                           "keep/deploy/restore: that action's inputs"},
                "label": {"type": "string"},
                "purpose": {"type": "string", "description": "create: one line, why this lab exists"},
                "member": {"type": "string", "description": "exec/put/get/logs/http/member/screenshot: the member name"},
                "cmd": {"type": "string", "description": "exec: a bash command run on the member"},
                "timeout_s": {"type": "integer", "description": "exec: seconds, default 120, max 900"},
                "workdir": {"type": "string"},
                "stdin": {"type": "string"},
                "path": {"type": "string", "description": "put/get: absolute path on the member (a file, or a folder "
                         "for a folder put/get); http: URL path"},
                "sandbox_path": {"type": "string", "description": "put: workspace file or FOLDER to send; get: where "
                                 "to save it (a folder on the member goes into this folder); screenshot: "
                                 "the .png file to write"},
                "op": {"type": "string", "enum": list(MEMBER_OPS), "description": "member: what to do to it; app: start|stop|restart"},
                "port": {"type": "integer", "description": "http/screenshot: the member's port (default: the kept app's port, else the member's first published port, else 80)"},
                "method": {"type": "string", "enum": ["GET", "HEAD"], "description": "http: default GET"},
                "tail": {"type": "integer", "description": "logs: lines (default 200)"},
                "ttl_idle_s": {"type": "integer", "description": "create/extend: idle lifetime in seconds"},
                "all_owners": {"type": "boolean", "description": "list: every lab, not only this conversation's/project's"},
            },
            "required": ["action"],
        },
    },
}


_BOOT_TASKS: set = set()


def start_labs_boot_line(context) -> None:
    """Schedule :func:`labs_boot_line` on the running loop; the task is held
    here (not on the context) until it finishes."""
    import asyncio
    t = asyncio.get_running_loop().create_task(labs_boot_line(context))
    _BOOT_TASKS.add(t)
    t.add_done_callback(_BOOT_TASKS.discard)


async def labs_boot_line(context) -> None:
    """One startup line: labs host, version, health (UNIFIED §11). Runs as a
    background task, so it never raises."""
    try:
        await _labs_boot_line(context)
    except Exception as e:  # noqa: BLE001
        logger.warning("labs boot line failed: %s: %s", type(e).__name__, e)


async def _labs_boot_line(context) -> None:
    host, _ = labs_settings(context)
    if not host:
        return
    if not labs_configured(context):
        pretty_log("Labs", f"labs host {host} set but its key file is empty or unreadable — `lab` is hidden",
                   level="WARNING", icon=Icons.WARN)
        return
    try:
        st, h = await _call(context, "GET", "/v1/health", origin="autopilot", timeout=8)
        if st == 200:
            pretty_log("Labs", f"labs host {host} v{h.get('version')} ok={h.get('ok')} labs={h.get('labs')} "
                               f"ram {h.get('ram_used_mb')}/{h.get('ram_budget_mb')} MB", icon=Icons.LAB_CREATE)
            await reconcile_inventory(context)          # §4WY: records of labs the host no longer has
        else:
            pretty_log("Labs", f"labs host {host} answered {st}: {str(h)[:160]}", level="WARNING", icon=Icons.WARN)
    except LabsUnreachable as e:
        pretty_log("Labs", f"labs host {host} unreachable at boot ({e}) — `lab` stays listed and reports it",
                   level="WARNING", icon=Icons.WARN)
