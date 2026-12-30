"""The running service: one Manager plus its background threads (reaper,
Docker events listener, app supervisor). Built once by api.create_app()."""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from . import cleaning
from . import config as C
from . import templates as T
from .errors import LabError
from .labs import Manager
from .store import Store

log = logging.getLogger("ghost_labs")

#: review §4UD — behaviours a client may rely on only when the host names them in /v1/health:
#:   drop_data_guard — DELETE ?drop_data=1 keeps the data volumes while another kept version of the app exists
#:   exec_free_lock  — destroy and member ops do not wait behind a running foreground exec
#:   put_into_folder — PUT /files takes `name` and puts the file INSIDE a path that is a folder (an older build
#:                     replaced the folder by the file); `published: false` says a put went into a kept app's code
#:   job_env         — a detached exec passes body.env to the job (it always did; named for clients that probe)
FEATURES = ("drop_data_guard", "exec_free_lock", "job_env", "exec_cancel", "member_ready", "tree", "no_switch",
            "put_into_folder")


class ActionLog:
    """JSON lines in /var/lib/ghost-labs/actions.log (contract v1 §10). Never output, never keys.
    Every text field passes the secret redactor BEFORE it is cut to 200 characters (review 11-05 #17:
    an exec `cmd` carrying a secret went to this file and to journald as typed)."""

    def __init__(self, path: Path, redactor: Optional[Callable[[str], str]] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.redactor = redactor

    def _clean(self, v: Any) -> Any:
        if not isinstance(v, str):
            return v
        if self.redactor:
            try:
                v = self.redactor(v)
            except Exception:  # noqa: BLE001 — a broken redactor must not let the text through
                return "<unredactable>"
        return v

    def write(self, lab_id: str, action: str, outcome: str, duration_ms: int = 0, member: str = "",
              origin: str = "", **extra: Any) -> None:
        row = {"ts": round(time.time(), 3), "lab_id": lab_id, "action": action, "member": member,
               "outcome": self._clean(outcome), "duration_ms": duration_ms, "origin": origin}
        for k, v in extra.items():
            v = self._clean(v)
            row[k] = (v[:200] if isinstance(v, str) else v)
        line = json.dumps(row, sort_keys=True)
        log.info(line)
        with self._lock, open(self.path, "a") as f:
            f.write(line + "\n")


class Service:
    def __init__(self, cfg: C.Config, client, templates_dir: Path, state_dir: Path, runner=None,
                 start_threads: bool = True, extra_templates_dir: Optional[Path] = None):
        import subprocess
        self.cfg = cfg
        self.store = Store(Path(state_dir) / "labs.sqlite")
        self.templates, notes = T.load_all(templates_dir, extra_templates_dir)
        for note in notes:
            log.warning("template file in %s is NOT used — %s", extra_templates_dir, note)
        self.mgr = Manager(cfg, self.store, client, self.templates, runner=runner or subprocess.run)
        self.actions = ActionLog(Path(state_dir) / "actions.log", redactor=self.mgr.redact_text)
        self.mgr.actions = self.actions
        self._stop = threading.Event()
        self.threads: Dict[str, threading.Thread] = {}
        self.kept = None
        try:
            from .kept import Kept
            self.kept = Kept(self.mgr)
            self.mgr.kept = self.kept
        except ImportError:
            pass
        if start_threads:
            self.start()

    # -- startup ---------------------------------------------------------
    def start(self) -> None:
        missing = self.mgr.check_firewall()
        if missing:
            raise RuntimeError(("firewall not checked" if self.mgr.firewall_state == "unknown" else
                                "firewall rules missing") + "; refusing to start: " + "; ".join(missing[:3]))
        self.mgr.ensure_infra()
        self.mgr.gateway(start=True)
        for line in self.mgr.reconcile():
            self.actions.write("", "reconcile", line)
        if self.kept:
            self.kept.remove_unfinished_files()
            self.kept.start_all(reason="service_start")
        self._spawn("reaper", self._reaper_loop)
        self._spawn("events", self._events_loop)
        if self.kept:
            self._spawn("apps", self._apps_loop)
        self._spawn("cleaning", self._cleaning_loop)

    def _spawn(self, name: str, fn) -> None:
        t = threading.Thread(target=fn, name=f"ghost-labs-{name}", daemon=True)
        t.start()
        self.threads[name] = t

    def stop(self) -> None:
        self._stop.set()

    # -- loops -----------------------------------------------------------
    def _reaper_loop(self) -> None:
        while not self._stop.wait(int(self.cfg.reaper_interval_s)):
            try:
                for a in self.mgr.reap_once():
                    self.actions.write(a["lab_id"], "reap", a["reason"])
                if self.mgr.firewall_state == "unknown":
                    log.warning("the firewall could not be checked this time; looked at again in the next round")
                elif self.mgr.firewall_state != "ok":
                    log.error("ghost-labs firewall rules are MISSING; creates are refused; re-applying")
                    self.actions.write("", "firewall_missing", "reapply")
                    self.mgr.run([str(C.OPT_DIR / "bin" / "ghost-labs-fw")], capture_output=True, text=True, timeout=60)
                    self.mgr.check_firewall()
            except Exception:  # noqa: BLE001
                log.exception("reaper tick failed")

    def _cleaning_loop(self) -> None:
        """Once a day (the first time an hour after the start): the images and build cache this service left behind.
        Its own thread: Docker may take minutes to say what its build cache holds."""
        wait = 3600
        while not self._stop.wait(wait):
            wait = 86400
            try:
                done = cleaning.clean_own(self.mgr.docker)
                if done["images_removed"] or done["build_cache_removed"] or done.get("error"):
                    self.actions.write("", "cleaning", done.get("error") or "ok", images=len(done["images_removed"]),
                                       build_cache=done["build_cache_removed"], bytes=done["bytes_reclaimed"])
            except Exception:  # noqa: BLE001
                log.exception("cleaning failed")

    def _events_loop(self) -> None:
        """Re-apply routes on container start and network connect (contract v2 §11.10).
        The sweep in the reaper covers events missed while dockerd restarts."""
        while not self._stop.is_set():
            try:
                for ev in self.mgr.docker.events(decode=True, filters={"type": ["container", "network"]}):
                    if self._stop.is_set():
                        return
                    self._on_event(ev)
            except Exception:  # noqa: BLE001
                log.exception("docker events stream broke; reconnecting")
                time.sleep(5)

    def _on_event(self, ev: Dict[str, Any]) -> None:
        action = ev.get("Action") or ev.get("status") or ""
        attrs = (ev.get("Actor") or {}).get("Attributes") or {}
        if ev.get("Type") == "container" and action == "start":
            lab_id, member = attrs.get("ghost.lab.id"), attrs.get("ghost.lab.member")
        elif ev.get("Type") == "network" and action == "connect":
            cid = attrs.get("container", "")
            try:
                c = self.mgr.docker.containers.get(cid)
            except Exception:  # noqa: BLE001
                return
            lab_id, member = (c.labels or {}).get("ghost.lab.id"), (c.labels or {}).get("ghost.lab.member")
        else:
            return
        if not lab_id or not member or not self.store.lab(lab_id):
            return
        try:
            self.mgr.apply_route(lab_id, member)
            if action == "start" and self.kept:
                # its own thread: starting an app waits on the lab lock (up to 60 s) and must not stall events
                threading.Thread(target=self._member_started, args=(lab_id, member), daemon=True,
                                 name=f"ghost-labs-start-{lab_id}").start()
        except LabError as e:
            log.info("event %s for %s/%s deferred: %s", action, lab_id, member, e.message)
        except Exception:  # noqa: BLE001
            log.exception("route apply on event failed for %s/%s", lab_id, member)

    def _member_started(self, lab_id: str, member: str) -> None:
        try:
            self.kept.on_member_start(lab_id, member)
        except LabError as e:
            log.info("app start for %s/%s deferred: %s", lab_id, member, e.message)
        except Exception:  # noqa: BLE001
            log.exception("app start on event failed for %s/%s", lab_id, member)

    def _apps_loop(self) -> None:
        while not self._stop.wait(5):
            try:
                self.kept.tick()
            except Exception:  # noqa: BLE001
                log.exception("app supervisor tick failed")

    # -- health ----------------------------------------------------------
    def health(self) -> Dict[str, Any]:
        from . import __version__
        b = self.mgr.budgets()
        used = self.mgr._used()
        try:
            self.mgr.docker.ping()
            docker = "ok"
        except Exception as e:  # noqa: BLE001
            docker = f"{type(e).__name__}: {e}"[:200]
        mi = C.meminfo()
        self.mgr.check_firewall()   # live, not the last reaper tick
        return {"ok": docker == "ok" and self.mgr.firewall_state == "ok", "version": __version__,
                "host_id": C.host_id(), "ram_budget_mb": b["total"], "ram_used_mb": used["kept"] + used["disposable"],
                "kept_mb": b["kept"], "kept_mb_used": used["kept"], "disposable_mb_used": used["disposable"],
                "mem_available_mb": mi.get("MemAvailable", 0), "disk_free_mb": self.mgr.disk_free_mb(),
                "disk_floor_mb": int(self.cfg.disk_floor_mb),   # agent §4SX D4 r3 #1: what a create needs
                "labs": len(self.mgr._disposable_labs()), "kept_labs": len(self.store.labs()) - len(self.mgr._disposable_labs()),
                "max_labs": self.cfg.max_labs, "docker": docker, "tor": self.mgr.tor_state(),
                "firewall": self.mgr.firewall_state,
                # review 11-05 #5: labs whose bridge the interface rules don't cover (recreate them)
                "legacy_lab_networks": self.mgr.legacy_lab_networks(),
                "apps": self.kept.apps_health() if self.kept else [],
                "url_host": self.cfg.resolved_dns_name,
                # review §4UD: what this build decides by itself, so a client need not (read with a default)
                "features": list(FEATURES)}
