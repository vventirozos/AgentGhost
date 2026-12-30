"""Old images and build cache of this service (never a volume, a container, or what others made).

What is ours is written down when it is made: `ghost-labs build-images` records in ``built.json`` the image each
of its tags pointed to before (two builds back: the one just replaced keeps a tag, ``<tag>-prev``, for a rollback)
and the build cache entries its builds added. Only recorded ids are ever removed, one at a time, never with force:

    recorded image that carries a tag, or that any container uses (running or not) | stays, looked at again tomorrow
    recorded build cache used in the last CACHE_KEEP_S, or in use                   | stays
    anything not in the record (made by others, or before this record existed)      | never touched
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config as C

log = logging.getLogger("ghost_labs")

#: the tag of the image a rebuild replaced: `docker tag ghost-lab/pg:19-prev ghost-lab/pg:19` goes back
PREV = "-prev"
HELD = "-held"          # the image from before, while its successor is built
CACHE_KEEP_S = 30 * 86400


@contextmanager
def _record(path: Optional[Path] = None):
    """The record, held against the other process (the CLI adds, the service removes), written back whole."""
    path = path or C.STATE_DIR / "built.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            rec = json.loads(path.read_text())
            rec = {k: [str(x) for x in rec.get(k) or []] for k in ("images", "cache")}
        except (OSError, ValueError, AttributeError):
            rec = {"images": [], "cache": []}         # no record, or not readable: nothing is ours
        before = json.dumps(rec)
        yield rec
        if json.dumps(rec) != before:
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, path)


def note_built(images: List[str], cache: List[str], path: Optional[Path] = None) -> None:
    with _record(path) as rec:
        for key, new in (("images", images), ("cache", cache)):
            rec[key] += [x for x in new if x and x not in rec[key]]


def cache_entries(api) -> List[Dict[str, Any]]:
    """The build cache's entries, without asking Docker to measure every volume (what a plain `df` does)."""
    r = api._get(api._url("/system/df"), params={"type": "build-cache"})
    return api._result(r, json=True).get("BuildCache") or []


def _age_s(entry: Dict[str, Any]) -> float:
    t = str(entry.get("LastUsedAt") or entry.get("CreatedAt") or "")[:19]
    try:
        return time.time() - datetime.strptime(t, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return 0.0                                     # not known: young


def _missing(e: BaseException) -> bool:
    return getattr(getattr(e, "response", None), "status_code", None) == 404 or type(e).__name__ in ("NotFound", "ImageNotFound")


def clean_own(docker, path: Optional[Path] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"images_removed": [], "build_cache_removed": 0, "bytes_reclaimed": 0}
    with _record(path) as rec:
        try:
            if rec["images"]:
                used = {str(c.attrs.get("Image") or "") for c in docker.containers.list(all=True)}
                rec["images"] = [i for i in rec["images"] if not _remove_image(docker, i, used, out)]
            if rec["cache"]:
                rec["cache"] = _remove_cache(docker.api, rec["cache"], out)
        except Exception as e:  # noqa: BLE001 — Docker slow or failing: tomorrow again
            out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def _remove_image(docker, iid: str, used: set, out: Dict[str, Any]) -> bool:
    """True when the image is gone (now or before): its id leaves the record."""
    try:
        img = docker.images.get(iid)
        if img.tags or iid in used:
            return False
        size = int((img.attrs or {}).get("Size") or 0)
        docker.images.remove(iid, force=False, noprune=True)      # noprune: its untagged parents may be another's
    except Exception as e:  # noqa: BLE001 — 409: something builds on it or uses it
        if not _missing(e):
            log.info("old image %s stays: %s", iid[:19], e)
        return _missing(e)
    out["images_removed"].append(iid)
    out["bytes_reclaimed"] += size
    return True


def _remove_cache(api, ours: List[str], out: Dict[str, Any]) -> List[str]:
    entries = {str(x.get("ID")): x for x in cache_entries(api)}
    left = [i for i in ours if i in entries]
    for i in list(left):
        if entries[i].get("InUse") or _age_s(entries[i]) < CACHE_KEEP_S:
            continue
        r = api._result(api._post(api._url("/build/prune"), params={
            "all": "true", "filters": json.dumps({"id": [i]})}), json=True)
        gone = [str(x) for x in r.get("CachesDeleted") or []]
        out["build_cache_removed"] += len(gone)
        out["bytes_reclaimed"] += int(r.get("SpaceReclaimed") or 0)
        if any(g not in ours for g in gone):
            # this Docker did not keep to the one id it was given: never asked again
            log.error("the build cache prune removed entries that were not asked for; cache cleaning is given up")
            out["error"] = "docker pruned more build cache than asked; cache cleaning is given up"
            return []
        if i in gone:
            left.remove(i)
    return left
