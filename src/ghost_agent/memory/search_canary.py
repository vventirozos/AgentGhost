"""Search-engine canary (§4XK, 2026-12-10, operator: "make a canary mini process for the search pages … like we do
with youtube … so we can automatically maintain the list with the search addresses").

Why: in December dark-web search ran on one engine of four and nothing noticed for weeks — torgle's onion had
moved (301 to a new onion, same form) and torch returned an empty reply to the browser-impersonating client.

**Dark-web engines (active, self-repairing).** Once a day every onion engine is asked one fixed query with the
search code itself (`darkweb_search._query_engine`). An engine with no results is diagnosed:
  * *moved* — its own onion answers 301/302/303/307/308 to ANOTHER v3 onion and the same path/query there returns
    results → the new address is ADOPTED (operator 12-10: auto-adopt + notify). Only the holder of the old onion's
    key can issue that redirect, so it is the engine's own move, not a third party's.
  * *client* — it answers a plain client but not the impersonating one → ``plain_client`` is adopted.
Adoptions are kept in ``$GHOST_HOME/system/search_canary.json`` (``overrides``) and applied by
`darkweb_search._load_engines`; the built-in table in the code is not rewritten. New engines are never added: an
unknown index is a trust decision for the operator.

**Clearnet engines (passive).** They race (the first answer wins, the rest are cancelled), so a canary query
cannot judge them all; real traffic already logs every engine's outcome per wave (``| engines: …``). The canary
reads the last ``CLEAR_WINDOW_DAYS`` of the durable log: an engine with ``CLEAR_MIN_TRIED`` finished tries and no
results is ``failing``.
``EXPECTED_BLOCKED`` engines (refused at Tor exits for months) are reported only when they WIN again.

**Announcing.** One ``notify`` activity per transition (→ Slack DM): an adoption at once; ``failing`` only when
two consecutive runs agree (one bad circuit is not news); recovery once. A steady state says nothing.
``GHOST_SEARCH_CANARY_HOURS`` (default 24; 0 disables), first run ``GHOST_SEARCH_CANARY_BOOT_DELAY_S`` (default
900) after boot; a task on the agent's own loop (file work in threads), never started while a foreground turn
runs, never overlapping itself.
"""
from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger("GhostAgent")

PHASE = "search_canary"
QUERY = "bitcoin"                          # every onion index has results for it
CLEAR_WINDOW_DAYS = 3
EXPECTED_BLOCKED = frozenset({"duckduckgo", "brave"})
#: §5BL: fewer finished tries than this say nothing about an engine. A slow, healthy one is cut off by a faster
#: winner nearly every time; one connection error in three days was announced as "failing"
CLEAR_MIN_TRIED = 10
IGNORED_CLEAR = frozenset({"wikipedia"})   # a supplement that never wins a wave by design
_V3_ONION_RE = re.compile(r"^[a-z2-7]{56}\.onion$")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


INTERVAL_S = _env_float("GHOST_SEARCH_CANARY_HOURS", 24.0) * 3600.0
BOOT_DELAY_S = _env_float("GHOST_SEARCH_CANARY_BOOT_DELAY_S", 900.0)


# ── persistence ─────────────────────────────────────────────────────────────

def home_state_path() -> Path:
    home = os.environ.get("GHOST_HOME") or os.path.expanduser("~/Data/AI/Data")
    return Path(home) / "system" / "search_canary.json"


def load_state(path: Optional[Path] = None) -> Dict:
    path = path or home_state_path()
    for cand in (path, path.with_suffix(path.suffix + ".bak")):
        try:
            if cand.exists():
                d = json.loads(cand.read_text(encoding="utf-8") or "{}")
                if isinstance(d, dict):
                    d.setdefault("engines", {})
                    d.setdefault("overrides", {})
                    return d
        except Exception as exc:  # noqa: BLE001
            logger.warning("search canary state unreadable (%s): %s", cand.name, exc)
    return {"last_run": 0.0, "engines": {}, "overrides": {}}


def save_state(st: Dict, path: Optional[Path] = None) -> None:
    path = path or home_state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
        if path.exists():
            os.replace(path, path.with_suffix(path.suffix + ".bak"))
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("search canary state not saved: %s", exc)


def engine_overrides() -> Dict[str, Dict]:
    """``{engine name: {"url"?, "plain_client"?}}`` adopted by the canary (read by `darkweb_search`). Review r1:
    an adoption records the built-in url it replaced (``from_url``) and stops applying once the code's url
    differs — a later fix in the code wins over a stale adoption."""
    try:
        from ..tools.darkweb_search import _DEFAULT_ONION_ENGINES
        builtin = {e["name"]: e["url"] for e in _DEFAULT_ONION_ENGINES}
        ov = load_state().get("overrides") or {}
        out = {}
        for k, v in ov.items():
            if not isinstance(v, dict):
                continue
            if v.get("from_url") and builtin.get(k) and v["from_url"] != builtin[k]:
                continue
            out[str(k)] = {kk: vv for kk, vv in v.items() if kk in ("url", "plain_client")}
        return out
    except Exception:  # noqa: BLE001
        return {}


# ── dark-web probe ──────────────────────────────────────────────────────────

def _with_host(url: str, host: str) -> str:
    p = urlsplit(url)
    return urlunsplit((p.scheme, host, p.path, p.query, p.fragment))


async def _redirect_target(url: str, proxy: str) -> str:
    """The v3 onion host the engine's own onion redirects to ('' when none)."""
    try:
        import curl_cffi.requests as creq
        async with creq.AsyncSession(proxies={"http": proxy, "https": proxy}, timeout=60) as c:
            r = await c.get(url, allow_redirects=False)
        loc = str(r.headers.get("location") or "")
        if r.status_code not in (301, 302, 303, 307, 308) or not loc:
            return ""
        old, new = urlsplit(url).hostname or "", urlsplit(loc).hostname or ""
        if new and new != old and _V3_ONION_RE.match(new) and _V3_ONION_RE.match(old):
            return new
    except Exception:  # noqa: BLE001
        return ""
    return ""


async def _probe_darkweb(proxy: str, query_engine=None, redirect_target=None) -> Dict[str, Dict]:
    from ..tools import darkweb_search as dws
    query_engine = query_engine or dws._query_engine
    redirect_target = redirect_target or _redirect_target

    async def _count(e: Dict) -> int:
        """Results for ``e``; the circuit breaker is bypassed (live 12-10 22:40: open breakers made three engines
        "0 results" in 0.05 s) and a miss is retried once on a fresh circuit (one slow exit is not a verdict)."""
        for _ in range(2):
            try:
                try:
                    n = len(await query_engine(e, QUERY, proxy, bypass_breaker=True) or [])
                except TypeError:                     # a test double without the keyword
                    n = len(await query_engine(e, QUERY, proxy) or [])
            except Exception:  # noqa: BLE001
                n = 0
            if n:
                return n
        return 0

    builtin = {b["name"]: dict(b) for b in dws._DEFAULT_ONION_ENGINES}

    async def one(e: Dict) -> Dict:
        n = await _count(e)
        if n:
            return {"results": n}
        base = builtin.get(e["name"])
        if base and (base["url"] != e["url"] or bool(base.get("plain_client")) != bool(e.get("plain_client"))):
            n0 = await _count(base)                       # review r1: an adoption that died — try the built-in
            if n0:
                return {"results": n0, "drop": True, "why": "back on its built-in address/client"}
        url = e["url"].format(q=QUERY)
        new_host = await redirect_target(url, proxy)
        if new_host:
            moved = dict(e, url=_with_host(e["url"], new_host))
            n2 = await _count(moved)
            if n2:
                return {"results": n2, "adopt": {"url": moved["url"], "from_url": (base or e)["url"]},
                        "why": f"moved to {new_host[:16]}…"}
        if not e.get("plain_client"):
            n3 = await _count(dict(e, plain_client=True))
            if n3:
                return {"results": n3, "adopt": {"plain_client": True, "from_url": (base or e)["url"]},
                        "why": "answers a plain client only"}
        return {"results": 0}

    engines = dws._load_engines()
    outs = await asyncio.gather(*[one(e) for e in engines])
    return {e["name"]: o for e, o in zip(engines, outs)}


# ── clearnet (passive) ──────────────────────────────────────────────────────

_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2}) \d{2}:\d{2}:\d{2} ")
_ENGINES_RE = re.compile(r" \| engines: ((?:[\w.-]+=[\w-]+ ?)+)\s*$")


def clearnet_tally(paths: Optional[List[str]] = None, days: int = CLEAR_WINDOW_DAYS,
                   today: Optional[_dt.date] = None) -> Dict[str, Dict[str, int]]:
    home = os.environ.get("GHOST_HOME") or os.path.expanduser("~/Data/AI/Data")
    base = os.path.join(home, "system", "ghost-agent.log")
    paths = paths if paths is not None else [p for p in (base + ".1", base) if os.path.exists(p)]
    since = (today or _dt.date.today()) - _dt.timedelta(days=days)
    out: Dict[str, Dict[str, int]] = {}
    for p in paths:
        try:                                        # review r1: a rotated file older than the window is skipped
            if _dt.date.fromtimestamp(os.path.getmtime(p)) < since:
                continue
        except OSError:
            continue
        try:
            fh = open(p, encoding="utf-8", errors="replace")
        except OSError:
            continue
        with fh:
            for line in fh:
                e = _ENGINES_RE.search(line)
                if not e or "darkweb" in line:
                    continue
                m = _DATE_RE.match(line)
                if not m or _dt.date(int(m[1]), int(m[2]), int(m[3])) < since:
                    continue
                for tok in e.group(1).split():
                    name, _, outcome = tok.partition("=")
                    name = name.removesuffix("-h")
                    d = out.setdefault(name, {})
                    d[outcome] = d.get(outcome, 0) + 1
    return out


def clearnet_verdicts(tally: Dict[str, Dict[str, int]]) -> Dict[str, Dict]:
    v = {}
    for name, d in tally.items():
        if name in IGNORED_CLEAR:
            continue
        wins = d.get("win", 0)
        tried = sum(n for k, n in d.items() if k not in ("unfinished", "abandoned", "late"))
        if name in EXPECTED_BLOCKED and not wins:
            continue
        # a page of results that did not fit the question was still read: the engine works. "empty" is not
        # such a sign: an engine that changed its page answers empty every time
        works = wins + d.get("low-relevance", 0) + d.get("off-topic", 0)
        if tried < CLEAR_MIN_TRIED and not works:
            continue                        # (nearly) always cancelled by a faster winner: no evidence
        v[name] = {"results": works, "tried": tried}
    return v


# ── folding a run into the state ────────────────────────────────────────────

def apply_run(st: Dict, dark: Dict[str, Dict], clear: Dict[str, Dict], *, now: float,
              record: Optional[Callable[[str, str, str, dict], object]] = None) -> List[str]:
    """Update ``st`` in place; return the messages announced. Adoptions are announced at once, a failure once
    two consecutive runs agree, a recovery once."""
    msgs: List[str] = []

    def _say(msg: str, meta: Dict) -> bool:
        if record is None:
            msgs.append(msg)
            return True
        ok = record(PHASE, msg, "notify", meta) is not False
        if ok:
            msgs.append(msg)
        return ok

    for kind, runs in (("dark-web", dark), ("clearnet", clear)):
        for name, r in runs.items():
            e = st["engines"].setdefault(name, {"state": "ok", "since": now, "announced": "ok", "fails": 0})
            e["kind"], e["results"], e["checked"] = kind, int(r.get("results") or 0), now
            if r.get("drop"):
                st["overrides"].pop(name, None)
                _say(f"Search canary: {kind} engine {name} {r.get('why')} — the earlier adoption was dropped, "
                     f"{e['results']} results now.", {"engine": name, "dropped": True})
            if r.get("adopt"):
                st["overrides"].setdefault(name, {}).update(r["adopt"])
                _say(f"Search canary: {kind} engine {name} {r.get('why')} — adopted automatically, "
                     f"{e['results']} results now.", {"engine": name, "adopted": r["adopt"]})
            if e["results"] > 0:
                e["fails"] = 0
                if e["state"] != "ok":
                    e["state"], e["since"] = "ok", now
                if e["announced"] != "ok":
                    if _say(f"Search canary: {kind} engine {name} works again ({e['results']} results).",
                            {"engine": name, "state": "ok"}):
                        e["announced"] = "ok"
                continue
            e["fails"] = int(e.get("fails") or 0) + 1
            if e["fails"] >= 2 and e["state"] != "failing":
                e["state"], e["since"] = "failing", now
            if e["state"] == "failing" and e["announced"] != "failing":
                detail = (f"no results on {e['fails']} daily checks in a row" if kind == "dark-web"
                          else f"no results in {r.get('tried', 0)} tries over {CLEAR_WINDOW_DAYS} days")
                if _say(f"Search canary: {kind} engine {name} is failing — {detail}. It was not changed.",
                        {"engine": name, "state": "failing"}):
                    e["announced"] = "failing"
    st["last_run"] = now
    return msgs


# ── scheduling from the biological tick ────────────────────────────────────

_lock = threading.Lock()
_running = False
_process_start_monotonic = time.monotonic()


def due(st: Dict, *, now: float, monotonic_now: float, boot_monotonic: float) -> bool:
    if INTERVAL_S <= 0:
        return False
    if monotonic_now - boot_monotonic < BOOT_DELAY_S:
        return False
    last = float(st.get("last_run") or 0.0)
    return last > now or now - last >= INTERVAL_S


async def run_once_async(tor_proxy: str, record=None) -> List[str]:
    """One full check ON THE CALLER'S LOOP (review r1: a private loop in a thread re-bound the shared onion
    fetch limiter `_onion_gate`); file and log work goes to worker threads."""
    st = await asyncio.to_thread(load_state)
    from ..tools.darkweb_search import _normalize_tor_proxy
    tor_proxy = _normalize_tor_proxy(tor_proxy)   # §4XK live 23:04: the agent's socks5:// resolved onions locally → all 0
    dark = await _probe_darkweb(tor_proxy)
    clear = clearnet_verdicts(await asyncio.to_thread(clearnet_tally))
    msgs = apply_run(st, dark, clear, now=time.time(), record=record)
    await asyncio.to_thread(save_state, st)
    return msgs


def maybe_run(agent, *, force: bool = False) -> bool:
    """Called from the async biological tick (~60 s). Cheap when nothing is due; starts one task on the
    running loop."""
    global _running
    ctx = getattr(agent, "context", None)
    if ctx is None:
        return False
    lc = getattr(ctx, "llm_client", None)
    if not force and (getattr(lc, "foreground_tasks", 0) > 0 or getattr(lc, "foreground_requests", 0) > 0):
        return False
    if not force and not due(load_state(), now=time.time(), monotonic_now=time.monotonic(),
                             boot_monotonic=_process_start_monotonic):
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    with _lock:
        if _running:
            return False
        _running = True

    async def _task():
        global _running
        try:
            from ..utils.logging import Icons, pretty_log

            def _record(phase, msg, severity, meta):
                log_obj = getattr(ctx, "activity_log", None)
                if log_obj is not None and hasattr(log_obj, "record"):
                    return log_obj.record(phase, msg, severity=severity, **meta)
                rec = getattr(agent, "_record_autonomous_activity", None)
                if callable(rec):
                    rec(phase, msg, severity=severity, **meta)
                    return True
                return False
            proxy = str(getattr(ctx, "tor_proxy", "") or "socks5h://127.0.0.1:9050")
            msgs = await run_once_async(proxy, record=_record)
            st = await asyncio.to_thread(load_state)
            summary = ", ".join(f"{n}={e.get('results', 0)}" for n, e in sorted(st["engines"].items()))
            pretty_log("Search Canary", (" · ".join(msgs) + " · " if msgs else "") + summary,
                       level="WARNING" if msgs else "INFO", icon=Icons.WARN if msgs else Icons.OK)
        except Exception as exc:  # noqa: BLE001 — the canary must never break the tick
            logger.warning("search canary run failed: %s", exc)
        finally:
            with _lock:
                _running = False

    try:
        agent._search_canary_task = loop.create_task(_task())      # a reference, so it is not collected
    except Exception as exc:  # noqa: BLE001
        with _lock:
            _running = False
        logger.warning("search canary task not started: %s", exc)
        return False
    return True
