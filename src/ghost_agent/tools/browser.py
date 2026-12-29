"""Native headless-browser tool.

Wraps Playwright inside the sandbox so the LLM can navigate, extract
text, click, and screenshot without having to hand-write async
Playwright code. Compared to the stateful-Jupyter escape hatch documented
in prompts.py, this tool:

  1. Is the canonical path for the 80%-case scrape/interact flow; the
     LLM doesn't have to remember `await async_playwright().start()` vs
     `async with`, top-level-await rules, or cleanup order.
  2. Forces DNS-over-SOCKS via Chromium args (`--proxy-server` +
     `--host-resolver-rules`) so the browser path can't leak DNS to the
     host resolver even if the LLM forgets — the biggest footgun on the
     stateful-kernel path.
  3. Persists session state (cookies, localStorage) AND the last-
     navigated URL across tool calls, via Chromium's
     `launch_persistent_context(user_data_dir=...)` + a `.last_url`
     sidecar inside the profile dir. So the LLM can chain
     navigate → extract_text → click → screenshot without re-passing
     `url` each time: a subsequent op without an explicit `url` falls
     back to the sidecar and re-navigates under the hood.
  4. Fails loudly: each op exits non-zero on Playwright error so the
     planner sees the failure, rather than silently continuing with a
     half-dead page. When NO URL is available (no arg, no sidecar), the
     runner emits a clear "pass url=... or call navigate first" error
     rather than querying against an empty about:blank page.

All execution stays inside the Docker sandbox — same as the stateful
path. This tool is just a thin JSON-over-subprocess wrapper around a
tiny Playwright runner script.
"""

import asyncio
import json
import logging
from pathlib import Path
import os
import re
import time
from typing import Dict, Optional
from urllib.parse import urlparse as _urlparse

from ..utils.logging import Icons, pretty_log
from .file_system import _get_safe_path, _to_container_path
from .outcome import ToolOutcome
from .browser_routes import (  # §4HB / §4HH
    _deterministic_error_route, blocked_page_reason, blocked_page_hint)
from .browser_routes import _is_own_host as _is_own_host_url

logger = logging.getLogger("GhostAgent")

# Persistent per-sandbox browser profile — lives inside the sandbox
# workspace so it survives across turns / tool calls but doesn't leak
# onto the host filesystem outside GHOST_SANDBOX_DIR.
from .browser_support import _BROWSER_PROFILE_DIR, _INTERACT_ONLY_ACTIONS, run_action_as_interact  # noqa: E402 — one definition; §4SH


def _interact_read_failed(parsed) -> bool:
    """An interact whose page was NOT read: the sequence aborted, or its last
    goto failed / landed on a refusal page (§4LP: those were booked "pulled")."""
    if not isinstance(parsed, dict) or parsed.get("aborted"):
        return True
    gotos = [r for r in (parsed.get("actions") or []) if isinstance(r, dict) and r.get("action") == "goto"]
    if not gotos:
        return False
    last = gotos[-1]
    return (not last.get("ok")) or bool(blocked_page_reason(goto_page_view(parsed.get("actions") or [], last)))


_BROWSER_RUNNER_FILENAME = ".browser_runner.py"
from .browser_support import ensure_runner_file as _ensure_runner_file, preview_cap_chars   # §4OE-5, §4OG-5
from .browser_support import (_note_sandbox_down, _sandbox_down_recently, _sandbox_down_result,   # §4PC
                              _links_block, _last_url_conv_filename, _new_nonce, _parse_runner_output,
                              text_block, goto_page_view)                              # §4UY N5

# Serializes Chromium launches against the shared persistent profile dir.
# `launch_persistent_context` takes an exclusive SingletonLock on its
# user-data-dir; when the agent fires several browser tool-calls in one
# turn (e.g. navigate three URLs at once), the concurrent Chromium
# processes contend for that lock and the losers SIGSEGV / TargetClosed —
# 2 of 3 succeed, the rest crash (verified). We can't just hand each op
# its own profile: the persistent profile is what gives cross-op cookie/
# session continuity and the `.last_url` sidecar. So instead we serialize
# launches — browser ops queue and run one at a time. They're seconds-long
# and inherently single-writer, so this is the correct semantics, not a
# perf regression. Module-global so it spans all tool_browser calls in the
# (single-event-loop) agent process.
_BROWSER_PROFILE_LOCK = asyncio.Lock()
_MAX_INTERACT_ACTIONS = 60
from .browser_support import (  # noqa: E402 — §4LN helpers, re-exported
    _exec_holding_lock, _overwrite_refusal, fresh_shot_path as _fresh_shot_path, log_launch_race, log_profile_settle,
    _UNSEEN_SCREENSHOT_NOTE, _runner_failure_hint, budget_used_up_line, _log_runner_failure, runner_cmd, _last_url_filename, _runner_first_url, interact_notes, no_effect_line, _note_shot)
_STEP_WAIT_KEYS = ("ms", "timeout_ms", "wait_for_hidden_ms", "settle_ms", "post_click_ms")


_MAX_TEXT_CHARS = 64 * 1024  # ~16k tokens — more than enough for LLM reasoning


def _wallclock_ceiling_s() -> int:
    """The ONE wall-clock ceiling for a browser call (§4GI, 2026-09-13).

    `timeout_ms` is model-supplied and was unclamped, and `interact`
    multiplied it by the action count: `timeout_ms=3600000`, or 60 actions
    at the default 30 s, held `_BROWSER_PROFILE_LOCK` for up to an hour and
    queued every other conversation's browser call behind it. `execute`
    caps at 600 s; so does this. Env-overridable (`GHOST_BROWSER_WALLCLOCK_S`),
    floored at 60 s so the subprocess slack below stays meaningful."""
    try:
        v = int(os.environ.get("GHOST_BROWSER_WALLCLOCK_S", "600"))
    except (TypeError, ValueError):
        v = 600
    return max(60, v)


#: Slack the subprocess gets over the in-runner timeout, so a genuinely hung
#: browser produces a runner-level error rather than a sandbox-level kill.
_SUBPROCESS_SLACK_S = 30


def _bounded_subprocess_timeout(effective_timeout_ms: int) -> int:
    """Seconds the sandbox exec may wait: the runner budget plus slack,
    never below 60 s and NEVER above the ceiling. Every exec of the runner
    goes through this (pinned by an AST enumeration)."""
    want = max(60, (int(effective_timeout_ms) // 1000) + _SUBPROCESS_SLACK_S)
    return min(_wallclock_ceiling_s(), want)


def _clamp_runner_timeout_ms(timeout_ms: int) -> int:
    """The in-runner budget for ONE op (or an interact total), kept under
    the ceiling minus the slack so the runner always times out before the
    sandbox kills it."""
    cap_ms = max(1000, (_wallclock_ceiling_s() - _SUBPROCESS_SLACK_S) * 1000)
    return max(1000, min(int(timeout_ms), cap_ms))


#: Below this many seconds left, a RETRY is not worth issuing: it cannot
#: finish, and a doomed exec only burns the remainder and returns exit 124.
_MIN_EXEC_S = 15
#: Never starve a single interact action below this, however many there are.
_MIN_ACTION_MS = 5000


def _call_deadline(now: float = None) -> float:
    """The ONE deadline for a whole browser call, retries included (§4GI
    round 3). §4GI clamped each exec to the ceiling but shared nothing
    between them: the two retry sites re-used the FULL `subprocess_timeout`,
    so one measured `navigate` issued 600 + 600 + 600 = 1800 s of wall clock
    for a single tool call while holding `_BROWSER_PROFILE_LOCK`."""
    return (time.monotonic() if now is None else now) + _wallclock_ceiling_s()


def _remaining_s(deadline: float, now: float = None) -> float:
    return deadline - (time.monotonic() if now is None else now)


def _exec_timeout_for(deadline: float, want_s: int, now: float = None) -> int:
    """Seconds this exec may wait: its own budget, never past the call
    deadline. 0 means DO NOT ISSUE IT — the caller skips the attempt."""
    rem = _remaining_s(deadline, now)
    if rem < _MIN_EXEC_S:
        return 0
    return max(1, int(min(int(want_s), rem)))


def _runner_action_timeout_ms(runner_total_ms: int, n_actions: int) -> int:
    """The PER-ACTION in-runner budget, divided so the runner's worst case
    (n actions x per-action) fits the total it was given.

    §4GI gave the runner a per-action `timeout_ms` and no total: 30 actions
    at 30 s is 900 s of runner against a 600 s exec cap, so `timeout -k 5s`
    SIGTERMed the sequence mid-flow — exit 124, no `[BROWSER_OK]`, and the
    model could not tell which actions had landed. Dividing is strictly
    better than being killed: "action 17 timed out" is a diagnosis."""
    n = max(1, int(n_actions))
    return max(_MIN_ACTION_MS, int(runner_total_ms) // n)


def _safe_int(v, default: int) -> int:
    """int() an LLM-supplied value without letting a non-numeric string
    (e.g. timeout_ms="30s") raise out of the tool."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


_RUNNER_SRC_CACHE = None


def _runner_script() -> str:
    """Return the Playwright runner source, read from `browser_runner.py`.

    ⚠ IT USED TO LIVE HERE AS A 1,205-LINE STRING — 48% of this file —
    and that was a trap generator. Four separate defects in one feature
    came from it, every one invisible to the usual checks:

      * helpers anchored on text that also appears INSIDE the string
        landed in the runner instead of the module. They compiled, and
        `grep -n "^def …"` showed them at column 0.
      * `urlparse` and `os` were imported only inside the string, so
        module code referencing them raised NameError — which a bare
        `except Exception` then turned into a plausible return value,
        silently disabling a whole feature.
      * worst: a SYNTAX ERROR anywhere in those 1,205 lines was
        undetectable. Measured — breaking `async def op_navigate(op):`
        left `py_compile` green, `import` green, and the browser tests
        green; it would have failed only inside the container, on the
        operator's next browser call.

    As a real file it is compiled by every ordinary tool, linted,
    navigable, and its names cannot be confused with this module's. The
    accessor is kept so all seven callers are unchanged.

    Never imported host-side (it imports playwright, which lives in the
    sandbox image); it is read as text and written into the workspace.
    """
    global _RUNNER_SRC_CACHE
    if _RUNNER_SRC_CACHE is None:
        _RUNNER_SRC_CACHE = (Path(__file__).parent
                             / "browser_runner.py").read_text(encoding="utf-8")
    return _RUNNER_SRC_CACHE


def _build_op_payload(
    op: str,
    url: Optional[str],
    selector: Optional[str],
    out_path: Optional[str],
    wait_until: Optional[str],
    full_page: Optional[bool],
    max_chars: Optional[int],
    timeout_ms: int,
    tor_proxy: Optional[str],
    actions: Optional[list] = None,
    stop_on_error: Optional[bool] = None,
    click_center: Optional[bool] = None,
    settle_ms: Optional[int] = None,
    post_click_ms: Optional[int] = None,
    nav_text_chars: Optional[int] = None,
    allowed_local_ports=None,
    offset: Optional[int] = None,
) -> dict:
    """Assemble the op dict the runner expects.

    Centralised so the same validation & proxy-rewrite rules apply to
    every op (instead of being duplicated at each call site).
    """
    # Chromium only accepts `socks5://` — unlike httpx, there's no
    # `socks5h://` scheme; DNS-over-proxy is controlled via
    # --host-resolver-rules in the runner instead.
    proxy = tor_proxy
    if proxy and proxy.startswith("socks5h://"):
        proxy = "socks5://" + proxy[len("socks5h://"):]

    # Tor-robust navigation default: the full `load` event frequently
    # NEVER fires within the timeout on JS-heavy pages over Tor —
    # analytics beacons, long-poll sockets, and slow third-party
    # subresources stall on a slow exit, so a navigation that had already
    # delivered the real content times out and the runner exits 1 (the
    # exact "navigate: runner exit 1" seen in production). When the caller
    # hasn't pinned `wait_until` AND we're going through a proxy, default
    # to `domcontentloaded` (the HTML-parsed milestone) — far more
    # reliable over Tor and sufficient for navigate/extract_text. An
    # explicit `wait_until` from the caller always wins.
    if wait_until is None and proxy:
        wait_until = "domcontentloaded"

    payload: dict = {
        "op": op,
        "profile_dir": f"/workspace/{_BROWSER_PROFILE_DIR}",
        "timeout_ms": int(timeout_ms),
        "proxy": proxy,
        "last_url_file": _last_url_filename(),
        "last_url_conv_file": _last_url_conv_filename(),
    }
    _nn = _new_nonce()
    if _nn:
        payload["nonce"] = _nn                    # §4PC: the sentinel frame nobody else can write
    if offset is not None:
        payload["offset"] = max(0, _safe_int(offset, 0))
    if url is not None:
        payload["url"] = url
    if selector is not None:
        payload["selector"] = selector
    if out_path is not None:
        payload["out_path"] = out_path
    if wait_until is not None:
        payload["wait_until"] = wait_until
    if full_page is not None:
        payload["full_page"] = bool(full_page)
    if max_chars is not None:
        payload["max_chars"] = int(max_chars)
    if actions is not None:
        payload["actions"] = actions
    if stop_on_error is not None:
        payload["stop_on_error"] = bool(stop_on_error)
    if click_center is not None:
        payload["click_center"] = bool(click_center)
    if settle_ms is not None:
        # _safe_int, not int(): these are LLM-supplied (settle_ms="2s" was
        # possible) and a ValueError here raised OUT of the tool as a raw
        # traceback instead of an op error.
        payload["settle_ms"] = _safe_int(settle_ms, 0)
    if post_click_ms is not None:
        payload["post_click_ms"] = _safe_int(post_click_ms, 800)
    if nav_text_chars is not None:
        # Clamp like max_chars so a huge value can't flood the context.
        payload["nav_text_chars"] = max(0, min(_safe_int(nav_text_chars, 8 * 1024), preview_cap_chars(_MAX_TEXT_CHARS)))
    if allowed_local_ports:
        payload["allowed_local_ports"] = sorted(
            int(p) for p in allowed_local_ports)
    return payload


# ── Unreachable hidden services (2026-08-15) ──────────────────────────
# LIVE FAILURE. Asked for dark-web news, the agent got 7 onion results,
# picked #1, navigated to it — `net::ERR_SOCKS_CONNECTION_FAILED` — then
# navigated to THE SAME URL again, failed identically, and the no-progress
# loop-breaker forced a grounded conclusion. The operator got a list of
# links instead of content, with six untried candidates sitting there.
#
# Measured afterwards through the same Tor the browser uses: a live onion
# loads in ~3s, while the one it chose (a Keybase profile — that hidden
# service is gone) is indistinguishable from a fabricated address. So the
# error means "this service is dead", not "Tor is broken", and the only
# useful next action is a DIFFERENT result.
#
# Per-process and TTL'd: hidden services do come back, and a restart
# re-probes everything.
#
# ⚠ Defined HERE, after `_runner_script`, on purpose. That function
# returns the Playwright runner as one long string which contains its own
# `async def _install_ssrf_guard(...)` line — anchoring an insert on text
# that also appears inside it puts the code in the SCRIPT instead of the
# module. It still compiles, and the functions still look top-level to
# grep. Caught only by importing the module and finding them absent.
#: 600s, deliberately NOT longer. Tor's default MaxCircuitDirtiness is
#: 600s, so a longer memo outlives the circuit whose failure created it —
#: i.e. it would keep punishing a service after the cause was gone.
_DEAD_ONION_TTL = 600.0
_DEAD_ONIONS: Dict[str, float] = {}
#: Both dicts are swept only for the host being queried, so a long-lived
#: process that meets thousands of one-off dead onions would grow without
#: bound (measured: 5000 entries ≈ 1 MB). Cap them like this codebase's
#: other in-process caches, evicting oldest-first.
_ONION_MEMO_MAX = 512


def _cap(d: Dict[str, object], key_time) -> None:
    if len(d) <= _ONION_MEMO_MAX:
        return
    for host in sorted(d, key=key_time)[:len(d) - _ONION_MEMO_MAX]:
        d.pop(host, None)

#: The ONE Chromium shape that means "the SOCKS proxy could not reach the
#: target". Deliberately narrow (R1 review): the first version also listed
#: ERR_PROXY_CONNECTION_FAILED, ERR_TUNNEL_CONNECTION_FAILED and
#: ERR_NAME_NOT_RESOLVED — but those mean the proxy itself was
#: unreachable, or Chromium got no proxy and tried real DNS on a .onion.
#: Those are OUR failures, not the service's, and treating them as
#: "this hidden service is dead" blacklists LIVE sites (proven: the known-
#: good DuckDuckGo onion was memoised from a synthetic proxy error) while
#: handing the model a confidently false diagnosis that forecloses the
#: correct one. With Tor down, every candidate would be burned at zero
#: cost and the whole result set declared dead.
_ONION_UNREACHABLE_MARKERS = ("ERR_SOCKS_CONNECTION_FAILED",)

#: CONSECUTIVE strikes before a hidden service is treated as dead. TWO,
#: not one (R1): onion rendezvous failures are transient and circuit-
#: dependent, so a single failure is one bad circuit's opinion.
#:
#: CONSECUTIVE is load-bearing and was NOT what the first version did
#: (R2). With no success path, "2 strikes" meant "any 2 failures inside
#: the TTL" — measured: fail, load ten pages successfully, fail once more,
#: and the host is declared offline while the model is told "other onion
#: sites load fine… retrying will fail the same way" about a service it
#: read from a minute ago. The sibling engine breaker gets this right
#: (a win pops the record); the asymmetry was the tell.
_DEAD_ONION_STRIKES = 2
#: {onion_host: [strike_count, first_strike_monotonic]}
_ONION_STRIKES: Dict[str, list] = {}


def _onion_host(url: str) -> str:
    """The .onion host of `url`, or "". Keyed on HOST: a dead hidden
    service is dead at every path, and the live failure retried a
    different path of the same host."""
    try:
        host = (_urlparse(str(url or "")).hostname or "").lower()
    except (ValueError, TypeError) as exc:
        # NARROW on purpose. The first version caught bare `Exception` and
        # returned "" — which silently turned a NameError (module-level
        # `urlparse` was never imported; the `from urllib.parse import`
        # near the top of this file lives INSIDE the runner-script string)
        # into "this is not an onion", disabling the whole feature while
        # every test and the compiler stayed happy.
        logger.debug("onion host parse failed for %r: %s", url, exc)
        return ""
    return host if host.endswith(".onion") else ""


def _mark_onion_alive(url: str) -> None:
    """A successful load clears the strike streak for this host.

    Without this the count is cumulative-within-a-window rather than
    consecutive, so an ordinarily-flaky-but-working onion accumulates its
    way to a ban. Does NOT lift an existing ban: that expires on its own
    TTL, and re-dialling a banned host is exactly what the memo prevents,
    so a success there is not observable anyway.
    """
    host = _onion_host(url)
    if host:
        _ONION_STRIKES.pop(host, None)


def _mark_onion_dead(url: str, cause: str) -> None:
    """Record a Tor-layer failure; declare the service dead on the SECOND.

    Clearnet hosts are never recorded — a SOCKS error there means
    something else entirely. `GHOST_DEAD_ONION_MEMO=0` disables the whole
    mechanism, matching the engine breaker's kill switch (R1 review: the
    memo had none, and a false positive was unrecoverable for its TTL)."""
    if os.environ.get("GHOST_DEAD_ONION_MEMO", "1") != "1":
        return
    host = _onion_host(url)
    if not host or not any(m in str(cause)
                           for m in _ONION_UNREACHABLE_MARKERS):
        return
    now = time.monotonic()
    rec = _ONION_STRIKES.get(host)
    # A strike older than the TTL is stale evidence — start over rather
    # than accumulating one failure an hour into a ban.
    if rec is None or (now - rec[1]) >= _DEAD_ONION_TTL:
        _ONION_STRIKES[host] = [1, now]
        _cap(_ONION_STRIKES, lambda h: _ONION_STRIKES[h][1])
        return
    rec[0] += 1
    if rec[0] >= _DEAD_ONION_STRIKES:
        _DEAD_ONIONS[host] = now
        _ONION_STRIKES.pop(host, None)
        _cap(_DEAD_ONIONS, lambda h: _DEAD_ONIONS[h])


# §4LG: the clearnet host memory lives in `host_memo` (browser.py is held
# under its size guard).
from .host_reach import note_asked_reach, note_browser_reach  # noqa: E402
from .host_memo import (  # noqa: E402
    _clearnet_host, _mark_host_failed, _mark_host_ok, _dead_host_notice,
    _retired_onion_notice, note_host_loaded, ONION_FIRST_FAILURE_HINT)


def _dead_onion_notice(url: str):
    """A directive message when `url`'s host is a known-dead onion."""
    host = _onion_host(url)
    if not host:
        return None
    if os.environ.get("GHOST_DEAD_ONION_MEMO", "1") != "1":
        return None
    at = _DEAD_ONIONS.get(host)
    if at is None or (time.monotonic() - at) >= _DEAD_ONION_TTL:
        _DEAD_ONIONS.pop(host, None)
        return None
    return (
        f"The hidden service {host} is UNREACHABLE — an earlier navigation "
        f"failed at the Tor layer, which for an onion address means the "
        f"service is offline, not that Tor is broken (other onion sites "
        f"load fine). Retrying it will fail the same way. Pick a DIFFERENT "
        f"result from your search: onion indexes are full of dead links, so "
        f"working down the list is normal. If every candidate is dead, say "
        f"so and report the links you found rather than looping."
    )


_IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")


def _main_image_line(parsed) -> str:
    """The page's own main image, as a ready-to-download URL (§4JY).

    The model could not obtain a photo: it guessed thumbnail widths that
    404/400, then screenshotted the file PAGE. Sites declare the answer in
    `og:image`. `source` travels with it because `largest-rendered` is a
    guess and a declaration is not.
    """
    mi = (parsed or {}).get("main_image") or {}
    url = mi.get("url")
    if not url:
        return ""
    src = mi.get("source", "?")
    dims = f", {mi['w']}x{mi['h']} as rendered" if mi.get("w") else ""
    # ⚠ NAME THE DESTINATION. With no `path` the download's auto-heal takes the
    # filename from the URL, so a page declaring og:image=…/main.py overwrote
    # the agent's own main.py. Only a whitelisted extension survives.
    try:
        _ext = Path(_urlparse(url).path).suffix.lower()
    except Exception:  # noqa: BLE001
        _ext = ""
    suggested = "main_image" + (_ext if _ext in _IMG_EXTS else ".jpg")
    return (f"\nMAIN_IMAGE: {url}\n"
            f"MAIN_IMAGE_SOURCE: {src}{dims} — to get the picture itself call "
            f"file_system(operation=\"download\", url=<that URL>, "
            f"path=\"{suggested}\"). ALWAYS pass an explicit `path`: without one the "
            f"filename comes from the page, which can then overwrite your own files.")


def _fresh_load_line(parsed: dict) -> str:
    """§4XQ-4 (req c43fa313: a plain `screenshot` after an `interact` that started the game showed the menu): a
    screenshot loads its page anew. Said for the agent's OWN pages only (an app it is building)."""
    from .browser_routes import _is_own_host
    _pu = (parsed.get("url") or parsed.get("final_url") or "") if isinstance(parsed, dict) else ""
    if not _pu or not _is_own_host(_pu):
        return ""
    return ("\nFRESH LOAD: this screenshot loaded the page anew — nothing an earlier call started is on it. To "
            "capture a state (a started game, an opened menu), take the screenshot inside ONE operation='interact' "
            "actions list, after the steps that make it.")


def _pre_interaction_line(parsed: dict) -> str:
    """Render the PRE_INTERACTION warning for a navigate/screenshot result.

    The verifier reads tool output as EVIDENCE, so surfacing "a start/play
    control is visible" here is what lets a 'the app works' claim made over a
    menu/loading screen be REFUTED instead of confabulated-and-confirmed."""
    pre = parsed.get("pre_interaction") if isinstance(parsed, dict) else None
    if not (pre and pre.get("pre_interaction")):
        return ""
    # §4LN: a "menu screen" verdict is about the agent's OWN app; on a
    # third-party site (Hetzner's video Play buttons, 9 live results) it told
    # the model an ordinary page "has NOT started".
    from .browser_routes import _is_own_host
    _pu = parsed.get("url") or parsed.get("final_url") or ""
    if _pu and not _is_own_host(_pu):               # a known THIRD-PARTY page only
        return ""
    ctrls = ", ".join(repr(c) for c in (pre.get("controls") or [])[:3])
    return (
        f"\nPRE_INTERACTION: a start/play/loading control is visible "
        f"({ctrls}). The app has NOT started — this is the MENU/LOADING "
        f"screen, not the running app. Do NOT claim it works/renders from "
        f"this capture. Interact FIRST (screenshot with click_center=true, or "
        f"operation='click' the control, e.g. selector='#startBtn'), THEN "
        f"re-capture and judge that."
    )


from .screenshot_render import analyze_screenshot_render  # noqa: E402,F401  (§4XC: moved out; re-exported)


_VALID_OPS = {"navigate", "extract_text", "click", "screenshot", "close", "interact"}


# Schemes the browser is allowed to navigate. file:// renders self-play
# fixtures; about:/data: are inert. Everything else (chrome://, view-source:,
# ftp://, gopher://, …) is refused rather than allowed-by-default.
_BROWSER_ALLOWED_SCHEMES = frozenset({"http", "https", "file", "about", "data"})


def _browser_blocked_url(u: Optional[str], *, anonymous: bool = False,
                         allowed_local_ports=frozenset()) -> Optional[str]:
    """SSRF guard for the browser: block http(s) navigation to internal /
    loopback / link-local / metadata hosts (which the host-network sandbox
    can otherwise reach), while ALLOWING file:// (self-play fixtures render
    as file:// pages) and about:/data:. Returns a refusal reason or None.

    ``anonymous`` — in Tor mode we must NOT resolve the hostname on the host
    (getaddrinfo would leak the DNS query for the site we're about to visit,
    defeating the browser's DNS-over-SOCKS hardening). Tor can't route to an
    internal address anyway, so skipping resolution loses no protection there;
    literal-IP internal targets are still blocked without resolving.

    ``allowed_local_ports`` — loopback ports of SUPERVISED sandbox services
    (sandbox/services.py registry). An explicit-loopback URL on one of these
    ports is admitted (the agent hosting an app must be able to drive it);
    literal hosts only, so no DNS/rebind surface. Everything else loopback
    stays blocked."""
    if not u:
        return None
    from urllib.parse import urlparse
    try:
        parsed = urlparse(str(u))
        scheme = (parsed.scheme or "").lower()
    except Exception:
        # Fail CLOSED: an unparseable URL is refused, not allowed. (A security
        # guard should not fail open.)
        return f"refused unparseable URL: {u!r}"
    if scheme not in _BROWSER_ALLOWED_SCHEMES:
        return f"refused disallowed scheme {scheme!r} (only http/https/file/about/data)."
    if scheme in ("http", "https"):
        if allowed_local_ports:
            try:
                host = (parsed.hostname or "").lower()
                port = parsed.port or (443 if scheme == "https" else 80)
                if host in ("127.0.0.1", "localhost", "::1") \
                        and port in allowed_local_ports:
                    return None
            except ValueError:
                pass  # invalid port literal → let the SSRF guard refuse it
        from ..utils.helpers import url_ssrf_reason
        return url_ssrf_reason(u, resolve=not anonymous)
    return None


def _resolve_file_url(sandbox_dir, url):
    """Rewrite a ``file://`` URL so it points at where the file actually
    lives when a project scopes the sandbox to ``<root>/projects/<id>/``.

    The model emits absolute container paths it can "see" — e.g.
    ``file:///workspace/browser_os/index.html`` — but the project-scoped
    ``file_system`` wrote that file to ``<root>/projects/<id>/browser_os/
    index.html`` (``/workspace/projects/<id>/browser_os/index.html`` in the
    container), so the bare ``/workspace/...`` URL is a 404. Resolve the
    path the SAME way file_system does (``_get_safe_path`` heals the
    ``/workspace/`` and redundant ``projects/<id>/`` prefixes) and translate
    back with ``_to_container_path`` (which un-scopes to the root mount).

    Only active when scoped (sandbox_dir's parent is literally ``projects``);
    otherwise the URL passes through byte-for-byte so non-project behaviour
    is untouched. Falls back to the sandbox-root location if the scoped file
    is absent but the root one exists (mirrors the vision_analysis fallback).
    Non-file URLs and unparseable inputs pass through unchanged.
    """
    if not isinstance(url, str) or not url.startswith("file://"):
        return url
    sb = Path(sandbox_dir) if sandbox_dir is not None else None
    if sb is None or sb.parent.name != "projects":
        return url
    try:
        path_part = url[len("file://"):]
        host = _get_safe_path(sb, path_part)
        if not host.exists():
            root = sb.parent.parent
            root_host = _get_safe_path(root, path_part)
            if root_host.exists():
                return "file://" + _to_container_path(root, root_host)
        return "file://" + _to_container_path(sb, host)
    except Exception:
        return url


def _format_js_diagnostics(parsed: dict) -> str:
    """Render captured uncaught exceptions + console errors as a block the
    LLM can act on. Returns "" when the page was clean.

    This is the antidote to the "loading screen frozen forever, agent
    burns 40 minutes guessing it's a perf problem" failure: an uncaught
    TypeError in init() shows up here verbatim, so the very next turn can
    fix the actual line instead of poll-screenshotting a dead page."""
    if not isinstance(parsed, dict):
        return ""
    out = []
    js_errors = parsed.get("js_errors") or []
    if js_errors:
        out.append(
            f"⚠ UNCAUGHT JS EXCEPTIONS ({len(js_errors)}) — these crash the "
            "page silently and are almost always the real bug; fix these "
            "BEFORE assuming a performance/timeout problem:"
        )
        for e in js_errors:
            first = str(e).splitlines()[0] if str(e).splitlines() else str(e)
            out.append(f"  • {first}")
            rest = str(e).splitlines()[1:]
            for ln in rest[:4]:
                out.append(f"      {ln}")
    console = parsed.get("console") or []
    errs = [c for c in console if isinstance(c, dict) and c.get("type") in ("error", "warning")]
    if errs:
        out.append(f"CONSOLE ({len(errs)} error/warning):")
        for c in errs[:10]:
            # `loc` (source file:line:col, captured from msg.location in
            # the runner) turns "Unexpected identifier 't'" into
            # "data.js:35:47 — Unexpected identifier 't'" — the agent can
            # open the exact line instead of hypothesizing causes.
            loc = c.get("loc") or ""
            prefix = f"{loc} — " if loc else ""
            out.append(f"  • [{c.get('type')}] {prefix}{c.get('text')}")
    return ("\n" + "\n".join(out)) if out else ""


# §4JP (2026-09-21, req fd89fd6d): the page printed "WebGL2 required", the
# model believed it ("the headless browser doesn't support WebGL2"), threw
# away a two-minute GPU rewrite and went back to a 3 FPS CPU renderer.
# Measured in the sandbox through this very runner (proxy, loopback http,
# the persistent profile): `canvas.getContext("webgl2")` is LIVE — ANGLE on
# SwiftShader/Vulkan, software-rendered, slow but real. A page that says
# WebGL is missing has failed on its own side (a shader that did not
# compile, an exception in init — see the exceptions block); say so.
_WEBGL_DENIAL_RE = re.compile(
    r"webgl\s*2?\s*(?:is\s+)?(?:required|not\s+(?:supported|available)|unavailable|unsupported|missing|"
    r"could\s+not\s+be\s+initiali[sz]ed|failed)", re.IGNORECASE)
WEBGL_CAPABILITY_NOTE = (
    "\nNOTE (browser capability): this headless browser DOES have WebGL2 — ANGLE on "
    "SwiftShader (software rendering: slow, but real). The page's own check failed on the "
    "page's side (a shader that did not compile, an exception in its init — see the "
    "exceptions/console above); do not abandon a WebGL approach on this message alone.")


def webgl_denial_note(page_text: str) -> str:
    """The capability note when the page text claims WebGL is missing."""
    return WEBGL_CAPABILITY_NOTE if _WEBGL_DENIAL_RE.search(page_text or "") else ""


from .browser_events import (  # noqa: E402  §5BD
    RENDER_NOT_CHECKED, around, ended_on_nothing, event_lines, frame_lines, land_files, landed_hint, landed_view, unfinished_line,
    no_text_line, upload_source)
from .browser_tailnet import tailnet_refusal  # noqa: E402  §4UU-4


async def tool_browser(
    operation: str = None,
    url: Optional[str] = None,
    selector: Optional[str] = None,
    out_path: Optional[str] = None,
    wait_until: Optional[str] = None,
    full_page: Optional[bool] = None,
    max_chars: Optional[int] = None,
    offset: Optional[int] = None,
    timeout_ms: int = 30000,
    actions: Optional[list] = None,
    stop_on_error: Optional[bool] = None,
    sandbox_dir: Path = None,
    sandbox_manager=None,
    tor_proxy: Optional[str] = None,
    workspace_model=None,
    container_workdir: Optional[str] = None,
    allowed_local_ports=None,
    **kwargs,
):
    """Run a single browser operation inside the sandbox.

    Operations:
      navigate: go to a URL, return {status, url, title, text, length,
                truncated}. `text` is a capped (~8 KB) innerText preview —
                you usually do NOT need a follow-up extract_text; only call
                extract_text for the FULL page or a specific CSS selector.
      extract_text: go to URL (optional), return innerText — body or
                    a CSS selector. Truncates at `max_chars` (64 KB default).
      click: click a selector, wait for load, return {url, title, text} —
             the post-click page text (~8 KB preview), same as navigate.
             NOTE: reloads the page first (fresh context) — an element that
             only exists after a previous click (opened window/menu) will
             NOT be there; use `interact` for any multi-step flow.
      screenshot: save a PNG to `out_path` inside /workspace.
      close: delete the persistent profile so the next session is fresh.
      interact: run a list of sub-actions in ONE Chromium context
                (click + extract + screenshot etc. share transient DOM
                state). Required for multi-step SPA flows where the
                atomic per-op re-navigation would wipe intermediate
                state. Includes an `evaluate` sub-action that runs a JS
                expression in the page and returns its value — the
                exact-state probe for apps the agent built itself.

    `tor_proxy` is forwarded as Chromium's `--proxy-server` with
    `--host-resolver-rules` forcing DNS through the proxy.
    """
    # --- PARAMETER HALLUCINATION HEALING (matches execute.py style) ---
    operation = operation or kwargs.get("op") or kwargs.get("action")
    url = url or kwargs.get("link") or kwargs.get("href")
    selector = selector or kwargs.get("css") or kwargs.get("query_selector")
    out_path = out_path or kwargs.get("path") or kwargs.get("filename")
    actions = actions or kwargs.get("steps") or kwargs.get("sequence")

    # Coerce LLM-supplied numerics up front (JSON args aren't type-enforced):
    # a non-numeric timeout_ms/max_chars would otherwise raise ValueError out
    # of the tool. max_chars is also CLAMPED so a huge value can't flood the
    # model context with a whole page (the _MAX_TEXT_CHARS ceiling was dead).
    timeout_ms = _clamp_runner_timeout_ms(_safe_int(timeout_ms, 30000))
    _max_chars_note = ""
    if max_chars is not None:
        _asked_chars = _safe_int(max_chars, _MAX_TEXT_CHARS)
        max_chars = max(256, min(_asked_chars, _MAX_TEXT_CHARS))
        if _asked_chars > _MAX_TEXT_CHARS:
            _max_chars_note = (f"\nNOTE: max_chars is capped at {_MAX_TEXT_CHARS}; to read further, call again "
                               "with the offset the NEXT line gives.")

    def _err(msg: str, hint: str = None, ran: bool = False) -> "ToolOutcome":
        """A browser failure — and it says so.

        `--- BROWSER RESULT ---` heads the string, so the loop's anchored
        failure-prefix rule never matched and NONE of these were failures to
        the dispatch loop: measured, 42 live rows over 32 turns booked 0/42
        as failures — no strike, no pre-flight guard record, no competence
        signal, and `STATUS: ERROR` reported to the model as a SUCCEEDED
        operation. That is the single largest remaining loop-vs-corpus
        disagreement class, larger than the exit-code class §4DO closed.
        Nothing here ran, so nothing changed.
        """
        from .outcome import ToolOutcome
        out = f"--- BROWSER RESULT ---\nSTATUS: ERROR\n{msg}"
        if hint:
            out += f"\n\n--- HINT ---\n{hint}\n-----------"
        # `world_changed` is a PARAMETER now: `_err` is called both before
        # the runner starts and after it has already navigated, clicked and
        # filled. Declaring "nothing changed" for the post-execution case
        # lied to the pre-flight guard and to the loop-breaker's
        # world-changed reset on 12 live rows.
        return ToolOutcome.failed(out, world_changed=ran,
                                  reason_code="browser_error")

    def _reject(msg: str):
        """An ARGUMENT refusal: nothing ran, and the message names what to
        change. Booking these FAILED armed the pre-flight guard against the
        corrected re-issue — the pathology the guard's own docstring
        records."""
        from .outcome import ToolOutcome
        return ToolOutcome.rejected(
            f"--- BROWSER RESULT ---\nSTATUS: ERROR\n{msg}",
            reason_code="browser_bad_arguments")

    valid_list = ", ".join(sorted(_VALID_OPS))
    if not operation:
        return _reject(f"Missing 'operation'. Valid: {valid_list}.")
    operation = str(operation)
    if operation in _INTERACT_ONLY_ACTIONS:      # §4SH: an interact action named as the operation
        return await run_action_as_interact(tool_browser, dict(locals()), _reject)
    if operation not in _VALID_OPS:
        return _reject(f"Unknown operation {operation!r}. Valid: {valid_list}.")
    if not sandbox_dir or not sandbox_manager:
        return _err("Sandbox is not initialised — cannot run browser.")

    # Fail-closed (§4P): under --mandatory-tor a falsy proxy on a PUBLIC target
    # is replaced with the loopback Tor default so Chromium (a subprocess the
    # socket guard can't see) never navigates a public URL cleartext. A
    # loopback/LAN target stays direct (Tor can't route it; resolve returns
    # unchanged), preserving the supervised-sandbox-service capability.
    from ..utils.egress_guard import resolve_egress_proxy as _resolve_egress_proxy
    # ⚠ DECIDE ON THE URL ACTUALLY DIALED FIRST, not the top-level `url`
    # (§5 lens A). For `interact` the runner dials `actions[0]`'s goto target
    # before the top-level url, so a loopback top-level url with a PUBLIC
    # first goto yielded proxy=None and would have launched Chromium cleartext
    # against the public host. Currently unreachable (the sole caller always
    # threads a truthy tor_proxy and --mandatory-tor aborts on a dead one),
    # but it becomes a live deanonymization leak the moment any in-process
    # caller runs with tor_proxy=None. `_runner_first_url` is the same
    # host/runner "which URL is dialed first" resolver the SSRF pre-flight
    # already uses below — reuse it here so both guards agree.
    # §4GI: the sandbox's egress must be Tor-only or cut off before the
    # browser runs — same predicate as `execute`.
    from ..sandbox.egress_gate import network_refusal as _egress_refusal
    _egress_block = _egress_refusal(sandbox_manager)
    if _egress_block is not None:
        pretty_log("Sandbox Egress", "refusing browser — egress unavailable",
                   level="ERROR", icon=Icons.SHIELD)
        return _egress_block
    _proxy_decision_url = _runner_first_url(operation, url, actions, sandbox_dir)
    tor_proxy = _resolve_egress_proxy(tor_proxy, _proxy_decision_url or url)

    # SSRF guard: refuse http(s) navigation to internal/metadata hosts.
    # (file:// fixtures and about:/data: are allowed; loopback ports of
    # supervised sandbox services are admitted — see sandbox/services.py.)
    # In Tor mode we skip host-side DNS resolution so the guard itself
    # can't leak the DNS query.
    _anon = bool(tor_proxy)
    try:
        _svc_ports = frozenset(int(p) for p in (allowed_local_ports or ()))
    except (TypeError, ValueError):
        _svc_ports = frozenset()
    if tailnet_refusal(url, actions):                   # §4UU-4: never loads from here — say what reaches it
        return _reject(tailnet_refusal(url, actions))
    _b = _browser_blocked_url(url, anonymous=_anon,
                              allowed_local_ports=_svc_ports)
    if _b:
        return _reject(f"Refused navigation: {_b}")
    # ("goto", "navigate"): the sanitiser below heals BOTH spellings'
    # file:// URLs, so the guard must inspect both — checking only "goto"
    # would let a future runner-side "navigate" alias skip the host-side
    # SSRF pre-flight silently.
    for _a in (actions or []):
        if isinstance(_a, dict) and _a.get("action") in ("goto", "navigate"):
            _b = _browser_blocked_url(_a.get("url"), anonymous=_anon,
                                      allowed_local_ports=_svc_ports)
            if _b:
                return _reject(f"Refused goto: {_b}")

    # Write the runner once per call. Cheap (~10 KB) and avoids stale-
    # runner bugs if the file is edited mid-session.
    try:
        if _sandbox_down_recently():
            return _sandbox_down_result()
        runner_host_path = _get_safe_path(sandbox_dir, _BROWSER_RUNNER_FILENAME)
    except ValueError as ve:
        return _reject(str(ve))
    try:
        from ..utils.host_paths import makedirs_in_sandbox   # §4XC r1b: folders made relative to pinned fds
        await asyncio.to_thread(makedirs_in_sandbox, sandbox_dir, runner_host_path.parent)
    except Exception as e:
        return _err(f"Could not write browser runner: {e}")

    # Rewrite out_path for screenshot: must be inside /workspace and
    # reachable via the same relative path inside the container.
    container_out_path = None
    _fresh_shot_note = ""
    if operation == "screenshot":
        target = out_path or "screenshot.png"
        try:
            # `_get_safe_path` already rejects path escapes.
            host_out = _get_safe_path(sandbox_dir, target)
        except ValueError as ve:
            return _reject(str(ve))
        # §5AT r2 F5: the picture is a file in the workspace — under the one rule of every file writer
        from .file_system import probe_write_refusal
        _wall = probe_write_refusal(sandbox_dir, host_out)
        if _wall:
            return _reject(_wall)
        _ow = _overwrite_refusal(host_out, sandbox_dir)
        if _ow:
            return _reject(_ow)
        host_out, _fresh_shot_note = _fresh_shot_path(host_out, sandbox_dir)    # §4YG: never over an earlier reply's picture
        from ..utils.host_paths import makedirs_in_sandbox   # §4XC r1b: never created through a link
        try:
            await asyncio.to_thread(makedirs_in_sandbox, sandbox_dir, host_out.parent)
        except (OSError, ValueError) as _mk:
            return _reject(f"Could not prepare the screenshot folder inside the sandbox: {_mk}")
        _note_shot(host_out)          # §4NY: overwritable + cleaned up unless named
        # Translate host → container path. _to_container_path un-scopes a
        # project-scoped sandbox_dir to the root mount, so a scoped file at
        # <root>/projects/<id>/x.png maps to /workspace/projects/<id>/x.png
        # (not /workspace/x.png — which is where it would NOT exist).
        container_out_path = _to_container_path(sandbox_dir, host_out)
        screenshot_host_path = host_out  # host-side PNG, for the render check

    # Same translation for any screenshot sub-action inside interact.
    # Without this, the runner would try to write to paths that were
    # never safety-checked against the sandbox root, which either
    # silently escapes or fails in a confusing way.
    sanitised_actions = None
    # container out_path → host path for every interact screenshot, so the
    # objective render check runs on those too (previously ONLY the atomic
    # screenshot op was checked — routing a capture through interact silently
    # bypassed the whole anti-"it renders" apparatus).
    _interact_shot_hosts: dict = {}
    _interact_shot_notes: list = []
    _interact_shot_taken: set = set()
    if operation == "interact":
        if not isinstance(actions, list) or not actions:
            return _reject(
                "interact requires a non-empty 'actions' list, e.g. "
                "[{\"action\":\"click\",\"selector\":\"...\"}, "
                "{\"action\":\"extract_text\",\"selector\":\"...\"}]."
            )
        if len(actions) > _MAX_INTERACT_ACTIONS:
            # §4LN: the per-action budget is divided by the count, and a
            # long list ran past the exec window — exit 124, every
            # completed action's result lost.
            return _reject(
                f"interact takes at most {_MAX_INTERACT_ACTIONS} actions per call "
                f"(got {len(actions)}). Split the flow into several interact calls.")
        sanitised_actions = []
        # True when the runner will have ALREADY navigated (implicitly)
        # before the first explicit goto — see `_runner_first_url`. Its
        # target is checked by the `_nav_url` short-circuit instead.
        _saw_nav = not (isinstance(actions[0], dict)
                        and actions[0].get("action") == "goto") \
            if actions else False
        for idx, step in enumerate(actions):
            if not isinstance(step, dict):
                return _reject(
                    f"actions[{idx}] must be a dict, got {type(step).__name__}"
                )
            new_step = dict(step)
            # Clamp a per-step max_chars the same way as the top-level one so
            # one interact step can't dump a whole page into context.
            if "max_chars" in new_step:
                new_step["max_chars"] = max(256, min(_safe_int(new_step.get("max_chars"), _MAX_TEXT_CHARS), _MAX_TEXT_CHARS))
            if new_step.get("action") == "screenshot":
                sub_target = new_step.get("out_path") or f"screenshot_{idx}.png"
                try:
                    host_sub = _get_safe_path(sandbox_dir, sub_target)
                except ValueError as ve:
                    return _reject(f"actions[{idx}]: {ve}")
                _ow = _overwrite_refusal(host_sub, sandbox_dir)
                if _ow:
                    return _reject(f"actions[{idx}]: {_ow}")
                host_sub, _sub_note = _fresh_shot_path(host_sub, sandbox_dir, _interact_shot_taken)    # §4YG
                if _sub_note and (_sub_note, host_sub) not in _interact_shot_notes:
                    _interact_shot_notes.append((_sub_note, host_sub))
                from ..utils.host_paths import makedirs_in_sandbox   # §4XC r1b
                try:
                    await asyncio.to_thread(makedirs_in_sandbox, sandbox_dir, host_sub.parent)
                except (OSError, ValueError) as _mk:
                    return _reject(f"actions[{idx}]: could not prepare the screenshot folder: {_mk}")
                _note_shot(host_sub)
                new_step["out_path"] = _to_container_path(sandbox_dir, host_sub)
                _interact_shot_hosts[new_step["out_path"]] = host_sub
            if new_step.get("action") == "upload":           # §5BD: a file leaves the workspace
                new_step["path"], _why = upload_source(sandbox_dir, new_step.get("path"))
                if _why:
                    return _reject(f"actions[{idx}]: {_why}")
                pretty_log("Browser Upload", f"{new_step['path']} to the page's {new_step.get('selector')!r} "
                           f"({url or 'the page this call opens'})", icon=Icons.TOOL_BROWSER)
            # Heal a goto/navigate sub-action's file:// URL the same way the
            # top-level url is healed (so scoped files resolve mid-sequence).
            if new_step.get("action") in ("goto", "navigate") and new_step.get("url"):
                new_step["url"] = _resolve_file_url(sandbox_dir, new_step["url"])
                # R1 J2: the memo was navigate-only, so the identical-retry
                # loop it exists to break was still fully reachable through
                # `interact` — which is exactly what the OTHER failure hint
                # tells the model to switch to. Only the FIRST navigating
                # hop is refused (R3): a dead goto at index N>0 used to
                # return before ANYTHING ran, so a ten-step sequence whose
                # step 8 was dead lost steps 0-7 too. A later dead hop is
                # left to the runner, which aborts the sequence itself and
                # reports the failure — which the scan below then records.
                _dead_step = (_dead_onion_notice(new_step["url"])
                              if not _saw_nav else None)
                _saw_nav = True
                if _dead_step:
                    pretty_log("Browser Skipped",
                               f"{_onion_host(new_step['url'])} is a "
                               f"known-dead hidden service (actions[{idx}])",
                               icon=Icons.TOOL_BROWSER, level="INFO")
                    return _err(_dead_step, hint=None)
            sanitised_actions.append(new_step)

    # Heal file:// URLs to the project-scoped location (no-op when not in a
    # project). Done after the SSRF guard (which already permits file://).
    url = _resolve_file_url(sandbox_dir, url)

    # Known-dead hidden service? Answer immediately with the next action
    # instead of paying another Tor round trip to relearn it. This is the
    # exact loop that cost a live turn: the same dead onion twice, a
    # loop-breaker, then links instead of content.
    # `_runner_first_url` replaced a hand-rolled `_first_is_goto` that
    # disagreed with the runner in both directions (R4).
    _nav_url = _runner_first_url(operation, url, sanitised_actions,
                                 sandbox_dir)
    _dead = (_retired_onion_notice(_nav_url) or _dead_onion_notice(_nav_url)
             or _dead_host_notice(_nav_url))
    if _dead:
        pretty_log("Browser Skipped",
                   f"{_onion_host(_nav_url) or _clearnet_host(_nav_url)} skipped (dead, retired or failing) — "
                   f"told the model to try another result",
                   icon=Icons.TOOL_BROWSER, level="INFO")             # §4RX: a memo decision, not a fault
        return _err(_dead, hint=None)

    # ONE deadline for this call, retries included (§4GI round 3). Set
    # BEFORE the payload is built, because the in-runner per-action budget
    # is derived from it: the runner must finish inside the exec window
    # rather than be SIGTERMed mid-sequence.
    _deadline = _call_deadline()

    # For interact, the wall-clock the sequence wants grows with the action
    # count — a 30-action flow at the per-action default needs far more than
    # the one-shot budget. That WANT is what sizes the exec; the ceiling then
    # caps it, and the per-action budget is divided to fit what survives.
    effective_timeout_ms = int(timeout_ms)
    _n_actions = max(1, len(sanitised_actions or [])) if operation == "interact" else 1
    if operation == "interact":
        effective_timeout_ms = max(
            effective_timeout_ms,
            int(timeout_ms) * _n_actions,
        )

    # Give the subprocess some slack over the in-runner timeout so an
    # actually-hung browser produces a runner-level error, not a
    # sandbox-level kill that swallows diagnostics.
    subprocess_timeout = _bounded_subprocess_timeout(effective_timeout_ms)
    # What the runner may spend in total, and therefore per action. For a
    # single op this is just the clamped per-op budget; for interact it is
    # the total divided by the action count (never below _MIN_ACTION_MS).
    _runner_total_ms = max(1000, (subprocess_timeout - _SUBPROCESS_SLACK_S) * 1000)
    _runner_timeout_ms = (
        _runner_action_timeout_ms(_runner_total_ms, _n_actions)
        if operation == "interact"
        else min(int(timeout_ms), _runner_total_ms)
    )
    # §4LN: a step's OWN wait (sleep ms, wait_for_selector timeout_ms,
    # settle/post-click/wait_for_hidden) never exceeds that step's share of
    # the budget — `{"action":"sleep","ms":900000}` outlived the exec window
    # and the whole sequence's results were lost with it.
    for _st in sanitised_actions or []:
        for _k in _STEP_WAIT_KEYS:
            if _k in _st:
                _st[_k] = max(0, min(_safe_int(_st.get(_k), 0), int(_runner_timeout_ms)))

    payload = _build_op_payload(
        op=operation,
        url=url,
        selector=selector,
        out_path=container_out_path,
        wait_until=wait_until,
        full_page=full_page,
        max_chars=max_chars,
        offset=offset,
        timeout_ms=_runner_timeout_ms,
        tor_proxy=tor_proxy,
        actions=sanitised_actions,
        stop_on_error=stop_on_error,
        click_center=kwargs.get("click_center"),
        settle_ms=(None if kwargs.get("settle_ms") is None
                   else min(_safe_int(kwargs.get("settle_ms"), 0), int(_runner_timeout_ms))),
        post_click_ms=(None if kwargs.get("post_click_ms") is None
                       else min(_safe_int(kwargs.get("post_click_ms"), 0), int(_runner_timeout_ms))),
        nav_text_chars=kwargs.get("nav_text_chars"),
        allowed_local_ports=_svc_ports,
    )

    pretty_log("Browser", f"{operation} {url or selector or ''}".strip(), icon=Icons.TOOL_BROWSER)

    # When project-scoped, run from /workspace/projects/<id> so the runner
    # (written into the scoped dir as `.browser_runner.py`) is found by its
    # relative name. Passed ONLY when set, so managers without a `workdir`
    # param are unaffected (matches execute.py).
    _wd_kw = {"workdir": container_workdir} if container_workdir else {}
    try:
        # Serialize on the shared profile dir — concurrent Chromium launches
        # on one user-data-dir crash each other (see _BROWSER_PROFILE_LOCK).
        async with _BROWSER_PROFILE_LOCK:
            try:
                await asyncio.to_thread(_ensure_runner_file, runner_host_path, _runner_script())
            except Exception as e:
                return _err(f"Could not write browser runner: {e}", ran=False)
            # ⚠ `or 1` INVERTED THE SENTINEL (§4GK round 4). `_exec_timeout_for`
            # returns 0 to mean "do NOT issue this exec"; both retry sites
            # honour it and say so. Here it became a ONE-SECOND exec, which
            # cannot launch Chromium — the model got "runner exit 124", which
            # reads as "the site timed out", plus a failure strike, and paid a
            # doomed browser launch for it. The deadline starts before the
            # profile lock is taken, and that lock serialises every browser
            # call agent-wide, so arriving here with a spent budget is the
            # ordinary queued case, not an edge one.
            _first_t = _exec_timeout_for(_deadline, subprocess_timeout)
            if not _first_t:
                pretty_log("Browser", f"{operation}: skipped — the call's "
                           "wall-clock budget was spent before the browser "
                           "could start (queued behind another browser call)",
                           icon=Icons.WARN, level="WARNING")
                return _err("the call's wall-clock budget was spent before the "
                            "browser could start (it was queued behind another "
                            "browser call) — retry as a fresh call", ran=False)
            cmd = runner_cmd(_BROWSER_RUNNER_FILENAME, payload, operation, _first_t, _runner_total_ms)
            output, exit_code = await _exec_holding_lock(
                sandbox_manager.execute, cmd,
                timeout=_first_t,
                **_wd_kw
            )
            ok, parsed = _parse_runner_output(output or "", str(payload.get("nonce") or ""))
            _file_short = ok and await land_files(parsed, sandbox_dir)       # §5BD: before the next call empties its folder
    except Exception as e:
        pretty_log("Browser Failed", f"{operation}: {type(e).__name__}: {e}",
                   icon=Icons.FAIL, level="ERROR")
        return _err(f"sandbox execute failed: {e}", ran=True)

    _nonce = str(payload.get("nonce") or "")
    # §4PC: the sandbox daemon is down — infrastructure, not this call, and
    # not the next one either: latch it for the request so the model is told
    # ONCE instead of burning a strike per site (live 769baad7: six calls,
    # four "different" weather sites, no reply).
    if "[SANDBOX INFRA ERROR" in (output or ""):
        _note_sandbox_down()
        return _sandbox_down_result()

    # Chromium launch-race retry (2026-07-31, probe req 68033190). The first
    # atomic op after recent browser activity can hit `TargetClosedError:
    # BrowserType.launch_persistent_context: Target page, context or browser
    # has been closed` — the previous call's Chromium is still tearing down
    # on the SHARED profile dir when the new launch grabs it. The lock
    # serialises our runner subprocesses, not Chromium's own shutdown. One
    # bounded retry after a short settle absorbs it; without this the agent
    # self-heals but burns ~2 turns and an error strike doing so.
    # §5BD: only when the browser did not START. The same error from a page that closed itself ran the click twice.
    if not ok and "TargetClosedError" in str(parsed) and "launch_persistent_context" in str(parsed):
        log_launch_race(pretty_log, operation, parsed)           # §4SK: INFO, with the runner's text
        await asyncio.sleep(1.5)
        _retry_t = _exec_timeout_for(_deadline, subprocess_timeout)
        if not _retry_t:
            pretty_log("Browser Retry",
                       "skipped the launch-race retry — the call's wall-clock "
                       "budget is spent (a doomed exec only burns the "
                       "remainder and returns exit 124)",
                       icon=Icons.RETRY, level="WARNING")
        else:
            cmd = runner_cmd(_BROWSER_RUNNER_FILENAME, payload, operation, _retry_t, _runner_total_ms)
            try:
                async with _BROWSER_PROFILE_LOCK:
                    output, exit_code = await _exec_holding_lock(
                        sandbox_manager.execute, cmd,
                        timeout=_retry_t, **_wd_kw
                    )
                    ok, parsed = _parse_runner_output(output or "", _nonce)
                    _file_short = ok and await land_files(parsed, sandbox_dir)
                if not ok:
                    log_launch_race(pretty_log, operation, parsed, retry_failed=True)
            except Exception as e:
                logger.debug("TargetClosedError retry failed: %s", e)
    log_profile_settle(pretty_log, operation, ok, parsed)          # §4SK

    # Degraded-milestone navigate retry (2026-07-18). Over Tor a slow exit
    # circuit stalls subresources and even `domcontentloaded` can miss the
    # window, producing two IDENTICAL timeouts that the no-progress breaker
    # then kills (observed: jordanmechner.com navigate failed 2x → turn
    # forced to conclude). Chromium cannot do SOCKS auth, so a fresh Tor
    # circuit per attempt isn't available — but `commit` (navigation
    # committed, HTML streaming) is a much weaker milestone that usually
    # lands on the same circuit. One retry, only for proxied navigates that
    # timed out, and only when the caller didn't already pin `commit`.
    # §4LG: OPT-IN — measured, the retry recovered 1 of 17 timeouts and cost
    # ~30 s each (the same circuit, the same slow exit)
    if (not ok and operation == "navigate" and tor_proxy
            and os.environ.get("GHOST_BROWSER_COMMIT_RETRY", "0") == "1"
            and payload.get("wait_until") != "commit"
            and "timeout" in str(parsed).lower()):
        pretty_log("Browser Retry",
                   "navigate timed out — retrying once with wait_until='commit' "
                   "(weakest milestone; slow Tor exit suspected)",
                   icon=Icons.RETRY, level="WARNING")
        retry_payload = dict(payload, wait_until="commit")
        _retry_t = _exec_timeout_for(_deadline, subprocess_timeout)
        # the shared builder: the §4RZ stop kills the runner by this exact head
        retry_cmd = runner_cmd(_BROWSER_RUNNER_FILENAME, retry_payload, operation,
                               _retry_t or 0, _runner_total_ms)
        if not _retry_t:
            pretty_log("Browser Retry",
                       "skipped the commit-milestone retry — the call's "
                       "wall-clock budget is spent",
                       icon=Icons.RETRY, level="WARNING")
        else:
            try:
                async with _BROWSER_PROFILE_LOCK:
                    output, exit_code = await _exec_holding_lock(
                        sandbox_manager.execute, retry_cmd,
                        timeout=_retry_t, **_wd_kw
                    )
                    ok, parsed = _parse_runner_output(output or "", _nonce)
                    _file_short = ok and await land_files(parsed, sandbox_dir)
            except Exception as e:
                logger.debug("navigate commit-retry failed: %s", e)
    if ok and operation not in ("interact", "close"):
        # A successful load clears this host's strike streak, which is
        # what makes the count CONSECUTIVE rather than cumulative.
        #
        # NOT for `interact`: that returns a [BROWSER_OK] payload even
        # when the sequence ABORTED on a failed goto, so `ok` is True and
        # `final_url` is the host that just failed. Clearing there undid
        # the strike the per-action scan below was about to record — the
        # streak never reached two and the memo could never arm. The
        # per-action results carry their own ok flag and are handled in
        # that scan.
        _mark_onion_alive(
            (parsed or {}).get("url")
            or (parsed or {}).get("final_url") or url)
    if ok and operation == "interact":
        # R1 J2: an interact `goto` that fails at the Tor layer is
        # TERMINAL for the sequence but is reported as a per-action result
        # inside a [BROWSER_OK] payload — so `ok` is True and the failure
        # branch below never runs. The memo was therefore navigate-only,
        # leaving the identical-retry loop fully available through the very
        # operation the other hint recommends.
        try:
            # The key is "actions" — `op_interact` returns
            # `{"actions": results, ...}` (browser.py:1233) and the
            # initial-goto failure shape at :918 uses it too. "results" is
            # only the runner's LOCAL variable name; scanning for it would
            # have been a silent no-op, which is this feature's recurring
            # failure mode.
            for _step in (parsed or {}).get("actions", []) or []:
                if not isinstance(_step, dict):
                    continue
                _serr = str(_step.get("error") or "")
                # ⚠ NO `final_url` FALLBACK (R4, measured against real Tor
                # and the shipped runner). A connection that fails at the
                # SOCKS layer never commits a document, so `page.url` is
                # either `chrome-error://chromewebdata/` — which parses to
                # no host — or the PREVIOUS, WORKING page, which would
                # blame a live service. And the only action that can fail
                # a navigation, `goto`, always carries its own `url`. The
                # fallback could therefore never name the dead host and
                # could name the wrong one: a mechanism with no correct
                # outcome, so it is gone rather than "improved".
                _surl = _step.get("url") or ""
                # ALIVE only from a step that genuinely NAVIGATED, i.e.
                # one carrying its own `url` (the two goto shapes). R3
                # MAJOR: the previous version marked `final_url` alive for
                # ANY successful urlless step, so a trailing `sleep` /
                # `extract_text` / `screenshot` — the commonest shape a
                # model writes — erased the strike the failing step had
                # just recorded, and the memo could never arm. Measured:
                # 25 identical failing sequences, banned=True with no
                # trailing action, banned=False with one.
                if _step.get("ok"):
                    if _step.get("url"):
                        _mark_onion_alive(_step["url"])
                        note_browser_reach(_step["url"], True)              # §4VG
                        note_asked_reach(_step, sanitised_actions, url)     # §4VG r5: a redirect's asked host
                elif _serr and _surl:
                    _mark_onion_dead(_surl, _serr)
                    note_browser_reach(_surl, False, _serr)                 # §4VG
        except Exception as _ie:  # noqa: BLE001
            logger.debug("interact onion-failure scan skipped: %s", _ie)
    if not ok:
        # Surface the ACTUAL failure cause in the operator's live stream,
        # not just "runner exit 1". `parsed` holds the runner's
        # [BROWSER_ERR] line (or, when the runner died before emitting a
        # sentinel, the raw stdout+stderr tail — stderr is merged in via
        # docker exec demux=False). Truncated so a long Playwright
        # traceback doesn't flood the stream; the full text still goes to
        # the agent in the returned error below.
        _cause = str(parsed).replace("\n", " ⏎ ")
        if len(_cause) > 300:
            _cause = _cause[:300] + "…"
        _log_runner_failure(pretty_log, operation, exit_code, parsed, _cause, _clearnet_host(_nav_url))   # §4RX
        # R3 MAJOR: was `url`. With an interact whose actions[0] is a
        # goto, the runner never dialled it, so a failure banned the
        # HEALTHY top-level host for 600s while the dead one went
        # unrecorded — a perfect inversion, and the direction R1 called
        # the worst outcome. `_nav_url` is empty in exactly that case,
        # and `_mark_onion_dead("")` is a no-op; the interact scan is
        # what records the real host.
        _mark_onion_dead(_nav_url, str(parsed))
        _mark_host_failed(_nav_url, str(parsed))
        note_browser_reach(_nav_url, False, str(parsed))                    # §4VG
        # A FAILING re-fetch is the loop most worth interrupting, and the
        # success-only counter could not see it: the 2026-09-15 Revolut
        # turn hit one Telegram post five times (one of them a selector
        # error that returned here, before the counter) and the nudge
        # never fired. Count the attempt, and put the nudge in the hint —
        # the failure hint is the text the model actually reads next.
        _fail_nav_note = ""
        if workspace_model is not None and getattr(workspace_model, "enabled", False):
            try:
                # Same key preference as the success path below, or the
                # two would split on a redirect — the very thing the
                # canonical key exists to prevent. An interact failure
                # can still carry a final_url; an atomic one cannot, and
                # falls back to the URL that was asked for.
                _fail_url = ""
                if isinstance(parsed, dict):
                    _fail_url = parsed.get("url") or parsed.get("final_url") or ""
                _fail_url = _fail_url or _nav_url
                if _fail_url:
                    _fail_nav_note = workspace_model.record_navigation(_fail_url) or ""
            except Exception:  # noqa: BLE001 — never mask the real failure
                _fail_nav_note = ""
        _onion_note = _dead_onion_notice(_nav_url)
        if _onion_note:
            # An onion that failed at the Tor layer needs a DIFFERENT next
            # action, not the generic browser advice below — "raise the
            # timeout / use interact" is wrong here and is what invited the
            # identical retry that produced this fix.
            # No repeat-nudge here on purpose: a host reaches this branch
            # on its SECOND Tor-layer failure (that is when it is declared
            # dead), and from the third fetch onward the pre-flight skip
            # short-circuits before the runner runs — so the count can
            # never reach the nudge threshold on this path. Threading it
            # through anyway was dead code that no mutant could falsify.
            return _err(f"Runner failed (exit {exit_code}): {parsed}", ran=True,
                        hint=_onion_note)
        if _onion_host(_nav_url) and any(m in str(parsed) for m in _ONION_UNREACHABLE_MARKERS):
            return _err(f"Runner failed (exit {exit_code}): {parsed}", ran=True,
                        hint=ONION_FIRST_FAILURE_HINT)
        # §4HB: name the next action for errors an IDENTICAL retry cannot
        # fix, ahead of the generic advice. Live (req 6a7882f5) both of
        # these were re-issued unchanged on the very next turn and failed
        # the same way; the generic hint below never mentions either.
        _specific_route = _deterministic_error_route(str(parsed))
        _kill_note = ("the sandbox killed the runner at its wall-clock limit — the page kept the "
                      "browser busy; a retry of the same page will too. "
                      if exit_code in (124, 137, 143) else "")
        return _err(
            f"Runner failed (exit {exit_code}): {parsed}",
            ran=True,
            hint=(
                _kill_note +
                ((_fail_nav_note + " ") if _fail_nav_note else "") +
                ((_specific_route + " ") if _specific_route else "") +
                _runner_failure_hint(str(parsed))
            ),
        )

    # Workspace research dedup: record the URL we actually loaded so
    # a later research turn can ask "did I already pull this?" via the
    # workspace tool. Operations that meaningfully fetch a page
    # (navigate / extract_text / click / interact / screenshot) carry
    # a `parsed['url']` (or `final_url`). Non-fatal — must never break
    # a successful browser turn.
    _nav_suggestion = ""
    _blocked = (blocked_page_reason(parsed)
                if operation in ("navigate", "extract_text", "screenshot", "click") else "")
    # §4LN: a refused/challenge page was booked "pulled" before this check
    # ran, and the dedup then dropped the later REAL pull (persisted); a
    # url-less re-read of the sidecar page is not a new visit either.
    from ..utils.logging import is_probe_request_id as _ipr, request_id_context as _ridc
    if (workspace_model is not None and getattr(workspace_model, "enabled", False)
            and not _ipr(_ridc.get()) and not _blocked and not parsed.get("used_last_url")   # §4MW r2: a probe books no visit
            and not (operation == "interact" and _interact_read_failed(parsed))):
        try:
            _hit_url = parsed.get("url") or parsed.get("final_url")
            if _hit_url:
                workspace_model.record_research_artifact(
                    url=_hit_url, source="browser",
                    title=parsed.get("title") or parsed.get("final_title") or "",
                    note=operation,
                )
                # Repeated-navigation nudge (feature 2C): if this is the 3rd
                # visit to the same page, suggest caching / a strategy switch.
                _nav_suggestion = workspace_model.record_navigation(_hit_url) or ""
        except Exception:  # noqa: BLE001
            pass

    # Pretty-print the success result for the LLM. Keep each op's
    # return shape deterministic so downstream prompts can rely on it.
    header = f"--- BROWSER RESULT ---\nSTATUS: OK\nOP: {operation}"
    # §5BD: files the steps brought are stored now; one that is not there, or a next page that did not load, is not OK
    _short = ("a file was not saved, or is not what its name says" if _file_short else
              "the page this led to did not load" if ended_on_nothing(parsed) else
              "the click was done, what followed is not known" if parsed.get("unfinished") else "")
    if _short and operation != "interact":
        header = header.replace("STATUS: OK", f"STATUS: PARTIAL ({_short})", 1)
    # §4HH: a document that answered 4xx/5xx, or a bot-challenge interstitial
    # with no article behind it, is a fetch that DID NOT read the page. It
    # was labelled OK (12.8% of corpus fetches) and the model cited the
    # sources it never read. The header says BLOCKED, the hint says what to
    # do; the page's own text stays below so the model can see what it got.
    if _blocked:
        header = (f"--- BROWSER RESULT ---\nSTATUS: BLOCKED ({_blocked})\nOP: {operation}"
                  f"\nHINT: {blocked_page_hint(_blocked, parsed.get('url') or _nav_url)}")
        _refused_url = _nav_url
        if operation == "click":                                 # §5BD: the page it LED to refused, not the one it is on
            _refused_url = parsed.get("url") or _nav_url
            note_host_loaded(_nav_url, parsed.get("start_status"))
        _mark_host_failed(_refused_url, f"blocked: {_blocked}")  # the memo decides (host_level_block)
        note_browser_reach(_nav_url, True)                       # §4VG: a refusal is an answer
    elif ok and operation in ("navigate", "extract_text", "click", "screenshot"):     # interact: judged below
        _mark_host_ok(_nav_url)                                  # §4PC: any clean load clears it
        note_browser_reach(_nav_url, True)                       # §4VG
    if _nav_suggestion:
        header += f"\nNOTE: {_nav_suggestion}"
    if parsed.get("used_last_url"):
        # §4LN: say which page a url-less call re-opened — it read a page the
        # model did not name, and live it was the wrong one, unflagged.
        # §4XQ-4 (reqs 07657b05, c43fa313: "re-opened" was read as the SAME page going on — a game started in the
        # previous call was taken to be running, `App.game null` twice)
        header += (f"\nNOTE: no url was given — this LOADED AGAIN the last page asked for "
                   f"(now at {parsed.get('url') or parsed.get('final_url')}): a fresh page, so nothing an earlier "
                   "call clicked, typed or started is still there — do those steps in this same call. Pass url= to "
                   "read a different page.")

    def _declared(text: str):
        """A blocked fetch is a DECLARED failure: the loop's strike ledger,
        the no-progress window and the corpus label all read the outcome,
        not the header, and a plain string would coerce to ok (§4HH)."""
        if _blocked:
            return ToolOutcome.failed(text, world_changed=False,
                                      reason_code="browser_blocked")
        # §4LN: a success is DECLARED — the page's own text ("TypeError: …",
        # "Exception handling", a CI log's "EXIT CODE: 1") is content, and
        # every text sniffer re-read it as this call failing.
        if _short:
            return ToolOutcome.partial(text, world_changed=True, reason_code="browser_partial")
        return ToolOutcome.ok(text)
    js_diag = _format_js_diagnostics(parsed)

    _text_block = text_block                       # §4PC: lives in browser_support

    if operation == "navigate":
        return _declared(
            f"{header}\nURL: {parsed.get('url')}\n"
            f"HTTP_STATUS: {parsed.get('status')}\n"
            f"TITLE: {parsed.get('title')}{js_diag}{_pre_interaction_line(parsed)}{around(parsed)}{no_text_line(parsed)}"
            f"{_main_image_line(parsed)}{_text_block(parsed)}{_links_block(parsed)}"
        )
    if operation == "extract_text":
        body = parsed.get("text", "")
        trunc = " (truncated)" if parsed.get("truncated") else ""
        _http = f"\nHTTP_STATUS: {parsed.get('status')}" if parsed.get("status") is not None else ""
        _off = int(parsed.get("offset") or 0)                    # §5BD: NEXT is counted by the runner, on the raw text
        _next = f"\nNEXT: offset={parsed.get('next_offset', _off + len(body))} reads the rest" if parsed.get("truncated") else ""
        return _declared(
            f"{header}\nURL: {parsed.get('url')}{_http}\n"
            f"TITLE: {parsed.get('title')}\n"
            f"LENGTH: {parsed.get('length')}{trunc}{(' OFFSET: ' + str(_off)) if _off else ''}{_next}{_max_chars_note}{js_diag}"
            f"{around(parsed)}{no_text_line(dict(parsed, selector=selector))}"
            f"{_main_image_line(parsed)}{_links_block(parsed)}\n"
            f"--- TEXT ---\n{body}"
        )
    if operation == "click":
        # js_diag + the post-click text preview were computed by the runner
        # but dropped here (same formatter gap as navigate) — a click that
        # crashed page JS looked identical to one that worked.
        return _declared(
            f"{header}\nURL: {parsed.get('url')}\n"
            f"TITLE: {parsed.get('title')}{js_diag}{unfinished_line(parsed)}{around(parsed)}{no_text_line(parsed)}"
            f"{_text_block(parsed)}"
        )
    if operation == "screenshot":
        # Echo the host-relative path so the user can reference it via
        # /api/download/<name>.
        host_rel = str(Path(parsed.get("path", "")).relative_to("/workspace")) if parsed.get("path", "").startswith("/workspace/") else parsed.get("path", "")
        # Objective render check: read the PNG the runner just wrote and
        # report whether the frame actually contains visual content. This is
        # the un-gameable counter to the model confabulating "it renders"
        # over a blank/sky-only capture (verifier reads this as EVIDENCE).
        render_line = ""
        try:
            probe = analyze_screenshot_render(screenshot_host_path, sandbox_dir=sandbox_dir)
            if probe is None:
                render_line = RENDER_NOT_CHECKED
            else:
                render_line = (
                    f"\nRENDER_CHECK: {probe['verdict'].upper()} "
                    f"(dominant_colour={probe['dominant_pct']:.0%}, "
                    f"distinct_colours={probe['distinct_colors']}) — {probe['note']}"
                )
        except Exception:
            pass
        # The DOM-side half of the render question: pixels cannot tell a
        # loaded page from page chrome, a near-empty innerText can. A
        # number, not a verdict — a canvas/chart page legitimately has none.
        dom_line = ""
        _dom_chars = parsed.get("dom_text_chars")
        if isinstance(_dom_chars, int):
            dom_line = f"\nDOM_TEXT_CHARS: {_dom_chars}"
            if _dom_chars < 200:
                dom_line += (
                    " — the page carried almost no text at capture time. For a "
                    "TEXT page that means it had not rendered yet (lazy media, "
                    "an overlay, a consent wall): re-take with settle_ms=3000, "
                    "or run goto → sleep → screenshot in one "
                    "operation='interact' actions list. For a canvas/game/chart "
                    "page zero text is normal — read the image instead."
                )
        return _declared(
            f"{header}\nURL: {parsed.get('url')}\n"
            f"SAVED: {host_rel}\n"
            f"DOWNLOAD: /api/download/{host_rel}{_fresh_shot_note}{js_diag}{around(parsed)}{render_line}{dom_line}"
            f"{_fresh_load_line(parsed)}"
            f"{_pre_interaction_line(parsed)}"
            f"{_UNSEEN_SCREENSHOT_NOTE}"
        )
    if operation == "close":
        return ToolOutcome.ok(f"{header}\nPROFILE_DIR: {parsed.get('profile_dir')}\nCLEARED: {parsed.get('closed')}")
    if operation == "interact":
        action_results = parsed.get("actions") or []
        ok_count = sum(1 for r in action_results if r.get("ok"))
        err_count = len(action_results) - ok_count
        # The header says `STATUS: OK` for every interact, whatever happened
        # inside — 5 live rows where EVERY action failed were booked a clean
        # success, and 24 more where some did. The per-action results are
        # right here; the envelope just never used them.
        # §4RJ: a throw inside the model's own `evaluate` is that step's RESULT, not a failed action (43fe95a2; a timed-out evaluate stays one) — see docs/reference/search/browser.html
        _script_errs = [r for r in action_results if not r.get("ok") and r.get("action") == "evaluate" and "timed out" not in str(r.get("error") or "")]
        _own_script_only = bool(err_count) and len(_script_errs) == err_count and ok_count > 0
        _interact_status = "ok" if _own_script_only else "failed" if (err_count and not ok_count) else "partial" if err_count else "ok"
        if _own_script_only:
            header = header.replace("STATUS: OK", f"STATUS: OK ({err_count} evaluate step{'s' if err_count != 1 else ''} "
                                    "threw inside YOUR script — the page loaded and the other actions ran; read the ERR "
                                    "line and fix the script, or treat the throw as that check's result)", 1)
        # §4LN: and the header the MODEL reads says so too. `STATUS: OK` over
        # "0 OK, 3 errors" (live probe B2) also unlocked the verifier's
        # interaction-evidence cap, which matches that header text.
        # §4LN: a goto that landed on a refusal / challenge makes the whole
        # sequence a BLOCKED read (its extracts are of the challenge page)
        # the LAST successful goto decides — the steps after it read that
        # page; an earlier blocked goto followed by a real one is a real read
        # (review). Its OWN url takes the strike and picks the hint.
        _last_goto = next((r for r in reversed(action_results)
                           if r.get("action") == "goto" and r.get("ok")), None)
        if _last_goto is None and isinstance(parsed.get("initial_goto"), dict):
            _last_goto = parsed["initial_goto"]                      # §4PC: the implicit first navigation
        for _g in [parsed.get("initial_goto")] + action_results:        # §5BD: pages that loaded: these sites work
            if isinstance(_g, dict) and _g.get("url") and not blocked_page_reason(_g):
                note_host_loaded(_g["url"], _g.get("status"))
        _landed = landed_view(parsed, action_results, _last_goto)        # §5BD: a step (not a goto) led further
        _gb = blocked_page_reason(goto_page_view(action_results, _last_goto)) if _last_goto else ""
        _ib = blocked_page_reason(_landed) if _landed else _gb
        if not _gb and not _interact_read_failed(parsed):            # §4RX r2: an aborted goto proves nothing. §5BD: and
            _mark_host_ok(_nav_url)                                  # only once it is judged: a refusing site was cleared
        note_browser_reach(_nav_url, True) if not _interact_read_failed(parsed) else None           # §4VG
        if _ib:
            _ib_url = (_landed or _last_goto).get("url") or ""
            header = header.replace(
                "STATUS: OK", f"STATUS: BLOCKED ({_ib})\nHINT: "
                f"{landed_hint(_ib) if _landed else blocked_page_hint(_ib, _ib_url)}", 1)
            _interact_status = "blocked"
            if not _is_own_host_url(_ib_url):
                _mark_host_failed(_ib_url, f"blocked: {_ib}")
        elif _interact_status != "ok":
            header = header.replace(
                "STATUS: OK",
                "STATUS: ERROR (every action failed)" if _interact_status == "failed"
                else f"STATUS: PARTIAL ({err_count} of {len(action_results)} actions failed)", 1)
        elif _short:
            _interact_status = "partial"
            header = header.replace("STATUS: OK", f"STATUS: PARTIAL ({_short})", 1)
        lines = [
            header,
            f"FINAL_URL: {parsed.get('final_url')}",
            f"FINAL_TITLE: {parsed.get('final_title')}",
            f"ACTIONS: {ok_count} OK, {err_count} error{'s' if err_count != 1 else ''} "
            f"(of {len(action_results)} total)",
        ]
        # Aborted sequences get a loud banner so the agent's next-turn
        # planner can't miss the abort. Without this the "5 OK / 48 err"
        # summary could be mistaken for a partial success that needs
        # retry of individual actions, when the right fix is to retry
        # the whole sequence with a corrected goto URL.
        if parsed.get("aborted"):
            lines.append(
                f"⚠ SEQUENCE ABORTED: {parsed.get('abort_reason') or 'goto_failed'}. "
                "Remaining actions were NOT executed because the initial "
                "navigation failed — page.click/fill/extract on an error "
                "page would have just timed out one-by-one. Fix the URL "
                "and retry the whole interact call."
            )
        if parsed.get("budget_exhausted"):
            lines.append(budget_used_up_line(parsed))                # §4RX
        lines += event_lines(parsed.get("page_events"), own=False).split("\n")[1:]      # §5BD
        if js_diag:
            # Surface uncaught exceptions / console errors collected across
            # the whole interact sequence — strip the leading newline the
            # helper adds (we're already line-buffered here).
            lines.append(js_diag.lstrip("\n"))
        lines += [n.strip() for n, _hp in _interact_shot_notes if _hp.exists()]   # §4YG: only a picture that was written
        lines += interact_notes(action_results, parsed.get("covered_controls")) + ["--- PER-ACTION RESULTS ---"]  # §4NW/§4NY/§4VG
        for r in action_results:
            status = "OK" if r.get("ok") else "ERR"
            idx = r.get("index")
            act = r.get("action")
            if r.get("ok"):
                if act == "extract_text":
                    text = r.get("text", "")
                    trunc = " (truncated)" if r.get("truncated") else ""
                    # Keep per-line output readable — newlines inside the
                    # extracted text get escaped so each action is ONE
                    # log line, but a TEXT block follows for full fidelity.
                    summary = f"len={r.get('length')}{trunc} sel={r.get('selector')!r}"
                    lines.append(f"  [{idx}] {status} {act}: {summary}")
                    # §4LN: the whole text (already capped runner-side at the
                    # action's max_chars) — a 500-char teaser hid what the
                    # model asked to read, and it re-read in a loop.
                    lines.append(f"      TEXT: {text}" + frame_lines(r, "      ") + no_text_line(r, "      "))
                elif act in ("click", "dblclick"):
                    lines.append(f"  [{idx}] {status} {act} {r.get('selector')!r}" + no_effect_line(r))
                elif act == "goto":
                    lines.append(
                        f"  [{idx}] {status} goto → {r.get('url')} "
                        f"(title={r.get('title')!r})"
                    )
                elif act == "screenshot":
                    host_rel = r.get("path", "")
                    if isinstance(host_rel, str) and host_rel.startswith("/workspace/"):
                        host_rel = host_rel[len("/workspace/"):]
                    lines.append(
                        f"  [{idx}] {status} screenshot → {host_rel} "
                        f"(download: /api/download/{host_rel})"
                    )
                    # Same objective render check as the atomic screenshot
                    # op — an interact-captured frame is evidence too.
                    try:
                        _hp = _interact_shot_hosts.get(r.get("path", ""))
                        probe = analyze_screenshot_render(_hp, sandbox_dir=sandbox_dir) if _hp else None
                        if _hp and probe is None:
                            lines.append("      " + RENDER_NOT_CHECKED.strip())
                        elif probe:
                            lines.append(
                                f"      RENDER_CHECK: {probe['verdict'].upper()} "
                                f"(dominant_colour={probe['dominant_pct']:.0%}, "
                                f"distinct_colours={probe['distinct_colors']}) — "
                                f"{probe['note']}"
                            )
                    except Exception:
                        pass
                elif act == "fill":
                    lines.append(
                        f"  [{idx}] {status} fill {r.get('selector')!r} "
                        f"len={r.get('length')}"
                    )
                elif act == "wait_for_selector":
                    lines.append(
                        f"  [{idx}] {status} wait_for_selector {r.get('selector')!r}"
                    )
                elif act in ("press", "select", "upload"):
                    _w = {"press": r.get("key"), "select": r.get("value"), "upload": r.get("path")}[act]
                    lines.append(f"  [{idx}] {status} {act} {_w!r} in {r.get('selector') or 'the focused element'!r}"
                                 + (f" on {r.get('site')}" if act == "upload" else ""))
                elif act == "sleep":
                    lines.append(f"  [{idx}] {status} sleep {r.get('ms')}ms")
                elif act == "evaluate":
                    val = r.get("value", "")
                    trunc = " (truncated)" if r.get("truncated") else ""
                    lines.append(f"  [{idx}] {status} evaluate: len={r.get('length')}{trunc}")
                    # The value IS the point of this action — surface it in
                    # full (it is already capped runner-side), not a 500-char
                    # teaser like extract_text's preview.
                    lines.append(f"      VALUE: {val}")
                else:
                    lines.append(f"  [{idx}] {status} {act}")
            else:
                lines.append(
                    f"  [{idx}] {status} {act}: {r.get('error')}"
                )
            lines += event_lines(r.get("events"), indent="      ").split("\n")[1:]                 # §5BD
        _txt = "\n".join(lines)
        if _interact_status == "ok":
            return ToolOutcome.ok(_txt, world_changed=True)
        if _interact_status == "blocked":
            # its fill/click steps may have run before the refusal page
            return ToolOutcome.failed(_txt, world_changed=True, reason_code="browser_blocked")
        # The runner already navigated, clicked and filled, so this DID
        # change the world even when every action errored.
        return (ToolOutcome.failed if _interact_status == "failed"
                else ToolOutcome.partial)(
            _txt, world_changed=True,
            reason_code=("browser_interact_failed" if _interact_status == "failed"
                         else "browser_interact_partial"))
    # Defensive default — never hit because we validated above.
    return f"{header}\nRAW: {json.dumps(parsed)}"



# §4UY N6 r3: a browser call moves the sandbox's container-wide counters — an overlapped run records no file
_tool_browser_impl = tool_browser


async def _tool_browser_noting(*args, **kwargs):
    from ..utils.provenance import sandbox_call
    return await sandbox_call("browser", lambda: _tool_browser_impl(*args, **kwargs))
tool_browser = __import__("functools").update_wrapper(_tool_browser_noting, _tool_browser_impl)
