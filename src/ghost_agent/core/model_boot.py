"""§4VM: line the agent up with the model the main server actually runs.

One step, ``sync``, run at boot (``main.py``), then by a timer of its own
(``GhostAgent.watch_model_loop``) and before every head warm-up (both through
``GhostAgent._model_resync``; the server is asked at most once a minute), so a
server restarted on another model — or a profile file the operator just added —
is picked up without restarting the agent, also while a request runs (§5BI):

1. read the profile files again if the directory changed;
2. ask the server which model file it runs and how large its window is
   (``/props``: read-only);
3. choose the main model's profile from that (``model_profile.choose_main``);
4. the tokenizer: the server's own, built from the model file and checked id
   for id against the server (``utils/gguf_tokenizer``); when that cannot be
   had (a server on another machine, an unknown vocabulary), the profile's;
5. check the token counter against the server's own count
   (``token_counter.calibrate``);
6. fit ``args.max_context`` into the server's window
   (``model_profile.context_budget``): the operator's ``--max-context`` is
   kept as the ceiling and lowered only when the window cannot hold it with
   room for a reply; ``--max-context 0`` takes the budget from the server.

A server that does not answer AT BOOT leaves the profile to ``--model``, the
profile's tokenizer still loads and the flag stands. A RE-SYNC changes
something only when the server answered with a model file — one that does not
answer, or answers without naming a model, changes nothing — and a re-sync
that fails half-way puts the counting back as it was and is tried again.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from . import engine as _engine
from . import model_profile as _mp
from .head_saves import server_base
from ..utils import gguf_tokenizer as _gguf
from ..utils import token_counter as _tc

logger = logging.getLogger("GhostAgent")

#: The budget when ``--max-context 0`` (from the server) and no server answers.
FALLBACK_CONTEXT = 65536

#: A re-sync asks the server at most this often (the re-warm loop ticks every
#: 10–120 s; one ``/props`` read costs a millisecond, but it need not be every tick).
RESYNC_EVERY_S = 60.0

_lock = threading.Lock()
#: one sync at a time: a second caller (a slow server outliving the throttle) gets the last summary
_running = threading.Lock()
_FRESH = {"booted": False, "system_dir": None, "flag": None, "profile": None, "seen": {},
          "files": None, "calibrated": False, "build_again": False, "asked_at": 0.0, "last": {}}
_state: Dict[str, Any] = dict(_FRESH)


def booted() -> bool:
    """``sync`` ran at boot in this process. The warm-up re-sync is a no-op
    otherwise (a test's agent, a script: no boot, no server to ask)."""
    return bool(_state["booted"])


def last() -> Dict[str, Any]:
    """The summary of the state in force (health, the log): what the last
    sync that finished left behind."""
    return dict(_state["last"])


def _model_name(path: Any) -> str:
    """A model file's name: no folder, no extension."""
    name = os.path.basename(str(path or ""))
    for ext in (".gguf", ".safetensors", ".bin"):
        if name.lower().endswith(ext):
            return name[:-len(ext)]
    return name


def served_model_record() -> Dict[str, str]:
    """§4VS-3: what a turn record says about the model that answered — the
    file the server reported it runs (its name without the extension) and the
    profile in force. Empty when no sync has named a model (a test, a script,
    a server that reports none): the caller then keeps its own label."""
    cur = _state["last"] or {}
    name = _model_name(cur.get("server_model"))
    out: Dict[str, str] = {}
    if name:
        out["server_model"] = name
        if cur.get("profile"):
            out["profile"] = str(cur["profile"])
    return out


def _running_text(seen: Dict[str, Any]) -> str:
    """A server's answer (`model_profile.probe_server`) in words; "" when it names no model. Only ``/props``
    (llama-server) and Splash name a model file, so the program is never a guess."""
    name = " ".join(_model_name(seen.get("model_path")).split())
    name = re.sub(r"-\d{5}-of-\d{5}$", "", name)[:120]
    if not name:
        return ""
    n = seen.get("n_ctx")
    return (name + ", served by " + ("Splash" if seen.get("engine") == _engine.SPLASH else "llama-server (llama.cpp)")
            + (f", context window {n:,} tokens" if n else ""))


def last_known_text() -> str:
    """What `running_now` says when the server does not: the last known model, said as that. No I/O."""
    with _lock:
        before = _running_text(dict(_state["seen"]))
    return f"not known now, its server did not say; the last known was {before}" if before else ""


def running_now(args, timeout: float = 2.0) -> str:
    """§4YX: which model, server program and context window the agent runs on, ASKED NOW (a few ms; Splash and llama
    answer while they generate). For what the agent reads about itself: nothing it could look up said this, and it
    named the previous model and engine. The last sync is not enough: it can be minutes old, and stays for good when
    a new server names no model (review). No answer: the last known one, said as that. "" before a boot (tests,
    scripts) and when no server ever named a model. Blocking: call it off the event loop. Never raises."""
    if not booted():
        return ""
    try:
        base = server_base(getattr(args, "upstream_url", ""))
        now = _running_text(_mp.probe_server(base, timeout)) if base else ""
        if now:
            return now + " (its server said so just now)"
        return last_known_text()
    except Exception as e:  # noqa: BLE001 — a line of a report
        logger.debug("running model not read: %s: %s", type(e).__name__, e)
        return ""


def reset() -> None:
    """Forget the boot (tests)."""
    with _lock:
        _state.clear()
        _state.update(_FRESH)
        _NO_RULE_SEEN.clear()


#: §4YP (review r3): model files whose own tokenizer no split rule reproduced, by
#: file as it is now, on Splash — not re-read (seconds, and a warning) on every full sync
_NO_RULE_SEEN: set = set()


def _load_counting(profile, model_path: str, sysdir: Optional[Path], base: str, timeout: float) -> str:
    """Step 4. Returns where the tokenizer came from: "model file", "profile" or "none"."""
    seen_key = None
    expected = False
    if model_path and _engine.is_splash():          # (on llama every full sync checks the file again, as it always did)
        try:
            st = os.stat(model_path)
            seen_key = (model_path, st.st_size, st.st_mtime_ns)
        except (OSError, ValueError):
            seen_key = None
    if seen_key is not None and seen_key in _NO_RULE_SEEN:
        enc = None
        _gguf.last_outcome = _gguf.NO_RULE          # review r4: never another model's outcome (`build_again`)
    else:
        # §4YP: on Splash a profile that names its own tokenizer (Splash's tokenizer.json)
        # expects the GGUF-built one to miss — that miss is the plan, not news
        expected = _engine.is_splash() and bool(getattr(profile, "tokenizer_repo", ""))
        enc = (_gguf.from_model_file(model_path, sysdir, base, timeout, expected_miss=expected)
               if model_path else None)
        if enc is None and seen_key is not None and _gguf.last_outcome == _gguf.NO_RULE:
            _NO_RULE_SEEN.add(seen_key)
    if enc is not None:
        _tc.set_encoder(enc)
        _tc.reset_calibration()
        return "model file"
    loaded = None
    if sysdir is not None:
        loaded = _tc.load_tokenizer(_tc.tokenizer_path(sysdir, profile), repo=profile.tokenizer_repo,
                                    profile_name=profile.name)
    if loaded is None:
        _tc.set_encoder(None)                       # never the previous model's tokenizer
        if expected and _gguf.last_outcome == _gguf.NO_RULE:   # the miss went to INFO on this promise
            logger.warning("tokenizer: the model file's tokenizer does not match the server and the "
                           "profile's (%s) could not be loaded — token counts are estimated",
                           profile.tokenizer_repo)
    _tc.reset_calibration()
    return "profile" if loaded is not None else "none"


def ask_again_now() -> None:
    """§5BI: the server was away: the next re-sync does not wait out its minute."""
    with _lock:
        _state["asked_at"] = float("-inf")


def sync(args, system_dir: Optional[Path] = None, *, boot: bool = False, timeout: float = 3.0,
         now: Optional[float] = None) -> Dict[str, Any]:
    """Run the steps above. ``boot=True`` is the first call: it records the
    operator's ``--max-context`` and always loads a tokenizer.

    A later call (a RE-SYNC) needs a boot before it and asks the server at
    most every ``RESYNC_EVERY_S``. It does the full work when the server named
    another model file, the profile files changed, or the last attempt did
    not finish; it refits the budget when only the window changed; it tries
    the token check again when the last one got no answer. A server that is
    down, loading, or answering without a model name changes nothing.

    Returns the summary of the state in force; never raises."""
    now = time.monotonic() if now is None else now
    with _lock:
        if not boot and not _state["booted"]:
            return {}
        if not boot and now - _state["asked_at"] < RESYNC_EVERY_S:
            return dict(_state["last"])
    if not _running.acquire(blocking=boot):
        return last()
    try:
        return _sync(args, system_dir, boot, timeout, now)
    finally:
        _running.release()


#: What a model file said it is, by (path, size, modified): reading it parses the
#: file's whole key-value block (seconds), and a model whose tokenizer cannot be
#: checked yet is looked at again every minute.
_META_SEEN: dict = {}


def _file_meta(path: str):
    """``read_meta`` of a model file this process can read, remembered while
    the file is unchanged. None = not readable here (another machine's file)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _META_SEEN:
        _META_SEEN.clear()                          # one model at a time
        _META_SEEN[key] = _gguf.read_meta(path)
    return _META_SEEN[key]


def _check_template(base: str, profile, timeout: float) -> None:
    """§5BI: does the model's template take what the agent sends it? Thinking off with every level a request may have
    picked, rendered by the server (text only, milliseconds). A refusal is a 400 in the middle of the owner's request,
    at its forced report: one WARNING here names the combination. Never raises; a server without the route says nothing."""
    for level in ("",) + tuple(profile.effort.levels if profile.effort is not None else ()):
        body: Dict[str, Any] = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                                "chat_template_kwargs": _mp.no_think_kwargs()}
        if level:
            body["chat_template_kwargs"][_mp.EFFORT_KEY] = level
        req = urllib.request.Request(base + "/apply-template", data=json.dumps(_mp.shape(body, profile)).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            from ..utils.egress_guard import direct_urlopen   # §4XC: never a system/env proxy
            with direct_urlopen(req, timeout=timeout):
                pass
        except urllib.error.HTTPError as exc:
            if exc.code not in (400, 500):
                return                                        # no such route, or not ready: nothing was said
            said = " ".join(exc.read(2000).decode("utf-8", "replace").split())[:300]
            logger.warning("model profile %s: the model's template refuses a call with thinking off%s — such calls will "
                           "fail (HTTP %d: %s). Correct 'think_off' in the profile.", profile.name,
                           f" at level {level}" if level else "", exc.code, said)
            return
        except Exception:  # noqa: BLE001 — a check, never a boot's problem
            return


def _sync(args, system_dir, boot: bool, timeout: float, now: float) -> Dict[str, Any]:
    with _lock:
        _state["asked_at"] = now
        if boot:
            _state["system_dir"] = Path(system_dir) if system_dir is not None else None
            _state["flag"] = max(0, int(getattr(args, "max_context", 0) or 0))
        sysdir, flag, before, seen_before, files_before, calibrated, build_again = (
            _state["system_dir"], _state["flag"], _state["profile"], _state["seen"],
            _state["files"], _state["calibrated"], _state["build_again"])
    out: Dict[str, Any] = dict(_state["last"]) if not boot else {}
    counting, why_before = _tc.counting_state(), _mp.main_why()
    profile = before or _mp.main()
    seen: Dict[str, Any] = {}
    done = False
    try:
        _mp.reload_if_changed()
        files = _mp.files_signature()
        base = server_base(getattr(args, "upstream_url", ""))
        seen = _mp.probe_server(base, timeout) if base else {}
        if not boot and not seen:
            return last()                               # silent, or it named no model: nothing to decide
        if seen:
            # §4YP: llama answers /props; Splash says so itself. The same file on another engine is a change.
            _engine.set_main(seen.get("engine") or _engine.LLAMA)
        # `build_again`: last time the model file's tokenizer could not be CHECKED (the
        # server's /tokenize did not answer) — the fallback is in use; the build is owed
        model_changed = (boot or seen.get("model_path") != seen_before.get("model_path")
                         or seen.get("engine", "") != seen_before.get("engine", "")
                         or files != files_before or build_again)
        if model_changed:
            path = seen.get("model_path", "")
            meta = None
            eng = seen.get("engine", "")
            if path and _mp.resolve(_mp.profiles(), path, engine=eng) is None:
                meta = _file_meta(path)             # the name fits nothing: what does the file say it is?
            profile, why, sure = _mp.choose_main(str(getattr(args, "model", "") or ""), path, meta=meta,
                                                 engine=eng)
            if not sure and path and meta is None:
                why += " (its file cannot be read from here, so its family is not known)"
            source = _load_counting(profile, seen.get("model_path", ""), sysdir, base, timeout)
            build_again = source != "model file" and _gguf.last_outcome == _gguf.SERVER_SILENT
            _mp.announce_main(profile, why, sure)
            if path:
                _check_template(base, profile, timeout)
            out = {"profile": profile.name, "why": why, "tokenizer": source,
                   "server_model": os.path.basename(seen.get("model_path", "")),
                   "engine": eng or _engine.LLAMA}
            calibrated = False
        if seen and not calibrated:
            out["tokens"] = _tc.calibrate(base, timeout)
            calibrated = bool(out["tokens"])
        # the window: a server that gave none (0) leaves the budget where it is
        n_ctx = seen.get("n_ctx", 0)
        if n_ctx or boot or model_changed:
            budget = _mp.context_budget(flag, n_ctx, profile) or FALLBACK_CONTEXT
            if flag and budget < flag and budget != int(getattr(args, "max_context", 0) or 0):
                logger.warning(
                    "context: --max-context %d does not fit the server's %d-token window with "
                    "%d left for a reply — using %d", flag, n_ctx, min(profile.reply_reserve, n_ctx // 4), budget)
            args.max_context = budget
            _tc.set_window(budget)
            out.update(n_ctx=n_ctx, max_context=budget, max_context_flag=flag)
        done = True
    except Exception as exc:  # noqa: BLE001 — never stop a boot or a warm-up on this
        # §4YP: the engine is what the server said, whatever failed after (it shapes every request)
        eng_now = _engine.main() or _engine.LLAMA
        logger.warning("model sync failed (%s: %s) — %s", type(exc).__name__, exc,
                       "booting on the default profile" if boot else
                       "the profile and tokenizer stay as they were (requests are shaped for %s); "
                       "tried again in a minute" % eng_now)
        if boot:
            # a boot must end with a profile, a tokenizer when one can be had, and a budget
            profile = _mp.main()
            try:
                if _tc.TOKEN_ENCODER is None and sysdir is not None:
                    _tc.load_tokenizer(_tc.tokenizer_path(sysdir, profile), repo=profile.tokenizer_repo,
                                       profile_name=profile.name)
            except Exception:  # noqa: BLE001
                pass
            if not int(getattr(args, "max_context", 0) or 0):
                args.max_context = FALLBACK_CONTEXT
            out = {"profile": profile.name, "why": _mp.main_why() or "default",
                   "max_context": int(args.max_context), "max_context_flag": flag}
        else:
            _tc.restore_counting(counting)              # the old profile keeps the old tokenizer and scale
            if before is not None and _mp.main() is not before:
                _mp.set_main(before, why_before)
            profile = before or _mp.main()
            out = dict(_state["last"])
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    with _lock:
        if boot:
            _state["booted"] = True
        if done:
            # only a sync that FINISHED is remembered: a failed one is tried again
            _state["seen"], _state["files"], _state["calibrated"] = dict(seen), files, calibrated
            _state["build_again"] = build_again
            out.pop("error", None)
        _state["profile"], _state["last"] = profile, dict(out)
    return dict(out)


def describe(summary: Dict[str, Any]) -> str:
    """One line for the boot banner."""
    if not summary or "profile" not in summary:
        return "model profile: unknown"
    tok = summary.get("tokens") or {}
    if tok.get("exact") or summary.get("tokenizer") == "model file":
        count = "tokens counted with the model file's own tokenizer (matches the server)"
    elif tok.get("local_tokens") and tok.get("encoder_scale") == 1.0:
        count = f"tokenizer within {abs(tok.get('drift') or 0.0) * 100:.1f}% of the server's count"
    elif tok.get("local_tokens"):
        count = f"tokenizer is NOT the server's (counts ×{tok.get('encoder_scale')})"
    elif tok:
        count = f"tokens estimated at {tok.get('chars_per_token')} chars each"
    else:
        count = "token counts not checked against the server"
    return f"model profile: {summary['profile']} ({summary.get('why') or 'default'}); {count}"
