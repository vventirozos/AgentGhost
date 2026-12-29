"""§4YP: which inference engine serves the main model — llama.cpp's
``llama-server`` or Splash (incoai, an Apple-silicon engine) — and what the
agent must do differently for Splash.

The agent was written against llama-server. Splash speaks the same OpenAI
chat API and most of llama's extras (``/tokenize``, ``/apply-template``,
``/health``, ``chat_template_kwargs``, a ``timings`` block), and differs in
these, measured 2026-12-21 (Muse Glimmer 1.5 + LoRA):

- tool calls are free text unless a tool is ``strict`` (llama constrains every
  call with a grammar on its own); unconstrained, Muse named 6 of 25 calls
  after an action (``file_system.write``) and left the argument out. ONE strict
  tool holds the NAME of every call to the tools offered, the others' too;
- a strict tool's fields can only be written in the order its schema lists them
  (§4ZB): after ``more_parts`` a call could not go back to ``content``, so a file
  written in parts went out without its text (24 of 25 replays; 0 of 25 freed);
- a request that names a model Splash does not serve is a 404, so the model
  field is left out (Splash answers with the model it has loaded);
- ``timings.prompt_n`` was the WHOLE prompt up to Splash 1.9.1 (llama: only
  what it read; the rest is ``cache_n``), so what was read was ``prompt_n -
  cache_n``. Since 1.9.2 it counts what was read, as llama's does. A reply says
  which it is: ``usage.prompt_tokens`` is the whole prompt in both (§5AN);
- it runs `RUNS_AT_ONCE` requests together, takes `ADMITS` in all (one more is a
  503) and orders them by ``priority`` (§5BI, `with_priority`); llama-server
  runs one per slot, first come first served, and is never sent the field;
- no ``/props`` (model, window) and no ``/slots`` (save and restore): the model
  and window come from ``/v1/models`` and ``/status``, and the head saves are
  off — Splash keeps prompts itself, in memory and on disk, across restarts.

Detection is one read of ``/v1/models``: Splash names itself ``owned_by:
splash``. Nothing here changes a request to llama: ``shape`` returns the same
object unless the engine is Splash. Stdlib only.
"""
from __future__ import annotations

import json
import math
import os
import threading
from typing import Any, Dict, Optional

LLAMA = "llama"
SPLASH = "splash"

#: §5BI: what Splash does with several requests, as our launchers start it (neither ``--max-concurrent-requests`` nor
#: ``--queue-size`` is given: 1.9.3's defaults). `RUNS_AT_ONCE` are read and written together, the rest up to `ADMITS`
#: wait, one more is refused with 503.
RUNS_AT_ONCE = 4
ADMITS = 32

#: §5BI: a request's ``priority``. Splash reads prompts and gives free places in this order; a request that finds no
#: place makes a running one of a LOWER priority stand aside, which goes on later from where it was. One that got
#: nothing for 10 s moves up a step, so background work is late, never lost. No field = "normal".
FOREGROUND, NORMAL, BACKGROUND = "foreground", "normal", "background"
PRIORITY_KEY = "priority"

_lock = threading.Lock()
#: the main server's engine, set by ``model_boot.sync`` from what the server
#: said; "" = not known yet (treated as llama: what the agent always did)
_main: Dict[str, str] = {"engine": ""}
#: (server, Splash model id) → the model file last read from its /status
_paths: Dict[tuple, str] = {}


def main() -> str:
    """The main server's engine: ``LLAMA``, ``SPLASH``, or "" (not known)."""
    return _main["engine"]


def is_splash() -> bool:
    return _main["engine"] == SPLASH


def set_main(engine: str) -> None:
    """Record the main server's engine (``model_boot``; tests)."""
    with _lock:
        _main["engine"] = engine if engine in (LLAMA, SPLASH) else ""


def _get(url: str, timeout: float) -> Any:
    from ..utils.egress_guard import direct_urlopen   # §4XC: never a system/env proxy
    with direct_urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _splash_model_file(status: Any) -> str:
    """The GGUF file a Splash server runs, from its ``/status``: Splash 1.9
    names it at ``memory_plan.model.model_name`` (the file, or a resolved
    folder whose ``target/<file>.gguf`` links to it). "" when the answer does
    not lead to a file readable here."""
    if not isinstance(status, dict):
        return ""
    plan = status.get("memory_plan")
    model = plan.get("model") if isinstance(plan, dict) else None
    folder = model.get("model_name") if isinstance(model, dict) else None
    if not isinstance(folder, str) or not folder.startswith("/"):
        return ""
    if folder.lower().endswith(".gguf") and not os.path.isdir(folder):
        return os.path.realpath(folder) if os.path.isfile(folder) else ""
    target = os.path.join(folder, "target")
    try:
        files = sorted(f for f in os.listdir(target) if f.lower().endswith(".gguf"))
    except OSError:
        return ""
    if not files:
        return ""
    real = os.path.realpath(os.path.join(target, files[0]))
    return real if os.path.isfile(real) else ""


def probe_splash(base_url: str, timeout: float = 3.0) -> Dict[str, Any]:
    """What a Splash server says about itself, in ``model_profile.probe_server``'s
    shape: ``model_path`` (the GGUF file when it can be found, else Splash's
    model id), ``n_ctx`` (its context window, 0 = not said) and ``engine``.
    Empty when the server is not Splash or does not answer."""
    base = str(base_url or "").rstrip("/")
    if not base:
        return {}
    try:
        models = _get(base + "/v1/models", timeout)
    except Exception:  # noqa: BLE001 — down or not an OpenAI server: not Splash
        return {}
    data = models.get("data") if isinstance(models, dict) else None
    entries = [m for m in data if isinstance(m, dict)] if isinstance(data, list) else []
    # review r3: a --served-model-name alias is listed with a ``root`` (the model it names) —
    # the model is the entry without one (else the first)
    first = next((m for m in entries if not m.get("root") or m.get("root") == m.get("id")),
                 entries[0] if entries else None)
    if not first or first.get("owned_by") != SPLASH or not isinstance(first.get("id"), str) or not first["id"]:
        return {}
    n = first.get("context_length")
    n = n if isinstance(n, int) and not isinstance(n, bool) else 0
    path = ""
    try:
        path = _splash_model_file(_get(base + "/status", timeout))
    except Exception:  # noqa: BLE001 — the id still names the model
        pass
    with _lock:
        # review r2: one slow /status must not flip the model from its file to its id (a
        # full re-sync, and estimated token counts) — the same id keeps the file last read
        key = (base, first["id"])
        if path:
            _paths[key] = path
        else:
            path = _paths.get(key, "")
    return {"model_path": path or first["id"], "n_ctx": n, "engine": SPLASH}


def with_priority(payload: Any, priority: str) -> Any:
    """§5BI: ``payload`` carrying ``priority`` when the main server is Splash; the same object otherwise, for
    "normal" (the server's own default), and when the caller set one."""
    if not is_splash() or priority == NORMAL or not isinstance(payload, dict) or PRIORITY_KEY in payload:
        return payload
    return {**payload, PRIORITY_KEY: priority}


def without_priority(payload: Any) -> Any:
    """``payload`` for a server that is not Splash (it may have been one when the call was made)."""
    if not isinstance(payload, dict) or PRIORITY_KEY not in payload:
        return payload
    return {k: v for k, v in payload.items() if k != PRIORITY_KEY}


def without_date(payload: Any) -> Any:
    """§5BI: a main call as Splash should render it: no "Current date" line. Muse's template writes the day into the
    first tokens of the prompt, so at midnight nothing kept of any conversation fitted any more (39 of 31,643 tokens
    shared). A turn has the time in its state block. Only for calls built like a turn (tools, or a system text): a
    bare question sent straight through has nothing else that tells the day. Qwen4's template takes the variable and
    writes nothing for it."""
    if not is_splash() or not isinstance(payload, dict):
        return payload
    msgs = payload.get("messages")
    first = msgs[0] if isinstance(msgs, list) and msgs else None
    if not payload.get("tools") and not (isinstance(first, dict) and first.get("role") == "system"):
        return payload
    kw = payload.get("chat_template_kwargs")
    kw = kw if isinstance(kw, dict) else {}
    return payload if "current_date" in kw else {**payload, "chat_template_kwargs": {**kw, "current_date": ""}}


def shape(payload: Any) -> Any:
    """``payload`` as the main server's engine must receive it. The SAME
    object for llama (and an unknown engine); for Splash a copy which names no
    model and whose tools say ``strict``: true for a tool with at most one
    optional field, false for the others (``_order_matters``)."""
    if not is_splash() or not isinstance(payload, dict):
        return without_priority(payload)
    out = {k: v for k, v in payload.items() if k != "model"}
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        strict = []
        fns = [t["function"] for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)]
        # one strict tool keeps the names right for all; with none, every tool stays strict
        may_free = any(f["strict"] is True if "strict" in f else not _order_matters(f) for f in fns)
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and "strict" not in fn:
                fn = {**fn, "strict": not (may_free and _order_matters(fn))}
                if "parameters" in fn:
                    fn["parameters"] = open_schema(fn["parameters"])
                t = {**t, "function": fn}
            strict.append(t)
        out["tools"] = strict
    return out


def _order_matters(fn: Dict[str, Any]) -> bool:
    """§4ZB: can strict mode's fixed field order cost this tool a field? Yes with two or more optional ones: a
    model that writes the later one first cannot write the earlier one any more. (Required fields are always
    written, so their order costs nothing.)"""
    p = fn.get("parameters")
    if not isinstance(p, dict) or not isinstance(p.get("properties"), dict):
        return False
    required = p.get("required")
    return len(set(p["properties"]) - set(required if isinstance(required, list) else ())) >= 2


#: keywords by which an object says what it takes beyond its declared properties
_MORE_PROPERTIES = ("additionalProperties", "unevaluatedProperties", "patternProperties")
_SUBSCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SUBSCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SUBSCHEMA_ONE = ("items", "additionalProperties", "not", "if", "then", "else", "contains",
                  "unevaluatedItems", "unevaluatedProperties", "propertyNames", "additionalItems")


def open_schema(schema: Any, _depth: int = 0) -> Any:
    """§4YP (bench 12-21): ``schema`` with what JSON Schema leaves OPEN said so.
    Splash's strict mode closes every object that does not say what it takes
    beyond its declared properties (so ``{"type": "object"}`` can only be
    ``{}``) and every array that does not say what its items are (so it can
    only be empty): the browser tool's ``actions`` came out ``[{}, {}]`` and
    the model called it 7 times. llama-server's grammar reads an object with
    no declared properties, and an array with no ``items``, as taking any;
    this writes that meaning out (``additionalProperties: true``, ``items:
    true``). An object that declares properties stays closed on both. A copy;
    the caller's schema is untouched."""
    if _depth > 64:
        return schema
    if isinstance(schema, list):
        return [open_schema(x, _depth + 1) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    for k in _SUBSCHEMA_MAPS:
        if isinstance(out.get(k), dict):
            out[k] = {name: open_schema(v, _depth + 1) for name, v in out[k].items()}
    for k in _SUBSCHEMA_LISTS:
        if isinstance(out.get(k), list):
            out[k] = [open_schema(v, _depth + 1) for v in out[k]]
    for k in _SUBSCHEMA_ONE:
        if isinstance(out.get(k), (dict, list)):
            out[k] = open_schema(out[k], _depth + 1)
    if any(k in out for k in ("anyOf", "oneOf", "$ref")):
        return out                     # (described by its alternatives / target, opened in their places)
    kind = out.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    # as llama.cpp's grammar reads a schema (common/json-schema.cpp): an object with no
    # declared properties takes any; one that declares properties takes only those
    if ("object" in kinds and "properties" not in out) and not any(k in out for k in _MORE_PROPERTIES):
        out["additionalProperties"] = True
    if ("array" in kinds or (kind is None and "prefixItems" in out)) and not any(
            k in out for k in ("items", "prefixItems", "unevaluatedItems")):
        out["items"] = True
    return out


def prompt_read(response: Any) -> Optional[int]:
    """How many prompt tokens the server READ for a reply (not those it took
    from its cache). llama: ``timings.prompt_n``. Splash (a reply with a
    ``metrics`` block): up to 1.9.1 ``prompt_n`` is the whole prompt and the
    read part is ``prompt_n - cache_n``; since 1.9.2 ``prompt_n`` is the read
    part itself (§5AN). The reply tells them apart: ``usage.prompt_tokens`` is
    the whole prompt in both, so a ``prompt_n`` that reaches it still holds
    the cache. Without that count: ``metrics.prefill.tokens``, the read part
    in both. None when the reply does not say, or says a cache and nothing
    that tells which ``prompt_n`` it is (a guess taught the reading speed
    16 times too high)."""
    if not isinstance(response, dict):
        return None
    t = response.get("timings")
    if not isinstance(t, dict):
        return None
    n = t.get("prompt_n")
    if not _count(n):
        return None
    m = response.get("metrics")
    if not isinstance(m, dict):
        return int(n)
    cached = _cached(t)
    whole = _usage_prompt(response)
    if whole is not None:
        # 1.9.1: prompt_n == whole.  1.9.2: prompt_n + cache_n == whole.
        return max(0, int(n) - cached) if int(n) >= whole else int(n)
    read = _prefill(m)
    if read is not None:
        return read
    return int(n) if not cached else None


def prompt_whole(response: Any) -> Optional[int]:
    """How many tokens the WHOLE prompt of a reply was, read or cached: what a
    chars-per-token ratio must divide by. A Splash reply: ``usage.prompt_tokens``
    (the same in 1.9.1 and 1.9.2), else ``metrics.prefill.tokens`` plus
    ``cache_n``, else ``prompt_n`` when nothing was cached. Any other reply:
    ``timings.prompt_n`` as before. None when the reply does not say."""
    if not isinstance(response, dict):
        return None
    t = response.get("timings")
    n = t.get("prompt_n") if isinstance(t, dict) else None
    m = response.get("metrics")
    if not isinstance(m, dict):
        return int(n) if _count(n) else None
    whole = _usage_prompt(response)
    if whole is not None:
        return whole
    cached = _cached(t) if isinstance(t, dict) else 0
    read = _prefill(m)
    if read is not None:
        return read + cached
    return int(n) if _count(n) and not cached else None


def _cached(timings: Dict[str, Any]) -> int:
    """``timings.cache_n`` when it is a positive count, else 0."""
    c = timings.get("cache_n")
    return int(c) if _count(c) and c > 0 else 0


def _prefill(metrics: Dict[str, Any]) -> Optional[int]:
    """Splash's ``metrics.prefill.tokens`` (tokens read) when it is a count."""
    pre = metrics.get("prefill")
    v = pre.get("tokens") if isinstance(pre, dict) else None
    return int(v) if _count(v) and v >= 0 else None


def _usage_prompt(response: Dict[str, Any]) -> Optional[int]:
    """``usage.prompt_tokens`` of a reply when it is a positive count."""
    u = response.get("usage")
    v = u.get("prompt_tokens") if isinstance(u, dict) else None
    return int(v) if _count(v) and v > 0 else None


def _count(x: Any) -> bool:
    """A number a reply may count tokens with (never a bool, inf or NaN)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
