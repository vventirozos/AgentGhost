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
- ``timings.prompt_n`` is the WHOLE prompt (llama: only what it read; the rest
  is ``cache_n``), so what was read is ``prompt_n - cache_n``;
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


def shape(payload: Any) -> Any:
    """``payload`` as the main server's engine must receive it. The SAME
    object for llama (and an unknown engine); for Splash a copy which names no
    model and whose tools say ``strict``: true for a tool with at most one
    optional field, false for the others (``_order_matters``)."""
    if not is_splash() or not isinstance(payload, dict):
        return payload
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
    from its cache): llama's ``timings.prompt_n``; for a Splash reply (its
    ``metrics`` block) ``prompt_n - cache_n``. None when the reply does not say."""
    if not isinstance(response, dict):
        return None
    t = response.get("timings")
    if not isinstance(t, dict):
        return None
    n = t.get("prompt_n")
    if not _count(n):
        return None
    if isinstance(response.get("metrics"), dict):
        c = t.get("cache_n")
        if _count(c):
            return max(0, int(n) - int(c))
    return int(n)


def _count(x: Any) -> bool:
    """A number a reply may count tokens with (never a bool, inf or NaN)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
