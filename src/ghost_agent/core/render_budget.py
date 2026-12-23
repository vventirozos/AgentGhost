"""§4VS-1 — how many renders one request may spend on the same picture.

Live 2026-11-26..28 (Slack): the image tool's result says "you may re-attempt
AT MOST ONCE", and the model edited the same picture three times and asked for
a fourth (slack-72, 22 minutes), or rendered the same scene three times from
scratch (slack-fe, 15 minutes). The rule was prose in a tool result; only the
deadline preflight ever stopped it. Each render holds the image node's one GPU
for about six minutes.

The rule, deterministic and read only from the image tool's own results in
this request (no reading of the user's words, no per-model behaviour):

* every successful render result carries its markdown line (the output name);
  the picture it STARTED from is the first reference of the call's arguments
  (the loop keeps them on the result) — an edit, a face swap, a new scene
  around an upload alike;
* a render belongs to the LINEAGE of the picture it started from — a render
  from a render's result is the same lineage;
* one request may run ``edit_tries()`` renders in one lineage (first try + one
  re-attempt) and ``fresh_renders()`` renders that start from no picture. A
  call past either number is not run; the model is told to show what exists.

A new user message is a new request and a new budget (a message queued INTO a
running request joins it and its budget). Only the FIRST reference of a call
names its picture. Pure functions, no I/O.
"""
from __future__ import annotations

import json
import os
import re
import threading

from ..utils.image_node import node_words as _node_words   # §4ZS
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Tuple

_SUCCESS_HEAD = "SUCCESS: Image generated"
#: a result that IS a render the node made: the tool's success, or its face swap that rendered (up to twice)
#: and could not be put back. At the start of a line near the top — the loop may put a "[FAILURE BANNER]"
#: line above a success whose scene text reads like an error.
_SPENT_RE = re.compile(r"(?m)^(?:SUCCESS: Image generated|ERROR: the face swap did not work)")
_HEAD_WINDOW = 600
_GENERATED_RE = re.compile(r"!\[generated image\]\(/api/download/([^)\s]+)\)")
_EDITED_FROM_RE = re.compile(r"^EDITED FROM: (.+?)\s*$", re.MULTILINE)
#: the names the image tool accepts for its reference argument (tools/image_gen._REF_KEYS)
REF_KEYS = ("reference_images", "reference_image", "references", "input_image",
            "image_path", "source_image", "base_image")

NOT_RUN = ("SYSTEM BLOCK — BLOCKED: this image_generation call did NOT run; "
           "nothing new was generated. ")


def _int_env(name: str, default: int) -> int:
    try:
        v = int(str(os.environ.get(name, "")).strip() or default)
    except (TypeError, ValueError):
        return default
    return max(0, v)


def edit_tries() -> int:
    """Edits of one picture per request (0 = no limit). GHOST_IMAGE_EDIT_TRIES, default 2."""
    return _int_env("GHOST_IMAGE_EDIT_TRIES", 2)


def fresh_renders() -> int:
    """Renders that are not edits per request (0 = no limit). GHOST_IMAGE_FRESH_RENDERS, default 3."""
    return _int_env("GHOST_IMAGE_FRESH_RENDERS", 3)


def _base(name) -> str:
    """A picture's name as both sides are compared: the basename, percent-decoded, lower case, with the
    characters the tool's own record replaces (`me (1).jpg` is written `me _1_.jpg`) replaced the same way."""
    text = str(name or "").strip().strip("\"'")
    try:
        from urllib.parse import unquote
        text = unquote(text)
    except Exception:  # noqa: BLE001
        pass
    return re.sub(r"[()\[\]\r\n]", "_", os.path.basename(text.strip())).casefold()


def _loads(text):
    """JSON the way the loop reads a call's arguments (control characters allowed), else None."""
    try:
        return json.loads(text, strict=False)
    except Exception:  # noqa: BLE001
        return None


def first_reference(args) -> str:
    """The name (see `_base`) of the first reference picture a call names, else "". The arguments may
    still be the model's raw text, and a list may itself be JSON text (`"[\"gen_2.png\"]"`, the shape
    `shape_call_arguments` decodes after this check runs): both are read as the tool will receive them."""
    if isinstance(args, str):
        args = _loads(args)
    if not isinstance(args, dict):
        return ""
    for k in REF_KEYS:
        v = args.get(k)
        if not v:
            continue
        if isinstance(v, str) and v.lstrip().startswith("["):
            decoded = _loads(v)
            v = decoded if isinstance(decoded, list) else v
        if isinstance(v, (list, tuple)):
            v = next((x for x in v if isinstance(x, str) and x.strip()), "")
        return _base(v) if isinstance(v, str) else ""
    return ""


def _row(item) -> Tuple[str, object]:
    """(result text, the call's arguments or None) of one entry: a result text, or (text, args)."""
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return str(item[0] or ""), item[1]
    return str(item or ""), getattr(item, "call_args", None)


def spent(results: Iterable) -> Tuple[Dict[str, str], Dict[str, int], int]:
    """(root of every picture seen, renders per root that started from a reference, renders from nothing)
    for the request's image results, oldest first. Only a result that IS a successful render counts: a
    refused, failed or blocked call spent nothing.

    The reference a render started from is read from the CALL's arguments when the entry carries them (a
    tool result does: `ToolOutcome.call_args`) — whatever the tool then wrote about it: an edit, a face
    swap, a new scene around an uploaded picture, a file name with a space in it. Without arguments the
    tool's own `EDITED FROM:` line is the record."""
    roots: Dict[str, str] = {}
    edits: Dict[str, int] = {}
    fresh = 0
    for item in results or ():
        text, args = _row(item)
        if not _SPENT_RE.search(text[:_HEAD_WINDOW]):
            continue
        names = [_base(m.group(1)) for m in _GENERATED_RE.finditer(text)]
        src = first_reference(args) if args is not None else ""
        if not src and args is None:
            head = text.split("![generated image](", 1)[0]     # the tool's own lines, before the vision model's words
            m = _EDITED_FROM_RE.search(head)
            src = _base(m.group(1)) if m else ""
        if src:
            root = roots.get(src, src)
            roots.setdefault(src, root)
            edits[root] = edits.get(root, 0) + 1
        else:
            fresh += 1
            root = ""
        for n in names:
            if n:
                roots.setdefault(n, root or n)
    return roots, edits, fresh


def block(args, results: Iterable) -> Optional[Tuple[str, str]]:
    """(message for the model, reason for the log) when this image call is
    past the request's budget, else None."""
    roots, edits, fresh = spent(results)
    ref = first_reference(args)
    if ref:
        cap = edit_tries()
        root = roots.get(ref, ref)
        done = edits.get(root, 0)
        if cap and done >= cap:
            return (NOT_RUN
                    + f"This request already rendered from {root} {done} times; one request runs at most {cap} "
                    + _node_words("renders that start from the same picture (each holds the image node for minutes). Do not ")
                    + "call image_generation again for it. Show the best result with its markdown line and say "
                      "plainly which part of what the user asked for is there and which is not; the user can "
                      "ask for another attempt.",
                    f"{done} renders from {root} already ran in this request (limit {cap})")
        return None
    cap = fresh_renders()
    if cap and fresh >= cap:
        return (NOT_RUN
                + f"This request already rendered {fresh} pictures; one request runs at most {cap} renders that "
                + _node_words("start from no picture (each holds the image node for minutes). Do not call image_generation ")
                + "again. Show the pictures that exist with their markdown lines and say plainly what is "
                  "missing; the user can ask for more.",
                f"{fresh} renders already ran in this request (limit {cap})")
    return None


_MAX_REQUESTS = 256
_calls: "OrderedDict[str, set]" = OrderedDict()
_lock = threading.Lock()


def note_image_call(req_id, call_id) -> None:
    """Remember that this tool call of this request went to the image tool (the loop resolved its name).
    Its result row is then read as a render's; no other tool's row is. Bounded; per request."""
    rid, cid = str(req_id or ""), str(call_id or "")
    if not rid or not cid:
        return
    with _lock:
        ids = _calls.pop(rid, None) or set()
        ids.add(cid)
        _calls[rid] = ids
        while len(_calls) > _MAX_REQUESTS:
            _calls.popitem(last=False)


def image_calls(req_id):
    """The image call ids noted for this request, or None when the request is not known (a test, a
    script): every row is then read."""
    rid = str(req_id or "")
    if not rid:
        return None
    with _lock:
        return set(_calls.get(rid) or ())


def bodies_of(tools_run_this_turn, image_ids=None) -> List:
    """The results of the IMAGE calls that really ran, oldest first — each as the loop stored it (the text,
    with the call's arguments on it when the loop recorded them). ``image_ids``: the tool call ids that
    went to the image tool (`image_calls`); a row of any other call is not a render, whatever its text
    says (a file whose first line quotes the success head). None = every row is read."""
    out: List = []
    for t in tools_run_this_turn or ():
        if isinstance(t, dict) and not t.get("_synthetic"):
            if image_ids is not None and str(t.get("tool_call_id") or "") not in image_ids:
                continue
            c = t.get("content")
            out.append(c if getattr(c, "call_args", None) is not None else str(c or ""))
    return out
