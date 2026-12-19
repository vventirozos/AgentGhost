"""§4RB: a reasoning effort the operator picks per request in the web UI, for
a main model whose chat template takes `reasoning_effort` (Qwen3.8-27B: low /
medium / xhigh).

Off unless ``GHOST_REASONING_EFFORT=1`` (set in the launcher only while the
27B is the main model; the web UI shows its selector only then). Off, or on
with no level picked ("Default"), no payload is touched — the 35B gets
byte-identical requests and the 27B thinks at the llama server's own
``--chat-template-kwargs`` level (medium in bin/start-llama-server.sh; the
template's built-in default, xhigh, only when the server sets none).

A change of the template level re-processes everything after the effort
sentence: the official template writes it at the START of the system message
(the whole 25k head, 164 s on the 27B); the launcher's moved template
(Models/qwen3.8/qwen38-27b-effort-moved.jinja) at the END of the system block
(the conversation after it). The head re-warm follows the owner's last level
(`GhostAgent._warm_up_effort`), so messages at one level reuse the cache.

The automatic xhigh after the first failure (§4RB, operator 2026-10-24) is
REMOVED (§4XO, operator 2026-12-12: "remove the automatic escalation to
x-high, i'm not sure it helps"): a request thinks at the level the owner
picked, or the server's default, from its first turn to its last.

§4VM: what is Qwen's own — the level sentence, the xhigh sentence, the end of
the system block, the template variable — lives in the main model's profile
(`core/model_profile.py`, `ModelProfile.effort`). A main model whose profile
has no effort is the switch off; the levels here are the agent's own scale,
which the profile maps to the model's words at the send (`model_profile.shape`).
"""
import json
import os
import re
import threading
import time
import urllib.request
from typing import Optional

from . import model_profile as _mp

#: The agent's effort scale (§4YK: four levels; a model without one leaves it out of its profile).
LEVELS = _mp.EFFORT_LEVELS


def _spec():
    """The main model's effort description (None = its template takes none)."""
    return _mp.main().effort


def enabled() -> bool:
    """The startup switch (read per call; the launcher sets it once) — and a
    main model whose template takes an effort (§4VM)."""
    return os.environ.get("GHOST_REASONING_EFFORT", "0").strip() == "1" and _spec() is not None


def level_names() -> dict:
    """§4WD: the main model's own word for each agent level it has, for the
    clients' labels (Qwen4: medium → "high"); {} = its template takes none."""
    spec = _spec()
    return {k: str(spec.levels[k]) for k in LEVELS if k in spec.levels} if spec is not None else {}


def shown(level) -> str:
    """§4WD: an agent level in the main model's own word, for log lines and
    labels (Qwen4: "medium" → "high"); the level itself when the model has no
    word for it. Records and headers keep the agent's level."""
    try:
        return level_names().get(level) or str(level or "")
    except Exception:  # noqa: BLE001 — a log line never fails a turn
        return str(level or "")


def parse_override(value) -> str:
    """A level as the web UI sends it, or "" (auto: send nothing). §4YK: a level
    the main model does not have is read as the model's word ("high" on Qwen4 is
    the agent's medium: one level, one name, so no head is re-read for it), else ""."""
    v = str(value or "").strip().lower().replace("-", "")
    if v not in LEVELS:
        return ""
    spec = _spec()
    return v if spec is None or v in spec.levels else spec.agent_level(v)


def thinking_off(payload) -> bool:
    return _mp.is_no_think(payload)


def apply(payload, level: str, *, think_off_too: bool = False):
    """A copy of ``payload`` carrying ``reasoning_effort`` (a caller's own
    value wins); the same object when there is nothing to set or the turn
    does not think — unless ``think_off_too``.

    §4VW ``think_off_too``: a main turn with thinking off keeps the request's
    level, so the template renders the same prompt as the request's other
    turns. Inkling 2 writes "Thinking effort level" right after the head
    whatever the thinking switch says: the report turn of req 06f7f76a fell
    back to the server's level (0.99 → 0.7) and re-read 47k tokens from that
    line on (611 s). The template decides what the level does on a
    thinking-off call (Qwen's writes no sentence then: the same prompt as
    before), and a model whose thinking-off switch is itself a level drops
    it at the send (`model_profile.shape`: thinking off wins)."""
    if level not in LEVELS or not isinstance(payload, dict):
        return payload
    if thinking_off(payload) and not think_off_too:
        return payload
    kw = payload.get("chat_template_kwargs")
    kw = dict(kw) if isinstance(kw, dict) else {}
    kw.setdefault(_mp.EFFORT_KEY, level)
    return {**payload, "chat_template_kwargs": kw}


#: The 27B template's own xhigh sentence, verbatim — what the template writes
#: when the owner picks xhigh (the built-in Qwen profile's).
XHIGH_SENTENCE = _mp.QWEN38.effort.escalation

#: How long a looked-up server default is trusted: a llama restart can
#: change it without the agent restarting.
SERVER_DEFAULT_TTL_S = 300.0
#: ``gen`` counts the forgets: a look-up that began before one keeps nothing (§4WB)
_server_default = {"level": "", "at": 0.0, "busy": False, "leads": False, "gen": 0}
_server_default_lock = threading.Lock()


def level_in_render(prompt: str) -> str:
    """The level a rendered prompt was made at: the template's sentence, or
    medium when it wrote none (the template's medium has no sentence)."""
    # §4RW-f r2: the system block only (a profile could quote the sentence),
    # and its last match — the template appends the sentence last. §4WB (review
    # r2): its FIRST match on a template that writes the level first (Qwen4:
    # the tools follow it in the same block, and a tool text could quote it)
    spec = _spec()
    if spec is None:
        return "medium"
    written = _written_level(prompt, spec, first=level_leads_head())
    return (spec.agent_level(written) or spec.unmarked) if written is not None else spec.unmarked


def _written_level(prompt, spec, first: bool = False):
    """What the template wrote as the level in the system part of ``prompt``
    (the model's word, or what it renders that word as) — None = no sentence."""
    text = str(prompt or "")
    if spec.system_end:
        text = text.split(spec.system_end, 1)[0]
    found = re.findall(spec.sentence_re, text) if spec.sentence_re else []
    return (found[0] if first else found[-1]) if found else None


#: The system text of the render that also tells WHERE the level is written.
_HEAD_MARK = "GHOST-HEAD-MARK"


def leads_in_render(prompt: str, spec, probe: str) -> Optional[bool]:
    """§4WB: in a render made at level ``probe`` with `_HEAD_MARK` as its
    system text — is the level written BEFORE the system text (Qwen4: a block
    of its own that opens the prompt)? Then two levels' prompts part at their
    first tokens and no head of one serves the other. False = after it (Qwen
    3.8: the sentence closes the system block, ~28k tokens in). None = the
    render does not say (no such sentence, or the system text is not in it)."""
    try:
        text = str(prompt or "")
        at = text.find(_HEAD_MARK)
        found = [m for m in re.finditer(spec.sentence_re, text) if spec.agent_level(m.group(1)) == probe]
        if at < 0 or not found:
            return None
        return found[0].start() < at
    except Exception:  # noqa: BLE001
        return None


def _render(base_url: str, timeout: float, kwargs=None, system: str = "S") -> str:
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": "U"}]}
    if kwargs:
        body["chat_template_kwargs"] = kwargs
        body = _mp.shape_main(body, quiet=True)  # §4VM: the level in the model's own word (a render: nothing is sent)
    req = urllib.request.Request(str(base_url).rstrip("/") + "/apply-template",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    from ..utils.egress_guard import direct_urlopen   # §4XC: never a system/env proxy
    with direct_urlopen(req, timeout=timeout) as r:
        prompt = json.loads(r.read().decode("utf-8", "replace")).get("prompt")
    return prompt if isinstance(prompt, str) else ""


def fetch_server_default(base_url: str, timeout: float = 3.0) -> str:
    """§4RC: the level the llama server's own ``--chat-template-kwargs`` gives
    a request that sends none — read from its renderer (``/apply-template``
    renders text only; it does not touch the slot or the cache). "" when the
    server cannot say, or its template has no levels (review r1: the 35B's
    writes no sentence either — it is checked with a low render first)."""
    try:
        spec = _spec()
        if spec is None or not spec.sentence_re:
            return ""
        # a level that writes a sentence, asked for: a template without levels writes none
        probe = next((lv for lv in LEVELS if lv != spec.unmarked and lv in spec.levels), "")
        if not probe:
            return ""
        with _server_default_lock:
            gen = _server_default["gen"]     # (§4WB r2: what a forget during the renders voids)
        asked = _render(base_url, timeout, {_mp.EFFORT_KEY: probe}, system=_HEAD_MARK)
        marked = re.findall(spec.sentence_re, asked)
        if not any(spec.agent_level(m) == probe for m in marked):    # the word, or what the template writes for it
            return ""
        # §4WB: the same render says where the level is written (kept with the
        # level; a render that does not say changes nothing)
        leads = leads_in_render(asked, spec, probe)
        if leads is not None:
            with _server_default_lock:
                if _server_default["gen"] == gen:
                    _server_default["leads"] = leads
        prompt = _render(base_url, timeout)
        if not prompt:
            return ""
        # §4VM-d: a default the template WRITES but that is none of the agent's levels (Inkling's
        # own 0.9 when the launcher sets none) is not "medium" — it is unknown
        written = _written_level(prompt, spec)
        if written is not None and not spec.agent_level(written):
            return ""
        return level_in_render(prompt)
    except Exception:  # noqa: BLE001
        return ""


def refresh_server_default(base_url: str, timeout: float = 3.0) -> str:
    """Look the server default up now (blocking; call off the event loop).
    A failed lookup keeps the last known value."""
    with _server_default_lock:
        gen = _server_default["gen"]
    level = fetch_server_default(base_url, timeout)
    if level:
        with _server_default_lock:
            if _server_default["gen"] != gen:
                return ""                    # §4WB r2: forgotten meanwhile — that was the model before
            _server_default.update(level=level, at=time.monotonic())
    return level


def _refresh_in_thread(base_url: str) -> None:
    try:
        for _ in range(2):                   # (once more when a forget came while it ran: the new model's)
            with _server_default_lock:
                gen = _server_default["gen"]
            refresh_server_default(base_url)
            with _server_default_lock:
                if _server_default["gen"] == gen:
                    break
    finally:
        with _server_default_lock:
            _server_default["busy"] = False


def known_server_default() -> str:
    """The last known server default, without starting a lookup ("" before
    the first one) — for the health answer, which clients poll."""
    with _server_default_lock:
        return _server_default["level"]


def server_default(base_url: str) -> str:
    """The last known server default ("" before the first lookup). Never
    blocks: a stale or missing value starts one lookup in a thread."""
    with _server_default_lock:
        level, at = _server_default["level"], _server_default["at"]
        stale = not level or time.monotonic() - at > SERVER_DEFAULT_TTL_S
        start = stale and bool(base_url) and not _server_default["busy"]
        if start:
            _server_default["busy"] = True
    if start:
        threading.Thread(target=_refresh_in_thread, args=(base_url,), daemon=True,
                         name="effort-server-default").start()
    return level


def thinking_off_level() -> Optional[str]:
    """The level a thinking-off call is BOOKED as: the main model's unmarked
    level. For Qwen that is exact (its template writes no sentence then, the
    same text as medium). For a template that writes something of its own for
    "off" it is a label only: the rendered text differs from the unmarked
    level's, the server re-reads from that line on, and the saved head — keyed
    on the rendered text — is never served for the wrong text. (§4VW: Inkling 2
    has no off switch in its profile — a main thinking-off turn carries the
    request's level and its template writes that level.) None when the model
    has no switch to turn thinking off — the call then renders whatever level
    it carries."""
    spec, profile = _spec(), _mp.main()
    if profile.think_off is None:
        return None
    return spec.unmarked if spec is not None else "medium"


def level_is_in_head() -> bool:
    """The main model's template writes the effort level inside the request
    head, so the head differs per level (Qwen). False = it is written after
    the head (or the model has no levels): one head serves every level, and
    the agent neither tracks a level for the slot nor keeps a head per level."""
    spec = _spec()
    return spec is not None and spec.in_head


def level_leads_head() -> bool:
    """§4WB: the level is written before the head (`leads_in_render`), as
    last read from the server — False until then, and for a template that
    writes it after the head or has no levels."""
    if not level_is_in_head():
        return False
    with _server_default_lock:
        return bool(_server_default.get("leads"))


def forget_server_default() -> None:
    """Drop the looked-up server level (the main model changed: the old
    model's level says nothing about the new one)."""
    with _server_default_lock:
        _server_default.update(level="", at=0.0, leads=False, gen=_server_default["gen"] + 1)


