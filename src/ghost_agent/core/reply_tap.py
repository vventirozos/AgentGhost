"""§4MP: token streaming for the tools-on generation.

Since the planner arm was concluded (§4LF, 2026-10-04) every answer comes
from the tools-on call, which streams from llama-server internally but whose
text reached a streaming client only after the whole reply was finalized —
4–13 s (p90 ~18 s) after its first token. A `ReplyTap` forwards that text as
it is generated, under these rules:

* **hold** — nothing is sent before ``HOLD_CHARS`` of content: 84% of
  tool-call generations write no text first, and of those that do the p90
  is 238 chars (§4MP lens, 825 generations). A call inside the hold sends
  nothing.
* **may release** — the agent says when the text can be an answer at all:
  with thinking on and no reasoning channel yet, the content may itself be
  unparsed reasoning (§4KO/§4KP, r2 M2) and is held.
* **latch** — a call, think block, prompt bleed or raw-JSON call in the
  content (the agent's SHARED detectors, passed in as ``unsafe`` — r2 M3:
  a private copy missed four call shapes) or a native call delta stops
  forwarding for the generation; text already shown is retracted at once
  (r2: it used to stay on screen for the whole tool phase). The text from
  an unclosed ``<`` is never sent.
* **commit or retract** — when the request ends, the finalized reply either
  extends what was sent exactly (the rest goes out) or it does not: a
  ``ghost.retract`` frame tells the client to drop what it showed, and the
  whole reply follows. A new generation after shown text retracts first.
  When the one change is reply smoothing's own trim (the finalize reports it,
  §4TE), the frame also says ``trimmed`` and ``tail_chars``: a client that cannot
  erase keeps what it printed and prints only that many characters from the
  end of the reply. Never inferred from a diff: a review found that a removed
  "3 failed." reads exactly like removed narration.

The tap is created by the chat route for an owner's streamed request and
reached through ``reply_tap_context``; the agent only feeds it. No tap — the
route's old path, byte for byte.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("GhostAgent")

reply_tap_context: "contextvars.ContextVar[Optional[ReplyTap]]" = contextvars.ContextVar(
    "reply_tap", default=None)

#: content sent before this much text exists could still turn out to be the
#: preamble of a tool call (p90 238 chars before a call)
HOLD_CHARS = 240
#: the fallback when no detector is passed (unit use): call/think/result
#: tags and chat-template tokens
_BASIC_UNSAFE_RE = re.compile(
    r"<\s*/?\s*(?:tool_call|tool(?=[^\w]|$)|function|parameter|think|tool_response)|<\|im_|<\|endoftext", re.I)
#: every marker is shorter than this — the re-scan window behind new text
#: (r2: re-scanning the whole buffer on every delta was quadratic)
_SCAN_OVERLAP = 96
FRAME_CHARS = 15

def _default_unsafe(text: str) -> bool:
    """The agent's shared detector when it is loaded (always, in the
    service); the basic tag check otherwise."""
    try:
        from .agent import reply_tap_unsafe
    except Exception:  # noqa: BLE001
        return bool(_BASIC_UNSAFE_RE.search(text))
    return reply_tap_unsafe(text) or bool(_BASIC_UNSAFE_RE.search(text))


def _frame(chunk_id: str, created: int, model: str, delta: Dict[str, Any],
           finish: Optional[str] = None, ghost: Optional[Dict[str, Any]] = None,
           extra: Optional[Dict[str, Any]] = None) -> bytes:
    obj: Dict[str, Any] = {"id": chunk_id, "object": "chat.completion.chunk", "created": created,
                           "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if extra:
        obj.update(extra)
    if ghost:
        obj["ghost"] = {**(obj.get("ghost") or {}), **ghost}
    return f"data: {json.dumps(obj)}\n\n".encode("utf-8")


class ReplyTap:
    """One per streamed request. The agent calls `begin_generation`, `feed`
    and `tool_call_seen`; the route drains `queue` while the request runs and
    calls `finish` with the finalized reply."""

    def __init__(self, req_id: str, model: str, created: int, hold_chars: int = HOLD_CHARS):
        self.chunk_id = f"chatcmpl-{req_id}"
        self.model = model
        self.created = int(created)
        self.hold_chars = int(hold_chars)
        self.queue: "asyncio.Queue[bytes]" = asyncio.Queue()
        self.sent = ""              # the text the client shows now
        self._gen_raw = ""
        self._gen_sent = 0          # how much of this generation went out
        self._scanned = 0           # how much of it the unsafe check has seen
        self._open = False
        self._latched = False
        self._role_sent = False
        self._unsafe: Callable[[str], bool] = _default_unsafe
        self.retracts: List[str] = []
        self.released_generations = 0
        self.outcome = "not streamed"
        self.lead = ""              # §4MU: text the finalize will put at the reply's head
        self.quote_view = False     # §4OJ-c: show the reply with its quote markers hidden
        self.quote_sources = None   # §5AV n11: a callable, the evidence a quote is looked up in
        self._qf = None             # the generation's MarkerFilter
        self._qf_len = 0
        self._qf_seen = ""
        self._trims: List[str] = []   # §4TE: the reply through finalize's reported trims
        self.progress_wanted = False  # §4UT: the client shows steps (`X-Ghost-Progress: 1` or `steps`)
        self.progress_sentences = True  # §4UY S10: and their Nova sentences (`1`; `steps` = no Nova call)
        self.progress_results = False   # §4XU-b: the client shows what the calls returned (`X-Ghost-Results: 1`)
        self._look_rows: List[Any] = []  # §4UY image-1: the owned look lines of this request's pictures
        self._looks = None               # the generation's LookPlacer

    def set_lead(self, text: str) -> None:
        """§4MU: the finalize prepends a staged block (a deferred correction
        or caveat from an earlier turn) to the reply. Streamed without it,
        the shown text no longer prefixed the final one and the whole reply
        was retracted — and with every verdict now late, more of them queue
        one. The tap opens the stream with it instead."""
        self.lead = str(text or "")

    # ── the agent's side ──────────────────────────────────────────────
    def note_trim(self, before: str, after: str) -> None:
        """§4TE: finalize's reply smoothing changed ``before`` into ``after``.
        Consecutive trims chain; an unreported edit between two starts over, so
        the earlier text can no longer explain the screen."""
        before, after = str(before or ""), str(after or "")
        if self._trims and self._trims[-1] == before:
            self._trims.append(after)
        else:
            self._trims = [before, after]

    def bind(self, req_id: str) -> None:
        """The id the turn was filed under (a colliding client id is renamed
        `id#2` by the turn registry — r2: frames carried the route's)."""
        if req_id:
            self.chunk_id = f"chatcmpl-{req_id}"

    def begin_generation(self, unsafe: Optional[Callable[[str], bool]] = None) -> None:
        if self.sent:
            self._retract("a new generation")
        if unsafe is not None:
            self._unsafe = unsafe
        self._gen_raw, self._gen_sent, self._scanned = "", 0, 0
        self._qf, self._qf_len, self._qf_seen = None, 0, ""
        self._open, self._latched = True, False
        self._looks = None
        if self._look_rows:
            try:
                from .agent import LookPlacer
                self._looks = LookPlacer(self._look_rows)
            except Exception:  # noqa: BLE001 — the line then comes with the rest
                self._looks = None

    def set_looks(self, rows) -> None:
        """§4UY image-1: the look lines the SYSTEM shows under this request's
        pictures (`agent._owned_look_rows` of the tool results so far), for the
        generations that follow. A line goes out under its picture as soon as
        the picture's markdown block has ended — by `agent.owned_look_insertions`,
        the rule the finalized reply is placed by, so the reply extends what was
        shown (live 76e8b1d0: the line came 54 s later, at the reply's end)."""
        self._look_rows = list(rows or [])

    def tool_call_seen(self) -> None:
        self._latch("a tool call followed")

    def end_generation(self) -> None:
        self._open = False

    def feed(self, full_content: str, may_release: bool = True) -> None:
        """``full_content``: this generation's content so far."""
        if not self._open or self._latched:
            return
        text = full_content or ""
        if self.quote_view:                  # §4OJ-c: markers never reach the screen (r5: one append-only
            if self._qf is None or len(text) < self._qf_len or not text.startswith(self._qf_seen):
                from .quote_bound import MarkerFilter       # machine per generation, fed the NEW text only)
                self._qf, self._qf_len, self._qf_seen = MarkerFilter(self.quote_sources), 0, ""
            self._qf.feed(text[self._qf_len:])
            self._qf_len, self._qf_seen = len(text), text[:64]
            text = self._qf.text()
        self._gen_raw = text
        start = max(0, self._scanned - _SCAN_OVERLAP)
        if text.lstrip().startswith("{"):       # the raw-JSON call shape (agent.py fallback parser)
            self._latch("raw JSON (a call shape)")
            return
        if self._unsafe(text[start:]):
            self._latch("call, think or bleed markup")
            return
        self._scanned = len(text)
        if not may_release:
            return
        if not self._gen_sent and len(text.strip()) < self.hold_chars:
            return
        safe_end = len(text)
        lt = text.rfind("<", max(0, len(text) - 32))
        if lt >= 0 and ">" not in text[lt:] and "\n" not in text[lt:]:
            safe_end = lt                       # may be the start of a marker
        if self._looks is not None:             # §4UY image-1: a picture's block end is not known yet
            safe_end = self._looks.hold(text, self._gen_sent, safe_end)
        if safe_end <= self._gen_sent:
            return
        piece = (self._looks.take(text, self._gen_sent, safe_end) if self._looks is not None
                 else text[self._gen_sent:safe_end])
        if not self._gen_sent:
            piece = piece.lstrip()
            if not piece:
                return
            self.released_generations += 1
            if self.lead and not self.sent:
                piece = self.lead + piece
        self._gen_sent = safe_end
        self._send_text(piece)

    # ── the route's side ──────────────────────────────────────────────
    def finish(self, final_text: str, extra: Optional[Dict[str, Any]] = None,
               created: Optional[int] = None) -> List[bytes]:
        """The frames that close the reply: the rest of ``final_text`` when
        it extends what was sent exactly, else a retract and all of it."""
        final_text = final_text or ""
        out: List[bytes] = []
        if created:
            self.created = int(created)
        _shown = self.sent.replace("\r", "")        # finalize drops "\r" (§4MR: CRLF always retracted)
        if self.sent and final_text.startswith(_shown):
            rest = final_text[len(_shown):]
            outcome = "committed"
        elif self.sent and final_text.rstrip() == self.sent.rstrip():
            rest = ""                           # only trailing whitespace differs
            outcome = "committed"
        else:
            had_sent = bool(self.sent)
            if had_sent:
                _tail = self._trim_tail(_shown, final_text)
                if _tail is None:
                    out.append(self._retract_frame("the reply was rewritten"))
                else:       # §4TE: a client that cannot erase need not reprint
                    out.append(self._retract_frame("narration trimmed", {
                        "trimmed": True, "tail_chars": len(_tail)}))
            rest = final_text
            outcome = "retracted" if (had_sent or self.retracts) else "not streamed"
        if not self._role_sent:
            out.append(_frame(self.chunk_id, self.created, self.model, {"role": "assistant"}, extra=extra))
            self._role_sent = True
        for i in range(0, len(rest), FRAME_CHARS):
            out.append(_frame(self.chunk_id, self.created, self.model,
                              {"content": rest[i:i + FRAME_CHARS]}, extra=extra))
        out.append(_frame(self.chunk_id, self.created, self.model, {}, finish="stop", extra=extra))
        out.append(b"data: [DONE]\n\n")
        self.outcome = outcome
        return out

    def progress(self, step: Dict[str, Any]) -> None:
        """§4UT: a progress frame (a finished tool step, or its sentence) — never reply text: no choices,
        ``ghost.progress`` first (``core.progress.frame_bytes``), so the route does not count it as the reply
        having started and a retract never touches it. Never raises."""
        try:
            from .progress import frame_bytes
            self.queue.put_nowait(frame_bytes(self.chunk_id, self.created, self.model, dict(step)))
        except Exception as e:  # noqa: BLE001 — progress never breaks a reply
            logger.debug("progress frame dropped: %s", e)

    def retract_before_stream(self) -> List[bytes]:
        """A forced final (or an error) follows: drop what was shown first."""
        return [self._retract_frame("a streamed final follows")] if self.sent else []

    # ── internals ─────────────────────────────────────────────────────
    def _client_view(self, text: str) -> str:
        """``text`` as the client is shown it (quote markers hidden)."""
        if not self.quote_view:
            return text
        from .quote_bound import MarkerFilter
        f = MarkerFilter(self.quote_sources)
        f.feed(text)
        f.finish()
        return f.text()

    def _trim_tail(self, shown: str, final_text: str) -> Optional[str]:
        """§4TE: the new text at the end of ``final_text`` when the screen
        differs from it by smoothing's reported trims and nothing else; None
        otherwise. Both ends are exact: what was shown is a reply smoothing
        received, and the final starts with the reply it finally returned."""
        if not self._trims:
            return None
        views = [self._client_view(t).replace("\r", "").strip() for t in self._trims]
        if self._look_rows:
            # §4UY image-1 (review m1): the screen and the final carry the look lines the
            # placement rule put in — a trim view is compared as the stream would send it
            try:
                from .agent import place_owned_looks
                views = [place_owned_looks(v, self._look_rows, final=False) for v in views]
            except Exception:  # noqa: BLE001 — no views: a plain retract, as before
                return None
        after = views[-1]
        final = final_text.lstrip()
        if not after or shown.strip() not in views[:-1] or not final.startswith(after):
            return None
        if after.count("```") % 2:      # a tail opening inside a fence renders wrongly on its own
            return None
        return final[len(after):]

    def _latch(self, why: str) -> None:
        self._latched = True
        if self.sent:
            self._retract(why)

    def _send_text(self, text: str) -> None:
        if not self._role_sent:
            self.queue.put_nowait(_frame(self.chunk_id, self.created, self.model, {"role": "assistant"}))
            self._role_sent = True
        for i in range(0, len(text), FRAME_CHARS):
            self.queue.put_nowait(_frame(self.chunk_id, self.created, self.model,
                                         {"content": text[i:i + FRAME_CHARS]}))
        self.sent += text

    def _retract_frame(self, why: str, detail: Optional[Dict[str, Any]] = None) -> bytes:
        self.retracts.append(why)
        self.sent = ""
        return _frame(self.chunk_id, self.created, self.model, {},
                      ghost={"retract": True, **(detail or {})})

    def _retract(self, why: str) -> None:
        self.queue.put_nowait(self._retract_frame(why))
