"""Reply finishing audit (12-10 review of the reply finishing pipeline).

After the model writes its reply, many steps rewrite it before the user reads it: prompt-bleed truncation, markup
scrubs, label strips, paragraph dedupe, link scrubs, quote markers, the start-with hoist. About a dozen of them
removed text without a trace — the raw model text is stored nowhere — so a step that ate a sentence ("it refused
—.") was invisible until someone read the reply. This module records, per finished turn, each step that SHRANK
the reply: its name, the non-space characters it removed, and a short excerpt of what went. One census row per
turn (kind "finish", owner turns only, redacted like every census row). Recording only — it never changes text.
"""
from __future__ import annotations

import difflib
import re
from typing import List, Optional

#: excerpt of the removed text kept per step
EXCERPT_CHARS = 160


def _visible(t: str) -> int:
    return len(re.sub(r"\s+", "", t or ""))


#: the middle (after the shared start and end are trimmed) is diffed only up to this size — review r1 MAJOR: a
#: character diff of a 19k reply with scattered cuts took 17 s on the event loop
DIFF_MAX = 4000


def _removed(before: str, after: str):
    """``(visible chars removed, excerpt)`` — deletions only, so text appended in the same span never hides a cut
    (review r1 m3). Shared start and end are trimmed first (linear); the middle is diffed when small, else counted
    by size. Whitespace is collapsed first: a re-spaced line removes nothing."""
    before, after = re.sub(r"\s+", " ", before).strip(), re.sub(r"\s+", " ", after).strip()
    i, n = 0, min(len(before), len(after))
    while i < n and before[i] == after[i]:
        i += 1
    j = 0
    while j < n - i and before[len(before) - 1 - j] == after[len(after) - 1 - j]:
        j += 1
    mb, ma = before[i:len(before) - j], after[i:len(after) - j]
    if not mb:
        return 0, ""
    if len(mb) + len(ma) > DIFF_MAX:
        gone = max(0, _visible(mb) - _visible(ma))
        return gone, re.sub(r"\s+", " ", mb.strip())[:EXCERPT_CHARS] if gone else ""
    sm = difflib.SequenceMatcher(None, mb, ma)
    runs = [mb[i1:i2] for op, i1, i2, _j1, _j2 in sm.get_opcodes() if op in ("delete", "replace")]
    gone = sum(_visible(r) for r in runs)
    return gone, re.sub(r"\s+", " ", " … ".join(r.strip() for r in runs if r.strip()))[:EXCERPT_CHARS]


class FinishAudit:
    """Snapshots of the reply between the finishing steps. ``note(step, text)`` after each step that may remove."""

    def __init__(self, text: str) -> None:
        self.prev = str(text or "")
        self.start_chars = _visible(self.prev)
        self.steps: List[dict] = []

    def note(self, step: str, text: Optional[str]) -> None:
        try:
            now = str(text or "")
            if now != self.prev:
                gone, excerpt = _removed(self.prev, now)
                if gone > 0:
                    self.steps.append({"step": step, "removed": gone, "excerpt": excerpt})
            self.prev = now
        except Exception:  # noqa: BLE001 — recording never costs a reply
            pass

    def row(self) -> dict:
        return {"start_chars": self.start_chars, "end_chars": _visible(self.prev), "steps": self.steps}
