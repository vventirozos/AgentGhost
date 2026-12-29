"""§5BI — tool-call text in the format of a model that writes to channels (Muse Glimmer).

Such a model writes a call as ``<atem:function_calls><atem:invoke name="…"><atem:parameter name="…">…`` and a
remark between calls under a ``commentary`` header. When it makes a mistake in one, the model server cannot read it
and returns the raw text as the answer; everything after the client knows only the ``<tool_call>`` /
``<function …>`` formats, so the owner was shown ``</commentary>`` and half a call.

One rule, at the client, where every reply of a model passes (`core/llm.py`, beside `core/think_split.py`): a call in
this format is REWRITTEN as a ``<tool_call>`` block. The parser, the retry, the clean-up of the stream and of the
reply, the "was not executed" note and the pages then treat it exactly as they treat the old formats. What belongs to
no call — a stray closing tag, a channel header — is removed.

* A call without its opening (it starts at ``<atem:parameter name=…>``) becomes a block no parser can read: it is
  answered with the retry and the note, never run by a guess.
* A value is written as CDATA with the parser's own tags split, so it comes back to the letter whatever it holds.
* A call that stands in a tool result or a user message of the same request (a page, a mail, a file) is a quotation:
  it stays as text and does not run. Only then is a call kept back until it closes.
* Not touched: closed code fences, inline code, strings of a JSON answer, a ``</commentary>`` that has its opening, a
  tag named in a sentence, structured calls (their arguments never pass here).

`CallText` reads the text in pieces; the whole text is one piece, so a streamed and a non-streamed reply cannot
differ. It is used only for a model whose profile says so (`applies`): other models' replies are not looked at.
"""
from __future__ import annotations

import html
import re
from typing import Any, AsyncIterator, Optional

from .think_split import HELD_TICK, _delta, _finish, _frame, _is_end, _synth, _with_content, _without_content

_START_RE = re.compile(r"<(?=/?atem:|/?commentary\b|\|(?:start|eom|eot|message)\|>)|(?:(?<=\n)|\A)(?=(?:assistant )?to=)")
_STARTS = ("<atem:", "</atem:", "<commentary", "</commentary", "<|start|>", "<|eom|>", "<|eot|>", "<|message|>")
_TO_LINE_RE = re.compile(r"(?:assistant )?to=[\w.$-]+[ \t]*\n\s*(?=<atem:(?:function_calls|invoke|parameter)\b)")
_TO_LINE_OPEN_RE = re.compile(r"(?:assistant )?to=[\w.$-]*[ \t]*(?:\n\s*(?:<[a-z:_]*)?)?\Z")
_ATTR = r"\s+[a-z_]+\s*=\s*(?:\"[^\"<>]*\"|'[^'<>]*'|[\w.$-]+)"
_NAME = r"\s+name\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([\w.$-]+))(?:" + _ATTR + r")*\s*/?>"
_INVOKE_RE = re.compile(r"<atem:invoke" + _NAME)
_NAMELESS_RE = re.compile(r"<atem:invoke(?:" + _ATTR + r")*\s*>")
_PARAM_RE = re.compile(r"<atem:parameter" + _NAME)
_VALUE_TAG_RE = re.compile(r"</?atem:parameter\b[^<>]*>")
_BARE_TAG_RE = re.compile(r"</?atem:parameter\b[^<>]*>|</atem:(?:invoke|function_calls)\s*>")
_TAG_OPEN_RE = re.compile(r"</?atem:(?:[a-z_]*|[a-z_]+(?:" + _ATTR + r")*\s*/?|[a-z_]+(?:" + _ATTR + r")*\s+[a-z_]+"
                          r"\s*(?:=\s*(?:\"[^\"<]*|'[^'<]*|[\w.$-]*))?)\Z|<commentary\b[^<>\n]*\Z|</commentary\s*\Z")
_PROSE_RE = re.compile(r"</?atem:[a-z_]+\s.*(?<=\s)(?!n?a?m?e?\Z)[a-z_]+\Z", re.DOTALL)      # "the <atem:invoke tag"
_CALLS_RE = re.compile(r"<atem:function_calls\s*>")
_CLOSE_RE = re.compile(r"</atem:[a-z_]*\s*>")
_HEADER_RE = re.compile(r"<\|start\|>([\w .=/-]{0,120})<\|message\|>")
_HEADER_OPEN_RE = re.compile(r"<\|start\|>[\w .=/-]{0,120}(?:<[|a-z]*)?\Z")
_FENCE_RE = re.compile(r"[ \t]*(`{3,}|~{3,})([^`\n]*)\Z")
_SENTENCE_END = ".!?…:;)\"'*_”’"
# the tags the parsers and scrubbers read as structure, split inside a value
_SPLIT_RE = re.compile(r"<(?=/?(?:tool|function|parameter|think)|!\[CDATA)|\]\]>", re.IGNORECASE)
_NAMED_AFTER = " \t,.;:)"
_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "«": "»", "(": ")", "[": "]", "*": "*"}
_CDATA, _ATADC = "<![CDATA[", "]]>"


def applies(profile: Any) -> bool:
    """The model writes its calls to channels of its own: shown its history in its own format, no think tags."""
    d = getattr(profile, "dialect", None)
    return d is not None and d.history == "native" and d.think_tags is False


def _value(text: str) -> str:
    return _SPLIT_RE.sub(lambda m: (m.group(0)[0] + _ATADC + _CDATA + m.group(0)[1:]), text)


def _bare(text: str) -> str:
    """``text`` without what a copy changes: white space, quote marks, a JSON or HTML escape, the ``>`` of a mail."""
    text = re.sub(r"(?m)^[ \t]*(?:>[ \t]?)+", "", html.unescape(text))
    return re.sub(r"\\[nrt]|\\(?=[\"'])|[\s\"']+", "", text)


def quotable(messages: Any) -> tuple:
    """The texts sent with a request that hold a call: tool results and user messages (a page, a mail, a file)."""
    found = []
    for m in messages if isinstance(messages, list) else ():
        if isinstance(m, dict) and m.get("role") in ("tool", "user"):
            c = m.get("content")
            for text in [c] if isinstance(c, str) else [p.get("text") for p in c or () if isinstance(p, dict)]:
                if isinstance(text, str) and "atem:invoke" in text:
                    found.append(_bare(text))
    return tuple(found)


def _open_run(par: str) -> str:
    """The backticks of a code span that ``par`` opens and does not close ("" = none)."""
    pos, runs = 0, list(re.finditer(r"`+", par))
    while pos < len(runs):
        run = runs[pos].group(0)
        close = next((i for i in range(pos + 1, len(runs)) if runs[i].group(0) == run), None)
        if close is None:
            if par.find("\n", runs[pos].end()) < 0 or len(run) < 3:
                return run
            pos += 1
            continue
        pos = close + 1
    return ""


class CallText:
    """``feed`` pieces of a reply, then ``finish``; both return the text to pass on. ``drop`` = leave a call out
    altogether (a side call that offers no tools: a title, a summary, a check). ``quoted`` = `quotable` texts: a call
    that stands in one of them is a quotation. It stays text and does not run."""

    def __init__(self, drop: bool = False, quoted: tuple = ()):
        self.quoted, self.cited = quoted, False      # cited: the text just passed on was a quotation
        self.cut = False             # nothing but white space since a removed tag
        self.drop, self.buf, self.out = drop, "", []
        self.state = "text"          # → "call" (between values) | "value" | "self" (reasoning under its own header)
        self.headless = False        # the call has lost its opening
        self.depth = 0               # openings quoted in the value being read
        self.line = self.par = ""    # the line and the paragraph read so far
        self.fence = ""              # the mark of an open code fence
        self.opened = 0              # `<commentary>` openings that are the text's own
        self.blank, self.trim, self.seam = True, False, False
        self.json: Optional[list] = None    # [depth, in a string, after a backslash] of an answer that is JSON
        self.changed = False

    def feed(self, text: str) -> str:
        self.buf += text
        return self._run(False)

    def finish(self) -> str:
        return self._run(True)

    def _run(self, final: bool) -> str:
        step = {"text": self._text, "call": self._call, "value": self._read_value, "self": self._self}
        while self.buf and step[self.state](final):
            pass
        if final and self.state == "value" and not self.drop:
            self.out.append(_ATADC)          # a cut value reads as what arrived; its call stays open = cut
            self.state = "call"
        elif final and self.state == "call" and self.headless and not self.drop:
            self.out.append(_ATADC)
            self.headless = False
        got, self.out = "".join(self.out), []
        return got

    # -- plain text ------------------------------------------------------------

    def _take(self, n: int) -> str:
        got, self.buf = self.buf[:n], self.buf[n:]
        return got

    def _plain(self, n: int) -> None:
        """Pass ``n`` characters on, and keep what decides about the next tag."""
        text = self._take(n)
        if self.trim:                        # the white space after a tag removed at the start of the reply
            text = text.lstrip()
        if not text:
            return
        self.trim = False
        if text.strip():
            self.cut = self.cited = False
        if self.seam and not text[0].isspace():
            self.out.append("\n\n")
        self.seam = False
        if self.blank and text.strip():
            self.blank = False
            if text.lstrip()[0] in "{[":
                self.json = [0, False, False]
        if self.json:
            self._read_json(text)
        self.out.append(text)
        parts = text.split("\n")
        for i, part in enumerate(parts):
            self.line += part
            self.par += part
            if i == len(parts) - 1:
                break
            m = _FENCE_RE.match(self.line)
            if m and not self.fence:
                self.fence = m.group(1)
            elif m and m.group(1).startswith(self.fence) and not m.group(2).strip():
                self.fence = ""
            self.par = "" if (m or self.fence or not self.line.strip()) else self.par + "\n"
            self.line = ""

    def _read_json(self, text: str) -> None:
        depth, quoted, escaped = self.json
        for ch in text:
            if escaped:
                escaped = False
            elif quoted:
                quoted, escaped = ch != '"', ch == "\\"
            elif ch == '"':
                quoted = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth <= 0:
                    self.json = None
                    return
        self.json = [depth, quoted, escaped]

    def _hold_from(self) -> int:
        """Where the end of the buffer could still become a tag."""
        at = self.buf.rfind("<")
        if at >= 0 and any(s.startswith(self.buf[at:]) for s in _STARTS):
            return at
        nl = self.buf.rfind("\n") + 1
        tail = self.buf[nl:]
        if tail and (nl or not self.line) and any(s.startswith(tail) for s in ("to=", "assistant to=")):
            return nl
        return len(self.buf)

    def _text(self, final: bool) -> bool:
        m = _START_RE.search(self.buf)
        while m and m.start() == 0 and not m.group(0) and self.line:
            m = _START_RE.search(self.buf, 1)            # (`to=` at the start of a piece, not of a line)
        if m is None or m.start():
            n = m.start() if m else (len(self.buf) if final else self._hold_from())
            self._plain(n)
            return bool(n and self.buf)
        if self.json and self.json[1]:
            self._plain(1)
            return True
        if self.fence and not m.group(0):    # (a line `to=…` in a code block)
            self._plain(1)
            return True
        code = self._code(final)
        if code is not None:
            if code:
                self._plain(code)
            return bool(code)
        return self._to_line(final) if not m.group(0) else self._tag(final)

    def _code(self, final: bool) -> Optional[int]:
        """The length of the code the buffer starts in, 0 = not known yet, None = not code."""
        if self.fence:
            m = re.compile(r"\n[ \t]*" + re.escape(self.fence) + self.fence[0] + r"*[ \t]*(?=\n" + (r"|\Z)" if final else ")")).search(self.buf)
            if m:
                return m.end()
            if not final:
                return 0
            self.fence = ""                  # never closed: not a fence
            return None
        run = _open_run(self.par)
        if not run:
            return None
        end = re.search(r"\n[ \t]*\n", self.buf)
        zone = self.buf[:end.start()] if end else self.buf
        m = re.search(r"(?<!`)" + run + r"(?!`)", zone)
        if m and (end or final or m.end() < len(self.buf)):
            return m.end()
        return None if (end or final) else 0

    def _to_line(self, final: bool) -> bool:
        m = _TO_LINE_RE.match(self.buf)
        if m:                                # the recipient line in front of a call
            self._remove(m.end())
        elif not final and _TO_LINE_OPEN_RE.match(self.buf):
            return False
        else:
            self._plain(1)
        return True

    def _remove(self, n: int) -> None:
        self._take(n)
        self.changed = self.cut = True
        self.trim = self.trim or self.blank

    def _drop_tag(self, n: int, final: bool) -> bool:
        """Remove a tag, with its line when it stands alone on it."""
        if not self.line.strip():
            m = re.match(r"[ \t]*(\n|\Z)?", self.buf[n:])
            if m.group(1) is not None:
                if not m.group(1) and not final:
                    return False
                n += m.end()
        self._remove(n)
        return True

    # -- tags ------------------------------------------------------------------

    def _before(self) -> tuple:
        """(the line has text, the tag stands right behind it, that text is a finished sentence)"""
        before = self.line.rstrip()
        glued = bool(before) and before == self.line
        return bool(before), glued, before[-1:] in tuple(_SENTENCE_END) and (glued or before[-1] != ":")

    def _in_quotes(self, n: int) -> bool:
        return bool(self.line) and _QUOTES.get(self.line[-1]) == self.buf[n:n + 1]

    def _named(self, n: int, final: bool) -> Optional[bool]:
        """An opening tag of ``n`` characters is named in a sentence ("write <atem:invoke name=…> first").
        None = not known yet."""
        text, glued, said = self._before()
        if not text or said or glued and self.line[-1] not in _QUOTES:
            return False
        if n >= len(self.buf) and not final:
            return None
        return self._in_quotes(n) if glued else self.buf[n:n + 1] in tuple(_NAMED_AFTER)

    def _closer(self, n: int, final: bool) -> bool:
        """A closing tag of ``n`` characters that belongs to no call."""
        text, glued, said = self._before()
        if self.cited:
            self._plain(n)
            self.cited = True
            return True
        if self.cut or not text:
            return self._drop_tag(n, final)
        rest = self.buf[n:]
        after = rest.lstrip()
        if not final and (not after or not glued and (after[0] == "<" and any(s.startswith(after) for s in _STARTS))):
            return False
        if glued:
            stray = not self._in_quotes(n)
        else:
            lone = not after or "\n" in rest[:len(rest) - len(after)]
            stray = lone and (said or bool(re.match(r"</?atem:", after))) or after.startswith("<atem:")
        if stray:
            return self._drop_tag(n, final)
        self._plain(n)                       # named in a sentence
        return True

    def _quotation(self, final: bool) -> Optional[int]:
        """The length of the call the buffer starts with when it is a quotation, 0 = it is not, None = not known yet."""
        start = _CALLS_RE.match(self.buf)
        rest = self.buf[start.end() if start else 0:].lstrip()
        m = _INVOKE_RE.match(self.buf, len(self.buf) - len(rest))
        if not m:                            # (behind the wrapper the opening may still be on its way)
            return None if start and not final and ("<atem:".startswith(rest) or _TAG_OPEN_RE.match(rest)) else 0
        end = re.compile(r"</atem:invoke\s*>|(?=<atem:invoke\b)").search(self.buf, m.end())
        if not (end and end.group(0)):       # not closed: what counts is its values
            if not (end or final):
                return None
            values = [v.end() for v in re.finditer(r"</atem:parameter\s*>", self.buf[:end.start() if end else None])]
            if not values:
                return 0
            stop, n = values[-1], values[-1]
        else:
            stop, n = end.start(), end.end()
        raw = _bare(self.buf[m.start():stop])
        for text in self.quoted:
            found = text.find(raw)
            while found >= 0:                # (the call to its end, not the first of its values)
                rest = text[found + len(raw):]
                if not rest.startswith("<atem:parameter") and (raw[-1] == ">" or rest[:1] in ("", "<")):
                    return n
                found = text.find(raw, found + 1)
        return 0

    def _tag(self, final: bool) -> bool:
        buf = self.buf
        if buf.startswith("<|"):
            return self._token(final)
        gt = buf.find(">")
        if gt < 0:
            if not _TAG_OPEN_RE.match(buf) or final and _PROSE_RE.match(buf):  # ("the <atem: prefix"): a mention
                self._plain(1)
            elif not final:
                return False
            elif buf.startswith("</"):       # cut inside a closing tag
                self._remove(len(buf))
            elif buf.startswith("<atem:"):   # cut inside an opening one: a cut call
                self._begin("", False)
                self.buf = ""
            else:
                self._plain(len(buf))
            return True
        if re.match(r"</commentary\s*>", buf):
            return self._commentary(gt + 1, final)
        if buf.startswith("<commentary"):
            self.opened += buf[gt - 1] != "/"
            self._plain(gt + 1)
            return True
        if _CLOSE_RE.match(buf):
            return self._closer(gt + 1, final)
        n = self._quotation(final) if self.quoted else 0
        if n is None:
            return False
        if n:
            self._plain(n)
            self.cited = True
            return True
        m = _CALLS_RE.match(buf)
        if m:
            rest = buf[m.end():].lstrip()
            if not rest and not final:
                return False
            if re.match(r"</?atem:", rest):
                self._take(len(buf) - len(rest))
            elif rest and not final and ("<atem:".startswith(rest) or "</atem:".startswith(rest)):
                return False
            elif (not rest or final and "<atem:".startswith(rest)) and not self.line.strip():
                self._begin("", False)
                self.buf = ""
            else:
                self._plain(m.end())         # the tag named in a sentence
            return True
        call, value = _INVOKE_RE.match(buf), _PARAM_RE.match(buf)
        m = call or value or (None if self.line.strip() else _NAMELESS_RE.match(buf))
        named = m and self._named(m.end(), final)
        if named is None and m:
            return False
        if not m or named:
            self._plain(m.end() if m else 1)
        elif value:
            self._begin("", True)
        else:
            self._begin((call.group(1) or call.group(2) or call.group(3) or "") if call else "", False)
            self._take(m.end())
        return True

    def _token(self, final: bool) -> bool:
        m = _HEADER_RE.match(self.buf)
        text, glued, said = self._before()
        if m:
            to_self = re.search(r"\bto=self\s*\Z", m.group(1))
            rest = self.buf[m.end():]
            if not (self.cut or not text or glued and said and not self._in_quotes(m.end())):
                self._plain(m.end())         # named in a sentence
                return True
            if not (self.cut or text or to_self):
                if not rest.strip(" \t") and not final:
                    return False
                if re.match(r"[ \t]+[a-z]", rest):
                    self._plain(m.end())
                    return True
            self._remove(m.end())
            self.state = "self" if to_self else "text"
            self.seam = self.state == "text" and not self.blank
            return True
        if not final and (any(s.startswith(self.buf) for s in _STARTS)
                          or _HEADER_OPEN_RE.match(self.buf)):
            return False
        m = re.match(r"<\|(?:eom|eot)\|>", self.buf)
        if m:
            after = self.buf[m.end():]
            follows = after.lstrip(" \t")
            if not final and ("<|start|>".startswith(follows) or "<atem:".startswith(follows)):
                return False
            if re.match(r"[ \t]*(?:<\|start\|>|<atem:)", after) or (
                    (self.cut or not text or glued or said) and re.match(r"[ \t]*(?:\n|\Z)", after)):
                self._remove(m.end())
                return True
        self._plain(2)
        return True

    def _commentary(self, n: int, final: bool) -> bool:
        if self.opened:
            self.opened -= 1
            self._plain(n)
            return True
        after = re.match(r"([ \t]*)(\S|\n|\Z)", self.buf[n:].replace("\r", ""))
        if not after.group(2) and not final:
            return False
        ends = after.group(2) in ("", "\n")
        before, glued, said = self._before()
        if not before:                       # "</commentary> closes the block", "</commentary>, the tag"
            stray = not (after.group(1) and after.group(2).islower() or after.group(2) in tuple(",;)"))
        else:
            stray = (glued or said) if ends else (glued and said)
        if not stray:
            self._plain(n)
            return True
        if before and not ends:
            self.seam = True
        return self._drop_tag(n, final)

    def _self(self, final: bool) -> bool:
        m = re.search(r"<\|(?:eom|eot)\|>|(?=<\|start\|>)", self.buf)
        if m:
            self.state = "text"
            self._take(m.end())
            return True
        self.buf = "" if final else self.buf[-9:]
        return False

    # -- a call ----------------------------------------------------------------

    def _put(self, text: str) -> None:
        if not self.drop:
            self.out.append(text)

    def _begin(self, name: str, headless: bool) -> None:
        self.changed = True
        self.state, self.headless = "call", headless
        self.trim, self.seam = self.drop and self.blank, False
        self.blank = self.drop and self.blank
        name = re.sub(r"[^\w.$-]", "", name)
        head = "" if not self.line else "\n"
        if headless:
            self._put(head + "<tool_call>\n" + _CDATA)
        else:
            self._put(head + "<tool_call>\n" + (f'<function name="{name}">\n' if name else ""))

    def _end(self, close: str) -> None:
        self._put((_ATADC + "\n</tool_call>") if self.headless else close)
        self.state, self.headless = "text", False
        self.seam = not self.blank
        self.line = self.par = ""
        self.cut = True

    def _call(self, final: bool) -> bool:
        """Between the values of a call."""
        if self.headless:                    # white space says nothing yet; text after it is the answer
            self.buf = self.buf.lstrip()
            if self.buf[:1] not in ("", "<"):
                self._end("")
                return True
        buf = self.buf
        if not buf:
            return False
        at = buf.find("<")
        if at:                               # (stray text in a call: the parser's to judge)
            self._put(self._take(at if at > 0 else len(buf)))
            return at > 0
        m = _PARAM_RE.match(buf)
        if m:
            name = re.sub(r"[^\w.$-]", "", m.group(1) or m.group(2) or m.group(3) or "")
            self._put(f"{name}: " if self.headless else f'<parameter name="{name}">{_CDATA}')
            self._take(m.end())
            self.state, self.depth = "value", 0
            return True
        if _INVOKE_RE.match(buf):            # the call before was not closed: the parser reads it as such
            if self.quoted and self._quotation(final) is None:
                return False
            if self.headless:
                self._put(_ATADC)
            self.state = "text"
            return self._tag(final)
        if _HEADER_RE.match(buf):            # another message begins
            self._end("</tool_call>")
            return True
        m = _CLOSE_RE.match(buf) or _CALLS_RE.match(buf) or re.match(r"<\|(?:eom|eot|message)\|>", buf)
        if m:
            tag = self._take(m.end())
            if tag.startswith("</atem:invoke"):
                self._end("</function>\n</tool_call>")
            elif tag.startswith("</atem:function_calls"):
                self._end("</tool_call>")
            return True
        if not final and (buf.startswith(("<atem:", "</atem:")) and ">" not in buf or any(s.startswith(buf) for s in _STARTS)
                          or _HEADER_OPEN_RE.match(buf)):
            return False
        if self.headless:
            self._end("")
        elif final and re.match(r"</?atem", buf):
            self.buf = ""                    # cut inside a tag of the call
        else:
            self._put(self._take(1))
        return True

    def _read_value(self, final: bool) -> bool:
        m = (_BARE_TAG_RE if self.headless else _VALUE_TAG_RE).search(self.buf)
        if m is None:
            n = len(re.sub(r"</?atem[a-z:]*\Z", "", self.buf)) if final else len(self.buf)
            if not final:                    # keep back what could become a tag, or the end mark of a value
                at = self.buf.rfind("<")
                if at >= 0 and (n - at < 24 or re.match(r"</?atem:parameter\b[^<>]*\Z", self.buf[at:])):
                    n = at
                n = min(n, len(self.buf.rstrip("]")))
            self._put(_value(self._take(n)))
            if final:
                self.buf = ""
            return False
        if m.start():
            self._put(_value(self._take(m.start())))
            return True
        if self.headless and "parameter" not in m.group(0):
            self.state = "call"
            return True
        if not m.group(0).startswith("</"):
            self.depth += bool(_PARAM_RE.match(m.group(0)))
            self._put(_value(self._take(m.end())))
            return True
        after = self.buf[m.end():].lstrip()
        if self.depth == 0 and not self.headless and not final and (
                not after or any(s.startswith(after) for s in _STARTS)):
            return False
        if self.depth or not (self.headless or not after or re.match(r"</?atem:|<\|", after)):
            self.depth -= bool(self.depth)
            self._put(_value(self._take(m.end())))
            return True
        self._take(m.end())
        self._put("\n" if self.headless else _ATADC + "</parameter>\n")
        self.state = "call"
        return True


def clean(text: str, drop: bool = False, quoted: tuple = ()) -> str:
    """A whole reply, as `CallText` reads it."""
    reader = CallText(drop, quoted)
    return reader.feed(text) + reader.finish()


def clean_message(result: Any, drop: bool = False, messages: Any = None) -> bool:
    """A non-streamed completion's text, in place. True when it changed. Never raises."""
    try:
        msg = result["choices"][0]["message"]
        text = msg.get("content")
        if not isinstance(text, str) or not text:
            return False
        new = clean(text, drop, quotable(messages))
        if new == text:
            return False
        msg["content"] = new
        return True
    except Exception:  # noqa: BLE001 — a repair never breaks a call
        return False


async def clean_stream(chunks: AsyncIterator[Any], messages: Any = None) -> AsyncIterator[Any]:
    """An SSE stream with its text read by `CallText`. A frame whose text does not change passes as it came; text kept
    back is sent before the end frame, before the first structured call, or with the next text."""
    quoted = quotable(messages)
    reader, template = CallText(quoted=quoted), None
    try:
        async for chunk in chunks:
            frame = _frame(chunk)
            delta = _delta(frame)
            text = delta.get("content")
            text = text if isinstance(text, str) else ""
            if text:
                template = frame
            new = reader.feed(text) if text else ""
            if (delta.get("tool_calls") or _is_end(chunk, frame)) and template is not None:
                tail = new + reader.finish()
                reader = CallText(quoted=quoted)      # (text after this is a message of its own)
                if text:
                    if tail == text:
                        yield chunk
                    else:
                        yield _with_content(frame, tail) if tail else _without_content(frame)
                else:
                    if tail:
                        yield _synth(template, "content", tail)
                    yield chunk
                template = None
            elif new == text:
                yield chunk
            elif new:
                yield _with_content(frame, new)
            elif any(v for k, v in delta.items() if k not in ("content", "role")) or _finish(frame):
                yield _without_content(frame)
            else:
                yield HELD_TICK
        tail = reader.finish()
        if tail and template is not None:
            yield _synth(template, "content", tail)
    finally:
        aclose = getattr(chunks, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:  # noqa: BLE001
                pass
