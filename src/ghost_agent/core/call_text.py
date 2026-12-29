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
* Not touched: closed code fences, inline code, strings of a JSON answer, a ``</commentary>`` that has its opening, a
  tag named in a sentence, structured calls (their arguments never pass here).

`CallText` reads the text in pieces; the whole text is one piece, so a streamed and a non-streamed reply cannot
differ. It is used only for a model whose profile says so (`applies`): other models' replies are not looked at.
"""
from __future__ import annotations

import html
import json
import re
from typing import Any, AsyncIterator, List, Optional

from .think_split import HELD_TICK, _delta, _finish, _frame, _is_end, _synth, _with_content, _without_content

_START_RE = re.compile(r"<(?=/?atem:|/?commentary\b|\|)|(?:(?<=\n)|\A)(?=(?:assistant )?to=)")
_STARTS = ("<atem:", "</atem:", "<commentary", "</commentary", "<|start|>", "<|eom|>", "<|eot|>", "<|message|>")
_TO_LINE_RE = re.compile(r"(?:assistant )?to=[\w.$-]+[ \t]*\n\s*(?=<atem:(?:function_calls|invoke|parameter)\b)")
_TO_LINE_OPEN_RE = re.compile(r"(?:assistant )?to=[\w.$-]*[ \t]*(?:\n\s*(?:<[a-z:_]*)?)?\Z")
_NAME = r"\s+name\s*=\s*(?:\"([^\"]*)\"|'([^']*)')[^<>]*>"
_INVOKE_RE = re.compile(r"<atem:invoke" + _NAME)
_PARAM_RE = re.compile(r"<atem:parameter" + _NAME)
_VALUE_TAG_RE = re.compile(r"</?atem:parameter\b[^<>]*>")
_BARE_TAG_RE = re.compile(r"</?atem:parameter\b[^<>]*>|</atem:(?:invoke|function_calls)\s*>")
_TAG_OPEN_RE = re.compile(r"</?atem:[a-z_]*\s*(?:(?<=\s)n?a?m?e?\s*(?:=\s*(?:\"[^\"<]*\"?|'[^'<]*'?)?\s*)?)?\Z"
                          r"|<commentary\b[^<>\n]*\Z|</commentary\s*\Z")
_CALLS_RE = re.compile(r"<atem:function_calls\s*>")
_CLOSE_RE = re.compile(r"</atem:[a-z_]*\s*>")
_HEADER_RE = re.compile(r"<\|start\|>([^<\n]{0,120})<\|message\|>")
_HEADER_OPEN_RE = re.compile(r"<\|start\|>[^<\n]{0,120}(?:<[|a-z]*)?\Z")
_FENCE_RE = re.compile(r"[ \t]*(`{3,}|~{3,})([^`\n]*)\Z")
_SENTENCE_END = ".!?…:;)\"'*_”’"
# the tags the parsers and scrubbers read as structure, split inside a value
_SPLIT_RE = re.compile(r"<(?=/?(?:tool|function|parameter|think)|!\[CDATA)|\]\]>", re.IGNORECASE)
_CDATA, _ATADC = "<![CDATA[", "]]>"


def applies(profile: Any) -> bool:
    """The model writes its calls to channels of its own: shown its history in its own format, no think tags."""
    d = getattr(profile, "dialect", None)
    return d is not None and d.history == "native" and d.think_tags is False


def _value(text: str) -> str:
    return _SPLIT_RE.sub(lambda m: (m.group(0)[0] + _ATADC + _CDATA + m.group(0)[1:]), text)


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
    altogether (a side call that offers no tools: a title, a summary, a check)."""

    def __init__(self, drop: bool = False):
        self.drop, self.buf, self.out = drop, "", []        # type: bool, str, List[str]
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
        code = self._code(final)
        if code is not None:
            if code:
                self._plain(code)
            return bool(code)
        return self._to_line(final) if not m.group(0) else self._tag(final)

    def _code(self, final: bool) -> Optional[int]:
        """The length of the code the buffer starts in, 0 = not known yet, None = not code."""
        if self.fence:
            m = re.compile(r"\n[ \t]*" + re.escape(self.fence) + r"[ \t]*(?=\n" + (r"|\Z)" if final else ")")).search(self.buf)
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
        self.changed = True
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

    def _tag(self, final: bool) -> bool:
        buf = self.buf
        if buf.startswith("<|"):
            return self._token(final)
        gt = buf.find(">")
        if gt < 0:
            if not _TAG_OPEN_RE.match(buf):  # ("the <atem: prefix"): a mention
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
            return self._drop_tag(gt + 1, final)
        m = _CALLS_RE.match(buf)
        if m:
            rest = buf[m.end():].lstrip()
            if not rest and not final:
                return False
            if re.match(r"</?atem:", rest):
                self._take(len(buf) - len(rest))
            elif rest and not final and ("<atem:".startswith(rest) or "</atem:".startswith(rest)):
                return False
            elif not rest and not self.line.strip():
                self._begin("", False)
                self.buf = ""
            else:
                self._plain(m.end())         # the tag named in a sentence
            return True
        m = _INVOKE_RE.match(buf)
        if m:
            self._begin(html.unescape(m.group(1) or m.group(2) or ""), False)
            self._take(m.end())
        elif _PARAM_RE.match(buf):
            self._begin("", True)
        else:
            self._plain(1)
        return True

    def _token(self, final: bool) -> bool:
        m = _HEADER_RE.match(self.buf)
        if m:
            self._remove(m.end())
            self.state = "self" if re.search(r"\bto=self\s*\Z", m.group(1)) else "text"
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
            if re.match(r"[ \t]*(?:\n|\Z|<\|start\|>|<atem:)", after):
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
        before = self.line.rstrip()
        glued = self.line[-1:] and not self.line[-1].isspace()
        said = before[-1:] and before[-1] in _SENTENCE_END
        if not before:
            stray = not (after.group(1) and after.group(2).islower())      # "</commentary> closes the block"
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
            name = re.sub(r"[^\w.$-]", "", html.unescape(m.group(1) or m.group(2) or ""))
            self._put(f"{name}: " if self.headless else f'<parameter name="{name}">{_CDATA}')
            self._take(m.end())
            self.state, self.depth = "value", 0
            return True
        if _INVOKE_RE.match(buf):            # the call before was not closed: the parser reads it as such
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


def clean(text: str, drop: bool = False) -> str:
    """A whole reply, as `CallText` reads it."""
    reader = CallText(drop)
    return reader.feed(text) + reader.finish()


def clean_message(result: Any, drop: bool = False) -> bool:
    """A non-streamed completion's text, in place. True when it changed. Never raises."""
    try:
        msg = result["choices"][0]["message"]
        text = msg.get("content")
        if not isinstance(text, str) or not text:
            return False
        new = clean(text, drop)
        if new == text:
            return False
        msg["content"] = new
        return True
    except Exception:  # noqa: BLE001 — a repair never breaks a call
        return False


async def clean_stream(chunks: AsyncIterator[Any]) -> AsyncIterator[Any]:
    """An SSE stream with its text read by `CallText`. A frame whose text does not change passes as it came; text kept
    back is sent before the end frame, before the first structured call, or with the next text."""
    reader, template = CallText(), None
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
                reader = CallText()          # (text after this is a message of its own)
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
