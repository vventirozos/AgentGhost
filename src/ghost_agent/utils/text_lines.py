"""§5BB: what a line of a file is, and how a tool reads some of them.

A line ends at ``\\n``; one ``\\r`` before it belongs to the line end. That is how ripgrep numbers lines, and
`file_system` search, ranged read, inspect, outline and symbols all number them this way. Python's text mode and
`str.splitlines()` also end a line at a bare ``\\r`` (a progress bar), a form feed or U+2028, so a number from
search named another line there.

Nothing here holds more of a file than the caller asked for, whatever the length of its lines.
"""
from __future__ import annotations

import codecs
import re
from typing import List, Optional, Tuple

_BLOCK = 1 << 17
_NULS = re.compile("\x00{8,}")


def split_lines(text: str) -> List[str]:
    """The lines of ``text``, without their ends."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in lines]


def utf16_encoding(head: bytes) -> Optional[str]:
    """``utf-16-le`` / ``utf-16-be`` when ``head`` (the first bytes of a file) is text behind that byte-order mark,
    else None. Two bytes can stand at the head of any binary: what follows must decode, and as text."""
    enc = {b"\xff\xfe": "utf-16-le", b"\xfe\xff": "utf-16-be"}.get(head[:2])
    if enc is None:
        return None
    try:
        # not final: the head may end inside a character
        text = codecs.getincrementaldecoder(enc)("strict").decode(head[2:])
    except UnicodeDecodeError:
        return None
    odd = sum(1 for c in text if c < " " and c not in "\t\n\r\f\x1b")
    return None if "\x00" in text or odd > 0.05 * len(text) else enc


def _straddles(raw: bytes, cut: int) -> int:
    """The start of the UTF-8 character that the position ``cut`` splits, or ``cut`` when it splits none."""
    for back in (1, 2, 3):
        i = cut - back
        if i < 0:
            break
        b = raw[i]
        n = 2 if 0xC2 <= b <= 0xDF else 3 if 0xE0 <= b <= 0xEF else 4 if 0xF0 <= b <= 0xF4 else 1
        if n > back:
            try:
                raw[i:i + n].decode("utf-8")
                return i if len(raw) >= i + n else cut
            except UnicodeDecodeError:
                return cut
        if b < 0x80 or b >= 0xC0:
            break
    return cut


def decode_window(raw: bytes, start: int, end: int) -> str:
    """``raw[start:end]`` as text. ``raw`` should hold up to 3 bytes more on each side: a character that a border
    splits is left to the neighbouring window; every other byte that is not UTF-8 shows as U+FFFD."""
    end = min(end, len(raw))
    a = _straddles(raw, start)
    if a != start:
        start = a + len(raw[a:a + 4].decode("utf-8", "ignore")[0].encode("utf-8"))
    return raw[start:max(start, _straddles(raw, end))].decode("utf-8", "replace")


def show_nuls(text: str) -> str:
    """Long runs of NUL bytes (a sparse or preallocated file) named by their length instead of sent."""
    return _NULS.sub(lambda m: f"[{len(m.group()):,} NUL bytes]", text) if "\x00" in text else text


class LineSource:
    """Lines of an open binary file as UTF-8 bytes, read block by block. ``line`` is the number of the line the next
    `next_line` returns."""

    def __init__(self, f, utf16: Optional[str] = None):
        self._f = f
        self._dec = codecs.getincrementaldecoder("utf-16")("replace") if utf16 else None
        self._buf, self._pos, self._eof = b"", 0, False
        self._open_tail = False
        self.line = 1

    def _fill(self, n: int = _BLOCK) -> bool:
        """Append one block to the buffer; False at the end of the file."""
        while not self._eof:
            raw = self._f.read(n)
            self._eof = not raw
            if self._dec is not None:
                raw = self._dec.decode(raw, self._eof).encode("utf-8", "replace")
            if raw:
                self._buf = self._buf[self._pos:] + raw
                self._pos = 0
                return True
        return False

    def more(self) -> bool:
        return self._pos < len(self._buf) or self._fill()

    @property
    def lines_seen(self) -> int:
        """How many lines the file has, once `skip_to` or `next_line` met its end."""
        return self.line - 1 + (1 if self._open_tail else 0)

    def skip_to(self, first: int) -> bool:
        """Move to line ``first``; False when the file ends before it."""
        while self.line < first:
            need, n = first - self.line, self._buf.count(b"\n", self._pos)
            if n >= need:
                for _ in range(need):
                    self._pos = self._buf.index(b"\n", self._pos) + 1
                self.line, self._open_tail = first, False
                return True
            if self._pos < len(self._buf):
                self._open_tail = not self._buf.endswith(b"\n")
            self.line += n
            self._buf, self._pos = b"", 0
            if not self._fill(1 << 20):
                return False
        return True

    def next_line(self, limit: int) -> Optional[Tuple[bytes, bool]]:
        """``(line, True)`` without its end, ``(its first `limit` bytes, False)`` when it is longer, None at the end
        of the file."""
        seen = 0
        while True:
            i = self._buf.find(b"\n", self._pos + seen)
            if i < 0 and len(self._buf) - self._pos <= limit:
                seen = len(self._buf) - self._pos
                if self._fill():
                    continue
                i = len(self._buf)
                if i == self._pos:
                    return None
            if i < 0 or i - self._pos > limit:
                out = self._buf[self._pos:self._pos + limit]
                self._pos += limit
                return out, False
            out = self._buf[self._pos:i]
            self._pos = min(i + 1, len(self._buf))
            self.line += 1
            return (out[:-1] if out.endswith(b"\r") else out), True

    def end_line(self, most: int) -> Tuple[int, bool]:
        """After a cut line: ``(bytes still to come in it, its end included, True)``, or ``(at least this many, False)`` when it goes on
        for more than ``most`` bytes."""
        n = 0
        while n <= most:
            i = self._buf.find(b"\n", self._pos)
            if i >= 0:
                n += i + 1 - self._pos
                self._pos = i + 1
                self.line += 1
                return n, True
            n += len(self._buf) - self._pos
            self._buf, self._pos = b"", 0
            if not self._fill(1 << 20):
                self.line += 1
                return n, True
        self._buf, self._pos, self._eof = b"", 0, True      # inside a line: no next line is known to exist
        return n, False
