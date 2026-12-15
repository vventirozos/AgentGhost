"""§4XS review r1 — a report body's html, rebuilt from a short list of tags.

A body is markdown that may hold text copied from the web. A pattern that REMOVES bad tags can be tricked into putting
one back together, and an unclosed `<title>` swallowed the rest of a report. So nothing is removed here: the markup is
read by a real parser and written again. A known tag is written with its few safe attributes and always closed; a layout
wrapper is dropped and its content kept; any other tag is shown as the text it is. So is a known tag that cannot be
one: `a<b and c>d`, `Map<a>`.
"""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from typing import Callable

_KEPT = frozenset("p ul ol li dl dt dd table thead tbody tfoot tr th td caption pre code blockquote h1 h2 h3 h4 h5 h6 b strong i em "
                  "u s del ins sub sup small mark kbd samp var abbr cite q a div".split())
_VOID = frozenset(("br", "hr", "wbr"))
_UNWRAPPED = frozenset("html body head main section article header footer nav aside details center font span label figure "
                       "picture big tt strike colgroup address time hgroup".split())
_BARE_ATTRS = frozenset("open border markdown align valign nowrap reversed compact hidden disabled checked noshade".split())
_LINK_RE = re.compile(r"(?:https?://|mailto:|#)", re.I)
_ALIGN_RE = re.compile(r"text-align\s*:\s*(left|right|center)", re.I)
_NOTE_ID_RE = re.compile(r"fn(?:ref)?\d*:[\w.-]{1,60}\Z")


def esc(s) -> str:
    return html.escape(str(s or ""), quote=True)


class _Rebuild(HTMLParser):
    def __init__(self, picture: Callable[[dict], str]):
        super().__init__(convert_charrefs=True)
        self.out, self.stack, self.picture = [], [], picture
        self.shown = []                              # known tags printed as text: their closing tag is text too

    def set_cdata_mode(self, *_a, **_k):
        """The text inside <script>, <style>, <title>, <textarea> is read like any other: an unclosed one swallows nothing."""

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        if tag == "img":
            self.out.append(self.picture(a))
        elif tag in _VOID:
            self.out.append(f"<{tag}>")
        elif tag == "summary":                       # the visible line of a fold: on paper, its heading
            self.out.append("<p><b>")
            self.stack.append("summary")
        elif tag in _KEPT and (any(v is None and k not in _BARE_ATTRS for k, v in attrs) or (tag == "a" and not attrs)):
            self.out.append(esc(self.get_starttag_text()))
            self.shown.append(tag)
        elif tag in _KEPT:
            self.out.append(f"<{tag}{self._attrs(tag, a)}>")
            self.stack.append(tag)
        elif tag not in _UNWRAPPED:
            self.out.append(esc(self.get_starttag_text()))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag in _KEPT or tag == "summary":
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in _KEPT or tag == "summary":
            if tag in self.stack[-60:]:
                while True:
                    top = self.stack.pop()
                    self.out.append(self._close(top))
                    if top == tag:
                        break
            elif tag in self.shown:
                self.shown.remove(tag)
                self.out.append(esc(f"</{tag}>"))
        elif tag not in _UNWRAPPED and tag not in _VOID and tag != "img":
            self.out.append(esc(f"</{tag}>"))

    def handle_data(self, data):
        self.out.append(html.escape(data, quote=False))

    def handle_decl(self, decl):
        pass

    def unknown_decl(self, data):
        self.out.append(esc(f"<![{data}]>"))

    def handle_pi(self, data):
        self.out.append(esc(f"<?{data}>"))

    @staticmethod
    def _close(tag):
        return "</b></p>" if tag == "summary" else f"</{tag}>"

    @staticmethod
    def _attrs(tag, a):
        out = ""
        if tag == "a" and _LINK_RE.match(a.get("href", "").strip()):
            out += f' href="{esc(a["href"].strip())}"'
        if tag in ("th", "td"):
            for k in ("colspan", "rowspan"):
                if a.get(k, "").isdigit():
                    out += f' {k}="{min(int(a[k][:4]), 50)}"'
            side = _ALIGN_RE.search(a.get("style", "")) or re.match(r"(left|right|center)\Z", a.get("align", ""), re.I)
            if side:
                out += f' style="text-align: {side.group(1).lower()}"'
        if tag == "ol" and a.get("start", "").isdigit():
            out += f' start="{a["start"][:6]}"'
        if _NOTE_ID_RE.match(a.get("id", "")):
            out += f' id="{esc(a["id"])}"'
        return out

    def result(self):
        self.close()
        return "".join(self.out) + "".join(self._close(t) for t in reversed(self.stack))


def rebuild(markup: str, picture: Callable[[dict], str]) -> str:
    """``markup`` written again with known tags only; ``picture(attributes)`` gives what stands for each `<img>`."""
    p = _Rebuild(picture)
    at = markup.rfind("<!--")
    while at >= 0 and "-->" not in markup[at:]:                  # never closed: text, not the start of a silence
        markup = markup[:at] + "&lt;!--" + markup[at + 4:]
        at = markup.rfind("<!--")
    p.feed(markup)
    return p.result()
