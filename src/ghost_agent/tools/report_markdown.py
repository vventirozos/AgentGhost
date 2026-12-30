"""§4XS — markdown as models and GitHub write it, to html.

The `markdown` library wants a blank line before a list or a table and four spaces for a nested list. Models write neither:
in 1,024 real README files it broke the lists of 150, and live (12-15) a report printed "- item" lines as plain text.
`markdown-it-py` follows the rules GitHub follows. Footnotes are added here; it has none of its own.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

_NOTE_RE = re.compile(r" {0,3}\[\^([\w.-]{1,60})\]:[ \t]*(.*)\Z")
_REF_RE = re.compile(r"\[\^([\w.-]{1,60})\]")
#: also on the first line of a list item or in a quote; "```one line```" opens nothing
_FENCE_RE = re.compile(r"\s*(?:(?:[-*+]|\d{1,9}[.)]|>)\s+)*>?(`{3,}(?!.*`)|~{3,})")
_CODE_RE = re.compile(r"(`+)(?!`).+?(?<!`)\1(?!`)")
_SPACED_RE = re.compile(r"(!\[[^\]\n]*\])\(\s*((?:[^()<>\n\"]|\([^()<>\n\"]*\))*?\.(?:png|jpe?g|gif|webp|svg|bmp|tiff?|avif))"
                        r"(\s+\"[^\"\n]*\")?\s*\)", re.I)
_BOLD_RE = re.compile(r"(\*\*[^*\s][^*\n]*[^\w\s*])\*\*(?=\w)")


def _habits(ln: str) -> str:
    """What models write and the standard does not read: a file name with spaces, `###Title`, `**Name:**text`."""
    if len(ln) > 20_000 or ln.count("`") > 400:
        return ln
    out, at = [], 0
    for code in list(_CODE_RE.finditer(ln)) + [None]:
        part = ln[at:code.start() if code else len(ln)]
        part = _SPACED_RE.sub(r"\1(<\2>\3)", part)
        out += [_BOLD_RE.sub(r"\1**<!-- -->", part), code.group(0) if code else ""]
        at = code.end() if code else at
    return re.sub(r"^( {0,3}#{2,6})(?=[^\s#])", r"\1 ", "".join(out))


def _prepare(text: str) -> Tuple[str, Dict[str, str]]:
    """The text as the renderer wants it, without its footnote definitions, and those: {label: markdown}."""
    out, notes, fence, label, gap, quoted = [], {}, "", None, False, False
    for ln in text.splitlines():
        if quoted and not ln.lstrip().startswith(">"):            # a fence ends with the quote it is in
            fence, quoted = "", False
        m = _FENCE_RE.match(ln)
        code = bool(fence or m)
        if m and not fence:
            fence, quoted = m.group(1), ">" in m.group(0)
        elif m and m.group(1).startswith(fence) and not ln[m.end():].strip(fence[0] + " \t"):
            fence, quoted = "", False
        if not code and not re.match(r" {4}|\t", ln):
            ln = _habits(ln)
        note = None if code else _NOTE_RE.match(ln)
        if note:
            label, gap = note.group(1), False
            notes[label] = note.group(2)
        elif label is not None and not code and not ln.strip():
            gap = True
        elif label is not None and not code and re.match(r" {4}|\t" if gap else r" {2,}\S|\t\S", ln):
            notes[label] += ("\n\n" if gap else "\n") + ln.strip()   # its next line or paragraph
            gap = False
        else:
            if gap:
                out.append("")
            label, gap = None, False
            out.append(ln)
    return "\n".join(out), notes


_ADDRESS_RE = re.compile(r"https?://[^\s<>\"\u201c\u201d\u2018\u2019`]+", re.I)
_BOX_RE = re.compile(r"\[([ xX])\](?=[ \t])")
_ALERT_RE = re.compile(r"(<blockquote>\n<p>)\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*(?:<br>\n)?", re.I)


def _address_in(m) -> str:
    """The address of a match, without the punctuation of the sentence around it."""
    url = m.group(0)
    while url:
        last = url[-1]
        if last in ".,;:!?'*_~|" or (last in ")]}" and url.count(last) > url.count("([{"[")]}".index(last)])):
            url = url[:-1]
        else:
            break
    return url if re.match(r"https?://\w", url, re.I) else ""


def _addresses_and_boxes(state) -> None:
    """On the finished text pieces (never code, never inside a link): a bare address becomes a link, as on GitHub,
    and `[ ]` / `[x]` at the start of a list item a box."""
    from markdown_it.token import Token
    for i, block in enumerate(state.tokens):
        if block.type != "inline" or not block.children:
            continue
        first = block.children[0]
        if i > 1 and state.tokens[i - 2].type == "list_item_open" and first.type == "text":
            first.content = _BOX_RE.sub(lambda m: "\u2610" if m.group(1) == " " else "\u2611", first.content, count=1) \
                if _BOX_RE.match(first.content) else first.content
        out, inside = [], 0
        for t in block.children:
            if t.type in ("link_open", "link_close"):
                inside += t.nesting
            elif t.type == "html_inline":
                inside += bool(re.match(r"<a[\s>]", t.content, re.I)) - bool(re.match(r"</a\s*>", t.content, re.I))
            if t.type != "text" or inside > 0 or "://" not in t.content:
                out.append(t)
                continue
            at = 0
            for m in _ADDRESS_RE.finditer(t.content):
                url = _address_in(m)
                if not url:
                    continue
                out.append(Token("text", "", 0, content=t.content[at:m.start()]))
                out.append(Token("link_open", "a", 1, attrs={"href": url}))
                out.append(Token("text", "", 0, content=url))
                out.append(Token("link_close", "a", -1))
                at = m.start() + len(url)
            out.append(Token("text", "", 0, content=t.content[at:]))
        block.children = out


def to_html(text: str) -> str:
    """Raises ImportError when markdown-it-py is missing."""
    from markdown_it import MarkdownIt
    md = MarkdownIt("commonmark", {"html": True, "breaks": True, "xhtmlOut": False}).enable(["table", "strikethrough"])
    md.validateLink = lambda url: True                            # `report_html` decides on links, the layout on pictures
    md.options["maxNesting"] = 100                                # 20 loses the text of a list nested ten deep
    md.core.ruler.push("addresses_and_boxes", _addresses_and_boxes)
    used: List[str] = []
    text, notes = _prepare(text)

    def ref(state, silent):
        m = _REF_RE.match(state.src, state.pos)
        if not m or m.group(1) not in notes:
            return False
        if not silent:
            again = m.group(1) in used
            if not again:
                used.append(m.group(1))
            at = "" if again else f' id="fnref:{m.group(1)}"'
            state.push("html_inline", "", 0).content = (
                f'<sup{at}><a href="#fn:{m.group(1)}">{used.index(m.group(1)) + 1}</a></sup>')
        state.pos = m.end()
        return True

    if notes:
        md.inline.ruler.before("link", "note_ref", ref)
    out = _ALERT_RE.sub(lambda m: f"{m.group(1)}<strong>{m.group(2).capitalize()}</strong><br>\n", md.render(text))
    if notes:
        def note(label):
            if "\n" not in notes[label]:
                return md.renderInline(notes[label])              # "2026. Report" is no list
            body = md.render(notes[label]).strip()
            return body[3:-4] if body.startswith("<p>") and body.endswith("</p>") and body.count("<p>") == 1 else body

        items = []
        for label in used:                                        # a note may name another: the list grows as it is read
            items.append(f'<li id="fn:{label}">{note(label)} <a href="#fnref:{label}">\u21a9</a></li>')
        items += [f"<li>{note(k)}</li>" for k in notes if k not in used]      # never drop text
        out += "<hr>\n<ol>\n" + "\n".join(items) + "\n</ol>\n"
    return out
