"""§4XS — the page of a PDF report: title block, summary, contents, figures, tables; and the two ways to print it.

`compose` turns the model's sections into one html page with numbered figures. `render_in_sandbox` prints it with the
sandbox's Chromium (`report_runner.py`, which also draws the charts); when the sandbox cannot, the caller falls back to
the basic engine (`basic_html` + PyMuPDF), which shows pictures but no charts.
Everything a page shows is read here, through the pinned sandbox walk, and put INSIDE the html: the printing side loads
nothing from disk or network.
"""
from __future__ import annotations

import base64
import html
import io
import json
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

from .report_charts import MAX_DATA_BYTES, ChartError, build_chart
from .report_html import esc as _esc, rebuild

MAX_CHARTS = 24
MAX_PICTURES = 60
MAX_PICTURE_BYTES = 30 * 1024 * 1024
MAX_TOTAL_PICTURE_BYTES = 60 * 1024 * 1024
MAX_PDF_BYTES = 120 * 1024 * 1024
MAX_PAGES = 200
_PICTURE_SIDE = 2200
_RENDER_TIMEOUT_S = 180
#: §5AT (delta m9): the job folders this module makes in the sandbox root, and the age past which one is a
#: leftover. The `finally` below removes a job folder, but not when the process is killed during the print: the
#: folder (the whole report as HTML, with its pictures) then stayed in the workspace for good. An hour is twenty
#: times the longest print, so a folder that old belongs to no running job.
_JOB_DIR_RE = re.compile(r"\.ghost_(?:report|chart)_[0-9a-f]{12}\Z")
_STALE_JOB_S = 3600
_CHART_TIMEOUT_S = 60
#: a report this long gets a table of contents unless the caller says otherwise
_TOC_HEADINGS, _TOC_CHARS = 6, 6000

CSS = """
@page { size: A4; margin: 20mm 18mm 18mm; }
* { box-sizing: border-box; }
body { font: 10.5pt/1.5 "Liberation Sans", "DejaVu Sans", "WenQuanYi Zen Hei", "Noto Color Emoji", sans-serif; color: #191919;
       margin: 0; overflow-wrap: break-word; }
h1 { font-size: 22pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-size: 14.5pt; line-height: 1.3; margin: 20pt 0 6pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 13pt 0 4pt; break-after: avoid; }
h4, h5, h6 { font-size: 10.5pt; margin: 10pt 0 3pt; break-after: avoid; }
p { margin: 0 0 7pt; orphans: 3; widows: 3; }
ul, ol { margin: 0 0 8pt; padding-left: 17pt; } li { margin-bottom: 2.5pt; } li > p { margin-bottom: 3pt; }
a { color: #1c5fb0; text-decoration: none; }
.subtitle { font-size: 12.5pt; color: #666; margin: 0 0 3pt; }
.meta { font-size: 9pt; color: #666; margin: 0; }
.head { border-bottom: 1.5pt solid #257de0; padding-bottom: 9pt; margin-bottom: 14pt; }
.summary { background: #eef5fd; border-left: 3pt solid #257de0; padding: 9pt 12pt 3pt; margin: 0 0 14pt; break-inside: avoid; }
.summary-name { font-weight: bold; margin-bottom: 3pt; }
.toc { margin: 0 0 14pt; } .toc-name { font-weight: bold; margin-bottom: 4pt; }
.toc a { display: block; color: #191919; padding: 2.5pt 30pt 2.5pt 0; border-bottom: .5pt dotted #bbb; }
figure { margin: 10pt 0 13pt; break-inside: avoid; }
figure img { display: block; max-width: 100%; max-height: 205mm; margin: 0 auto; }
figure.chart img { width: 100%; }
.fig-title { font-weight: bold; margin-bottom: 4pt; }
figcaption { font-size: 8.8pt; line-height: 1.4; color: #666; margin-top: 4pt; }
p img, td img, li img { max-width: 100%; max-height: 60mm; vertical-align: middle; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 12pt; font-size: 9.5pt; line-height: 1.35; }
table.short, tr { break-inside: avoid; }
th { text-align: left; border-bottom: 1pt solid #888; padding: 4pt 7pt; vertical-align: bottom; }
td { border-bottom: .5pt solid #ddd; padding: 4pt 7pt; vertical-align: top; }
th.n, td.n { text-align: right; font-variant-numeric: tabular-nums; } td.n { white-space: nowrap; }
code { font-family: "Liberation Mono", "DejaVu Sans Mono", monospace; font-size: 9pt; background: #f3f3f3; padding: 0 2.5pt; }
pre { background: #f6f6f6; border: .5pt solid #e2e2e2; padding: 7pt 9pt; margin: 4pt 0 10pt; white-space: pre-wrap;
      overflow-wrap: anywhere; line-height: 1.35; } pre code { background: none; padding: 0; font-size: 8.5pt; }
blockquote { margin: 6pt 0 9pt; padding: 1pt 0 1pt 10pt; border-left: 2.5pt solid #ccc; color: #444; }
hr { border: 0; border-top: .5pt solid #ccc; margin: 12pt 0; }
@page wide { size: A4 landscape; }
.wide { page: wide; } .cut { overflow-x: clip; } .wide .summary { break-inside: auto; }
table.small { font-size: 7.5pt; } table.small th, table.small td { padding: 3pt 4pt; }
table.least { font-size: 6pt; } table.least th, table.least td { padding: 2pt 2.5pt; }
ul > li.task { list-style: none; margin-left: -13pt; }
.gone { color: #666; border: .5pt dashed #aaa; padding: 6pt 9pt; font-size: 9pt; }
"""

#: the pictures of a rebuilt body (`report_html.rebuild` writes them in exactly this form)
_IMG_RE = re.compile(r'<img alt="([^"]*)" src="([^"]*)">')
_LONE_IMG_RE = re.compile(r'<p>\s*<img alt="([^"]*)" src="([^"]*)">\s*(?:<br>\s*)*</p>')
_TABLE_RE = re.compile(r"<table>.*?</table>", re.S)
_ROW_RE = re.compile(r"<tr>.*?</tr>", re.S)
_CELL_RE = re.compile(r"<(t[hd])\b([^>]*)>(.*?)</\1>", re.S)
_NUM_CELL_RE = re.compile(r"[~≈<>≤≥±]?\s*[-+−]?[€$£]?\s*\d[\d,.  ]*\s*"
                          r"(?:%|‰|x|×|[kKMGTP]?i?B(?:/s)?|[kMGT]?bit/s|ms|µs|us|s|sec|min|h|[kMB]|IOPS|pages?|rows?|€|\$)?\Z")


@dataclass
class Report:
    html: str = ""
    footer: str = ""
    nonce: str = ""
    charts: List[dict] = field(default_factory=list)
    pictures: List[Tuple[str, bytes]] = field(default_factory=list)     # (mime, bytes)
    facts: List[str] = field(default_factory=list)                      # what each figure shows, for the model
    missing: List[str] = field(default_factory=list)                    # pictures left out
    cut: List[str] = field(default_factory=list)                        # tables wider than even a landscape page
    figures: int = 0
    toc: bool = False


class _Builder:
    def __init__(self, sandbox_dir: Path, md_to_html):
        self.dir, self.md = Path(sandbox_dir), md_to_html
        self.r = Report(nonce=secrets.token_hex(8))
        self.errors: List[str] = []
        self._seen: Dict[str, int] = {}
        self._bytes = 0
        self._listed = False

    # ---- files

    def _read(self, path: str, cap: int, base: str = "") -> bytes:
        from ..utils.host_paths import read_in_sandbox
        from .file_system import _get_safe_path
        path = re.sub(r"\A(?:sandbox:)?/?api/download/", "", str(path).strip())
        names = [path, unquote(path), re.split(r"[?#]", path)[0], unquote(re.split(r"[?#]", path)[0])]
        tries = [f"{base}/{p}" for p in names if base and not p.startswith("/")] + names
        for p in dict.fromkeys(t for t in tries if t):
            try:
                raw = read_in_sandbox(self.dir, _get_safe_path(self.dir, p), cap + 1)
            except Exception:  # noqa: BLE001 — absent, a link out, not a regular file: all "not there"
                continue
            if len(raw) > cap:
                raise ChartError(f"{path} is larger than {cap // (1024 * 1024)} MB.")
            return raw
        hint = (" Files under /tmp are not in the workspace: have the script write it into the working folder."
                if path.startswith("/tmp") else "")
        if cap == MAX_DATA_BYTES and not self._listed:
            self._listed = True                                  # once: every chart of the call names its own miss
            hint += data_files_hint(self.dir)
        raise ChartError(f"{path} is not in the workspace.{hint}")

    def picture(self, src: str, base: str = "") -> Tuple[Optional[int], str]:
        """(index, "") or (None, why not)."""
        src = str(src or "").strip()
        if re.match(r"(?:https?:)?//", src, re.I):
            return None, f"{src[:120]} is a web address: download it into the workspace first, then use the file's path"
        src = re.sub(r"\Asandbox:", "", src)
        if not src or re.match(r"[a-z][a-z0-9+.\-]*:", src, re.I):
            return None, f"{src[:60] or 'a picture'} is not a file path"
        path = re.sub(r"\A/workspace/", "", src)
        key = f"{base}|{path}"
        if key in self._seen:
            return self._seen[key], ""
        if len(self.r.pictures) >= MAX_PICTURES:
            return None, f"{path} (a report holds at most {MAX_PICTURES} pictures)"
        try:
            raw = self._read(path, MAX_PICTURE_BYTES, base)
            mime, data = shrink_picture(raw, path)
        except ChartError as e:
            return None, str(e)
        except Exception as e:  # noqa: BLE001 — not a picture, or a broken one
            return None, f"{path} cannot be read as a picture ({type(e).__name__})"
        if self._bytes + len(data) > MAX_TOTAL_PICTURE_BYTES:
            return None, f"{path} (the pictures together are over {MAX_TOTAL_PICTURE_BYTES // (1024 * 1024)} MB)"
        self._bytes += len(data)
        self.r.pictures.append((mime, data))
        self._seen[key] = len(self.r.pictures) - 1
        return self._seen[key], ""

    # ---- figures

    def _caption(self, text: str, source: str = "") -> Tuple[int, str]:
        text = re.sub(r"\A\s*fig(?:ure|\.)?\s*\d+\s*[:.\u2013\u2014-]\s*", "", str(text or ""), flags=re.I)      # its own number is ours to give
        self.r.figures += 1
        parts = [f"<b>Figure {self.r.figures}.</b>"]
        if text:
            parts.append(_esc(text.rstrip()) + ("" if text.rstrip()[-1:] in ".!?" else "."))
        if source:
            parts.append(f"Source: {_esc(source)}.")
        return self.r.figures, f"<figcaption>{' '.join(parts)}</figcaption>"

    def picture_figure(self, src: str, caption: str, base: str = "") -> str:
        i, why = self.picture(src, base)
        if i is None:
            return self._gone(why)
        n, cap = self._caption(caption)
        self.r.facts.append(f"Figure {n}: picture {Path(unquote(str(src))).name}")
        return f"<figure><img alt=\"{_esc(caption)}\" src=\"{self._pic(i)}\">{cap}</figure>"

    def _gone(self, why: str) -> str:
        self.r.missing.append(why)
        return f"<p class=\"gone\">[Picture missing: {_esc(why)}]</p>"

    def _pic(self, i: int) -> str:
        return "{{PIC:%s:%d}}" % (self.r.nonce, i)

    def chart_figure(self, spec: Any, base: str = "") -> str:
        if len(self.r.charts) >= MAX_CHARTS:
            self.errors.append(f"a report holds at most {MAX_CHARTS} charts")
            return ""
        try:
            c = build_chart(spec, lambda p: self._read(p, MAX_DATA_BYTES, base))
        except ChartError as e:
            name = (spec.get("title") or spec.get("data") or "") if isinstance(spec, dict) else ""
            self.errors.append(f"{f'chart {str(name)[:80]!r}: ' if name else 'a chart: '}{e}")
            return ""
        n, cap = self._caption(c["caption"], c["source"])
        head = f"<div class=\"fig-title\">{_esc(c['title'])}</div>" if c["title"] else ""
        self.r.facts.append(f"Figure {n}: {c['type']} chart, {c['source']}\n    - " + "\n    - ".join(c["facts"] + [
            f"NOTE: {x}" for x in c["notes"]]))
        i = len(self.r.charts)
        self.r.charts.append({k: v for k, v in c.items() if k not in ("facts", "notes", "source", "title", "caption")})
        alt = _esc(c["title"] or c["caption"] or f"{c['type']} chart")
        return (f"<figure class=\"chart\" data-chart=\"{i}\">{head}<img alt=\"{alt}\" "
                f"src=\"{{{{CHART:{self.r.nonce}:{i}}}}}\">{cap}</figure>")

    # ---- text

    def body(self, md: str, base: str = "") -> str:
        text, specs, raw = _take_charts(_no_markers(md), self.r.nonce)
        block = rf"GHOSTHTML{self.r.nonce}N(\d+)"
        typed = re.sub(rf"<p>\s*{block}\s*</p>|{block}", lambda m: raw[int(m.group(1) or m.group(2))], self.md(text))
        out = rebuild(typed, lambda a: (f'<img alt="{_esc(a.get("alt") or a.get("title"))}" '
                                                f'src="{_esc(a.get("src"))}">'))
        out = re.sub(r"<(/?)h[12]>", r"<\1h3>", out)
        out = re.sub(r"<li>(\s*(?:<p>)?)(?=[\u2610\u2611] )", r'<li class="task">\1', out)      # the box stands for the bullet

        def inline(m):
            if m.group(2).startswith(("{{PIC:%s:" % self.r.nonce, "{{CHART:%s:" % self.r.nonce)):
                return m.group(0)
            i, why = self.picture(html.unescape(m.group(2)), base)
            if i is None:
                self.r.missing.append(why)
                return f"[Picture missing: {_esc(why)}]"
            return f"<img alt=\"{m.group(1)}\" src=\"{self._pic(i)}\">"

        # one pass in page order, so figures are numbered as they are read
        token = rf"GHOSTCHART{self.r.nonce}N(\d+)"
        both = re.compile(rf"<p>\s*{token}\s*(?:<br>\s*)?</p>|{token}|" + _LONE_IMG_RE.pattern)
        out = both.sub(lambda m: self.chart_figure(specs[int(m.group(1) or m.group(2))], base) if m.group(1) or m.group(2)
                       else self.picture_figure(html.unescape(m.group(4)), html.unescape(m.group(3)), base), out)
        return _TABLE_RE.sub(_align_table, _IMG_RE.sub(inline, out))


def _no_markers(md: str) -> str:
    """`[src: "…"]` notes belong to the turn's own check, never to a document."""
    try:
        from ..core.quote_bound import strip_leftover_markers
        return strip_leftover_markers(md)
    except Exception:  # noqa: BLE001
        return md


_CHART_FENCES = ("chart", "json-chart", "chart-json")
_FENCE_RE = re.compile(r"((?:\s{0,3}>)*\s*)(`{3,}|~{3,})\s*(\S*)([^`]*)\Z")          # "```one line```" opens nothing
_WRAP_RE = re.compile(r"<(/?)(details|div|section|center|table)\b[^<>]*>", re.I)
_WRAP_START_RE = re.compile(r" {0,3}</?(?:details|summary|div|section|center|table)\b", re.I)
_HTML_START_RE = re.compile(r"\s*</?(?:details|summary|div|section|center|table|thead|tbody|tfoot|tr|t[dh]|p|h[1-6]|[uo]l|li|d[ltd]|hr|br)\b"
                            r"|(?:\s{4,}|\t)</?(?:img|a|b|strong|i|em|sub|sup|span|picture|source|kbd|code)\b", re.I)


def _pre_open(ln: str) -> int:
    low = ln.lower()
    return low.count("<pre") - low.count("</pre>")


def _comment_end(lines: List[str], i: int) -> int:
    """The line after the one that closes a comment running at line ``i``; 0 when nothing closes it."""
    return next((j + 1 for j in range(i, min(len(lines), i + 2000)) if "-->" in lines[j]), 0)


def _take_charts(md: str, nonce: str) -> Tuple[str, List[str], List[str]]:
    """(text, chart descriptions, html blocks): each taken out and replaced by a token.

    A ```chart block inside another fence stays. An html block opened by a layout tag follows GitHub's rule: it ends at a
    blank line, and what comes after that is markdown again. Unlike there, html that
    goes on indented after the blank line stays html.
    """
    out, specs, raw, fence, buf, pad, depth, tables, deep = [], [], [], "", None, "", 0, 0, False
    quoted = False

    def end_chart():
        out.extend([pad.rstrip(), f"{pad}GHOSTCHART{nonce}N{len(specs)}", pad.rstrip()])
        specs.append("\n".join(buf))

    lines = md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        i += 1
        if fence and quoted and not ln.lstrip().startswith(">"):          # a fence ends with the quote it is in
            fence = ""
            if buf is not None:
                end_chart()
                buf = None
        m = _FENCE_RE.match(ln)
        name = m.group(3).lower() if m else ""
        indent = len(m.group(1).replace(">", "").expandtabs(4)) if m else 0
        if m and not fence and "`" not in name and (indent < 4 or name in _CHART_FENCES):
            fence, opened, quoted = m.group(2), indent, ">" in m.group(1)
            if name in _CHART_FENCES:                             # in a list item or a quote too: its place is kept
                buf, pad = [], m.group(1)
                continue
        elif m and fence and m.group(2)[0] == fence[0] and len(m.group(2)) >= len(fence) and not name and indent < opened + 4:
            fence = ""
            if buf is not None:
                end_chart()
                buf = None
                continue
        elif not fence and re.match(r" {0,3}<pre\b", ln, re.I):   # as typed, up to its end
            out.append(ln)
            while "</pre>" not in ln.lower() and i < len(lines):
                ln = lines[i]
                i += 1
                out.append(ln)
            continue
        elif not fence and re.match(r" {0,3}<!--", ln) and _comment_end(lines, i - 1):
            i = _comment_end(lines, i - 1)                        # whole, or the html in it would be taken out alone
            rest = lines[i - 1].split("-->", 1)[1]
            if rest.strip():
                i -= 1
                lines[i] = rest.lstrip()
            continue
        elif not fence and (_WRAP_START_RE.match(ln) or (
                depth > 0 and _HTML_START_RE.match(ln) and (deep or not re.match(r" {4}|\t", ln)))):
            block, pre = [ln], _pre_open(ln)
            while True:
                if "<!--" in block[-1] and "-->" not in block[-1].rsplit("<!--", 1)[1]:
                    end = _comment_end(lines, i)
                    if end:
                        block += lines[i:end]
                        i = end
                        continue
                if i >= len(lines) or _FENCE_RE.match(lines[i]) or (not lines[i].strip() and pre <= 0):
                    break
                block.append(lines[i])
                pre += _pre_open(lines[i])
                i += 1
            text = "\n".join(block)
            tables += sum(-1 if w.group(1) else 1 for w in _WRAP_RE.finditer(text) if w.group(2).lower() == "table")
            deep = tables > 0 or bool(re.match(r" {4}|\t", block[-1]))          # indented html goes on indented; else 4 spaces are code
            depth = max(0, depth + sum(-1 if w.group(1) else 1 for w in _WRAP_RE.finditer(text)))
            out += ["", f"GHOSTHTML{nonce}N{len(raw)}", ""]
            raw.append(text)
            continue
        if tables and not fence:
            tables = max(0, tables - ln.lower().count("</table"))  # closed at the end of a markdown line
        if ln.strip():
            deep = tables > 0
        if buf is not None:
            buf.append(re.sub(r"^(?:\s{0,3}>)+ ?", "", ln) if ">" in pad else ln)
        else:
            out.append(ln)
    if buf is not None:                       # never closed: its text is still a chart description
        out += ["", f"GHOSTCHART{nonce}N{len(specs)}", ""]
        specs.append("\n".join(buf))
    return "\n".join(out), specs, raw


_LONG_RUN_RE = re.compile(r"(?:&[#\w]+;|[^\s<>&]){25,}")
_RUN_UNIT_RE = re.compile(r"&[#\w]+;|.", re.S)


def _breakable(cell: str) -> str:
    """A cell in which an address or another run of 25 signs and more may be broken, at its own signs if it has any.
    Ordinary words are never broken ("Certificate / s" in a table of vendors)."""
    def run(m):
        out, since = [], 0
        for u in _RUN_UNIT_RE.findall(m.group(0)):
            out.append(u)
            since += 1
            if since >= 20 or (since >= 6 and u in ("/", "_", ".", "-", "?", "=", ",", ":", ";", "&amp;")):
                out.append("<wbr>")
                since = 0
        return "".join(out)
    return "".join(p if p.startswith("<") else _LONG_RUN_RE.sub(run, p) for p in re.split(r"(<[^>]*>)", cell))


def data_files_hint(sandbox_dir: Path) -> str:
    """The data files that ARE in the workspace, as one sentence ("" = none): a guessed name is corrected in one call."""
    from ..utils.host_paths import scoped_dir_refusal, walk_in_sandbox, within_sandbox
    try:
        if scoped_dir_refusal(sandbox_dir):
            return ""
        root, found, seen = Path(sandbox_dir).resolve(), [], 0
        for d, _ds, names in walk_in_sandbox(sandbox_dir, root):
            for n in names:
                seen += 1
                p = Path(d) / n
                if n.lower().endswith((".csv", ".tsv", ".json", ".jsonl")) and not n.endswith(".chart.json"):
                    rel = p.relative_to(root)
                    if (not any(x.startswith(".") or x == "node_modules" for x in rel.parts) and len(rel.parts) < 5
                            and within_sandbox(p, sandbox_dir) and p.is_file()):
                        found.append(rel.as_posix())
            if seen > 10_000:
                break
        found.sort(key=lambda f: (not f.lower().endswith((".csv", ".tsv")), f.count("/"), f))
        return (f" The data files there are: {', '.join(found[:15])}" + (f" and {len(found) - 15} more" if len(found) > 15 else "")
                + ".") if found else ""
    except Exception:  # noqa: BLE001 — a hint must never break the tool
        return ""


def _align_table(m) -> str:
    """Number columns sit right under a right-aligned name; a short table is kept on one page."""
    text = m.group(0)
    rows = [_CELL_RE.findall(r) for r in _ROW_RE.findall(text)]
    data = [r for r in rows if r and any(t.lower() == "td" for t, _, _ in r)]
    numeric = set()
    for col in range(max((len(r) for r in data), default=0)):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", r[col][2][:400])).strip()[:40] for r in data if len(r) > col]
        filled = [c for c in cells if c not in ("", "-", "–", "—", "n/a", "N/A")]
        if filled and all(_NUM_CELL_RE.match(c) for c in filled):
            numeric.add(col)

    def row(rm):
        col = iter(range(10_000))

        def cell(cm):
            i = next(col)
            kind = " class=\"n\"" if i in numeric else ""
            return f"<{cm.group(1)}{cm.group(2)}{kind}>{_breakable(cm.group(3))}</{cm.group(1)}>"
        return _CELL_RE.sub(cell, rm.group(0))
    text = _ROW_RE.sub(row, text)
    return text.replace("<table>", "<table class=\"short\">", 1) if len(rows) <= 14 else text


def shrink_picture(raw: bytes, name: str) -> Tuple[str, bytes]:
    """(mime, bytes) fit for a page: turned upright, at most 2200 px, no camera data. Raises on anything not a picture."""
    if name.lower().endswith(".svg"):
        if b"<svg" not in raw[:20_000].lower():
            raise ValueError("not an svg")
        return "image/svg+xml", raw
    from PIL import Image, ImageOps

    from ..utils.host_paths import cap_image_pixels
    cap_image_pixels()
    with Image.open(io.BytesIO(raw)) as im:
        if im.mode.startswith("I"):                              # 16-bit grey: its light end alone would show
            im = im.convert("I")
            top = im.getextrema()[1]                             # a 12-bit picture fills only part of the 16
            im = (im.point(lambda v: v * (255 / top)) if top > 255 else im).convert("L")
        photo = im.format in ("JPEG", "WEBP", "MPO", "HEIF")
        im = ImageOps.exif_transpose(im)
        alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        im = im.convert("RGBA" if alpha else "RGB")
        im.info.clear()
        im.thumbnail((_PICTURE_SIDE, _PICTURE_SIDE))
        buf = io.BytesIO()
        if not photo or alpha:
            im.save(buf, "PNG", optimize=True)
            if alpha or buf.tell() < 1_500_000:
                return "image/png", buf.getvalue()
            buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        return "image/jpeg", buf.getvalue()


def _as_list(v: Any) -> list:
    if isinstance(v, str):
        s = v.strip()
        if s[:1] in "[{":
            try:
                v = json.loads(s)
            except ValueError:
                return [s]
        else:
            return [s] if s else []
    return [v] if isinstance(v, dict) else list(v) if isinstance(v, (list, tuple)) else []


def _same(a: str, b: str) -> bool:
    return " ".join(a.split()).lower() == " ".join(b.split()).lower()


def compose(title: str, subtitle: str, author: str, summary: str, sections: List[dict], sandbox_dir: Path, md_to_html,
            toc: Optional[bool] = None, today: Optional[datetime] = None) -> Report:
    """The report's html. Raises ChartError (all chart problems at once) before anything is printed."""
    b = _Builder(sandbox_dir, md_to_html)
    head = [f"<div class=\"head\"><h1>{_esc(title)}</h1>"]
    if subtitle:
        head.append(f"<p class=\"subtitle\">{_esc(subtitle)}</p>")
    day = today or datetime.now()
    date = f"{day.day} {day:%B %Y}"
    head.append(f"<p class=\"meta\">{_esc(f'{author}, {date}' if author else date)}</p></div>")
    if summary.strip():
        head.append(f"<div class=\"summary\"><div class=\"summary-name\">Summary</div>{b.body(summary)}</div>")

    parts, names = [], []
    for n, sec in enumerate(sections):
        name, text, base = str(sec.get("heading") or "").strip(), str(sec.get("body") or ""), str(sec.get("base") or "")
        first, _, rest = text.lstrip().partition("\n")
        said = re.match(r"#{1,6}\s*(.*?)(?:\s+#+)?\s*\Z", first)
        if said and said.group(1) and (_same(said.group(1), name) or (n == 0 and _same(said.group(1), title))):
            text = rest                                          # the heading (or the title) repeated as the body's first line
        if not names and _same(name, title):
            name = ""                                            # a file's own "# Title": it stands above already
        if name:
            names.append((n, name))
            parts.append(f"<h2 id=\"sec-{n}\">{_esc(name)}</h2>")
        parts.append(b.body(text, base))
        for im in _as_list(sec.get("images")):
            if isinstance(im, dict):
                src = next((im[k] for k in ("path", "src", "file", "image", "url") if im.get(k)), "")
                parts.append(b.picture_figure(src, str(im.get("caption") or im.get("title") or im.get("alt") or ""), base))
            else:
                parts.append(b.picture_figure(str(im), "", base))
        for spec in _as_list(sec.get("charts")):
            parts.append(b.chart_figure(spec, base))
    if b.errors:
        raise ChartError("\n".join(f"- {e}" for e in b.errors))

    size = sum(len(str(s.get("body") or "")) for s in sections)
    b.r.toc = bool(names) and (toc if toc is not None else len(names) >= _TOC_HEADINGS and size >= _TOC_CHARS)
    if b.r.toc:
        head.append("<nav class=\"toc\"><div class=\"toc-name\">Contents</div>"
                    + "".join(f"<a href=\"#sec-{n}\">{_esc(name)}</a>" for n, name in names) + "</nav>")
    b.r.html = (f"<!doctype html><html><head><meta charset=\"utf-8\"><title>{_esc(title)}</title><style>{CSS}</style></head>"
                f"<body>{''.join(head)}{''.join(parts)}</body></html>")
    foot = title if len(title) <= 90 else title[:89] + "…"
    b.r.footer = ("<div style=\"font:7.5pt 'Liberation Sans',sans-serif;color:#777;width:100%;padding:0 18mm;display:flex;"
                  f"justify-content:space-between\"><span>{_esc(foot)}</span><span><span class=\"pageNumber\"></span> / "
                  "<span class=\"totalPages\"></span></span></div>")
    return b.r


# ------------------------------------------------------------------ printing

class SandboxRenderError(RuntimeError):
    """The sandbox could not print the page; the basic engine takes over."""


def _filled(r: Report) -> str:
    out = r.html
    for i, (mime, data) in enumerate(r.pictures):
        out = out.replace("{{PIC:%s:%d}}" % (r.nonce, i), f"data:{mime};base64,{base64.b64encode(data).decode()}")
    return out


def remove_stale_jobs(root: Path, now: Optional[float] = None) -> int:
    """Remove the job folders of prints that never finished (see `_STALE_JOB_S`); how many went. Only a real
    folder with this module's own name shape, older than the bound; never raises."""
    import os
    import time
    from ..utils.host_paths import listdir_in_sandbox, rmtree_under
    now = time.time() if now is None else now
    gone = 0
    try:
        names = listdir_in_sandbox(root)
    except (OSError, ValueError):
        return 0
    for name in names:
        if not _JOB_DIR_RE.match(name):
            continue
        try:
            # (`rmtree_under` removes a real folder only: a file or a link of that name is left)
            if now - os.lstat(root / name).st_mtime > _STALE_JOB_S and rmtree_under(root, root / name):
                gone += 1
        except (OSError, ValueError):
            continue
    return gone


def runner_source() -> str:
    return (Path(__file__).resolve().parent / "report_runner.py").read_text(encoding="utf-8")


MAX_CHART_PNG_BYTES = 8 * 1024 * 1024


def draw_png_in_sandbox(chart: dict, manager: Any) -> bytes:
    """§4XZ: one `build_chart` chart as a PNG picture, drawn by the same runner. Blocking. Raises SandboxRenderError."""
    from ..utils.host_paths import makedirs_in_sandbox, read_in_sandbox, rmtree_under, write_into_sandbox
    root = getattr(manager, "host_workspace", None)
    if not isinstance(root, (str, Path)) or not callable(getattr(manager, "execute", None)):
        raise SandboxRenderError("no sandbox")
    root = Path(root)
    remove_stale_jobs(root)
    name = f".ghost_chart_{secrets.token_hex(6)}"
    job = root / name
    try:
        makedirs_in_sandbox(root, job)
        write_into_sandbox(root, job / "draw.py", runner_source().encode())
        write_into_sandbox(root, job / "job.json", json.dumps({"picture": True, "charts": [chart]}).encode())
        out, code = manager.execute(f"python3 -I -u /workspace/{name}/draw.py /workspace/{name}",
                                    timeout=_CHART_TIMEOUT_S, quiet=True)
        if not re.search(r"^\[REPORT_OK\] ", str(out or ""), re.M):
            why = re.search(r"^\[REPORT_ERR\] (.*)$", str(out or ""), re.M)
            raise SandboxRenderError(why.group(1)[:300] if why else f"exit {code}: {str(out or '').strip()[-300:]}")
        png = read_in_sandbox(root, job / "out.png", MAX_CHART_PNG_BYTES + 1)
        if len(png) > MAX_CHART_PNG_BYTES or not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise SandboxRenderError("the drawn file is not a usable picture")
        return png
    except SandboxRenderError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SandboxRenderError(f"{type(e).__name__}: {e}"[:300]) from e
    finally:
        try:
            rmtree_under(root, job)
        except Exception:  # noqa: BLE001
            pass


def render_in_sandbox(r: Report, manager: Any) -> Tuple[bytes, List[dict]]:
    """(pdf bytes, charts that failed to draw). Blocking: call it off the event loop. Raises SandboxRenderError."""
    from ..utils.host_paths import makedirs_in_sandbox, read_in_sandbox, rmtree_under, write_into_sandbox
    root = getattr(manager, "host_workspace", None)
    if not isinstance(root, (str, Path)) or not callable(getattr(manager, "execute", None)):
        raise SandboxRenderError("no sandbox")
    root = Path(root)
    remove_stale_jobs(root)
    name = f".ghost_report_{secrets.token_hex(6)}"
    job = root / name
    try:
        makedirs_in_sandbox(root, job)
        write_into_sandbox(root, job / "draw.py", runner_source().encode())
        write_into_sandbox(root, job / "job.json", json.dumps(
            {"nonce": r.nonce, "charts": r.charts, "html": _filled(r), "footer": r.footer}).encode())
        out, code = manager.execute(f"python3 -I -u /workspace/{name}/draw.py /workspace/{name}",
                                    timeout=_RENDER_TIMEOUT_S, quiet=True)
        ok = re.search(r"^\[REPORT_OK\] (\{.*\})\s*$", str(out or ""), re.M)
        if not ok:
            why = re.search(r"^\[REPORT_ERR\] (.*)$", str(out or ""), re.M)
            raise SandboxRenderError(why.group(1)[:300] if why else f"exit {code}: {str(out or '').strip()[-300:]}")
        pdf = read_in_sandbox(root, job / "out.pdf", MAX_PDF_BYTES + 1)
        if len(pdf) > MAX_PDF_BYTES or not pdf.startswith(b"%PDF-"):
            raise SandboxRenderError("the printed file is not a usable PDF")
        said = json.loads(ok.group(1))
        for t in said.get("cut") or []:
            r.cut.append(f"a table{' under ' + repr(str(t.get('under'))) if t.get('under') else ''} is cut at the right edge: "
                         f"{t.get('shown')} of its {t.get('columns')} columns are whole. Split it into two tables, or "
                         "turn its rows and columns around")
        return pdf, list(said.get("failed") or [])
    except SandboxRenderError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SandboxRenderError(f"{type(e).__name__}: {e}"[:300]) from e
    finally:
        try:
            rmtree_under(root, job)
        except Exception:  # noqa: BLE001
            pass


def finish_pdf(pdf: bytes, r: Report, title: str, author: str) -> Tuple[bytes, int, bool]:
    """(bytes, pages, cut): page numbers in the contents, the 200-page cap, title and author."""
    import pymupdf
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        total = doc.page_count
        if r.toc:
            _number_contents(doc)
        if total > MAX_PAGES:
            doc.select(range(MAX_PAGES))
        doc.set_metadata({"title": title[:300], "author": author[:200], "producer": "Ghost Agent", "creator": "Ghost Agent"})
        return doc.tobytes(garbage=3, deflate=True), doc.page_count, total > MAX_PAGES
    finally:
        doc.close()


def _number_contents(doc) -> None:
    """Chromium links each contents line to its heading; the page it lands on is written at the line's end."""
    import pymupdf
    found = False                                                # a long summary may stand on pages of its own before
    for p in range(min(doc.page_count, 6)):
        page = doc[p]
        done = False
        for ln in page.get_links():
            target, box = ln.get("page", -1), pymupdf.Rect(ln["from"])
            if target is None or target < 0 or box.width < page.rect.width * 0.5:
                continue
            text = str(target + 1)
            page.insert_text((box.x1 - pymupdf.get_text_length(text, "helv", 10), box.y1 - box.height * 0.3), text,
                             fontname="helv", fontsize=10, color=(0.4, 0.4, 0.4))
            done = found = True
        if found and not done:
            break


#: the basic engine cannot turn a page: a wide table gets smaller letters there, as small as it takes
_BASIC_SIZES = {"b8": "8pt; padding: 3pt", "b6": "6pt; padding: 2pt", "b5": "5pt; padding: 1pt"}
_BASIC_WIDTH, _BASIC_CODE = 495, 82          # points between the margins; letters of code in that width


def _basic_fit(page: str, css: str, cut: List[str], archive: Any) -> str:
    """Tables and code lines made to fit the basic engine's page, which cuts them at the right edge without a word."""
    import pymupdf

    def table(m):
        for size in ("", *_BASIC_SIZES):
            t = re.sub(r"\A<table[^>]*>", f'<table class="{size}">' if size else "<table>", m.group(0))
            more, box = pymupdf.Story(html=f"<style>{css}</style>{t}", archive=archive).place(pymupdf.Rect(0, 0, _BASIC_WIDTH, 100_000))
            if not more and box[2] <= _BASIC_WIDTH + 1:
                return t
        head = re.findall(r"<h[2-6][^>]*>(.*?)</h[2-6]>", page[:m.start()], re.S)
        name = html.unescape(re.sub(r"<[^>]+>", "", head[-1]))[:80] if head else ""
        cut.append(f"a table{f' under {name!r}' if name else ''} is cut at the right edge. Split it into two tables, or turn "
                   "its rows and columns around")
        return t

    def code(m):
        out = []
        for ln in m.group(2).split("\n"):
            text = html.unescape(re.sub(r"<[^>]+>", "", ln))
            if len(text) <= _BASIC_CODE:
                out.append(ln)
                continue
            while len(text) > _BASIC_CODE:
                at = text.rfind(" ", _BASIC_CODE // 2, _BASIC_CODE) + 1 or _BASIC_CODE
                out.append(html.escape(text[:at], quote=False))
                text = text[at:]
            out.append(html.escape(text, quote=False))
        return m.group(1) + "\n".join(out) + m.group(3)
    page = re.sub(r"(<pre>(?:<code>)?)(.*?)((?:</code>)?</pre>)", code, page, flags=re.S)
    return re.sub(r"<table.*?</table>", table, page, flags=re.S)


def basic_html(r: Report, css: str) -> Tuple[str, Any, List[str]]:
    """(html, pymupdf.Archive, what it cannot show) for the engine that needs no sandbox: pictures, but no charts."""
    import pymupdf
    archive, lost = pymupdf.Archive(), []
    r.cut.clear()                                                # what the sandbox's own page had cut
    css += "".join(f".{k} th, .{k} td {{ font-size: {v}; }}\n" for k, v in _BASIC_SIZES.items())
    out = re.sub(r"<style>.*?</style>", "", r.html, count=1, flags=re.S)
    out = re.sub(r"<title>.*?</title>", "", out, count=1, flags=re.S)
    out = re.sub(r"<nav class=\"toc\">.*?</nav>", "", out, count=1, flags=re.S)

    def no_chart(m):
        cap = re.search(r"<figcaption>(.*?)</figcaption>", m.group(0), re.S)
        lost.append(f"chart {int(m.group(1)) + 1}")
        return f"<p>[Chart not drawn] {cap.group(1) if cap else ''}</p>"
    out = re.sub(r"<figure class=\"chart\" data-chart=\"(\d+)\">.*?</figure>", no_chart, out, flags=re.S)
    for i, (mime, data) in enumerate(r.pictures):
        token = "{{PIC:%s:%d}}" % (r.nonce, i)
        if mime == "image/svg+xml":
            out = re.sub(r"<img\b[^>]*" + re.escape(token) + r"[^>]*>", "[Picture not shown: SVG]", out)
            lost.append("an SVG picture")
            continue
        name = f"pic{i}.{'png' if mime == 'image/png' else 'jpg'}"
        archive.add(data, name)
        out = out.replace(token, name)
    out = re.sub(r"</?figure[^>]*>", "", out)
    out = out.replace("<figcaption>", "<p class=\"meta\">").replace("</figcaption>", "</p>")
    return f"<style>{css}</style>" + _basic_fit(out, css, r.cut, archive), archive, lost
