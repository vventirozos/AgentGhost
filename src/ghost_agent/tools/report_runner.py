#!/usr/bin/env python3
"""§4XS — draws a report's charts and prints its page, INSIDE the sandbox. Run by tools/report_pdf.py.

argv[1] is a job folder holding `job.json`: {"charts": [...report_charts.build_chart...], "html": "...{{CHART:n:0}}...",
"footer": "..."}. Writes `out.pdf` there. Prints one line: `[REPORT_OK] {...}` or `[REPORT_ERR] reason`.
The page runs no script and loads nothing: every picture is already inside the html.
"""
# pylint: disable=import-error  # matplotlib is in the sandbox image, not in the agent's own environment
import base64
import io
import json
import math
import os
import sys
import time
import unicodedata
from datetime import datetime

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
#: the validated categorical order (dataviz reference palette, light): fixed, never cycled
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
LIMIT = "#b3261e"
#: matplotlib hides a legend name that starts with "_": a zero-width space in front keeps it
SHOWN = chr(0x200B)
NOTE_BOX = {"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6, "alpha": 0.8}
#: §4XZ: the `chart` tool's job — one chart as a PNG picture with its title inside (a report's own figures are SVG and
#: take their title from the page)
PICTURE = {"on": False, "title": "", "under": ""}


# ------------------------------------------------------------------ text

def _numbers(vals, commas=True, ticks=False):
    """The values as text: one unit, and as many decimals as it takes to keep every two of them apart and none of them
    visibly changed (99.99 never reads 100). ``ticks``: exact to the step between them."""
    top = max((abs(v) for v in vals), default=0)
    if 0 < top < 1e-4:
        return ["0" if v == 0 else f"{v:.4g}" for v in vals]
    size, unit = next(((s, u) for s, u in ((1e12, "T"), (1e9, "B"), (1e6, "M")) if top >= s), (1, ""))
    scaled = [v / size for v in vals]
    line = sorted(set(scaled))
    step = min((b - a for a, b in zip(line, line[1:])), default=0) if ticks else 0
    text = []
    for d in range(10):
        text = [f"{v:,.{d}f}" if commas else f"{v:.{d}f}" for v in scaled]
        near = [step * 0.01 if step else 0.004 * abs(v) if d >= (2 if unit else 1) else 0 for v in scaled]
        shown = [float(t.replace(",", "")) for t in text]
        exact = all(abs(s - v) <= top / size * 1e-9 or (abs(s - v) <= n and _tens(s) == _tens(v))
                    for s, v, n in zip(shown, scaled, near))
        if exact and len(set(text)) == len(set(vals)):
            break
    return ["0" if v == 0 else t + unit for t, v in zip(text, vals)]


def _tens(v):
    """How many digits stand before (or zeros behind) the point: 99.99 and 100.0 differ."""
    return math.floor(math.log10(abs(v))) if v else None


def _counts(vals):
    """Labels of bars and slices: each value in its own unit (1.5M beside 320), alike in decimals within a unit."""
    size = [sum(abs(v) >= s for s in (1e3, 1e6, 1e9, 1e12)) for v in vals]
    text = {u: iter(_numbers([v for v, z in zip(vals, size) if z == u])) for u in set(size)}
    return [next(text[u]) for u in size]


def _ticks(axis, names=False):
    """Number an axis by its own ticks. ``names``: years and other small whole numbers get no thousands comma."""
    from matplotlib.ticker import Formatter

    class Ticks(Formatter):
        def format_ticks(self, values):
            self.set_locs(values)
            lo, hi = sorted(axis.get_view_interval())
            return _numbers([round(float(v), 12) + 0.0 for v in values],
                            ticks=True,
                            commas=not (names and -10_000 < lo and hi < 10_000))

        def __call__(self, v, pos=None):
            return _numbers([float(v)])[0]
    axis.set_major_formatter(Ticks())


FONTS = ("Liberation Sans", "DejaVu Sans", "WenQuanYi Zen Hei", "FreeSans", "FreeSerif")
_KNOWN = {}


def _has_glyph(ch):
    """Can one of the chart fonts draw it? (matplotlib has no colour emoji: it drew a box.)"""
    if "all" not in _KNOWN:
        from matplotlib import font_manager as fm
        known = set()
        for name in FONTS:
            try:
                known |= set(fm.get_font(fm.findfont(name, fallback_to_default=False)).get_charmap())
            except Exception:  # noqa: BLE001 — a font that is not installed
                continue
        _KNOWN["all"] = known
    return not _KNOWN["all"] or ord(ch) in _KNOWN["all"]


def _drawable(text, named=False):
    """The text without the signs no font here can draw; ``named``: with their names instead ("large red circle")."""
    if text.isascii():
        return text
    out = []
    for ch in text:
        if ch.isalnum() or ch.isspace() or _has_glyph(ch):
            out.append(ch)
        elif named and unicodedata.category(ch) == "So":
            out.append(f" {unicodedata.name(ch, '').lower()} ")
    return " ".join("".join(out).split()) or (text if named else _drawable(text, True))


def _clean(label, cap=80):
    text = _drawable(" ".join(str(label).split()))
    return text if len(text) <= cap else text[:cap - 1] + "…"


def _fit(labels, width):
    """Long names cut in the MIDDLE (their ends tell them apart); no two names may end up the same."""
    clean = [_clean(v, 200) for v in labels]
    if len(set(clean)) < len({" ".join(str(v).split()) for v in labels}):       # two names that differ only in their emoji
        clean = [" ".join(_drawable(str(v), True).split())[:200] for v in labels]
    while True:
        tail = width // 2
        out = [v if len(v) <= width else v[:width - tail - 1].rstrip() + "…" + v[-tail:].lstrip() for v in clean]
        if len(set(out)) == len(set(clean)) or width > 200:
            return out
        width += 6


# ------------------------------------------------------------------ shared parts

def _style():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": list(FONTS), "font.size": 8.5, "text.color": INK,
        "text.parse_math": False, "axes.labelcolor": INK2, "axes.labelsize": 8.5, "xtick.color": INK2,
        "ytick.color": INK2, "axes.edgecolor": "#b8b8b8", "axes.linewidth": 0.7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "svg.fonttype": "path", "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "axes.unicode_minus": False})


def _uri(fig, tight=True):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    if PICTURE["on"]:
        # the title above and the caption under EVERYTHING drawn so far (a legend may stand above the plot, long row
        # names to its left), at the drawing's own left edge
        fig.canvas.draw()
        box, (w, h) = fig.get_tightbbox(fig.canvas.get_renderer()), fig.get_size_inches()
        if PICTURE["title"]:
            fig.text(box.x0 / w, box.y1 / h + 0.03, _clean(PICTURE["title"], 90), ha="left", va="bottom", fontsize=10,
                     color=INK, fontweight="bold")
        if PICTURE["under"]:
            fig.text(box.x0 / w, box.y0 / h - 0.03, _clean(PICTURE["under"], 130), ha="left", va="top", fontsize=8,
                     color=INK2)
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    fig.savefig(buf, format="svg", dpi=200, metadata={"Date": None},
                **({"bbox_inches": "tight", "pad_inches": 0.04} if tight else {}))
    plt.close(fig)
    return "data:image/svg+xml;base64," + base64.b64encode(buf.getvalue()).decode()


def _legend(ax, n):
    if n > 1:
        ax.legend(frameon=False, ncol=min(n, 4), loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2,
                  handlelength=1.4, columnspacing=1.4, labelcolor=INK)


def _limits(ax, limits, horizontal=False):
    for lim in limits:
        (ax.axvline if horizontal else ax.axhline)(lim["at"], color=LIMIT, lw=1, ls=(0, (4, 3)), zorder=3)
        if not lim["label"]:
            continue
        if horizontal:
            ax.annotate(_clean(lim["label"]), (lim["at"], 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                        textcoords="offset points", va="top", color=INK, fontsize=8, bbox=NOTE_BOX)
        else:
            ax.annotate(_clean(lim["label"]), (0, lim["at"]), xycoords=("axes fraction", "data"), xytext=(4, 3),
                        textcoords="offset points", color=INK, fontsize=8, bbox=NOTE_BOX)


def _turn_if_tight(fig, ax):
    """Names on the x axis that touch their neighbour are turned: "2025-012025-022025-03" cannot be read."""
    import matplotlib.pyplot as plt
    fig.canvas.draw()
    box = [t.get_window_extent() for t in ax.get_xticklabels() if t.get_text() and t.get_visible()]
    if any(b.x0 - a.x1 < fig.dpi * 4 / 72 for a, b in zip(box, box[1:])):
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")


def _marks(ax, marks, place):
    for i, m in enumerate(sorted(marks, key=lambda m: m["at"])):
        x = place(m["at"])
        ax.axvline(x, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=2.5)
        if m["label"]:
            lo, hi = ax.get_xlim()
            at = x if isinstance(x, float) else ax.xaxis.convert_units(x)
            left = at > lo + 0.75 * (hi - lo)                    # near the right edge the text goes to the line's left
            ax.annotate(_clean(m["label"]), (x, 1), xycoords=("data", "axes fraction"),
                        xytext=(-3 if left else 3, -3 - 11 * (i % 3)), textcoords="offset points", va="top",
                        ha="right" if left else "left", color=INK, fontsize=8, bbox=NOTE_BOX)


# ------------------------------------------------------------------ the kinds

def _draw_xy(c):
    import matplotlib.dates as md
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, ax = plt.subplots(figsize=(6.9, 2.75))
    kind = c["kind"]
    place = datetime.fromisoformat if kind in ("time", "clock") else float
    ends = []
    for i, s in enumerate(c["series"]):
        xs = [place(x) for x in s["x"]]
        ys = [float("nan") if y is None else y for y in s["y"]]
        col, name = SERIES[i], SHOWN + _clean(s["name"])
        if c["type"] == "scatter":
            ax.scatter(xs, ys, s=16, color=col, edgecolors=SURFACE, linewidths=0.5, label=name, zorder=3 + i / 10,
                       rasterized=len(xs) > 1500)
            continue
        few = len(xs) <= 24
        ax.plot(xs, ys, color=col, lw=1.6, label=name, solid_joinstyle="round", solid_capstyle="round",
                marker="o" if few else None, ms=4, zorder=3 + i / 10)
        there = [y == y for y in ys] + [False]
        alone = [j for j in range(len(ys)) if there[j] and not there[j + 1] and (j == 0 or not there[j - 1])]
        if alone and not few:                                    # a value between two blanks has no line to sit on
            ax.plot([xs[j] for j in alone], [ys[j] for j in alone], "o", ms=3, color=col, zorder=3 + i / 10)
        if c["type"] == "area":
            ax.fill_between(xs, ys, 0, color=col, alpha=0.14, lw=0, zorder=2)
        ends.append(([(x, y) for x, y in zip(xs, ys) if y == y][-1], name))
    _limits(ax, c["limits"])                                     # before the floor is set, which freezes the top
    vals = [y for s in c["series"] for y in s["y"] if y is not None] + [m["at"] for m in c["limits"]]
    if c["type"] != "scatter" and min(vals) >= 0 and (c["type"] == "area" or min(vals) < max(vals) * 0.5):
        ax.set_ylim(bottom=0)
    if kind in ("time", "clock"):
        loc = md.AutoDateLocator(minticks=4, maxticks=9)
        ax.xaxis.set_major_locator(loc)
        lo, hi = ax.get_xlim()
        if kind == "clock":
            ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M" if (hi - lo) * 86_400 > 480 else "%H:%M:%S"))
        else:
            ax.xaxis.set_major_formatter(md.ConciseDateFormatter(
                loc, offset_formats=["", "%Y", "%B %Y", "%d %B %Y", "%d %B %Y", "%d %B %Y %H:%M"]))
    elif kind == "category":
        labels = _fit(c["categories"], 24)
        step = max(1, -(-len(labels) // 12))
        ax.set_xticks(range(0, len(labels), step), labels[::step])
        if max(len(v) for v in labels) * min(len(labels), 12) > 90:
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        else:
            _turn_if_tight(fig, ax)
    else:
        if all(x == int(x) for s in c["series"] for x in s["x"]):
            ax.xaxis.set_major_locator(MaxNLocator(9, integer=True))      # no year 2021.5
        _ticks(ax.xaxis, names=True)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    _ticks(ax.yaxis)
    if c["type"] != "scatter":
        ax.grid(axis="x", visible=False)
        ax.margins(x=0.005)
    _marks(ax, c["marks"], place)
    # names at the line ends when they sit well apart, else the legend carries them
    lo, hi = ax.get_ylim()
    at = sorted(e[0][1] for e in ends)
    last = max((e[0][0] for e in ends), default=None)
    if 2 <= len(ends) <= 4 and all(e[0][0] == last for e in ends) and all(
            b - a > 0.09 * (hi - lo) for a, b in zip(at, at[1:])) and max(len(e[1]) for e in ends) <= 18:
        for i, ((x, y), name) in enumerate(ends):
            ax.plot([x], [y], "o", ms=4, color=SERIES[i], zorder=4, clip_on=False)
            ax.annotate(name, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
    else:
        _legend(ax, len(c["series"]))
    ax.set_xlabel(_clean(c["x_label"]))
    ax.set_ylabel(_clean(c["y_label"]))
    return _uri(fig)


def _draw_bars(c):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    cats, series = _fit(c["categories"], 36), c["series"]
    n, k = len(cats), len(series)
    longest = max(len(v) for v in cats)
    flat = longest * n > 95 and n <= 30                         # long names read better beside horizontal bars
    stacked = c["type"] == "stacked_bar"
    rows = n * (1 if stacked else k)
    fig, ax = plt.subplots(figsize=(6.9, min(8.5, max(1.6, 0.6 + 0.24 * rows))) if flat else (6.9, 2.75))
    width = 0.7 if stacked or k == 1 else 0.8 / k
    base = [0.0] * n
    texts = iter(_counts([y for s in series for y in s["y"] if y is not None]))
    for i, s in enumerate(series):
        ys = [0 if y is None else y for y in s["y"]]
        pos = list(range(n)) if stacked or k == 1 else [j + (i - (k - 1) / 2) * width for j in range(n)]
        kw = {"color": SERIES[i], "label": SHOWN + _clean(s["name"]), "edgecolor": SURFACE, "linewidth": 0.8, "zorder": 3}
        bars = (ax.barh(pos, ys, height=width, left=base if stacked else None, **kw) if flat
                else ax.bar(pos, ys, width=width, bottom=base if stacked else None, **kw))
        if stacked:
            base = [a + b for a, b in zip(base, ys)]
        elif rows <= 14:
            ax.bar_label(bars, labels=["" if y is None else next(texts) for y in s["y"]], padding=2, fontsize=8, color=INK)
    if flat:
        ax.set_yticks(range(n), cats)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        _ticks(ax.xaxis)
        ax.set_ylabel(_clean(c["x_label"]))
        ax.set_xlabel(_clean(c["y_label"]))
        ax.margins(x=0.3 if any(m["label"] for m in c["marks"]) else 0.08)
    else:
        step = max(1, -(-n // 16))
        ax.set_xticks(range(0, n, step), cats[::step])
        if longest * min(n, 16) > 95:
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        else:
            _turn_if_tight(fig, ax)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        _ticks(ax.yaxis)
        ax.set_xlabel(_clean(c["x_label"]))
        ax.set_ylabel(_clean(c["y_label"]))
        ax.margins(x=0.02, y=0.3 if any(m["label"] for m in c["marks"]) else 0.1)    # room for the marks' text
    (ax.axvline if flat else ax.axhline)(0, color="#b8b8b8", lw=0.8, zorder=3.5)
    _limits(ax, c["limits"], horizontal=flat)
    if flat:
        for m in c["marks"]:
            ax.axhline(m["at"], color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=2.5)
            ax.annotate(_clean(m["label"]), (1, m["at"]), xycoords=("axes fraction", "data"), ha="right", va="bottom",
                        color=INK, fontsize=8)
    else:
        _marks(ax, c["marks"], float)
    _legend(ax, k)
    return _uri(fig)


def _draw_pie(c):
    import matplotlib.pyplot as plt
    ys = c["series"][0]["y"]
    fig = plt.figure(figsize=(6.9, 2.7))                        # fixed size: cropping would blow the letters up
    ax = fig.add_axes((0.02, 0.02, 0.38, 0.96))
    wedges, _ = ax.pie(ys, colors=SERIES[:len(ys)], startangle=90, counterclock=False,
                       wedgeprops={"linewidth": 1.2, "edgecolor": SURFACE})
    total = sum(ys)
    names = [f"{SHOWN}{n}   {'<0.1' if 100 * y / total < 0.05 else f'{100 * y / total:.1f}'}%   ({t})"
             for n, y, t in zip(_fit(c["categories"], 42), ys, _counts(ys))]
    ax.legend(wedges, names, loc="center left", bbox_to_anchor=(1.05, 0.5), frameon=False, labelspacing=0.8,
              labelcolor=INK, fontsize=9)
    return _uri(fig, tight=False)


def draw(chart):
    return (_draw_pie if chart["type"] == "pie" else
            _draw_bars if chart["type"] in ("bar", "stacked_bar") else _draw_xy)(chart)


# ------------------------------------------------------------------ the page

def _launch(p):
    for left in (3, 2, 1, 0):
        try:
            return p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
        except Exception as e:  # noqa: BLE001 — another Chromium closing at this moment can take ours with it (browser.py)
            if not left or "closed" not in str(e):
                raise
            time.sleep(1.5)


#: §5BL: a table wider than the page was cut at its right edge and nobody was told (and Chromium printed the WHOLE report
#: smaller for it). Each table is measured at the width of the paper: one that does not fit gets smaller letters, then a
#: landscape page of its own (with the heading and the short line that introduce it), smaller again if it must; one that
#: is still too wide is named to the caller. (A script of ours: the page's own stay off.)
_FIT_TABLES = """([tall, wide]) => {
  const body = document.body, cut = [], over = (t, w) => t.getBoundingClientRect().width > w + 1;
  const room = (t, w) => { let gone = 0; for (let p = t.parentElement; p && p !== body; p = p.parentElement) {
    const s = getComputedStyle(p); gone += ['paddingLeft', 'paddingRight', 'borderLeftWidth', 'borderRightWidth',
      'marginLeft', 'marginRight'].reduce((n, k) => n + (parseFloat(s[k]) || 0), 0); } return w - gone; };
  body.style.width = tall + 'px';
  for (const t of [...document.querySelectorAll('table')].filter((t) => !t.parentElement.closest('table') && over(t, room(t, tall)))) {
    t.classList.add('small');
    if (!over(t, room(t, tall))) continue;
    t.classList.remove('small');
    const box = document.createElement('div'), first = [], whole = t.closest('.summary') || t;   // the box is not torn
    for (let p = whole.previousElementSibling; p && first.length < 4; p = p.previousElementSibling) {
      const head = /^H[1-6]$/.test(p.tagName);
      if (!head && !(p.tagName === 'P' && !first.length && p.textContent.length < 300 && !p.querySelector('img'))) break;
      first.unshift(p);
    }
    while (first.length && !/^H[1-6]$/.test(first[0].tagName) && !/:\\s*$/.test(first[0].textContent)) first.shift();
    const lead = [];                                   // nothing but the title before it: no page for the title alone
    let p = (first[0] || whole).previousElementSibling;
    for (; p && p.matches('.head, .summary'); p = p.previousElementSibling) lead.unshift(p);
    if (!p) first.unshift(...lead);
    whole.before(box); box.append(...first, whole); box.className = 'wide';
    body.style.width = wide + 'px';
    if (over(t, room(t, wide))) t.classList.add('small');
    if (over(t, room(t, wide))) t.classList.add('least');
    if (over(t, room(t, wide))) {
      box.className = 'wide cut';
      const edge = t.getBoundingClientRect().left + room(t, wide), row = [...t.rows].sort((a, b) => b.cells.length - a.cells.length)[0];
      let head = null;
      for (const h of document.querySelectorAll('h2, h3, h4, h5, h6'))
        if (h.compareDocumentPosition(t) & Node.DOCUMENT_POSITION_FOLLOWING) head = h;
      cut.push({ under: head ? head.textContent.slice(0, 80) : '', columns: row.cells.length,
                 shown: [...row.cells].filter((c) => c.getBoundingClientRect().right <= edge + 1).length });
    }
    body.style.width = tall + 'px';
  }
  body.style.width = '';
  return cut;
}"""
#: A4 less the side margins of the page (18 mm each), in CSS pixels
_TALL, _WIDE = 174 / 25.4 * 96, 261 / 25.4 * 96


def print_page(html, footer, out):
    """Prints it; returns the tables that are cut at the right edge."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = _launch(p)
        try:
            ctx = browser.new_context(java_script_enabled=False, offline=True)
            ctx.route("**/*", lambda r: r.abort())
            page = ctx.new_page()
            page.set_content(html, wait_until="load", timeout=60_000)
            cut = []
            if "<table" in html:
                page.emulate_media(media="print")
                cut = page.evaluate(_FIT_TABLES, [_TALL, _WIDE])
            page.pdf(path=out, prefer_css_page_size=True, print_background=True, display_header_footer=True,
                     header_template="<span></span>", footer_template=footer, outline=True, tagged=True)
            return cut
        finally:
            browser.close()


def main():
    job_dir = sys.argv[1]
    with open(os.path.join(job_dir, "job.json"), encoding="utf-8") as fh:
        job = json.load(fh)
    if job.get("picture"):
        _style()
        one = job["charts"][0]
        PICTURE.update(on=True, title=str(one.get("title") or ""), under=" · ".join(
            t for t in (str(one.get("caption") or ""), f"Source: {one['source']}" if one.get("source") else "") if t))
        with open(os.path.join(job_dir, "out.png"), "wb") as fh:
            fh.write(base64.b64decode(draw(job["charts"][0]).split(",", 1)[1]))
        print("[REPORT_OK] " + json.dumps({"failed": []}))
        return
    html, failed = job["html"], []
    if job["charts"]:
        _style()
    for i, c in enumerate(job["charts"]):
        try:
            uri = draw(c)
        except Exception as e:  # noqa: BLE001 — one chart must not take the report with it
            failed.append({"chart": i, "why": f"{type(e).__name__}: {e}"[:300]})
            uri = ""
        html = html.replace("{{CHART:%s:%d}}" % (job["nonce"], i), uri)
    cut = print_page(html, job["footer"], os.path.join(job_dir, "out.pdf"))
    print("[REPORT_OK] " + json.dumps({"failed": failed, "cut": cut}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print(f"[REPORT_ERR] {type(e).__name__}: {str(e)[:600]}")
        sys.exit(1)
