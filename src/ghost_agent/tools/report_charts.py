"""§4XS — the charts of a PDF report: a data FILE and column names in, numbers ready to draw out.

Runs on the agent's side, before anything is drawn. A chart makes a wrong number look convincing, so this module is
strict where the model is known to slip: the numbers come from a file (never typed into the call), a row with another
number of cells than the header is refused (the columns after it would be shifted), and every series is described
back (`describe`) with its range, so a wrong column is visible before the owner reads the chart.
The drawing itself is `report_runner.py`, inside the sandbox.
"""
from __future__ import annotations

import csv
import heapq
import io
import json
import math
import re
from calendar import monthrange
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

TYPES = ("line", "area", "bar", "stacked_bar", "scatter", "pie")
_TYPE_ALIASES = {"column": "bar", "columns": "bar", "bars": "bar", "barchart": "bar", "lines": "line",
                 "timeseries": "line", "stacked": "stacked_bar", "stackedbar": "stacked_bar", "stacked_bars": "stacked_bar",
                 "stacked_column": "stacked_bar", "points": "scatter", "scatterplot": "scatter", "donut": "pie",
                 "doughnut": "pie", "filled_line": "area"}
_KEYS = {"type": ("type", "kind", "chart_type", "chart"),
         "data": ("data", "data_file", "file", "path", "csv", "filename"),
         "x": ("x", "x_column", "x_col", "labels"), "y": ("y", "y_columns", "y_column", "y_col", "columns", "values"),
         "group": ("group", "group_by", "series_column", "hue"), "title": ("title", "name"),
         "caption": ("caption", "description"), "x_label": ("x_label", "xlabel"), "y_label": ("y_label", "ylabel", "unit"),
         "x_range": ("x_range", "xlim", "range"), "marks": ("marks", "mark", "annotations"),
         "limits": ("limits", "limit", "thresholds"), "source": ("source",)}

MAX_DATA_BYTES = 20 * 1024 * 1024
MAX_ROWS = 300_000
MAX_SERIES = 8                 # the validated palette has eight colours; a ninth is never made up
MAX_SCATTER_SERIES = 3         # points of any two series can touch: only the first three colours stay apart
MAX_CATEGORIES = 60
MAX_SLICES = 7
MAX_MARKS = 8
_LINE_POINTS = 1600            # per series, after min/max thinning
_SCATTER_POINTS = 12_000

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\Z")
#: §5AT (delta m7): a grouped number does not START with a zero. "0,125" (a decimal comma with three decimals, in a
#: tab, pipe or JSON file) was read as 125 — a thousand times the value, drawn without a word. It is now "not a
#: number", and the column is refused with the cell shown, like "0,12" always was.
_THOUSANDS_RE = re.compile(r"[-+]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?\Z")
_DT_RE = re.compile(r"(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d):(\d\d)(?::(\d\d)(?:[.,](\d{1,9}))?)?)?"
                    r"[ \t]*([AaPp][Mm]\b)?[ \t]*(Z|[A-Z]{2,5}|[+-]\d\d:?\d\d)?\Z")
_CLOCK_RE = re.compile(r"(\d{1,2}):(\d\d)(?::(\d\d)(?:[.,](\d{1,9}))?)?[ \t]*([AaPp][Mm])?\Z")
_DAY_NUMBER_RE = re.compile(r"(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\Z")
_DATE_NAME_RE = re.compile(r"time|date|day|epoch|stamp|(?:^|_)(?:ts|at)$", re.I)
_DECIMAL_COMMA_RE = re.compile(r"[-+]?(?:\d{1,3}(?:\.\d{3})+|\d+),\d+\s*%?\Z")
_BLANK = frozenset({"", "nan", "null", "none", "n/a", "na", "-", "\\n"})
_CLOCK_DAY = datetime(2000, 1, 1)


class ChartError(ValueError):
    """The chart cannot be drawn as asked; the text tells the model what to change."""


# ------------------------------------------------------------------ the spec

def parse_spec(spec: Any) -> Dict[str, Any]:
    """The model's chart description with its usual name slips healed. Raises ChartError."""
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except ValueError as e:
            raise ChartError(f"the chart description is not valid JSON ({e})")
    if not isinstance(spec, dict):
        raise ChartError("a chart is described by an object: {type, data, x, y, title, caption}")
    out: Dict[str, Any] = {}
    used = set()
    for key, names in _KEYS.items():
        for n in names:
            if n in spec and spec[n] not in (None, "", [], {}) and n not in used:
                out[key] = spec[n]
                used.add(n)
                break
    out["ignored"] = sorted(str(k) for k, v in spec.items()
                            if k not in used and v not in (None, "", [], {}))
    t = re.sub(r"[\s\-]+", "_", str(out.get("type") or "line").strip().lower())
    t = re.sub(r"_?(?:chart|graph|plot)\Z", "", t) or t
    t = _TYPE_ALIASES.get(t, t)
    if t not in TYPES:
        raise ChartError(f"chart type '{t}' is not supported. Use one of: {', '.join(TYPES)}. "
                         "For anything else, draw it with a script, save a PNG and pass it as an image.")
    out["type"] = t
    data = out.get("data")
    if isinstance(data, (list, dict)):
        raise ChartError("'data' must be the NAME OF A FILE in the workspace (.csv, .tsv, .json, .jsonl), not typed-in "
                         "numbers: have the script that computed them write the file, then pass its path.")
    if not data:
        raise ChartError("'data' is missing: the .csv/.tsv/.json/.jsonl file in the workspace that holds the numbers.")
    out["data"] = str(data).strip()
    y = out.get("y")
    if isinstance(y, str):
        y = [y]
    if y is not None and not isinstance(y, (list, tuple)):
        raise ChartError("'y' is a column name or a list of column names.")
    out["y"] = list(dict.fromkeys(str(c).strip() for c in (y or []) if str(c).strip()))
    for k in ("x", "group", "title", "caption", "x_label", "y_label", "source"):
        if k in out:
            out[k] = str(out[k]).strip()
    return out


# ------------------------------------------------------------------ the file

def _is_number(cell: Any) -> bool:
    return to_number(cell) is not None


def to_number(cell: Any) -> Optional[float]:
    if isinstance(cell, bool):
        return None
    if isinstance(cell, (int, float)):
        try:
            return float(cell) if math.isfinite(cell) else None
        except OverflowError:
            return None
    s = str(cell or "").strip()
    if s.endswith("%"):
        s = s[:-1].rstrip()
    if _THOUSANDS_RE.match(s):
        s = s.replace(",", "")
    if not _NUM_RE.match(s):
        return None
    v = float(s)
    return v if math.isfinite(v) else None


def _empty(cell: Any) -> bool:
    """Nothing there at all: for labels, where "none" and "NA" are real names."""
    return cell is None or (isinstance(cell, float) and not math.isfinite(cell)) or str(cell).strip() == ""


def _blank(cell: Any) -> bool:
    """No number there: for number and time columns."""
    return cell is None or (isinstance(cell, float) and not math.isfinite(cell)) or (
        isinstance(cell, str) and cell.strip().lower() in _BLANK)


def load_table(raw: bytes, name: str, notes: Optional[List[str]] = None) -> Dict[str, list]:
    """{column: cells} in file order; what had to be assumed goes into ``notes``. Raises ChartError."""
    notes = notes if notes is not None else []
    try:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
        notes.append(f"{name} is not UTF-8: read as Windows Latin text, check its accented letters")
    if not text.strip():
        raise ChartError(f"{name} is empty.")
    low = name.lower()
    if low.endswith((".json", ".jsonl", ".ndjson")) or text.lstrip()[:1] in "[{":
        return _table_from_json(text, name, lines=low.endswith((".jsonl", ".ndjson")))
    return _table_from_csv(text, name, notes)


def _table_from_csv(text: str, name: str, notes: List[str]) -> Dict[str, list]:
    first = next(ln for ln in text.splitlines() if ln.strip())
    delim = max("\t,;|", key=first.count)
    if not first.count(delim):
        if len(first.split()) > 1:
            raise ChartError(f"{name} has no separators I can read (tab, comma, ';' or '|'): it looks like a raw "
                             "space-aligned log. Write the columns you need to a .csv with a script first.")
        delim = ","
    try:
        rows = [(i, r) for i, r in enumerate(csv.reader(io.StringIO(text), delimiter=delim), 1)
                if any(c.strip() for c in r)]
    except csv.Error as e:
        raise ChartError(f"{name} cannot be read as a table ({e}).")
    head = [c.strip() for c in rows[0][1]]
    if head[0] and all(_is_number(c) or _time_of(c) for c in head if c):   # pandas writes ",0": an unnamed index
        raise ChartError(f"{name} has no header: its first row is data ({', '.join(head[:6])}). Write the column names "
                         "as the first row.")
    head = [c or ("index" if i == 0 and "index" not in head else f"column {i + 1}") for i, c in enumerate(head)]
    dup = sorted({c for c in head if head.count(c) > 1})
    if dup:
        raise ChartError(f"{name} has two columns with the same name: {', '.join(repr(d) for d in dup)}.")
    body = rows[1:]
    if not body:
        raise ChartError(f"{name} has a header and no rows.")
    if len(body) > MAX_ROWS:
        raise ChartError(f"{name} has {len(body):,} rows (limit {MAX_ROWS:,}): aggregate it first.")
    for line, r in body:
        if len(r) != len(head):
            raise ChartError(f"{name}, row {line}: {len(r)} cells under a header of {len(head)} columns, so the values "
                             "no longer sit under their names. Fix the script that wrote the file, then try again.")
    table = {c: [r[i].strip() for _, r in body] for i, c in enumerate(head)}
    if delim == ";":                                             # the writer of a ';' file uses ',' inside numbers
        for c, cells in table.items():
            full = [v for v in cells if not _blank(v)]
            if full and any("," in v for v in full) and all(_DECIMAL_COMMA_RE.match(v) or _NUM_RE.match(v) for v in full):
                table[c] = [v.replace(".", "").replace(",", ".")
                            if _DECIMAL_COMMA_RE.match(v) or re.fullmatch(r"[-+]?[1-9]\d{0,2}(?:\.\d{3})+", v) else v for v in cells]
                notes.append(f"'{c}': the comma was read as the decimal sign (a ';' file)")
    return table


def _table_from_json(text: str, name: str, lines: bool) -> Dict[str, list]:
    try:
        obj = [json.loads(ln) for ln in text.splitlines() if ln.strip()] if lines else json.loads(text)
    except (ValueError, RecursionError) as e:
        raise ChartError(f"{name} is not valid JSON ({type(e).__name__}: {str(e)[:120]}).")
    if isinstance(obj, dict):
        inner = [v for v in obj.values() if isinstance(v, list)]
        if inner and len(inner) == len(obj) and not any(isinstance(c, (list, dict)) for v in inner for c in v[:5]):
            if len({len(v) for v in inner}) > 1:
                raise ChartError(f"{name}: its columns have different lengths "
                                 f"({', '.join(f'{k}: {len(v)}' for k, v in obj.items())}).")
            obj = [dict(zip(obj, t)) for t in zip(*inner)]
        else:
            lists = [v for v in inner if v and isinstance(v[0], dict)]
            if len(lists) != 1:
                raise ChartError(f"{name} must hold a list of rows: [{{\"time\": …, \"value\": …}}, …].")
            obj = lists[0]
    if not isinstance(obj, list) or not obj or not all(isinstance(r, dict) for r in obj):
        raise ChartError(f"{name} must hold a list of rows: [{{\"time\": …, \"value\": …}}, …].")
    if len(obj) > MAX_ROWS:
        raise ChartError(f"{name} has {len(obj):,} rows (limit {MAX_ROWS:,}): aggregate it first.")
    cols = list(dict.fromkeys(str(k) for r in obj for k in r))
    return {c: [r.get(c) for r in obj] for c in cols}


# ------------------------------------------------------------------ x values

def _time_of(cell: Any) -> Optional[Tuple[datetime, str]]:
    """(moment, 'date' | 'clock') of a cell, or None. A zone name is read and dropped: the file's own clock is shown."""
    s = str(cell if cell is not None else "").strip()
    m = _DT_RE.match(s)
    try:
        if m:
            us = int((m.group(7) or "0")[:6].ljust(6, "0"))
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), _hour(m.group(4) or 0, m.group(8)),
                            int(m.group(5) or 0), int(m.group(6) or 0), us), "date"
        m = _CLOCK_RE.match(s)
        if m:
            us = int((m.group(4) or "0")[:6].ljust(6, "0"))
            return _CLOCK_DAY.replace(hour=_hour(m.group(1), m.group(5)), minute=int(m.group(2)), second=int(m.group(3) or 0),
                                      microsecond=us), "clock"
    except ValueError:
        return None
    return None


def _hour(text: Any, half: Optional[str]) -> int:
    h = int(text)
    if half:
        if not 1 <= h <= 12:
            raise ValueError("not a 12-hour time")
        h = h % 12 + (12 if half.lower() == "pm" else 0)
    return h


#: §5BL: the other ways files write a date. Read as plain labels, a bank export (newest row first) was drawn from the
#: 28th back to the 1st, and February 2024 stood beside January 2025. In doubt a label stays a label: 2024.1.4 is a
#: version, 1001-02 a part, 3/2/20 a score.
_CLOCK_TAIL = r"(?:[ T,:]+(\d{1,2}:\d\d.*))?\Z"
_YEAR = r"((?:19|20)\d\d)"
_YEAR_MONTH_RE = re.compile(_YEAR + r"[-/](\d\d)\Z")
_YEAR_FIRST_RE = re.compile(_YEAR + r"(?:/(?=\d\d?/)|\.(?=\d\d\.\d\d(?!\d)))(\d\d?)[/.](\d\d?)" + _CLOCK_TAIL)
_YEAR_LAST_RE = re.compile(r"(\d{1,2})([/.-])(\d{1,2})\2" + _YEAR + _CLOCK_TAIL)
_YEAR_SHORT_RE = re.compile(r"(\d{1,2})(/)(\d{1,2})/(\d\d)" + _CLOCK_TAIL)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?"
          r"|nov(?:ember)?|dec(?:ember)?)\.?")
_DAY_NAMED_RE = re.compile(r"(?:(\d{1,2})[ /-])?" + _MONTH + r"[ /-]" + _YEAR + _CLOCK_TAIL, re.I)
_NAMED_DAY_RE = re.compile(_MONTH + r" (\d{1,2}),? " + _YEAR + _CLOCK_TAIL, re.I)
#: columns whose 2025-07 is the 7th week, and whose 2024.01.04 or 2024-01 is a version or a number of something
_WEEK_NAME_RE = re.compile(r"week|(?:^|[_\W])(?:wk|kw|cw|yw)(?:$|[_\W])", re.I)
_NUMBERED_NAME_RE = re.compile(r"(?:version|release|build|issue|invoice|ticket|batch)(?!d)|(?:^|[_\W])(?:ver|v|part|sku|model|item|code|id"
                               r"|ref|no|nr|num|number|lot|case|order|tag)(?:$|[_\W])", re.I)
#: more columns in which 28/03/26 is a day and no score
_SHORT_DATE_NAME_RE = re.compile(r"(?:^|[_\W])(?:posted|booked|booking|transaction|when|valuta)(?:$|[_\W])", re.I)


def _iso(cell: Any, day_first: Optional[bool]) -> Any:
    """``cell`` as 2026-03-28 (with its clock time) when it is a date in another common form, else ``cell`` itself.
    ``day_first`` says how 28/03/2026 and 3/28/2026 are read; None = not known, such a cell stays as it is."""
    s = re.sub(r"\s+", " ", str(cell if cell is not None else "")).strip()
    clock = None
    if m := _YEAR_MONTH_RE.match(s):
        y, mo, d = m.group(1), m.group(2), 1
    elif m := _YEAR_FIRST_RE.match(s):
        y, mo, d, clock = m.group(1), m.group(2), m.group(3), m.group(4)
    elif m := _DAY_NAMED_RE.match(s):
        y, mo, d, clock = m.group(3), _MONTHS.index(m.group(2)[:3].lower()) + 1, m.group(1) or 1, m.group(4)
    elif m := _NAMED_DAY_RE.match(s):
        y, mo, d, clock = m.group(3), _MONTHS.index(m.group(1)[:3].lower()) + 1, m.group(2), m.group(4)
    elif (m := _YEAR_LAST_RE.match(s) or _YEAR_SHORT_RE.match(s)) and day_first is not None:
        d, mo = (m.group(1), m.group(3)) if day_first else (m.group(3), m.group(1))
        y, clock = m.group(4) if len(m.group(4)) == 4 else f"20{m.group(4)}", m.group(5)
    else:
        return cell
    if clock and clock[1] == ":":
        clock = "0" + clock
    out = f"{y}-{int(mo):02d}-{int(d):02d}" + (f" {clock}" if clock else "")
    return out if _time_of(out) else cell


def _dates_in(cells: list, col: str) -> Tuple[list, Optional[bool]]:
    """(the cells with their dates as 2026-03-28, day_first), or the cells as they are when they are no dates.
    Raises ChartError when 05/03/2026 can be the 5th of March and the 3rd of May."""
    text = [re.sub(r"\s+", " ", str(c)).strip() for c in cells if not _blank(c)]
    dated = bool(_DATE_NAME_RE.search(col))
    months = [m for m in map(_YEAR_MONTH_RE.match, text) if m]
    if months and _WEEK_NAME_RE.search(col):
        return cells, None
    if (_NUMBERED_NAME_RE.search(col) and not dated and not re.search("month|year", col, re.I)
            and (months or any(t[4] == "." for t in text if _YEAR_FIRST_RE.match(t)))):
        return cells, None
    last = [m for m in map(_YEAR_LAST_RE.match, text) if m]
    # 3/2/20 is a score as well: a year of two digits needs a column named like a date, or a clock time beside it
    last += [m for m in map(_YEAR_SHORT_RE.match, text) if m and (dated or m.group(5) or _SHORT_DATE_NAME_RE.search(col))]
    day_first = None
    if last and len(last) > len(text) * 0.8:
        pairs = [(int(m.group(1)), int(m.group(3))) for m in last]
        if any(max(p) > 31 or min(p) > 12 or not min(p) for p in pairs):
            return cells, None                                   # no dates: 40/100/2026
        first, second = any(a > 12 for a, _ in pairs), any(b > 12 for _, b in pairs)
        if first and second:
            raise ChartError(f"column '{col}' mixes day/month and month/day dates. Write them as 2026-03-28.")
        if not first and not second and any(m.group(2) != "." for m in last):       # 05.03.2026 is the 5th of March
            raise ChartError(f"column '{col}' holds dates like {text[0]!r}, which can be read as day/month or as month/day. "
                             "Write them as 2026-03-28 in the data file, then try again.")
        day_first = not second
    if months and len(months) == len(text) and all((int(m.group(1)) + 1) % 100 == int(m.group(2)) for m in months):
        return cells, None                                       # 2009-10, 2010-11: seasons, not months
    out = [c if _blank(c) else _iso(c, day_first) for c in cells]
    n = sum(_time_of(c) is not None for c in out if not _blank(c))
    if n <= len(text) * 0.8 or (n < len(text) and any(map(_month_of, text))):       # 2025-13 or "Total" among months: names
        return cells, None
    return out, day_first


def _month_of(cell: Any) -> Optional[Tuple[int, int]]:
    """(year, month) of a cell that names a whole month: 2025-03, Mar 2025."""
    s = re.sub(r"\s+", " ", str(cell if cell is not None else "")).strip()
    if m := _YEAR_MONTH_RE.match(s):
        return (int(m.group(1)), int(m.group(2))) if 1 <= int(m.group(2)) <= 12 else None
    m = _DAY_NAMED_RE.match(s)
    return (int(m.group(3)), _MONTHS.index(m.group(2)[:3].lower()) + 1) if m and not m.group(1) and not m.group(4) else None


def _range_end(cell: Any, day_first: Optional[bool], last: bool) -> Any:
    """An end of x_range on a time axis. A month or a year means all of it: up to 2025-06 takes June in."""
    year = re.fullmatch(_YEAR, str(cell).strip())
    y, first, final = (int(year.group(1)), 1, 12) if year else ((*m, m[1]) if (m := _month_of(cell)) else (0, 0, 0))
    if not y:
        return _iso(cell, day_first)
    return f"{y}-{final:02d}-{monthrange(y, final)[1]} 23:59:59.999999" if last else f"{y}-{first:02d}-01"


_PERIOD_RE = re.compile(r"(?:(\d{4})[ -]?([QW])(\d{1,2})|([QW])(\d{1,2})[ -/]?(\d{4}))\Z", re.I)


def _in_time_order(names: list) -> list:
    """Quarters and weeks (2025-Q1, Q1 2025, 2025-W07) oldest first; any other labels as they are."""
    found = [_PERIOD_RE.match(str(n)) for n in names]
    if not names or not all(found) or len({(m.group(2) or m.group(4)).upper() for m in found}) > 1:
        return names
    key = {n: (int(m.group(1) or m.group(6)), int(m.group(3) or m.group(5))) for n, m in zip(names, found)}
    return sorted(names, key=key.__getitem__)


def _zone_of(cell: Any) -> str:
    m = _DT_RE.match(str(cell if cell is not None else "").strip())
    return (m.group(9) or "") if m else ""


def _x_axis(cells: list, col: str) -> Tuple[str, list]:
    """('time' | 'clock' | 'number' | 'category', values). One odd cell never turns a time axis into labels unnoticed."""
    if not any(not _empty(c) for c in cells):
        raise ChartError(f"column '{col}' is empty.")
    present = [c for c in cells if not _blank(c)]
    if present and _DATE_NAME_RE.search(col) and all(_DAY_NUMBER_RE.match(str(c).strip()) for c in present):
        cells = [None if _blank(c) else "{0[0]}{0[1]}{0[2]}{0[3]}-{0[4]}{0[5]}-{0[6]}{0[7]}".format(str(c).strip())
                 for c in cells]                                 # 20260131 in a date column
        present = [c for c in cells if c is not None]
    times = [_time_of(c) for c in present]
    n_time = sum(t is not None for t in times)
    n_num = sum(_is_number(c) for c in present)
    for n, what in ((n_time, "times"), (n_num, "numbers")):
        if len(present) * 0.8 < n < len(present):
            bad = next(c for c, t in zip(present, times)
                       if (t is None if what == "times" else not _is_number(c)))
            raise ChartError(f"column '{col}' holds {what} except for {len(present) - n} cell(s), for example "
                             f"{str(bad)[:40]!r}. Fix or remove those rows.")
    if present and n_time == len(present):
        kinds = {t[1] for t in times}
        if len(kinds) > 1:
            raise ChartError(f"column '{col}' mixes full dates and bare clock times.")
        zones = {_zone_of(c) for c in present}
        if len(zones) > 1:
            raise ChartError(f"column '{col}' mixes time zones ({', '.join(sorted(z or 'none' for z in zones))}). "
                             "Convert them to one zone first.")
        kind = "clock" if kinds == {"clock"} else "time"
        return kind, [None if _blank(c) else _time_of(c)[0] for c in cells]
    if present and n_num == len(present):
        vals = [None if _blank(c) else to_number(c) for c in cells]
        if all(v is None or 1e9 <= v < 4e9 or 1e12 <= v < 4e12 for v in vals) and _DATE_NAME_RE.search(col):
            raise ChartError(f"column '{col}' holds Unix timestamps. Write them as 2026-12-15 01:30:00 so the axis can "
                             "be read.")
        return "number", vals
    return "category", [None if _empty(c) else str(c).strip() for c in cells]


def _x_point(value: Any, kind: str, shown: list, what: str) -> Any:
    """A range end or a mark on the x axis. A bare clock time takes the day of the ``shown`` values, when there is one."""
    if kind == "number":
        v = to_number(value)
        if v is None:
            raise ChartError(f"{what}: {value!r} is not a number, and the x axis holds numbers.")
        return v
    t = _time_of(value)
    if t is None:
        raise ChartError(f"{what}: {value!r} is not a time like 2026-12-15 01:47 or 01:47.")
    if t[1] == "clock" and kind == "time":
        lo, hi = min(shown), max(shown)
        days = {lo.date() + timedelta(days=n) for n in range(min((hi.date() - lo.date()).days, 400) + 1)}
        at = [datetime.combine(d, t[0].time()) for d in days]
        if len(at) > 1:
            at = [a for a in at if lo <= a <= hi]
        if len(at) != 1:
            raise ChartError(f"{what}: the data runs from {_show_x(lo, kind)} to {_show_x(hi, kind)}, so {value!r} needs its "
                             "date: write 2026-12-15 01:47.")
        return at[0]
    if t[1] == "date" and kind == "clock":
        return datetime.combine(_CLOCK_DAY.date(), t[0].time())
    return t[0]


# ------------------------------------------------------------------ the chart

def _need_column(table: Dict[str, list], col: str, name: str, what: str) -> str:
    if col in table:
        return col
    folded = [c for c in table if c.lower() == col.lower()]
    if len(folded) == 1:
        return folded[0]
    raise ChartError(f"{what} column '{col}' is not in {name}. Its columns are: {', '.join(list(table)[:40])}.")


def _numbers(cells: list, col: str, name: str) -> list:
    out, bad = [], []
    for c in cells:
        v = None if _blank(c) else to_number(c)
        if v is None and not _blank(c):
            bad.append(c)
        out.append(v)
    if bad:
        _comma = (" The comma looks like a decimal sign: write the numbers with a point (0.125)."
                  if _DECIMAL_COMMA_RE.match(str(bad[0]).strip()) else "")
        raise ChartError(f"column '{col}' of {name} is not all numbers: {len(bad)} cell(s) like {str(bad[0])[:40]!r}.{_comma} "
                         "Pick the column that holds the values, or clean it first.")
    if all(v is None for v in out):
        raise ChartError(f"column '{col}' of {name} is empty.")
    return out


def _thin(xs: list, ys: list, limit: int) -> Tuple[list, list]:
    """At most ``limit`` points that keep the lowest and highest value of every stretch: no peak is lost."""
    n = len(xs)
    if n <= limit:
        return xs, ys
    size = n / (limit // 2 - 1)
    keep = {0, n - 1}
    i = 0
    while int(i * size) < n:
        part = range(int(i * size), min(n, int((i + 1) * size)))
        vals = [j for j in part if ys[j] is not None]
        if vals:
            keep.add(min(vals, key=ys.__getitem__))
            keep.add(max(vals, key=ys.__getitem__))
        gap = next((j for j in part if ys[j] is None), None)
        if gap is not None:
            keep.add(gap)
        i += 1
    idx = sorted(keep)
    return [xs[j] for j in idx], [ys[j] for j in idx]


def _show_x(v: Any, kind: str) -> str:
    if kind == "time":
        return v.strftime("%Y-%m-%d %H:%M:%S") if (v.hour or v.minute or v.second) else v.strftime("%Y-%m-%d")
    if kind == "clock":
        return v.strftime("%H:%M:%S")
    return fmt(v) if kind == "number" else str(v)


def fmt(v: float) -> str:
    if v == int(v) and abs(v) < 1e15:
        return f"{int(v):,}"
    return f"{v:,.2f}" if abs(v) >= 1 else f"{v:.4g}"


def build_chart(spec: Any, read: Callable[[str], bytes]) -> Dict[str, Any]:
    """One chart ready for the runner, plus `facts` (what was drawn, for the model) and `source` (for the reader).

    ``read(path)`` returns the file's bytes or raises ChartError."""
    s = parse_spec(spec)
    name = s["data"]
    notes: List[str] = []
    short = name.rsplit("/", 1)[-1]
    table = load_table(read(name), short, notes)
    typ = s["type"]
    if not s.get("x"):
        raise ChartError(f"'x' is missing: the column for the horizontal axis (or the pie's labels). {short} has: "
                         f"{', '.join(list(table)[:40])}.")
    if not s["y"]:
        raise ChartError(f"'y' is missing: the column(s) to draw. {short} has: {', '.join(list(table)[:40])}.")
    xcol = _need_column(table, s["x"], short, "x")
    ycols = [_need_column(table, c, short, "y") for c in s["y"]]
    cells, day_first = (table[xcol], None) if typ == "pie" else _dates_in(table[xcol], xcol)      # a pie's x are only names
    kind, xs = _x_axis(cells, xcol)
    raw = _labels(table[xcol])
    if kind == "category":
        xs = [v or None for v in raw]
    if s["ignored"]:
        notes.append(f"ignored option(s): {', '.join(s['ignored'][:8])}")

    # the series: one per y column, or one per value of `group`
    # (name, x values, y values, x as written in the file)
    series: List[Tuple[str, list, list, list]] = []
    no_x = sum(x is None for x in xs)
    if no_x:
        notes.append(f"{no_x:,} of {len(xs):,} rows have no '{xcol}' and are left out")
    if s.get("group"):
        if len(ycols) != 1:
            raise ChartError("'group' splits ONE y column into series: give a single y column with it.")
        gcol = _need_column(table, s["group"], short, "group")
        ys = _numbers(table[ycols[0]], ycols[0], short)
        names = list(dict.fromkeys(str(g).strip() for g in table[gcol] if not _empty(g)))
        if not names:
            raise ChartError(f"group column '{gcol}' is empty.")
        no_g = sum(_empty(g) for g in table[gcol])
        if no_g:
            notes.append(f"{no_g:,} of {len(xs):,} rows have no '{gcol}' and are left out")
        for g in names[:MAX_SERIES + 1]:
            rows = [i for i, v in enumerate(table[gcol]) if not _empty(v) and str(v).strip() == g and xs[i] is not None]
            series.append((g, [xs[i] for i in rows], [ys[i] for i in rows], [raw[i] for i in rows]))
    else:
        names = ycols
        for c in ycols:
            ys = _numbers(table[c], c, short)
            rows = [i for i in range(len(xs)) if xs[i] is not None]
            series.append((c, [xs[i] for i in rows], [ys[i] for i in rows], [raw[i] for i in rows]))
    cap = MAX_SCATTER_SERIES if typ == "scatter" else MAX_SERIES
    if len(names) > cap:
        raise ChartError(f"{len(names)} series is too many for one {typ} chart (limit {cap}). Keep the ones that matter, "
                         "or split them over several charts.")

    if kind == "clock" and any(q - p < -timedelta(hours=12) for _, a, _, _ in series for p, q in zip(a, a[1:])):
        raise ChartError(f"the clock times in '{xcol}' cross midnight (or are out of order). Write full dates "
                         "(2026-12-15 01:30:00).")
    seen = [x for _, a, _, _ in series for x in a]
    rng = s.get("x_range")
    if rng is not None and kind != "category":
        if isinstance(rng, str):
            rng = re.split(r"\s*(?:,|\bto\b|\.\.|–)\s*", rng.strip("[] "))
        if not isinstance(rng, (list, tuple)) or len(rng) != 2:
            raise ChartError("'x_range' is [from, to].")
        lo, hi = (_x_point(_range_end(v, day_first, last) if kind == "time" else v, kind, seen, "x_range")
                  for v, last in zip(rng, (False, True)))
        if not lo < hi:
            raise ChartError(f"'x_range' must run from low to high ({rng[0]} to {rng[1]})"
                             + (f"; the data runs from {_show_x(min(seen), kind)} to {_show_x(max(seen), kind)}, so give the dates "
                                "too." if kind == "time" else "."))
        total = len(seen)
        series = [(n, *_cut(a, b, w, lo, hi)) for n, a, b, w in series]
        left = sum(len(s_[1]) for s_ in series)
        if not left:
            raise ChartError(f"no row of {short} is inside x_range; the data runs from {_show_x(min(seen), kind)} to "
                             f"{_show_x(max(seen), kind)}.")
        if left < total:
            notes.append(f"x_range keeps {left:,} of {total:,} points")
        seen = [x for _, a, _, _ in series for x in a]
    elif rng is not None:
        notes.append("x_range ignored: the x column holds labels")
    empty = [n for n, _, b, _ in series if not any(v is not None for v in b)]
    if empty:
        raise ChartError(f"no values to draw for: {', '.join(empty[:8])}.")

    facts = [_describe(n, *((w, b, "category") if kind == "number" else (a, b, kind))) for n, a, b, w in series]
    out: Dict[str, Any] = {"type": typ, "x_label": s.get("x_label", ""), "y_label": s.get("y_label", ""), "marks": [],
                           "limits": []}
    places: Optional[list] = None                   # what stands at 0, 1, 2 … of a label axis, in the x column's own terms
    if typ == "pie":
        _pie(out, series, notes)
    elif typ in ("bar", "stacked_bar"):
        places = _bars(out, typ, series, kind, notes, xcol, raw)
    else:
        places = _lines(out, typ, series, kind, notes, xcol, raw)

    if typ != "pie":
        _say_flat(series, notes)
        out["marks"] = _marks(s.get("marks"), kind, seen, places, "x",
                              (lambda v: _iso(v, day_first)) if kind == "time" else None)
        out["limits"] = _marks(s.get("limits"), "number", [], None, "y")
    elif s.get("marks") or s.get("limits"):
        notes.append("marks and limits do not apply to a pie chart")
    out["title"] = s.get("title", "")
    out["caption"] = s.get("caption", "")
    if typ in ("bar", "stacked_bar") and kind == "time" and len(places) > 1:
        # the bars' names leave out the year (or the day) they share: it has to stand somewhere
        year, words = str(places[0].year), (out["title"], out["caption"], out["x_label"], *out["categories"])
        if not any(year in w for w in words):
            when = f"{places[0]:%Y-%m-%d}" if len({t.date() for t in places}) == 1 else year
            out["x_label"] = f"{out['x_label']} ({when})" if out["x_label"] else when
    cols = ", ".join(ycols) + (f" by {gcol}" if s.get("group") else "")
    out["source"] = (f"{s['source'].rstrip('. ')} ({short}, {cols})" if s.get("source") else f"{short} ({cols})")
    out["facts"] = facts
    out["notes"] = notes
    return out


def _cut(xs: list, ys: list, raw: list, lo: Any, hi: Any) -> Tuple[list, list, list]:
    idx = [i for i, x in enumerate(xs) if lo <= x <= hi]
    return [xs[i] for i in idx], [ys[i] for i in idx], [raw[i] for i in idx]


def _labels(cells: list) -> list:
    """The x cells as names, as written in the file: 2022 stays 2022 and 3.10 stays 3.10. Only a whole column of 2021.0,
    2022.0 (pandas) loses its zeros."""
    out = ["" if _empty(c) else str(c).strip() for c in cells]
    if all(re.fullmatch(r"[-+]?\d+\.0|", v) for v in out):
        out = [v[:-2] for v in out]
    short = [f"{float(v):.12g}" if re.fullmatch(r"-?\d+\.\d{13,}", v) else v for v in out]      # 0.30000000000000004
    return short if len(set(short)) == len(set(out)) else out


def _merged(lists: List[list], rows: list) -> list:
    """One order that keeps every list's own; where they leave it open, the file's order of rows (``rows``) decides."""
    place = {v: i for i, v in reversed(list(enumerate(rows)))}
    after: Dict[Any, set] = {v: set() for vals in lists for v in vals}
    waits = dict.fromkeys(after, 0)
    for vals in lists:
        for a, b in zip(vals, vals[1:]):
            if a != b and b not in after[a]:
                after[a].add(b)
                waits[b] += 1
    ready = [(place[v], v) for v, n in waits.items() if not n]
    heapq.heapify(ready)
    out = []
    while ready:
        v = heapq.heappop(ready)[1]
        out.append(v)
        for b in after[v]:
            waits[b] -= 1
            if not waits[b]:
                heapq.heappush(ready, (place[b], b))
    return out if len(out) == len(after) else sorted(after, key=place.__getitem__)      # the lists disagree


def _describe(name: str, xs: list, ys: list, kind: str) -> str:
    pts = [(y, x) for x, y in zip(xs, ys) if y is not None]
    vals = [p[0] for p in pts]
    lo, hi = min(vals), max(vals)
    blank = len(ys) - len(vals)
    tail = f", {blank} blank" if blank else ""
    if lo == hi and len(vals) > 2:
        return (f"{name}: {len(vals):,} values, ALL {fmt(lo)}{tail} — a flat column is often the wrong column: check it "
                "against the original file's header")
    at = {v: x for v, x in reversed(pts)}
    return (f"{name}: {len(vals):,} values{tail}, min {fmt(lo)}, average {fmt(sum(vals) / len(vals))}, max {fmt(hi)} at "
            f"{_show_x(at[hi], kind)}")


def _encode(x: Any, kind: str) -> Any:
    return x.isoformat(sep=" ") if kind in ("time", "clock") else x


def _lines(out: dict, typ: str, series: list, kind: str, notes: list, xcol: str, rows: list) -> Optional[list]:
    out["kind"] = kind
    cats = None
    if kind == "category":
        cats = _in_time_order(_merged([a for _, a, _, _ in series], rows))
        if len(cats) > MAX_CATEGORIES:
            raise ChartError(f"the x column '{xcol}' holds {len(cats)} or more different labels, not numbers or times (limit "
                             f"{MAX_CATEGORIES}), for example {cats[0][:40]!r}. Write times as 2026-12-15 01:30:00.")
        out["categories"] = cats
    out["series"] = []
    for n, a, b, _ in series:
        if cats is not None:
            a = [cats.index(x) for x in a]
        if typ != "scatter":
            order = sorted(range(len(a)), key=a.__getitem__)
            a, b = [a[i] for i in order], [b[i] for i in order]
            twice = len(a) - len(set(a))
            if twice > max(2, len(a) // 50):
                notes.append(f"'{n}' has {twice:,} rows that repeat an x value, so the line jumps up and down between them: "
                             "use 'group' if they are different things, or aggregate them")
            full = [i for i, y in enumerate(b) if y is not None]
            alone = sum((i == 0 or b[i - 1] is None) and (i + 1 == len(b) or b[i + 1] is None) for i in full)
            if len(full) > 2 and alone > len(full) / 2:           # two sources joined on time: blanks between all values
                a, b = [a[i] for i in full], [b[i] for i in full]
                notes.append(f"'{n}' has a blank between most of its values: the line runs across the blanks")
            a, b = _thin(a, b, _LINE_POINTS)
        elif len(a) > _SCATTER_POINTS:
            step = math.ceil(len(a) / _SCATTER_POINTS)
            notes.append(f"'{n}': every {step}th of {len(a):,} points is drawn")
            a, b = a[::step], b[::step]
        out["series"].append({"name": n, "x": [_encode(x, kind) for x in a], "y": b})
    return cats


def _bars(out: dict, typ: str, series: list, kind: str, notes: list, xcol: str, rows: list) -> list:
    """The bars; returns what stands at each place, for the marks."""
    if kind == "number":
        series = [(n, w, b, w) for n, _, b, w in series]          # names, not amounts: years, versions, ports
    places = (sorted({x for _, a, _, _ in series for x in a}) if kind in ("time", "clock")
              else _in_time_order(_merged([a for _, a, _, _ in series], rows)))
    if kind == "number" and all(re.fullmatch(r"[-+]?\d+", p) for p in places):
        places.sort(key=int)                                      # years and hours; versions (3.9, 3.10) keep the file's order
    if len(places) > MAX_CATEGORIES:
        raise ChartError(f"{len(places)} bars is too many (limit {MAX_CATEGORIES}): use a line chart, or aggregate first.")
    out["kind"] = "category"
    out["categories"] = _bar_times(places, kind) if kind in ("time", "clock") else list(places)
    _say_gaps(places, kind, notes)
    out["series"] = []
    for n, a, b, _ in series:
        if len(set(a)) != len(a):
            twice = next(x for x in a if a.count(x) > 1)
            raise ChartError(f"'{n}' has more than one value for {_show_x(twice, kind if kind != 'number' else 'category')!r} "
                             f"in '{xcol}': aggregate them first, or split them with 'group'.")
        at = dict(zip(a, b))
        vals = [at.get(c) for c in places]
        if typ == "stacked_bar" and any(v is not None and v < 0 for v in vals):
            raise ChartError(f"'{n}' has negative values, which cannot be stacked: use type 'bar'.")
        out["series"].append({"name": n, "y": vals})
    if typ == "stacked_bar" and len(series) < 2:
        out["type"] = "bar"
        notes.append("one series has nothing to stack: drawn as plain bars")
    return places


def _say_gaps(places: list, kind: str, notes: list) -> None:
    """Bars stand side by side: the 3rd beside the 20th looks like the next day. Said to the model, which can say it."""
    if kind == "number" and all(re.fullmatch(r"(?:19|20)\d\d", p) for p in places):
        at = [int(p) for p in places]
    elif kind in ("time", "clock"):
        at = [(p - _CLOCK_DAY).total_seconds() for p in places]
    else:
        return
    steps = [b - a for a, b in zip(at, at[1:])]
    if len(steps) < 2:
        return
    usual = sorted(steps)[(len(steps) - 1) // 2]
    wide = [i for i, d in enumerate(steps) if d > usual * 1.6
            and not (kind == "time" and usual == 86_400 and d == 3 * 86_400 and places[i].weekday() == 4)]      # a weekend
    if wide:
        i = max(wide, key=steps.__getitem__)
        a, b = (places[i], places[i + 1]) if kind == "number" else (_show_x(places[i], kind), _show_x(places[i + 1], kind))
        more = f", and {len(wide) - 1} more such gap(s)" if len(wide) > 1 else ""
        notes.append(f"the file has nothing between {a} and {b}{more}, but the bars stand side by side: say so in the "
                     "caption, or add the missing rows")


def _say_flat(series: list, notes: list) -> None:
    """A series a hundred times smaller than another is a line along zero: nothing of it can be read."""
    top = {n: max((abs(v) for v in b if v is not None), default=0) for n, _, b, _ in series}
    most = max(top, key=top.__getitem__)
    flat = [n for n, v in top.items() if 0 < v < top[most] / 100]
    if flat:
        notes.append(f"{', '.join(repr(n) for n in flat[:4])} cannot be read beside {most!r} (at most {fmt(max(top[n] for n in flat))} "
                     f"against {fmt(top[most])}): it is drawn as a flat line at zero. Give it a chart of its own")


def _bar_times(times: list, kind: str) -> list:
    """The shortest form that names every bar and hides nothing: a year or a second is left out only when all agree."""
    one_day = kind == "clock" or len({t.date() for t in times}) == 1
    one_year = len({t.year for t in times}) == 1
    whole_days = all(not (t.hour or t.minute or t.second or t.microsecond) for t in times)
    if whole_days and kind != "clock":
        if len(times) > 1 and all(t.day == 1 for t in times):
            form = "%b" if one_year and len(times) > 6 else "%b %Y"
        else:
            form = "%d %b" if one_year and len(times) > 1 else "%d %b %Y"
    else:
        clock = "%H:%M" if all(not (t.second or t.microsecond) for t in times) else "%H:%M:%S"
        form = clock if one_day and (kind == "clock" or len(times) > 1) else f"%d %b {clock}" if one_year else f"%d %b %Y {clock}"
    out = [t.strftime(form) for t in times]
    return out if len(set(out)) == len(out) else [t.isoformat(sep=" ") for t in times]


def _pie(out: dict, series: list, notes: list) -> None:
    if len(series) != 1:
        raise ChartError("a pie chart shows ONE y column: pick one, or use stacked bars.")
    name, _, b, w = series[0]
    parts = [(x, y) for x, y in zip(w, b) if y is not None]
    if any(y < 0 for _, y in parts):
        raise ChartError("a pie chart cannot show negative values: use bars.")
    if len({x for x, _ in parts}) != len(parts):
        raise ChartError("a pie label appears twice: add the values up first.")
    parts = sorted((p for p in parts if p[1] > 0), key=lambda p: -p[1])
    if len(parts) < 2:
        raise ChartError("a pie chart needs at least two parts above zero.")
    if len(parts) > MAX_SLICES:
        rest = parts[MAX_SLICES - 1:]
        parts = parts[:MAX_SLICES - 1] + [(f"Other ({len(rest)})", sum(p[1] for p in rest))]
        notes.append(f"the {len(rest)} smallest parts are drawn as 'Other'")
    out["kind"] = "category"
    out["categories"] = [p[0] for p in parts]
    out["series"] = [{"name": name, "y": [p[1] for p in parts]}]


def _marks(raw: Any, kind: str, shown: list, places: Optional[list], axis: str,
           read: Optional[Callable[[Any], Any]] = None) -> list:
    """[{at, label}]; on a label axis (``places``) `at` is the position. Refused when it would land elsewhere or outside."""
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    what = "limits" if axis == "y" else "marks"
    if len(raw) > MAX_MARKS:
        raise ChartError(f"{len(raw)} {what} is too many for one chart (limit {MAX_MARKS}).")
    out = []
    for m in raw:
        if isinstance(m, dict):
            val = next((m[k] for k in (axis, "value", "at", "x", "y") if m.get(k) not in (None, "")), None)
            label = str(m.get("label") or m.get("text") or "").strip()
        else:
            val, label = m, ""
        if val is None:
            raise ChartError(f"each entry of '{what}' needs '{axis}' (where) and 'label' (the text).")
        val = read(val) if read else val
        if places is not None:
            if kind in ("time", "clock"):
                v = _x_point(val, kind, shown, what)
                hit = [i for i, p in enumerate(places) if p == v]
            else:
                hit = [i for i, p in enumerate(places) if p == str(val).strip()] or [
                    i for i, p in enumerate(places) if to_number(p) is not None and to_number(p) == to_number(val)]
            if len(hit) != 1:
                raise ChartError(f"marks: {val!r} is not one of the labels on the x axis.")
            at: Any = hit[0]
        else:
            at = _x_point(val, kind, shown, what)
            if axis == "x" and not min(shown) <= at <= max(shown):
                raise ChartError(f"marks: {val!r} is outside the chart, which runs from {_show_x(min(shown), kind)} to "
                                 f"{_show_x(max(shown), kind)}.")
            at = _encode(at, kind)
        out.append({"at": at, "label": label[:60]})
    return out
