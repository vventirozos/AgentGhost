"""§4XZ — the `chart` tool: ONE chart from a data file, shown inside the reply.

The numbers come from a file in the workspace, exactly as for a PDF report's charts (`report_charts.build_chart`: the
same description, the same checks, the same "what it shows" lines back to the model). Two files are written beside
each other:

    NAME.chart.json   the chart, ready to draw (the dashboard draws it itself: interface/static/dash/chart.js)
    NAME.chart.png    the same chart as a picture, drawn in the sandbox (every other client shows this)

The reply carries one markdown line that names the picture. A client that can draw reads the json beside it; a client
that cannot shows the picture; so the model writes the same line whoever is asking.
"""
from __future__ import annotations

import asyncio
import json
import re
import secrets
from pathlib import Path
from typing import Any, Optional

from ..utils.logging import Icons, pretty_log

#: the fields of `build_chart`'s answer a drawing client needs (`facts` are for the model only)
_DRAWN = ("type", "kind", "categories", "series", "marks", "limits", "title", "caption", "x_label", "y_label", "source",
          "notes")
MAX_CHART_JSON_BYTES = 4 * 1024 * 1024


def _refusal(why: str):
    from .outcome import ToolOutcome
    # the reason names columns and cells of the file: one plain line, as everything else from the file
    return ToolOutcome.rejected(f"SYSTEM ERROR: no chart was drawn:\n{_plain(why, 700)}\nFix this and call chart again.",
                                world_changed=False, reason_code="chart_refused")


def chart_file_stem(title: str, data: str) -> str:
    """`chart_sales_by_region_3fa9c1`: readable, safe as a file name and in a link, and new at every call (an earlier
    reply keeps the chart it was written with). Always `chart_` first: a name that starts `gen_` reads as a generated
    image elsewhere (agent `_foreign_image_note`)."""
    slug = next((s for s in (re.sub(r"[^a-z0-9]+", "_", str(base).lower()).strip("_")[:40].strip("_")
                             for base in (title, Path(str(data)).stem)) if s), "")
    return f"chart_{slug}_{secrets.token_hex(3)}" if slug else f"chart_{secrets.token_hex(3)}"


def _plain(text: Any, cap: int = 300) -> str:
    """Text that came from the data file, the call or the sandbox, as ONE line that cannot pose as a status line or as
    markdown the model was told to copy: column names, labels and group values are whatever the file holds."""
    s = re.sub(r"[\x00-\x1f\x7f\u2028\u2029]+", " ", str(text))
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"<(?=[A-Za-z/!?])", "< ", s.replace("![", "! [").replace("](", "] ("))     # no image, link or tag
    return s if len(s) <= cap else s[:cap - 1] + "…"


def chart_payload(c: dict) -> bytes:
    """The chart file's bytes. Raises ValueError when it would be too large to hand to a page."""
    raw = json.dumps({"v": 1, **{k: c[k] for k in _DRAWN if k in c}}, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode()
    if len(raw) > MAX_CHART_JSON_BYTES:
        raise ValueError(f"the chart holds too many points ({len(raw) // 1024} KB): aggregate the data first")
    return raw


async def tool_chart(sandbox_dir: Path = None, sandbox_manager: Any = None, **kwargs) -> Any:
    """Returns ``"SUCCESS: …"`` with the line for the reply and what the chart shows, or a refusal that says what to
    change (nothing is written then)."""
    from . import report_layout as _layout
    from .file_system import project_download_prefix
    from .report_charts import MAX_DATA_BYTES, ChartError, build_chart, parse_spec
    from ..utils.host_paths import write_into_sandbox

    # the whole description passed as one object (or its JSON) instead of one parameter each
    spec: dict = {k: v for k, v in kwargs.items() if v not in (None, "", [], {})}
    for key in ("chart", "spec", "charts"):
        whole = spec.get(key)
        if isinstance(whole, list) and len(whole) == 1:          # the report's own shape: a list of one
            whole = whole[0]
        if key != "chart" and not isinstance(whole, (dict, str, type(None))):
            return _refusal(f"'{key}' must be ONE chart description (an object); pass type, data, x and y as parameters.")
        if isinstance(whole, str) and whole.strip().startswith("{"):
            try:
                whole = json.loads(whole)
            except ValueError:
                return _refusal(f"'{key}' is not valid JSON; pass type, data, x and y as parameters instead.")
        if isinstance(whole, dict):          # what it names wins; a parameter passed beside it still counts
            spec = {**{k: v for k, v in spec.items() if k != key}, **whole}
            break
    if sandbox_dir is None:
        return _refusal("there is no workspace to read the data file from")
    # §5AT M4: a probe writes nothing of the owner's (the one rule of every file writer)
    from .file_system import probe_write_refusal
    _wall = probe_write_refusal(sandbox_dir)
    if _wall:
        from .outcome import ToolOutcome
        return ToolOutcome.rejected(_wall, world_changed=False, reason_code="not_owner_write")
    reader = _layout._Builder(Path(sandbox_dir), None)       # the one way a tool reads a workspace file by name
    try:
        c = await asyncio.to_thread(build_chart, spec, lambda p: reader._read(p, MAX_DATA_BYTES))
        payload = chart_payload(c)
        data_name = parse_spec(spec)["data"]
    except (ChartError, ValueError) as e:
        return _refusal(str(e))
    except Exception as e:  # noqa: BLE001
        return _refusal(f"the data could not be read as a chart ({type(e).__name__}: {str(e)[:200]})")

    stem = chart_file_stem(c.get("title", ""), data_name)
    png: Optional[bytes] = None
    why_no_picture = "no sandbox"
    if sandbox_manager is not None:
        try:
            png = await asyncio.to_thread(_layout.draw_png_in_sandbox,
                                          {k: v for k, v in c.items() if k not in ("facts", "notes")},
                                          sandbox_manager)
        except Exception as e:  # noqa: BLE001 — the chart file alone still serves a client that draws
            why_no_picture = _plain(e, 200)
            pretty_log("Chart", f"no picture, the chart file only: {why_no_picture}", level="WARNING", icon=Icons.CHART)
    try:
        await asyncio.to_thread(write_into_sandbox, sandbox_dir, Path(sandbox_dir) / f"{stem}.chart.json", payload)
        if png:
            await asyncio.to_thread(write_into_sandbox, sandbox_dir, Path(sandbox_dir) / f"{stem}.chart.png", png)
    except Exception as e:  # noqa: BLE001 — one of the two files may be there
        from .outcome import ToolOutcome
        return ToolOutcome.failed(f"SYSTEM ERROR: the chart could not be saved: {type(e).__name__}: {_plain(e, 200)}",
                                  world_changed=True, reason_code="chart_not_saved")

    rel = f"{project_download_prefix(Path(sandbox_dir))}{stem}.chart"
    label = re.sub(r"[\[\]\\]+", " ", _plain(c.get("title"), 120)).strip() or f"{c['type'].replace('_', ' ')} chart"
    line = f"![{label}](/api/download/{rel}.png)" if png else f"[Chart: {label}](/api/download/{rel}.json)"
    text = ("the chart is drawn. DO NOT REPEAT THIS CALL and do not also draw it with a script. Put this exact "
            f"markdown on its own line of your reply, where the chart belongs:\n\n{line}\n\n"
            "WHAT IT SHOWS (read from the file — compare with what you know; if a range is wrong, fix the column names "
            "or the data file and call chart again):\n- " + "\n- ".join(_plain(f, 900) for f in c["facts"]))
    if c["notes"]:
        text += "\n\nNOTES:\n- " + "\n- ".join(_plain(n) for n in c["notes"])
    pretty_log("Chart", f"{stem}: {c['type']}, {len(c['series'])} series" + ("" if png else ", no picture"),
               icon=Icons.CHART)
    if png:
        return "SUCCESS: " + text
    # declared, as an incomplete report is (§4LZ B4): the owner must not be told a chart is there that they cannot see
    from .outcome import ToolOutcome
    return ToolOutcome.partial(
        "PARTIAL: only the dashboard can show this chart — the picture for the other clients could not be drawn"
        f"{': ' + why_no_picture if why_no_picture else ''}. Say so in your reply. Otherwise " + text,
        reason_code="chart_no_picture")
