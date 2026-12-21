"""§4XS: charts, pictures, summary and contents in report_pdf (report_charts.py, report_layout.py, report_runner.py)."""
import ast
import asyncio
import inspect
import io
import json
import re
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest
from PIL import Image

from ghost_agent.tools import report_charts as RC
from ghost_agent.tools import report_layout as RL
from ghost_agent.tools import report_pdf as RP

LAG = "time,lag,host\n" + "".join(f"2026-03-02 01:{m:02d}:00,{v},{h}\n" for m, v in ((0, 0), (1, 5), (2, 40), (3, 2))
                                  for h in ("a1", "b1"))


def chart(text, name="d.csv", **spec):
    spec = {"type": "line", "data": name, "x": "time", "y": ["lag"], **spec}
    return RC.build_chart(spec, lambda p: text.encode() if isinstance(text, str) else text)


def refuses(text, words, name="d.csv", **spec):
    with pytest.raises(RC.ChartError) as e:
        chart(text, name, **spec)
    for w in words:
        assert w in str(e.value), str(e.value)


# ------------------------------------------------------------------ the data file

def test_a_row_with_another_number_of_cells_is_refused():
    """The live fault: values one column to the left of their names."""
    refuses("time,lag,util\n2026-01-01 01:00,1,2\n2026-01-01 01:01,1,2,3\n", ["row 3", "4 cells", "3 columns"])
    refuses("time,lag,util\n2026-01-01 01:00,1\n", ["row 2", "2 cells"])


def test_numbers_typed_into_the_call_are_refused():
    for data in ([1, 2], {"a": 1}):
        with pytest.raises(RC.ChartError, match="NAME OF A FILE"):
            RC.parse_spec({"type": "line", "data": data, "x": "a", "y": "b"})


def test_an_unknown_column_names_the_real_ones():
    refuses(LAG, ["'delay'", "time, lag, host"], y=["delay"])
    refuses(LAG, ["x column 'when'"], x="when")
    refuses(LAG, ["group column 'server'"], group="server")
    assert chart(LAG, y=["LAG"], group="Host")["series"][0]["name"] == "a1"         # another case is not another column


def test_a_file_without_a_header_or_with_a_doubled_name_is_refused():
    refuses("2026-01-01 01:00,4\n2026-01-01 01:01,5\n", ["no header"])
    refuses("time,lag,lag\n1,2,3\n", ["same name", "'lag'"])
    refuses("time,lag\n", ["no rows"])
    refuses("  \n", ["empty"])


def test_a_space_aligned_log_is_refused_with_the_way_out():
    refuses("Device   r/s   util\nnvme0   5.0   1.0\n", ["space-aligned", ".csv"])


@pytest.mark.parametrize("sep", [",", "\t", ";", "|"])
def test_separators(sep):
    c = chart(LAG.replace(",", sep), group="host")
    assert [s["name"] for s in c["series"]] == ["a1", "b1"] and c["series"][0]["y"] == [0, 5, 40, 2]


@pytest.mark.parametrize("name,text", [
    ("d.json", '[{"time": 1, "lag": 2}, {"time": 2, "lag": null}, {"time": 3, "lag": 9}]'),
    ("d.json", '{"time": [1, 2, 3], "lag": [2, null, 9]}'),
    ("d.json", '{"meta": {"a": 1}, "rows": [{"time": 1, "lag": 2}, {"time": 2, "lag": null}, {"time": 3, "lag": 9}]}'),
    ("d.jsonl", '{"time": 1, "lag": 2}\n{"time": 2, "lag": null}\n\n{"time": 3, "lag": 9}\n')])
def test_json_shapes(name, text):
    c = chart(text, name)
    assert c["series"][0] == {"name": "lag", "x": [1, 2, 3], "y": [2, None, 9]}
    assert "1 blank" in c["facts"][0]


def test_bad_json_is_refused():
    refuses('{"time": [1, 2], "lag": [1]}', ["different lengths"], "d.json")
    refuses('[1, 2]', ["list of rows"], "d.json")
    refuses('{"time": ', ["not valid JSON"], "d.json")


def test_a_column_that_is_not_numbers_is_refused_with_the_cell():
    refuses("time,lag\n1,4\n2,OK\n", ["'lag'", "'OK'"])
    refuses("time,lag\n1,\n2,n/a\n", ["is empty"])


@pytest.mark.parametrize("cell,value", [("1,234.5", 1234.5), ("12%", 12), ("-3", -3), ("1e3", 1000), (".5", .5), ("1,5", None),
                                        ("inf", None), ("nan", None), ("3 ms", None), (True, None), ("", None)])
def test_to_number(cell, value):
    assert RC.to_number(cell) == value


def test_a_flat_column_is_flagged_and_a_range_is_reported():
    """The live fault again: `util 0.0` on every row was the wrong column."""
    flat = chart("time,lag\n1,0\n2,0\n3,0\n")["facts"][0]
    assert "ALL 0" in flat and "wrong column" in flat
    fact = chart(LAG, group="host")["facts"][0]
    assert fact == "a1: 4 values, min 0, average 11.75, max 40 at 2026-03-02 01:02:00"


def test_the_source_names_file_column_and_group():
    assert chart(LAG, name="out/d.csv", group="host")["source"] == "d.csv (lag by host)"
    assert chart(LAG, source="status log.")["source"] == "status log (d.csv, lag)"


# ------------------------------------------------------------------ axes

def test_time_axis_is_sorted_and_the_zone_word_is_read():
    c = chart("time,lag\n2026-03-02 01:02:00 EET,3\n2026-03-02 01:00:00 EET,1\n")
    assert c["kind"] == "time" and c["series"][0]["x"] == ["2026-03-02 01:00:00", "2026-03-02 01:02:00"]
    assert c["series"][0]["y"] == [1, 3]
    refuses("time,lag\n2026-03-02 01:02:00 EET,3\n2026-03-02 01:00:00Z,1\n", ["mixes time zones"])


def test_one_odd_cell_never_turns_a_time_axis_into_labels():
    refuses(LAG + "soon,4,a1\n", ["'soon'", "times"])


def test_clock_times():
    c = chart("time,lag\n01:00,3\n01:05,4\n", x_range=["00:30", "01:02"])
    assert c["kind"] == "clock" and c["series"][0]["y"] == [3]
    refuses("time,lag\n23:58,3\n23:59,3\n00:01,4\n", ["midnight"])
    refuses("time,lag\n23:58,3\n2026-01-01 00:01,4\n", ["mixes full dates"])


def test_unix_timestamps_are_refused():
    refuses("time,lag\n1767225600,3\n1767225660,4\n", ["Unix"])
    assert chart("n,lag\n1767225600,3\n1767225660,4\n", x="n")["kind"] == "number"


def test_x_range_takes_a_bare_clock_time_on_the_datas_day():
    c = chart(LAG, group="host", x_range=["01:01", "01:02"], marks=[{"x": "01:02", "label": "peak"}])
    assert c["series"][0]["y"] == [5, 40]
    assert c["marks"] == [{"at": "2026-03-02 01:02:00", "label": "peak"}]
    assert any("keeps 4 of 8" in n for n in c["notes"])
    refuses(LAG, ["no row", "2026-03-02 01:00", "01:03:00"], x_range=["05:00", "06:00"])
    refuses(LAG, ["low to high"], x_range=["01:02", "01:01"])


def test_many_labels_are_not_drawn_as_a_line():
    refuses("time,lag\n" + "".join(f"w{i},1\n" for i in range(RC.MAX_CATEGORIES + 1)), ["different labels"])


def test_repeated_x_values_are_pointed_out():
    assert any("group" in n for n in chart(LAG)["notes"])
    assert not chart(LAG, group="host")["notes"]


def test_thinning_keeps_every_peak_and_gap():
    ys = [1.0] * 50_000
    ys[33_333], ys[12_345], ys[40_000] = 99.0, -99.0, None
    xs, out = RC._thin(list(range(50_000)), ys, RC._LINE_POINTS)
    assert len(xs) <= RC._LINE_POINTS * 1.6 and xs == sorted(xs) and (xs[0], xs[-1]) == (0, 49_999)
    assert 99.0 in out and -99.0 in out and None in out
    assert xs[out.index(99.0)] == 33_333


# ------------------------------------------------------------------ kinds of chart

BAR = "name,a,b\n" + "x,1,2\ny,3,4\nz,5,6\n"


def test_bars_and_stacks():
    c = chart(BAR, type="column chart", x="name", y=["a", "b"])
    assert c["type"] == "bar" and c["categories"] == ["x", "y", "z"] and c["series"][1] == {"name": "b", "y": [2, 4, 6]}
    assert chart(BAR, type="stacked", x="name", y=["a", "b"])["type"] == "stacked_bar"
    assert chart(BAR, type="stacked", x="name", y="a")["type"] == "bar"
    refuses("name,a,b\nx,1,-2\n", ["negative"], type="stacked_bar", x="name", y=["a", "b"])
    refuses("name,a\nx,1\nx,2\n", ["more than one value", "'x'"], type="bar", x="name", y="a")
    refuses("name,a\n" + "".join(f"w{i},1\n" for i in range(61)), ["61 bars"], type="bar", x="name", y="a")


def test_bar_times_become_short_labels_and_can_be_marked():
    c = chart("time,lag\n2026-03-02 01:05,3\n2026-03-02 01:00,4\n", type="bar", marks=[{"x": "01:05", "label": "m"}])
    assert c["categories"] == ["01:00", "01:05"] and c["series"][0]["y"] == [4, 3] and c["marks"][0]["at"] == 1


def test_pie():
    rows = "name,a\n" + "".join(f"p{i},{i}\n" for i in range(0, 11))
    c = chart(rows, type="pie", x="name", y="a")
    assert len(c["categories"]) == RC.MAX_SLICES and c["categories"][-1] == "Other (4)" and c["categories"][0] == "p10"
    assert sum(c["series"][0]["y"]) == 55
    refuses("name,a\nx,1\ny,-1\n", ["negative"], type="pie", x="name", y="a")
    refuses(BAR, ["ONE y column"], type="pie", x="name", y=["a", "b"])


def test_series_caps_follow_the_palette():
    wide = "t," + ",".join(f"c{i}" for i in range(9)) + "\n" + "1," + ",".join("1" for _ in range(9)) + "\n"
    refuses(wide, ["9 series", "limit 8"], x="t", y=[f"c{i}" for i in range(9)])
    refuses(wide, ["4 series", "limit 3"], type="scatter", x="t", y=["c0", "c1", "c2", "c3"])
    long = "t,v,g\n" + "".join(f"1,2,g{i}\n" for i in range(9))
    refuses(long, ["9 series"], x="t", y="v", group="g")
    src = (Path(RC.__file__).parent / "report_runner.py").read_text()
    pal = next(n.value for n in ast.parse(src).body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "SERIES")
    assert len(pal.elts) == RC.MAX_SERIES


def test_unknown_type_and_unknown_option():
    refuses(LAG, ["radar", "image"], type="radar")
    assert any("y2" in n for n in chart(LAG, group="host", y2="x")["notes"])
    assert chart(LAG, group="host", limits=[{"y": 30, "label": "max"}, 5])["limits"] == [
        {"at": 30.0, "label": "max"}, {"at": 5.0, "label": ""}]


# ------------------------------------------------------------------ the page

def png(size=(40, 20), mode="RGB", fmt="PNG", **kw):
    b = io.BytesIO()
    Image.new(mode, size, 120 if mode == "L" else None).save(b, fmt, **kw)
    return b.getvalue()


def page(tmp_path, sections, **kw):
    return RL.compose("T", "", "", kw.pop("summary", ""), sections, tmp_path, RP._md_to_html, **kw)


def test_figures_are_numbered_in_page_order(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    (tmp_path / "p.png").write_bytes(png())
    spec = {"type": "line", "data": "d.csv", "x": "time", "y": ["lag"], "group": "host"}
    r = page(tmp_path, [
        {"heading": "A", "body": f"```chart\n{json.dumps(spec)}\n```\n\ntext\n\n![in text](p.png)"},
        {"heading": "B", "body": "x", "images": [{"path": "/workspace/p.png", "caption": "after"}], "charts": [spec]}])
    caps = re.findall(r"<figcaption>(.*?)</figcaption>", r.html)
    assert [re.search(r"Figure \d", c).group() for c in caps] == ["Figure 1", "Figure 2", "Figure 3", "Figure 4"]
    assert "d.csv (lag by host)" in caps[0] and "in text." in caps[1] and "after." in caps[2]
    assert r.figures == 4 and len(r.charts) == 2 and len(r.pictures) == 1 and not r.missing      # one file, one copy
    assert [f.split(":")[0] for f in r.facts] == ["Figure 1", "Figure 2", "Figure 3", "Figure 4"]


def test_a_chart_block_inside_another_fence_is_code(tmp_path):
    r = page(tmp_path, [{"heading": "A", "body": "````md\n```chart\n{}\n```\n````"}])
    assert not r.charts and "```chart" in r.html


def test_all_chart_problems_come_at_once(tmp_path):
    with pytest.raises(RC.ChartError) as e:
        page(tmp_path, [{"heading": "A", "body": "", "charts": [
            {"type": "line", "data": "no.csv", "x": "a", "y": "b", "title": "One"},
            {"type": "line", "data": "/tmp/x.csv", "x": "a", "y": "b", "title": "Two"}]}])
    assert "'One'" in str(e.value) and "'Two'" in str(e.value) and "/tmp are not in the workspace" in str(e.value)


@pytest.mark.parametrize("src,why", [("https://example.com/a.png", "web address"), ("//example.com/a.png", "web address"),
                                     ("file:///etc/hosts", "not a file path"), ("data:image/png;base64,AA", "not a file path"),
                                     ("nope.png", "not in the workspace"), ("../../etc/hosts", "not in the workspace"),
                                     ("bad.png", "cannot be read as a picture")])
def test_a_picture_that_cannot_be_shown_is_named(tmp_path, src, why):
    (tmp_path / "bad.png").write_text("not a picture")
    r = page(tmp_path, [{"heading": "A", "body": f"a\n\n![x]({src})\n\nb <img src='{src}'> c"}])
    assert len(r.missing) == 2 and all(why in m for m in r.missing) and "Picture missing" in r.html
    assert not r.pictures and src not in re.findall(r"src=[\"']([^\"']*)", r.html)


def test_a_link_out_of_the_workspace_is_not_followed(tmp_path):
    box, out = tmp_path / "box", tmp_path / "secret.png"
    box.mkdir()
    out.write_bytes(png())
    (box / "in.png").symlink_to(out)
    assert page(box, [{"heading": "", "body": "![x](in.png)"}]).missing


def test_download_links_and_files_beside_the_document(tmp_path):
    (tmp_path / "res").mkdir()
    (tmp_path / "res" / "a b.png").write_bytes(png())
    (tmp_path / "res" / "r.md").write_text("# R\n\n![x](a%20b.png)")
    assert not page(tmp_path, [{"heading": "", "body": "![x](/api/download/res/a%20b.png)"}]).missing
    secs, missing = RP._sections_from_files(tmp_path, ["res/r.md"])
    assert not missing and not page(tmp_path, secs).missing


def test_pictures_are_shrunk_and_lose_their_camera_data():
    exif = Image.Exif()
    exif[0x010F] = "SecretCam"
    exif[0x0112] = 6                                                # taken sideways
    mime, data = RL.shrink_picture(png((4000, 1000), fmt="JPEG", exif=exif), "a.jpg")
    im = Image.open(io.BytesIO(data))
    assert mime == "image/jpeg" and im.size == (550, 2200) and b"SecretCam" not in data
    assert RL.shrink_picture(png(mode="RGBA"), "a.png")[0] == "image/png"
    with pytest.raises(ValueError):
        RL.shrink_picture(b"hello", "a.svg")


def test_nothing_in_a_body_can_run_restyle_or_load(tmp_path):
    body = ("<script>bad()</script><style>p{display:none}</style><iframe src='file:///etc/hosts'></iframe>"
            "<link rel=stylesheet href='http://x/y'><base href='http://x/'>\n\nkept `<script>`")
    r = page(tmp_path, [{"heading": "A", "body": body}])
    inner = r.html.split("</head>")[1]
    assert not re.search(r"<(?:script|style|iframe|link|base)\b", inner) and "&lt;script&gt;bad()&lt;/script&gt;" in inner
    assert "kept <code>&lt;script&gt;</code>" in inner


def test_headings_markers_and_tables(tmp_path):
    r = page(tmp_path, [{"heading": "Disk use", "body":
                         "## Disk use\nBusy [src: \"util 100 all day\"] today.\n\n# Deeper\n\n"
                         "| Host | Rate | Note |\n|---|---|---|\n| a1 | 2,002 | 1 of 2 |\n| b1 | 15.5 MB/s | ok |\n"}])
    assert r.html.count("Disk use") == 1 and "<h3>Deeper</h3>" in r.html and "[src:" not in r.html
    assert '<th class="n">Rate</th>' in r.html and '<td class="n">15.5 MB/s</td>' in r.html
    assert "<th>Host</th>" in r.html and "<td>1 of 2</td>" in r.html and 'class="short"' in r.html


def test_summary_date_and_contents(tmp_path):
    day = datetime(2026, 3, 2)
    short = page(tmp_path, [{"heading": "A", "body": "x"}], summary="It was **full**.", today=day)
    assert "Summary</div><p>It was <strong>full</strong>.</p>" in short.html and "2 March 2026" in short.html
    assert not short.toc and "Contents" not in short.html
    many = [{"heading": f"H{i}", "body": "word " * 300} for i in range(6)]
    assert page(tmp_path, many).toc and page(tmp_path, [{"heading": "A", "body": "x"}], toc=True).toc
    assert not page(tmp_path, many, toc=False).toc and not page(tmp_path, many[:5]).toc


# ------------------------------------------------------------------ printing

class Box:
    """A sandbox whose `execute` behaves like the runner: prints the html it was handed with the basic engine."""

    def __init__(self, root, pages=1, say=None, pdf=None):
        self.host_workspace, self.calls, self.pages, self.say, self.pdf = root, [], pages, say, pdf

    def execute(self, cmd, timeout=600, quiet=False):
        job = Path(self.host_workspace) / cmd.split("/workspace/")[-1]
        self.calls.append((cmd, timeout, json.loads((job / "job.json").read_text()), (job / "draw.py").read_text()))
        doc = pymupdf.open()
        for _ in range(self.pages):
            doc.new_page()
        (job / "out.pdf").write_bytes(self.pdf if self.pdf is not None else doc.tobytes())
        return self.say or '[REPORT_OK] {"failed": []}', 0


def make(tmp_path, box, **kw):
    kw.setdefault("sections", [{"heading": "A", "body": "x"}])
    kw.setdefault("filename", "r.pdf")
    return asyncio.run(RP.tool_generate_pdf(title="T", sandbox_dir=tmp_path, sandbox_manager=box, **kw))


SPEC = {"type": "line", "data": "d.csv", "x": "time", "y": ["lag"], "group": "host"}


def test_the_sandbox_prints_and_the_model_is_told_the_ranges(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    (tmp_path / "p.png").write_bytes(png())
    box = Box(tmp_path, pages=3)
    r = make(tmp_path, box, sections=[{"heading": "A", "body": "![x](p.png)", "charts": [SPEC]}], author="Elena")
    assert r.startswith("SUCCESS") and "3 page(s)" in r and "a1: 4 values, min 0, average 11.75, max 40" in r
    cmd, timeout, job, runner = box.calls[0]
    assert "{{PIC:" not in job["html"] and "data:image/png;base64," in job["html"]
    assert "{{CHART:%s:0}}" % job["nonce"] in job["html"] and job["charts"][0]["series"][0]["name"] == "a1"
    assert runner == RL.runner_source() and 0 < timeout <= 300 and cmd.startswith("python3 -I ")
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".ghost_report")] == []
    doc = pymupdf.open(tmp_path / "r.pdf")
    assert doc.metadata["title"] == "T" and doc.metadata["author"] == "Elena"


def test_a_project_report_prints_from_the_outer_folder(tmp_path):
    proj = tmp_path / "projects" / "abc123abc123"
    proj.mkdir(parents=True)
    box = Box(tmp_path)
    r = make(proj, box)
    assert "/api/download/projects/abc123abc123/r.pdf" in r and (proj / "r.pdf").is_file()
    assert "projects" not in box.calls[0][0]


@pytest.mark.parametrize("kw", [{"say": "[REPORT_ERR] no chromium"}, {"say": "Killed"}, {"pdf": b"junk"}])
def test_a_sandbox_that_cannot_print_falls_back_and_says_so(tmp_path, kw):
    (tmp_path / "d.csv").write_text(LAG)
    (tmp_path / "p.png").write_bytes(png())
    plain = make(tmp_path, Box(tmp_path, **kw), sections=[{"heading": "A", "body": "![x](p.png)"}])
    assert plain.startswith("SUCCESS") and "basic layout" in plain
    assert pymupdf.open(tmp_path / "r.pdf")[0].get_images()                       # the picture is really in it
    r = make(tmp_path, Box(tmp_path, **kw), sections=[{"heading": "A", "body": "x", "charts": [SPEC]}])
    assert str(r).startswith("PARTIAL") and "chart 1" in r and r.reason_code == "report_incomplete"
    assert "Chart not drawn" in pymupdf.open(tmp_path / "r.pdf")[0].get_text()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".ghost_report")] == []


def test_a_chart_the_runner_could_not_draw_makes_the_report_partial(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    r = make(tmp_path, Box(tmp_path, say='[REPORT_OK] {"failed": [{"chart": 0, "why": "boom"}]}'),
             sections=[{"heading": "A", "body": "", "charts": [SPEC]}])
    assert str(r).startswith("PARTIAL") and "chart 1 could not be drawn (boom)" in r


def test_a_missing_picture_makes_the_report_partial(tmp_path):
    r = make(tmp_path, Box(tmp_path), sections=[{"heading": "A", "body": "![x](no.png)"}])
    assert str(r).startswith("PARTIAL") and "no.png is not in the workspace" in r


def test_a_bad_chart_makes_no_pdf(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    box = Box(tmp_path)
    r = make(tmp_path, box, sections=[{"heading": "A", "body": "", "charts": [dict(SPEC, y=["nope"])]}])
    assert r.startswith("SYSTEM ERROR") and "no PDF was made" in r and "time, lag, host" in r
    assert not (tmp_path / "r.pdf").exists() and not box.calls and r.reason_code == "report_chart_refused"


def test_charts_beside_the_sections_are_not_lost(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    box = Box(tmp_path)
    make(tmp_path, box, charts=json.dumps([SPEC]))
    assert len(box.calls[0][2]["charts"]) == 1


def test_the_page_cap_cuts_and_says_so(tmp_path):
    r = make(tmp_path, Box(tmp_path, pages=RL.MAX_PAGES + 5))
    assert str(r).startswith("PARTIAL") and "TRUNCATED" in r and pymupdf.open(tmp_path / "r.pdf").page_count == RL.MAX_PAGES


def test_contents_get_page_numbers():
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page()
    doc[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(50, 100, 545, 118), "page": 2, "to": pymupdf.Point(50, 50)})
    doc[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(50, 300, 90, 318), "page": 1, "to": pymupdf.Point(50, 50)})
    pdf, n, cut = RL.finish_pdf(doc.tobytes(), RL.Report(toc=True), "T", "")
    assert (n, cut) == (3, False) and pymupdf.open(stream=pdf, filetype="pdf")[0].get_text().split() == ["3"]


def test_the_runner_shuts_scripts_and_the_network():
    src = RL.runner_source()
    tree = ast.parse(src)
    ctx = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and ast.unparse(c.func).endswith("new_context")]
    assert len(ctx) == 1
    kw = {k.arg: ast.unparse(k.value) for k in ctx[0].keywords}
    assert kw == {"java_script_enabled": "False", "offline": "True"}
    assert 'ctx.route("**/*", lambda r: r.abort())' in src


# ------------------------------------------------------------------ review r1: one test per finding

def test_r1_labels_called_none_or_na_are_names():
    c = chart("x,y\nnone,100\ngzip,40\nzstd,30\n", type="bar", x="x", y="y")
    assert c["categories"] == ["none", "gzip", "zstd"] and "max 100 at none" in c["facts"][0]
    c = chart("x,y\nNA,50\nEU,30\nAPAC,20\n", type="pie", x="x", y="y")
    assert c["categories"] == ["NA", "EU", "APAC"]
    c = chart("t,v,g\n1,5,none\n2,6,none\n1,7,b\n2,900,\n", x="t", y="v", group="g")
    assert [s["name"] for s in c["series"]] == ["none", "b"] and any("1 of 4 rows have no 'g'" in n for n in c["notes"])
    refuses("t,v,g\n1,5,\n2,6,\n", ["group column 'g' is empty"], x="t", y="v", group="g")
    assert any("1 of 3 rows have no 't'" in n for n in chart("t,v\n1,5\n,6\n3,7\n", x="t", y="v")["notes"])


def test_r1_two_sources_joined_on_time_still_draw_lines():
    rows = "t,a,b\n" + "".join(f"{i},{i if i % 2 == 0 else ''},{i if i % 2 else ''}\n" for i in range(120))
    c = chart(rows, x="t", y=["a", "b"])
    assert all(None not in s["y"] and len(s["y"]) == 60 for s in c["series"]) and any("across the blanks" in n for n in c["notes"])
    real_gap = chart("t,a\n1,1\n2,2\n3,\n4,4\n5,5\n", x="t", y="a")
    assert real_gap["series"][0]["y"] == [1, 2, None, 4, 5]


@pytest.mark.parametrize("body", ["Put it inside the <title> tag of the page.", "A std::vector<template> here.", "See <textarea> below.",
                                  "An open <script> and <style> tag.", "<svg> and <noscript>", "a <!-- open comment"])
def test_r1_an_open_tag_swallows_nothing(tmp_path, body):
    r = page(tmp_path, [{"heading": "A", "body": body}, {"heading": "B", "body": "the rest"}])
    inner = r.html.split("<body>")[1]
    assert "the rest" in inner and not re.search(r"<(?:title|template|textarea|script|style|svg|noscript)\b", inner)
    assert "&lt;" in inner


def test_r1_text_after_an_open_script_keeps_its_markup():
    from ghost_agent.tools.report_html import rebuild
    out = rebuild("<p>a <script> b <b>c</b></p><p>d <title> e</p>", lambda a: "")
    assert out == "<p>a &lt;script&gt; b <b>c</b></p><p>d &lt;title&gt; e</p>"
    assert rebuild("<details><summary>Full</summary>x</details>", lambda a: "") == "<p><b>Full</b></p>x"


def test_r1_markdown_inside_a_wrapper_is_still_markdown(tmp_path):
    table = "| a | b |\n|---|---|\n| x | 1 |"
    for body in (f"<details>\n<summary>Full</summary>\n\n{table}\n\n</details>",
                 f"<details open><summary>Full</summary>\n\n{table}\n</details>", f"<div align=\"center\">\n\n{table}\n\n</div>"):
        inner = page(tmp_path, [{"heading": "A", "body": body}]).html.split("<body>")[1]
        assert "<td" in inner and "|---" not in inner and ("<b>Full</b>" in inner or "<strong>Full</strong>" in inner or "div align" in body)
    kept = page(tmp_path, [{"heading": "A", "body": "```\n<details>\n</details>\n```"}]).html
    assert kept.count("details&gt;") == 2


def test_r1_a_fold_is_opened(tmp_path):
    r = page(tmp_path, [{"heading": "A", "body": "<details><summary>Full results</summary>\n\n| a |\n|---|\n| 7 |\n\n</details>"}])
    assert "<b>Full results</b>" in r.html and "7" in r.html and "details" not in r.html.split("<body>")[1]


def test_r1_a_tag_cannot_be_put_back_together(tmp_path):
    body = ("<div><sty<meta>le>.meta{color:red} h2{display:none}</sty<meta>le></div><ifr<meta>ame src='x'>"
            "<sc<meta>ript>x</sc<meta>ript><image src='data:image/png;base64,AA'><p onclick=\"x()\" style=\"color:red\">k</p>"
            "<a href='javascript:x()'>l</a>")
    inner = page(tmp_path, [{"heading": "A", "body": body}]).html.split("<body>")[1]
    tags = set(re.findall(r"<([a-z0-9]+)", inner))
    assert tags <= {"div", "h1", "h2", "p", "a", "br"} and "onclick" not in re.sub(r"&lt;.*?&gt;", "", inner)
    assert "javascript" not in "".join(re.findall(r"<[^>]*>", inner)) and 'style="color' not in inner


def test_r1_open_tags_are_closed_before_the_next_section(tmp_path):
    inner = page(tmp_path, [{"heading": "A", "body": "<div><b>x"}, {"heading": "B", "body": "y"}]).html
    assert inner.index("</b>") < inner.index('id="sec-1"') and inner.count("<div") == inner.count("</div>")


def test_r1_hostile_bodies_are_quick(tmp_path):
    import time
    t = time.time()
    for body in ("<svg> " * 33_000, "<table> " * 25_000, "| a |\n|---|\n| 1" + " " * 20_000 + "z |", "# a" + " " * 3_000 + "b",
                 "<!--" * 5_000):
        page(tmp_path, [{"heading": "A", "body": body}])
    assert time.time() - t < 20


def test_r1_numbers_as_text():
    from ghost_agent.tools import report_runner as RR
    assert RR._numbers([99.95, 99.99, 99.9]) == ["99.95", "99.99", "99.90"]
    assert RR._numbers([1_000_000, 1_001_500, 1_003_000], ticks=True) == ["1.0000M", "1.0015M", "1.0030M"]
    assert RR._numbers([99.88, 99.9, 99.92], ticks=True) == ["99.88", "99.90", "99.92"]
    assert RR._numbers([0, 2000, 4000]) == ["0", "2,000", "4,000"] and RR._numbers([2021, 2022], commas=False) == ["2021", "2022"]
    assert RR._numbers([0.5, 1, 57]) == ["0.5", "1.0", "57.0"] and RR._numbers([]) == [] and RR._numbers([3, 3]) == ["3", "3"]


def test_r1_long_names_stay_apart():
    from ghost_agent.tools import report_runner as RR
    a, b = RR._fit(["intfloat/multilingual-e5-large-instruct-Q4", "intfloat/multilingual-e5-large-instruct-Q8"], 24)
    assert a != b and a.startswith("intfloat") and a.endswith("Q4") and len(a) <= 24
    mid = RR._fit(["x" * 30 + "1" + "y" * 30, "x" * 30 + "2" + "y" * 30], 24)
    assert len(set(mid)) == 2 and RR._fit(["short"], 24) == ["short"]


def test_r1_bar_labels_are_the_files_own_words():
    c = chart("y,v\n2021,1\n2022,2\n", type="bar", x="y", y="v", marks=[{"x": 2022, "label": "m"}])
    assert c["categories"] == ["2021", "2022"] and c["marks"][0]["at"] == 1 and "at 2022" in c["facts"][0]
    c = chart("ver,v\n3.9,1\n3.10,2\n3.11,3\n", type="bar", x="ver", y="v")
    assert c["categories"] == ["3.9", "3.10", "3.11"]
    c = chart('[{"y": 2021.0, "v": 1}, {"y": 2022.0, "v": 2}]', "d.json", type="pie", x="y", y="v")
    assert c["categories"] == ["2022", "2021"]


def test_r1_bar_dates_never_share_a_label():
    months = "t,v\n" + "".join(f"{y}-{m:02d}-01,{m}\n" for y in (2024, 2025) for m in range(1, 13) if (y, m) <= (2025, 6))
    c = chart(months, type="bar", x="t", y="v", marks=[{"x": "2025-06-01", "label": "j"}])
    assert len(set(c["categories"])) == 18 and c["categories"][-1] == "Jun 2025" and c["marks"][0]["at"] == 17
    c = chart("t,v\n2026-03-01 10:00:05,1\n2026-03-01 10:00:10,2\n2026-03-02 10:00:00,3\n", type="bar", x="t", y="v")
    assert len(set(c["categories"])) == 3
    c = chart("t,v\n2026-03-01 10:00,1\n2026-03-02 11:00,2\n", type="bar", x="t", y="v")
    assert c["categories"] == ["01 Mar 10:00", "02 Mar 11:00"]
    hours = "t,v\n2026-03-01 11:00,1\n2026-03-01 12:00,2\n"
    assert chart(hours, type="bar", x="t", y="v", marks=["12:00"])["marks"][0]["at"] == 1
    refuses(hours, ["not one of the labels"], type="bar", x="t", y="v", marks=["2026-03-05 11:00"])


DAYS = "t,v\n" + "".join(f"2026-03-0{d} {h:02d}:00,{h}\n" for d in (1, 2, 3) for h in range(24))


def test_r1_a_bare_clock_mark_takes_the_day_that_is_shown():
    c = chart(DAYS, x="t", y="v", x_range=["2026-03-03 06:00", "2026-03-03 18:00"], marks=[{"x": "12:00", "label": "n"}])
    assert c["marks"][0]["at"] == "2026-03-03 12:00:00"
    refuses(DAYS, ["needs its date"], x="t", y="v", marks=["12:00"])
    refuses(DAYS, ["outside the chart"], x="t", y="v", marks=["2026-03-09 12:00"])
    night = "t,v\n2026-03-01 23:00,1\n2026-03-02 00:30,2\n2026-03-02 01:00,3\n"
    assert chart(night, x="t", y="v", marks=["00:15"])["marks"][0]["at"] == "2026-03-02 00:15:00"


def test_r1_am_and_pm():
    c = chart("t,v\n2026-03-02 11:00:00 AM,1\n2026-03-02 01:00:00 PM,2\n", x="t", y="v")
    assert c["series"][0]["x"] == ["2026-03-02 11:00:00", "2026-03-02 13:00:00"]
    assert RC._time_of("12:05 am")[0].hour == 0 and RC._time_of("12:05 PM")[0].hour == 12 and RC._time_of("13:05 PM") is None
    assert RC._zone_of("2026-03-02 01:00 EET") == "EET"


def test_r1_category_order_and_midnight():
    c = chart("m,v,g\nJan,1,A\nMar,3,A\nJan,1,B\nFeb,2,B\nMar,3,B\n", x="m", y="v", group="g")
    assert c["categories"] == ["Jan", "Feb", "Mar"] and [s["x"] for s in c["series"]] == [[0, 2], [0, 1, 2]]
    refuses("t,v\n22:00,1\n23:00,2\n00:00,3\n01:00,4\n", ["midnight"], type="bar", x="t", y="v")


def test_r1_chart_blocks_in_lists_and_after_one_line_code(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    js = '{"type":"line","data":"d.csv","x":"time","y":["lag"],"group":"host"}'
    r = page(tmp_path, [{"heading": "A", "body": f"1. first\n\n    ```chart\n    {js}\n    ```\n\n2. second"},
                        {"heading": "B", "body": f"```one line```\n\n```chart\n{js}\n```"}])
    assert len(r.charts) == 2 and "```" not in r.html
    secs = RP._split_markdown_into_sections("# A\n```x```\n# B\ntext")
    assert [s["heading"] for s in secs] == ["A", "B"]


def test_r1_nothing_is_dropped_without_a_word(tmp_path):
    refuses(LAG, ["9 marks is too many"], group="host", marks=["01:01"] * 9)
    (tmp_path / "p.png").write_bytes(png())
    box = Box(tmp_path)
    r = make(tmp_path, box, image="p.png")
    assert "Figure 1: picture p.png" in r
    assert "exceeds" in make(tmp_path, box, summary="a" * (RP._MAX_BODY_CHARS + 1))


def test_r1_number_and_date_formats():
    c = chart("x;y\na;3,141\nb;2,5\n", type="bar", x="x", y="y")
    assert c["series"][0]["y"] == [3.141, 2.5] and any("decimal sign" in n for n in c["notes"])
    c = chart("date,v\n20260131,1\n20260201,2\n", x="date", y="v")
    assert c["kind"] == "time" and c["series"][0]["x"][1].startswith("2026-02-01")
    assert chart("id,v\n20260131,1\n20260201,2\n", x="id", y="v")["kind"] == "number"
    refuses("created_at,v\n1767225600,3\n1767225660,4\n", ["Unix"], x="created_at", y="v")
    c = chart("x,y\nCafé,1\nb,2\n".encode("latin-1"), type="bar", x="x", y="y")
    assert c["categories"][0] == "Café" and any("not UTF-8" in n for n in c["notes"])


def test_r1_pandas_index_column_and_hostile_json():
    assert chart(",0\na,3\nb,4\n", type="bar", x="index", y="0")["categories"] == ["a", "b"]
    refuses(",v\na,3\n", ["index, v"], x="name", y="v")
    refuses('[{"t": 1, "v": ' + "9" * 400 + "}]", ["not all numbers"], "d.json", x="t", y="v")
    refuses("[" * 100_000, ["not valid JSON"], "d.json", x="t", y="v")


def test_r1_odd_file_names_and_download_paths(tmp_path):
    (tmp_path / "plot#1.png").write_bytes(png())
    (tmp_path / "d.csv").write_text(LAG)
    r = page(tmp_path, [{"heading": "A", "body": "", "images": ["plot#1.png"],
                         "charts": [dict(SPEC, data="/api/download/d.csv"), dict(SPEC, data="/workspace/d.csv")]}])
    assert not r.missing and len(r.charts) == 2


def test_r1_sixteen_bit_grey_keeps_its_greys():
    b = io.BytesIO()
    im = Image.new("I;16", (4, 1))
    for x, v in enumerate((0, 16_000, 32_000, 65_535)):
        im.putpixel((x, 0), v)
    im.save(b, "PNG")
    out = Image.open(io.BytesIO(RL.shrink_picture(b.getvalue(), "g.png")[1])).convert("L")
    assert [out.getpixel((x, 0)) for x in range(4)] == [0, 62, 124, 255]
    dim = Image.new("I;16", (2, 1))
    dim.putpixel((1, 0), 4095)
    b = io.BytesIO()
    dim.save(b, "PNG")
    assert Image.open(io.BytesIO(RL.shrink_picture(b.getvalue(), "g.png")[1])).convert("L").getpixel((1, 0)) == 255


def test_r1_lost_charts_say_why_and_allow_one_more_try(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    RP._RETRY_OFFERED.clear()
    secs = [{"heading": "A", "body": "x", "charts": [SPEC]}]
    r, again = (str(make(tmp_path, Box(tmp_path, say="[REPORT_ERR] no chromium"), sections=secs)) for _ in range(2))
    assert "no chromium" in r and "ONCE more" in r and "DO NOT REPEAT" not in r and "WHAT THE FIGURES SHOW" not in r
    assert "ONCE more" not in again and "DO NOT REPEAT" in again
    RP._RETRY_OFFERED.clear()
    assert "ONCE more" not in str(make(tmp_path, None, sections=secs))


AFTER = "\n\n### Findings\n\nText **bold**\n\n| k | v |\n|---|---|\n| a | 1 |\n\n![shot](a.png)"


@pytest.mark.parametrize("top", [
    "<details><summary><b>Results</b></summary>\n\n- item **one**\n\n</details>",
    '<div align="center"><img src="a.png">\n</div>',
    '<div align="center">\n    <img src="a.png" alt="Logo">\n    <h1>My tool</h1>\n</div>',
    '<center>\n  <div>\n    <img src="a.png">\n\n    <img src="a.png">\n  </div>\n</center>',
    "<details>\n<summary>T</summary>\n\n  <table>\n      <tr><td>7</td></tr>\n\n      <tr><td>8</td></tr>\n    </table>\n\n</details>",
    "<details>\n<summary>T</summary>\n```\n<div>\n```\n</details>",
])
def test_r2_readme_layouts(tmp_path, top):
    (tmp_path / "a.png").write_bytes(png())
    r = page(tmp_path, [{"heading": "A", "body": top + AFTER}, {"heading": "B", "body": "z"}])
    inner = r.html.split("<body>")[1]
    assert "<strong>bold</strong>" in inner and ">1</td>" in inner and "**" not in inner and "|---" not in inner and not r.missing
    assert inner.count("<img") == 1 + top.count("<img") and "&lt;img" not in inner and "&lt;t" not in inner and "GHOST" not in inner
    assert inner.count("<div") == inner.count("</div>")


def test_r2_html_tables_and_code_outside_and_inside_a_fold(tmp_path):
    table = "<table>\n  <tr><td>7</td></tr>\n\n    <tr><td>8</td></tr>\n</table>"
    inner = page(tmp_path, [{"heading": "A", "body": table + "\n\n**c**"}]).html.split("<body>")[1]
    assert ">8</td>" in inner and "<code" not in inner and "<strong>c</strong>" in inner
    inner = page(tmp_path, [{"heading": "A", "body": "<details>\n<summary>T</summary>\n```\n<div>\n```\n</details>"}]).html
    assert re.search(r"<code[^>]*>&lt;div&gt;", inner)


def body_of(tmp_path, body):
    return page(tmp_path, [{"heading": "A", "body": body}]).html.split("<body>")[1]


def test_r3_comments_hide_only_themselves(tmp_path):
    for name in "abc":
        (tmp_path / f"{name}.png").write_bytes(png())
    inner = body_of(tmp_path, '<div align="center">\n  <img src="a.png">\n  <!--\n  <img src="b.png">\n\n  <img src="c.png">\n  -->\n'
                              "  <h3>Fast tool</h3>\n</div>\n\nIntro paragraph.\n\n- feature")
    assert inner.count("<img") == 1 and "Fast tool" in inner and "Intro paragraph" in inner and "<li>feature" in inner
    inner = body_of(tmp_path, "<details>\n<summary>S</summary>\n<!-- TODO\n\nfill in\n-->\n\ntext\n\n</details>\n\nREST")
    assert "text" in inner and "REST" in inner and "fill in" not in inner
    inner = body_of(tmp_path, "one\n\n<!--\n<div>\nold\n\n</div>\n--> two\n\nthree")
    assert "old" not in inner and "--" not in inner and "two" in inner and "three" in inner
    inner = body_of(tmp_path, "<div>\n<!-- never closed\n\nkept **b**\n</div>\n\nlast")
    assert "never closed" in inner and "<strong>b</strong>" in inner and "last" in inner
    assert "&lt;!--" in body_of(tmp_path, "```\n<!--\nx\n-->\n```")


@pytest.mark.parametrize("body", [
    "1. Add this:\n\n    ```html\n    <p class=\"x\">hi</p>\n    ```\n\n2. Next",
    "Add this:\n\n    <p class=\"x\">hi</p>\n\nNext", "```html\n<p class=\"x\">hi</p>\n```"])
def test_r3_html_samples_in_a_fold_stay_code(tmp_path, body):
    for top, end in (("<details>\n<summary>Embed</summary>", "</details>"), ("<div>", "")):
        assert "&lt;p class=" in body_of(tmp_path, f"{top}\n\n{body}\n\n{end}")


def test_r3_a_quotes_fence_ends_with_the_quote(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    js = '{"type":"line","data":"d.csv","x":"time","y":["lag"],"group":"host"}'
    for top in ("> ```\n> code", f"> ```chart\n> {js}"):
        r = page(tmp_path, [{"heading": "A", "body": f"{top}\n\n```chart\n{js}\n```\n\nend"}])
        assert len(r.charts) == 1 + ("chart" in top) and "end" in r.html


def test_r3_rounding_never_reaches_the_next_ten():
    from ghost_agent.tools import report_runner as RR
    assert RR._counts([99.99, 95.5]) == ["99.99", "95.50"] and RR._counts([999.97, 5]) == ["999.97", "5.00"]
    assert RR._counts([100.11, 100.12]) == ["100.11", "100.12"]
    assert RR._counts([0.9996, 0.5]) == ["0.9996", "0.5000"] and RR._counts([12.3456, 7]) == ["12.3", "7.0"]


def test_r3_small_ones(tmp_path):
    for typ in ("bar", "line"):
        assert chart("x,y\nall,1\nlow,1\n0.30000000000000004,3\n", type=typ, x="x", y="y")["categories"] == ["all", "low", "0.3"]
    assert chart("x;y\na;0.125\nb;2,5\n", type="bar", x="x", y="y")["series"][0]["y"] == [0.125, 2.5]
    inner = body_of(tmp_path, '<div class="grid" markdown>\n\n**b**\n\n</div>\n\n<table border width="100%"><tr><td valign>1</td></tr></table>')
    assert "&lt;" not in inner and "<strong>b</strong>" in inner


def test_r2_pre_keeps_its_lines(tmp_path):
    inner = page(tmp_path, [{"heading": "A", "body": "<pre>\na\n\n<div>\n\nb\n</pre>\n\n**c**"}]).html.split("<body>")[1]
    assert "GHOST" not in inner and "<strong>c</strong>" in inner and "<pre>\na\n\n<div>\n\nb\n" in inner


def test_r2_charts_in_quotes_and_after_a_sample(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    js = '{"type":"line","data":"d.csv","x":"time","y":["lag"],"group":"host"}'
    for body in (f"> said\n>\n> ```chart\n> {js}\n> ```\n\nend", f"```markdown\n1. a\n\n    ```\n    x\n    ```\n```\n\n```chart\n{js}\n```"):
        r = page(tmp_path, [{"heading": "A", "body": body}])
        assert len(r.charts) == 1 and '"type"' not in r.html


def test_r2_text_that_looks_like_a_tag_is_shown(tmp_path):
    inner = page(tmp_path, [{"heading": "A", "body": "if a<b and c>d then Map<a> x\n\n<a href='https://x.y'>l</a>"}]).html
    assert "a&lt;b and c&gt;d then Map&lt;a&gt; x" in inner and 'href="https://x.y"' in inner


@pytest.mark.parametrize("rows,want", [
    ("Q1,1,old\nQ2,2,old\nQ3,3,new\nQ4,4,new", "Q1 Q2 Q3 Q4"), ("Jan,1,A\nFeb,2,B\nMar,3,A\nApr,4,B", "Jan Feb Mar Apr"),
    ("Jan,1,A\nMar,3,A\nJan,1,B\nFeb,2,B\nMar,3,B", "Jan Feb Mar"), ("x,1,A\ny,2,A\ny,1,B\nx,2,B", "x y")])
def test_r2_order_of_labels(rows, want):
    for typ in ("line", "bar"):
        assert chart("x,y,g\n" + rows + "\n", type=typ, x="x", y="y", group="g")["categories"] == want.split()


def test_r2_years_and_hours_are_sorted_and_noise_is_cut():
    assert chart("h,v\n14,1\n9,2\n22,3\n", type="bar", x="h", y="v")["categories"] == ["9", "14", "22"]
    assert chart("h,v\n0.30000000000000004,1\n0.5,2\n", type="bar", x="h", y="v")["categories"] == ["0.3", "0.5"]


def test_r2_each_value_in_its_own_unit():
    from ghost_agent.tools import report_runner as RR
    assert RR._counts([1_500_000, 48_210, 320, 7]) == ["1.5M", "48,210", "320", "7"]
    assert RR._counts([2.5e9, 50.7, 57, 0]) == ["2.5B", "50.7", "57.0", "0"]
    assert RR._counts([3e-10, 5e-10]) == ["3e-10", "5e-10"] and RR._numbers([0, 2e-10], ticks=True) == ["0", "2e-10"]


def test_r2_thousands_dots_beside_a_decimal_comma():
    assert chart("x;y\na;1.234\nb;1.234,50\n", type="bar", x="x", y="y")["series"][0]["y"] == [1234, 1234.5]


def test_r2_an_unclear_clock_range_asks_for_the_date():
    refuses("t,v\n2026-03-01 00:30,1\n2026-03-01 12:00,2\n2026-03-02 00:00,3\n", ["give the dates"], x="t", y="v", x_range=["00:00", "06:00"])


def test_live_a_corrected_report_replaces_the_first(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    box = Box(tmp_path)
    first = str(make(tmp_path, box, filename=None))
    name = re.search(r'SAME title and filename="([\w.]+\.pdf)"', first).group(1)
    assert "NO charts" in first
    second = str(make(tmp_path, box, filename=name, sections=[{"heading": "A", "body": "x", "charts": [SPEC]}]))
    assert "NO charts" not in second and [p.name for p in tmp_path.glob("*.pdf")] == [name]


@pytest.mark.parametrize("body,want,count", [
    ("Evidence:\n- a\n- b", "<li>", 2), ("Steps:\n1. a\n2. b", "<li>", 2), ("- a\n  - b\n- c", "<ul>", 2),
    ("1. a\n   - b\n2. c", "<li>", 3), ("text\n| a |\n|---|\n| 1 |", "<td", 1), ("1. a\n\n   ```\n   x\n   ```\n2. b", "<li>", 2)])
def test_live_lists_and_tables_as_models_write_them(tmp_path, body, want, count):
    inner = body_of(tmp_path, body)
    assert inner.count(want) == count and "<br>\n- " not in inner and "|---" not in inner


def test_live_single_line_breaks_stay(tmp_path):
    assert "a<br>" in body_of(tmp_path, "a\nb") and "<s>x</s>" in body_of(tmp_path, "~~x~~").replace("del>", "s>")


def test_live_footnotes(tmp_path):
    inner = body_of(tmp_path, "One[^b] two[^a] one[^b] `x[^a]` [^zz]\n\n[^a]: first *a*\n  more\n[^b]: second\n[^c]: unused\n\n```\n[^a]: code\n```\nend")
    assert inner.count("<sup") == 3 and 'href="#fn:b">1</a>' in inner and 'href="#fn:a">2</a>' in inner
    assert inner.index("second") < inner.index("first <em>a</em>") and "more" in inner and "unused" in inner
    assert "x[^a]" in inner and "[^zz]" in inner and "[^a]: code" in inner and inner.count('id="fnref:b"') == 1


YAML_CALL = ("Lag — 01:50\nsubtitle>two replicas\nauthor>Ghost\nfilename>lag.pdf\nsummary>**Short**: it lagged\nsections>\n"
             "- heading: What\n  body: |\n    At 01:47:\n    - a\n- heading: Data\n  body: text\n  charts:\n"
             "    - {type: line, data: d.csv, x: time, y: [lag], group: host, x_range: [\"2026-12-15 01:00\", 2026-12-15 01:09:00]}\n")


def test_live_a_call_typed_into_the_title_is_read(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    title, found = RP._split_title(YAML_CALL)
    assert title == "Lag — 01:50" and found["filename"] == "lag.pdf" and found["summary"] == "**Short**: it lagged"
    assert [s["heading"] for s in found["sections"]] == ["What", "Data"] and found["sections"][0]["body"] == "At 01:47:\n- a\n"
    assert found["sections"][1]["charts"][0]["x_range"][1] == "2026-12-15 01:09:00"
    out = str(asyncio.run(RP.tool_generate_pdf(title=YAML_CALL.replace(', x_range: ["2026-12-15 01:00", 2026-12-15 01:09:00]', ""),
                                               sandbox_dir=tmp_path, sandbox_manager=Box(tmp_path))))
    assert out.startswith("SUCCESS") and "[📄 Lag — 01:50 (PDF)](/api/download/lag.pdf)" in out and "Figure 1" in out


def test_live_an_unclear_call_is_still_refused(tmp_path):
    twice = YAML_CALL + '  body: ""\n'
    assert RP._split_title(twice)[1]["sections"] is None
    out = str(asyncio.run(RP.tool_generate_pdf(title=twice, sandbox_dir=tmp_path, sandbox_manager=Box(tmp_path))))
    assert "SYSTEM ERROR" in out and not list(tmp_path.glob("*.pdf"))
    assert RP._split_title("A title: with a colon") == ("A title: with a colon", {})
    assert RP._split_title("summary: Q4 results") == ("summary: Q4 results", {})
    assert RP._split_title("T\nauthor>a\nauthor>b")[1] == {"unread": "author"} and RP._yaml_sections("- just\n- words") is None
    assert RP._yaml_sections("- !!python/object/apply:os.getcwd []") is None


@pytest.mark.parametrize("sections", [
    "- heading: Issue #5\n  body: We fixed issue #12 today.", "- heading: A\n  body: Intro line\n    - a\n    - b",
    "- heading: A\n  body: >\n    one\n    - a", "- heading: A\n  # a heading?\n  body: x", "- heading: A\n  body: \"one\n    two\"",
    "- &a {heading: A, body: x}\n- *a", "- heading: A\n  body: ![shot](a.png)\n- heading: B\n  body: x",
    "- heading: !Alert now\n  body: x", "- heading: A\n  body: &c text", "- heading: A\n  points: [one]"])
def test_r4_yaml_that_would_lose_text_is_refused(tmp_path, sections):
    assert RP._yaml_sections(sections) is None
    out = str(asyncio.run(RP.tool_generate_pdf(title="T\nsections>\n" + sections, sandbox_dir=tmp_path, images=["x.png"],
                                               source_files=["a.md"], sandbox_manager=Box(tmp_path))))
    assert "SYSTEM ERROR" in out and "'sections'" in out and not list(tmp_path.glob("*.pdf"))


def test_r4_yaml_values_stay_as_written(tmp_path):
    got = RP._yaml_sections("- heading: No\n  body: |\n    # not a comment\n    a #5\n- heading: 3.10\n  charts:\n"
                            "    - {type: line, x_range: [10:00, 12:00], limits: [{y: 100}]}\n")
    assert [s["heading"] for s in got] == ["No", "3.10"] and got[0]["body"] == "# not a comment\na #5\n"
    assert got[1]["charts"][0]["x_range"] == ["10:00", "12:00"]
    assert chart(LAG, group="host", limits=[{"y": "100"}])["limits"][0]["at"] == 100
    title, found = RP._split_title("T\nsubtitle: \"S\"\nsummary: |\n  one\n\n  - two\nsource_files>\n- a.md")
    assert found["subtitle"] == "S" and found["summary"] == "one\n\n- two" and found["unread"] == "source_files"


@pytest.mark.parametrize("tag", ["table", "div", "details"])
def test_r4_html_inside_a_comment(tmp_path, tag):
    for c in (f"<!--\n<{tag}>\nold\n</{tag}>\n-->", f"<!-- <{tag}>\nold</{tag}> -->", f"<!-- old --> **x**"):
        inner = body_of(tmp_path, c + "\n\n### Next\n\ntext **b**\n\n- a")
        assert "old" not in inner and "<h3>Next</h3>" in inner and "<strong>b</strong>" in inner and "<li>a" in inner and "**" not in inner


def test_r4_what_models_write(tmp_path):
    (tmp_path / "my chart.png").write_bytes(png())
    r = page(tmp_path, [{"heading": "A", "body": "![c](my chart.png)\n\n`![c](my chart.png)` and [x](see this)\n\n```\n![c](my chart.png)\n```"}])
    assert r.figures == 1 and r.html.count("![c](my chart.png)") == 2 and "(see this)" in r.html
    inner = body_of(tmp_path, "###Findings\n\n**Latency:**5 ms, **a** b, `**x:**y`\n\n#5 stays")
    assert "<h3>Findings</h3>" in inner and "<strong>Latency:</strong>5 ms" in inner and "<code>**x:**y</code>" in inner and "#5 stays" in inner
    deep = "\n".join("  " * n + f"- level{n}" for n in range(14))
    assert all(f"level{n}" in body_of(tmp_path, deep) for n in range(14))


def test_r5_picture_names(tmp_path):
    for name in ("my chart (1).png", "Bob's chart.png", "plot(2).png", "a b.PNG"):
        (tmp_path / name).write_bytes(png())
        for tail in ("", ' "ttl"'):
            r = page(tmp_path, [{"heading": "A", "body": f"![c]({name}{tail}) and [1](see Smith et al. 2020, p.12)"}])
            assert r.html.count("<img") == 1 and not r.missing and "see Smith et al. 2020, p.12" in r.html, name


def test_r5_code_on_a_list_line_or_in_a_quote(tmp_path):
    for body in ("- ```sh\n  ls **a:**b\n  ```", "> ```\n> ls **a:**b\n> ```"):
        inner = body_of(tmp_path, body + "\n\n**N:**t")
        assert "ls **a:**b" in inner and "&lt;!--" not in inner and "<strong>N:</strong>t" in inner


def test_r6_a_quotes_fence_ends_with_the_quote_for_notes_too(tmp_path):
    inner = body_of(tmp_path, "> ```\n> code\n\n**N:**t A[^1]\n\n[^1]: note")
    assert "<strong>N:</strong>t" in inner and "note <a" in inner


def test_live_a_caption_that_brings_its_own_number(tmp_path):
    (tmp_path / "d.csv").write_text(LAG)
    r = page(tmp_path, [{"heading": "A", "body": "", "charts": [dict(SPEC, caption="Figure 2: the plateau"), dict(SPEC, caption="Fig. 7 \u2014 b"),
                                                              dict(SPEC, caption="Figure 8 shows more")]}])
    assert "<b>Figure 1.</b> the plateau" in r.html and "<b>Figure 2.</b> b" in r.html and "Figure 8 shows more" in r.html


def test_r5_small_ones(tmp_path):
    inner = body_of(tmp_path, "<table>\n<tr>\n<td>\n\ntext</td></tr></table>\n\nSample:\n\n    <p class=x>hi</p>\n")
    assert "&lt;p class=x&gt;" in inner
    inner = body_of(tmp_path, "a[^1] b[^2]\n\n[^1]: 2026. Report\n[^2]: # of items")
    assert "2026. Report" in inner and "# of items" in inner
    assert RP._yaml_sections("- heading: A\n  body: |\n    x\n    ### End")[0]["body"].endswith("### End")
    import time
    t = time.time()
    body_of(tmp_path, " ".join("`" * n for n in range(1, 400)))
    body_of(tmp_path, "<!-- x\n" * 25_000)
    assert time.time() - t < 25


def test_r4_long_footnotes(tmp_path):
    inner = body_of(tmp_path, "```x```\n\nA[^1]\n\n[^1]: First para.\n\n    Second **bold**.\n\nAfter")
    assert "<pre" not in inner and inner.index("After") < inner.index("First para.") < inner.index("<strong>bold</strong>") and "<sup" in inner


def test_r4_indented_cells_with_markdown(tmp_path):
    (tmp_path / "a.png").write_bytes(png())
    r = page(tmp_path, [{"heading": "A", "body": "<table>\n  <tr>\n    <td>\n\n![s](a.png)\n\n    </td>\n    <td>b</td>\n  </tr>\n</table>\n\n**c**"}])
    assert "<pre" not in r.html and r.html.count("<img") == 1 and ">b</td>" in r.html and "<strong>c</strong>" in r.html


def test_live_given_values_win_over_the_title(tmp_path):
    out = str(asyncio.run(RP.tool_generate_pdf(title="T\nsubtitle>x\nfilename>b.pdf", filename="a.pdf", sandbox_dir=tmp_path,
                                               sandbox_manager=Box(tmp_path), sections=[{"heading": "A", "body": "x"}])))
    assert "a.pdf" in out and "b.pdf" not in out and "[📄 T (PDF)]" in out


def test_r1_the_launch_is_tried_again_when_another_browser_is_closing(monkeypatch):
    from ghost_agent.tools import report_runner as RR
    monkeypatch.setattr(RR.time, "sleep", lambda s: None)
    p, tries = MagicMock(), []

    def launch(**kw):
        tries.append(1)
        if len(tries) < 3:
            raise RuntimeError("Target page, context or browser has been closed")
        return "browser"
    p.chromium.launch = launch
    assert RR._launch(p) == "browser" and len(tries) == 3
    p.chromium.launch = MagicMock(side_effect=RuntimeError("no such file"))
    with pytest.raises(RuntimeError):
        RR._launch(p)
    assert p.chromium.launch.call_count == 1


# ------------------------------------------------------------------ registry

def test_the_registry_hands_over_the_sandbox_and_the_projects_folder(tmp_path, monkeypatch):
    from ghost_agent.tools import registry as R
    ctx = MagicMock()
    ctx.sandbox_dir = ctx.memory_dir = tmp_path
    ctx.memory_system = None
    ctx.llm_client.image_gen_clients = []
    ctx.args.default_db = None
    seen = {}

    async def fake(**kw):
        seen.update(kw)
        return "ok"
    monkeypatch.setattr(RP, "tool_generate_pdf", fake)
    tools = R.get_available_tools(ctx)
    asyncio.run(tools["report_pdf"](title="T", sandbox_manager="evil", sandbox_dir="/"))
    assert seen["sandbox_manager"] is ctx.sandbox_manager and Path(seen["sandbox_dir"]) == tmp_path


def test_the_model_is_told_about_charts():
    from ghost_agent.tools.registry import TOOL_DEFINITIONS
    d = next(t["function"] for t in TOOL_DEFINITIONS if t["function"]["name"] == "report_pdf")
    items = d["parameters"]["properties"]["sections"]["items"]["properties"]
    assert set(items["charts"]["items"]["properties"]["type"]["enum"]) == set(RC.TYPES)
    assert items["images"]["items"]["required"] == ["path"]
    assert "never type the numbers in" in d["description"] and "earlier answer" in d["description"]
    known = {n for names in RC._KEYS.values() for n in names}
    assert set(items["charts"]["items"]["properties"]) <= known
    assert {"summary", "contents"} <= set(d["parameters"]["properties"]) & set(inspect.signature(RP.tool_generate_pdf).parameters)
