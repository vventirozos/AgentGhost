"""§5BL: the finished report and the chart, as the owner sees them (reader sd). Each test names the world it fails in."""
import asyncio
import json
from pathlib import Path

import pymupdf
import pytest

from ghost_agent.tools import report_charts as RC
from ghost_agent.tools import report_layout as RL
from ghost_agent.tools import report_markdown as RM
from ghost_agent.tools import report_pdf as RP
from ghost_agent.tools import report_runner as RR


def chart(text, name="d.csv", **spec):
    return RC.build_chart({"type": "line", "data": name, **spec}, lambda p: text.encode())


def page(tmp_path, sections, **kw):
    return RL.compose(kw.pop("title", "T"), "", "", kw.pop("summary", ""), sections, tmp_path, RP._md_to_html, **kw)


def table(columns, rows=2, name="db-primary"):
    return ("| Host | " + " | ".join(f"M{i}" for i in range(columns)) + " |\n" + "|---" * (columns + 1) + "|\n" + "".join(
        f"| {name}-{r} | " + " | ".join(f"{12345.5 + i:,.2f}" for i in range(columns)) + " |\n" for r in range(rows)))


class Box:
    """Stands for the sandbox: answers as the runner does, with an empty page."""
    def __init__(self, root, said=None, fails=False):
        self.host_workspace, self.said, self.fails = root, said or {"failed": []}, fails

    def execute(self, cmd, timeout=600, quiet=False):
        if self.fails:
            return "killed", 137
        doc = pymupdf.open()
        doc.new_page()
        (Path(self.host_workspace) / cmd.split("/workspace/")[-1] / "out.pdf").write_bytes(doc.tobytes())
        return "[REPORT_OK] " + json.dumps(self.said), 0


def make(tmp_path, box=None, **kw):
    kw.setdefault("title", "T")
    return asyncio.run(RP.tool_generate_pdf(sandbox_dir=tmp_path, sandbox_manager=box, filename="r.pdf", **kw))


# ------------------------------------------------------------------ real pages (Chromium, where this machine has one)

@pytest.fixture(scope="module")
def chromium():
    sync = pytest.importorskip("playwright.sync_api")
    try:
        with sync.sync_playwright() as p:
            RR._launch(p).close()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no Chromium here: {str(e)[:80]}")


def printed(tmp_path, sections, **kw):
    r = page(tmp_path, sections, **kw)
    out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}.pdf"
    return RR.print_page(r.html, r.footer, str(out)), pymupdf.open(out)


def test_a_wide_table_is_whole_on_a_landscape_page(tmp_path, chromium):
    """Fails where a table wider than A4 is cut at the right edge: its last month is not in the PDF."""
    cut, doc = printed(tmp_path, [{"heading": "Before", "body": "Some text."},
                                  {"heading": "Costs", "body": "All in euro:\n\n" + table(14) + "\nText after."}])
    assert cut == [] and [p.rect.width > p.rect.height for p in doc] == [False, True, False]
    assert "12,358.50" in doc[1].get_text()
    assert "Costs" in doc[1].get_text() and "All in euro:" in doc[1].get_text()      # not alone on the page before
    assert "Text after." in doc[2].get_text()


def test_two_wide_tables_share_a_page_and_a_long_one_goes_on(tmp_path, chromium):
    """Fails where every wide table breaks the page anew, or where a long one loses its header on the second page."""
    cut, doc = printed(tmp_path, [{"heading": "One", "body": table(14)}, {"heading": "Two", "body": table(14)}], summary="All fine.")
    assert cut == [] and doc.page_count == 1 and "One" in doc[0].get_text() and "Two" in doc[0].get_text()
    assert "All fine." in doc[0].get_text()                      # no first page with the title alone
    cut, doc = printed(tmp_path, [{"heading": "Long", "body": table(14, 70)}])
    assert cut == [] and doc.page_count > 1
    assert all("M13" in p.get_text() and p.rect.width > p.rect.height for p in doc)
    assert sum(p.get_text().count("12,358.50") for p in doc) == 70


def test_a_somewhat_wide_table_stays_on_the_upright_page(tmp_path, chromium):
    """Fails where nine columns already turn the page, and where a wide table shrinks the letters of the whole report."""
    def title_size(doc):
        return max(s["size"] for b in doc[0].get_text("dict")["blocks"] for ln in b.get("lines", []) for s in ln["spans"])
    cut, doc = printed(tmp_path, [{"heading": "A", "body": table(9)}])
    assert cut == [] and doc.page_count == 1 and doc[0].rect.width < doc[0].rect.height and "12,353.50" in doc[0].get_text()
    plain = title_size(printed(tmp_path, [{"heading": "A", "body": "x"}])[1])
    assert abs(title_size(doc) - plain) < 0.1
    cut, doc = printed(tmp_path, [{"heading": "A", "body": "x"}, {"heading": "B", "body": table(45)}])
    assert cut and abs(title_size(doc) - plain) < 0.1


def test_a_table_too_wide_for_any_page_is_named(tmp_path, chromium):
    """Fails where a table of 45 months is cut and the printer says all is well."""
    cut, _ = printed(tmp_path, [{"heading": "Far too wide", "body": table(45)}])
    assert len(cut) == 1 and cut[0]["under"] == "Far too wide" and cut[0]["columns"] == 46 and 10 < cut[0]["shown"] < 40


def test_words_of_a_table_are_not_broken(tmp_path, chromium):
    """Fails where a table of vendors prints "Certificate / s" and "PostgreS / QL"."""
    address = "https://example.org/" + "a_very_long_name" * 9
    body = ("| Feature | Vendor A | Vendor B | Vendor C | Vendor D | Vendor E | Notes |\n|---|---|---|---|---|---|---|\n"
            "| Authentication | LDAP, Kerberos | LDAP | SCRAM | Certificates | OAuth | "
            + "Needs the extended log to be set up before it is used " * 3 + "|\n"
            f"| Point-in-time | Supported | Supported | Not in the community edition | PostgreSQL | Partially | {address} |\n")
    cut, doc = printed(tmp_path, [{"heading": "", "body": body}])
    text = doc[0].get_text()
    assert cut == [] and doc.page_count == 1
    for word in ("Authentication", "Certificates", "PostgreSQL", "Partially", "Supported"):
        assert word in text
    assert address in "".join(text.split()) and doc[0].rect.width < doc[0].rect.height


def cells_of(page_):
    return [w for w in page_.get_text("words", clip=pymupdf.INFINITE_RECT()) if ".50" in w[4]]


def test_the_smallest_letters_come_before_a_cut(tmp_path, chromium):
    """Fails where a table of 21 columns is cut although a smaller letter still holds it whole."""
    cut, doc = printed(tmp_path, [{"heading": "A", "body": table(20)}])
    assert cut == [] and max(w[2] for w in cells_of(doc[0])) <= 791 and "12,364.50" in doc[0].get_text()


@pytest.mark.parametrize("columns", [10, 11, 12])
def test_a_table_in_the_summary_stays_in_its_box(tmp_path, chromium, columns):
    """Fails where a table is measured against the page and not against the box it stands in, and where a wide one tears
    the box: the first page was the word Summary in an empty box."""
    cut, doc = printed(tmp_path, [{"heading": "A", "body": "y"}], summary="All fine.\n\n" + table(columns))
    assert cut == [] and cells_of(doc[0]) and "All fine." in doc[0].get_text() and doc.page_count <= 2
    for p in doc:
        assert all(w[2] <= p.rect.width - 51 - 12 + 1 for w in cells_of(p))        # 18 mm of page, 12 pt of box


def test_a_long_summary_with_a_wide_table_starts_under_the_title(tmp_path, chromium):
    """Fails where the title stands alone on page 1, and where the contents after a long summary have no page numbers."""
    text = "\n\n".join(["Some ordinary text about the service and its load in the last quarter. " * 6] * 4)
    r = page(tmp_path, [{"heading": f"Part {i}", "body": text} for i in range(6)], summary=f"{text}\n\n{table(14, 12)}\n\n{text}",
             toc=True)
    out = tmp_path / "long.pdf"
    assert RR.print_page(r.html, r.footer, str(out)) == []
    doc = pymupdf.open(stream=RL.finish_pdf(out.read_bytes(), r, "T", "")[0])
    assert "Some ordinary text" in doc[0].get_text()
    at = next(p for p in doc if "Contents" in p.get_text())
    assert at.number > 1                                         # pages without contents stand before it
    lines = [ln.split() for ln in at.get_text().split("Contents")[1].splitlines()]
    starts = [next(p.number + 1 for p in doc if p.number >= at.number and any(
        s["size"] > 12 and s["text"].strip() == f"Part {i}" for b in p.get_text("dict")["blocks"]
        for ln in b.get("lines", []) for s in ln["spans"])) for i in range(6)]
    numbers = [int(ln[0]) for ln in lines if len(ln) == 1 and ln[0].isdigit()]
    assert numbers[-6:] == starts


def test_a_table_cut_in_the_summary_counts_the_columns_its_box_shows(tmp_path, chromium):
    """Fails where a table is cut and the answer says that 23 of its 23 columns are whole."""
    seen = set()
    for n in (21, 22, 23, 24):
        cut, _ = printed(tmp_path, [{"heading": "A", "body": "y"}], summary="x\n\n" + table(n))
        assert all(t["shown"] < t["columns"] == n + 1 for t in cut)
        seen.update(t["shown"] for t in cut)
    assert len(seen) == 1                                        # the box is as wide each time


def test_a_script_in_the_page_does_not_run(tmp_path, chromium):
    """Fails where a script that reached the page changes the report while it is printed."""
    out = tmp_path / "s.pdf"
    page_ = "<html><body><p id='a'>as written</p>{}<script>document.getElementById('a').textContent = 'changed'</script></body></html>"
    for more in ("", "<table><tr><td>1</td></tr></table>"):
        RR.print_page(page_.format(more), "<span></span>", str(out))
        text = pymupdf.open(out)[0].get_text()
        assert "as written" in text and "changed" not in text


def test_a_numbered_step_with_a_box_keeps_its_number(tmp_path, chromium):
    """Fails where "1. [ ] step" prints the box and loses the 1."""
    _, doc = printed(tmp_path, [{"heading": "A", "body": "1. [ ] first\n2. [x] second\n\n- [ ] plain\n"}])
    text = " ".join(doc[0].get_text().split())
    assert "1. \u2610 first" in text and "2. \u2611 second" in text
    assert "\u2022" not in text and "\u2610 plain" in text        # there the box stands for the bullet


# ------------------------------------------------------------------ what the caller is told

def test_a_cut_table_makes_the_report_partial(tmp_path):
    """Fails where the printer names a cut table and the model still reads SUCCESS."""
    out = str(make(tmp_path, Box(tmp_path, {"failed": [], "cut": [{"under": "Costs", "columns": 46, "shown": 23}]}),
                   sections=[{"heading": "Costs", "body": "x"}]))
    assert out.startswith("PARTIAL") and "1 table(s) are cut" in out and "picture(s)" not in out
    assert "'Costs'" in out.split("NOT IN THE PDF")[1] and "23 of its 46" in out
    assert str(make(tmp_path, Box(tmp_path), sections=[{"heading": "A", "body": "x"}])).startswith("SUCCESS")


def test_the_basic_engine_fits_tables_and_code_or_says_so(tmp_path):
    """Fails where the fallback cuts the ninth column and the end of a long code line under SUCCESS."""
    code = "select " + ", ".join(f"col_{i}" for i in range(40)) + " from t where a < 5 -- the_end"
    out = str(make(tmp_path, Box(tmp_path, fails=True), sections=[{"heading": "A", "body": table(12) + f"\n```\n{code}\n```\n"}]))
    doc = pymupdf.open(tmp_path / "r.pdf")
    words = [w for p in doc for w in p.get_text("words", clip=pymupdf.INFINITE_RECT())]
    assert out.startswith("SUCCESS") and max(w[2] for w in words) <= 546
    assert {"12,356.50", "the_end", "<"} <= {w[4] for w in words}
    out = str(make(tmp_path, Box(tmp_path, fails=True), sections=[{"heading": "Costs & more", "body": table(40)}]))
    assert out.startswith("PARTIAL") and "'Costs & more' is cut at the right edge" in out


def test_the_basic_engine_measures_a_table_with_its_picture(tmp_path):
    """Fails where a picture pushes the last column off the page and the fallback says SUCCESS."""
    def report(width):
        pic = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, 60))
        pic.clear_with(120)
        pic.save(tmp_path / "p.png")
        out = str(make(tmp_path, Box(tmp_path, fails=True), sections=[
            {"heading": "Parts", "body": "| a | pic | address |\n|---|---|---|\n| 1 | ![x](p.png) | lastcolumn |\n"}]))
        return out, "lastcolumn" in pymupdf.open(tmp_path / "r.pdf")[0].get_text()
    out, there = report(900)
    assert not there and out.startswith("PARTIAL") and "'Parts' is cut at the right edge" in out
    out, there = report(100)
    assert there and out.startswith("SUCCESS")


def test_long_runs_get_places_to_break_and_nothing_else():
    """Fails where a cell's address pushes the next column off the page, or where an entity or a tag is torn."""
    assert RL._breakable("Certificates of authentication") == "Certificates of authentication"
    got = RL._breakable('<a href="https://example.org/one/two/three/four">https://example.org/one/two/three/four?a=1&amp;b=2</a>')
    assert got.startswith('<a href="https://example.org/one/two/three/four">') and "&amp;" in got
    assert "<wbr>" in got and got.replace("<wbr>", "").endswith("a=1&amp;b=2</a>")
    torn = RL._breakable("x" * 19 + "&amp;" * 5 + "&#x27;yyyyyyyyyyyy")
    assert "&amp;" * 5 in torn.replace("<wbr>", "") and torn.count("&amp;") == 5 and "&#x27;" in torn
    assert max(map(len, RL._breakable("x" * 100).split("<wbr>"))) == 20


def test_the_basic_page_does_not_repeat_what_the_other_printer_cut(tmp_path):
    """Fails where the sandbox's page was refused after printing and its cut table is reported for the fallback too."""
    r = page(tmp_path, [{"heading": "A", "body": table(3)}])
    r.cut.append("a table is cut")
    RL.basic_html(r, RP._CSS)
    assert r.cut == []


# ------------------------------------------------------------------ dates

def xs(c):
    return c["series"][0]["x"]


def test_a_bank_export_newest_first_runs_forward():
    """Fails where 28/03/2026 is a name: the balance was drawn from the 28th back to the 1st."""
    rows = "".join(f"{d:02d}/03/2026,{1000 - d * 20}\n" for d in range(28, 0, -1))
    c = chart("Date,Balance\n" + rows, x="Date", y="Balance", marks=[{"x": "05/03/2026", "label": "rent"}],
              x_range=["03/03/2026", "20/03/2026"])
    assert c["kind"] == "time" and xs(c)[0] == "2026-03-03 00:00:00" and xs(c)[-1] == "2026-03-20 00:00:00"
    assert c["series"][0]["y"][0] == 940 and c["marks"][0]["at"] == "2026-03-05 00:00:00"
    c = chart("Date,Balance\n" + rows, type="bar", x="Date", y="Balance")
    assert c["categories"][0] == "01 Mar" and c["x_label"] == "2026"


@pytest.mark.parametrize("cells, first", [
    (["3/28/2026", "3/1/2026"], "2026-03-01 00:00:00"),
    (["28.03.2026", "01.03.2026"], "2026-03-01 00:00:00"),
    (["28/03/26 9:05", "01/03/26 23:10"], "2026-03-01 23:10:00"),
    (["2026/03/28 10:00:00", "2026/3/1 10:00:00"], "2026-03-01 10:00:00"),
    (["2025-02", "2024-11"], "2024-11-01 00:00:00"),
    (["Feb 2025", "November 2024"], "2024-11-01 00:00:00"),
    (["28-Mar-2026", "1-Mar-2026"], "2026-03-01 00:00:00"),
    (["Mar 28; 2026", "Mar 1; 2026"], "2026-03-01 00:00:00"),
    (["28/Mar/2026:10:00:00 +0200", "01/Mar/2026:10:00:00 +0200"], "2026-03-01 10:00:00"),
    (["2026-03-28", "2026/03/01"], "2026-03-01 00:00:00"),
])
def test_common_date_forms_are_times(cells, first):
    """Fails where a date in another form than 2026-03-28 is a plain label, in the file's order."""
    c = chart("t,v\n" + "".join(f'"{x.replace(";", ",")}",{i}\n' for i, x in enumerate(cells)), x="t", y="v")
    assert c["kind"] == "time" and xs(c)[0] == first


def test_a_date_that_can_be_read_two_ways_is_asked_about(tmp_path):
    """Fails where 05/03/2026 is guessed, or drawn as a name: by the report and by the `chart` tool."""
    text = "t,v\n05/03/2026,1\n06/03/2026,2\n07/04/2026,3\n"
    with pytest.raises(RC.ChartError, match="2026-03-28"):
        chart(text, x="t", y="v")
    with pytest.raises(RC.ChartError, match="mixes day/month"):
        chart("t,v\n28/03/2026,1\n3/29/2026,2\n", x="t", y="v")
    from ghost_agent.tools.chart import tool_chart
    (tmp_path / "d.csv").write_text(text)
    out = str(asyncio.run(tool_chart(sandbox_dir=tmp_path, type="line", data="d.csv", x="t", y=["v"])))
    assert "no chart was drawn" in out and "2026-03-28" in out and not list(tmp_path.glob("*.chart.*"))


def test_what_is_no_date_stays_a_name():
    """Fails where seasons, versions or parts of a pie are taken for dates."""
    assert chart("s,v\n2009-10,1\n2010-11,2\n2011-12,3\n", x="s", y="v")["kind"] == "category"
    assert chart("s,v\n3.10,1\n3.9,2\n", type="bar", x="s", y="v")["categories"] == ["3.10", "3.9"]
    assert chart("s,v\n10/40/2000,1\n20/50/2000,2\n", x="s", y="v")["kind"] == "category"
    assert chart("s,v\nJan,1\nFeb,2\nMar,3\n", x="s", y="v")["categories"] == ["Jan", "Feb", "Mar"]
    assert set(chart("s,v\n05/03/2026,1\n06/03/2026,2\n", type="pie", x="s", y="v")["categories"]) == {"05/03/2026", "06/03/2026"}


@pytest.mark.parametrize("col, cells", [
    ("x", ["2024.3.1", "2024.2.3", "2024.1.4"]),                 # versions
    ("version", ["2024.10.12", "2024.02.03"]),
    ("release", ["2024-10", "2024-02"]),
    ("part_no", ["2024-02", "2024-01"]),
    ("x", ["1001-02", "1001-01"]),
    ("x", ["2101-12", "2101-10"]),
    ("x", ["4000/1", "4000/2"]),
    ("x", ["2024/3", "2024/1"]),
    ("x", ["2010-11"]),                                          # one season
    ("week", [f"2025-{w:02d}" for w in range(10, 0, -1)]),
    ("cw", ["2025-03", "2025-02"]),
    ("x", [f"2025-{w:02d}" for w in range(14, 0, -1)]),          # not all of them fit a month
    ("month", [f"2025-{m:02d}" for m in range(12, 0, -1)] + ["Total"]),
    ("m", ["Feb 2025", "Jan 2025", "Dec 2024", "Nov 2024", "Oct 2024", "Total"]),
    ("grade", ["20/10/10", "10/20/10"]),                         # fertiliser
    ("game", ["3/2/20", "6/4/10"]),
    ("game", ["13/2/20", "6/4/10"]),
    ("Transactions", ["13/2/20", "6/4/10"]),
    ("invoice", ["2025-03", "2025-02"]),
])
def test_in_doubt_a_label_stays_a_label(col, cells):
    """Fails where version 2024.1.4 is drawn as "04 Jan" and part 1001-02 as "Feb 1001", or where a score is refused."""
    c = chart(f"{col},v\n" + "".join(f"{x},{i}\n" for i, x in enumerate(cells)), type="bar", x=col, y="v")
    assert c["categories"] == cells and c["x_label"] == ""


@pytest.mark.parametrize("col, cells, first", [
    ("Date", ["28/03/26", "01/03/26"], "2026-03-01"),
    ("x", ["07.03.2026", "05.03.2026"], "2026-03-05"),           # dots: the day first
    ("x", ["3.28.2026", "3.2.2026"], "2026-03-02"),
    ("x", ["2024.02.04", "2024.02.03"], "2024-02-03"),
    ("release_date", ["2024.02.04", "2024.02.03"], "2024-02-03"),
    ("order month", ["2024-02", "2024-01"], "2024-01-01"),
    ("week", ["2025/01/13", "2025/01/06"], "2025-01-06"),        # the week that begins on
    ("issued", ["2025-03", "2025-02"], "2025-02-01"),
    ("invoiced", ["2025-03", "2025-02"], "2025-02-01"),
    ("Released on", ["2025-03", "2025-02"], "2025-02-01"),
    ("model year", ["2025-03", "2025-02"], "2025-02-01"),
    ("released", ["2025/03/28", "2025/03/02"], "2025-03-02"),
    ("Order", ["2025/03/28", "2025/03/02"], "2025-03-02"),
    ("Posted", ["28/03/26", "01/03/26"], "2026-03-01"),
    ("Booked on", ["28/03/26", "01/03/26"], "2026-03-01"),
    ("Booking", ["28/03/26", "01/03/26"], "2026-03-01"),
    ("Transaction", ["28/03/26", "01/03/26"], "2026-03-01"),
    ("When", ["3/28/26", "3/1/26"], "2026-03-01"),
    ("valuta", ["28/03/26", "01/03/26"], "2026-03-01"),
])
def test_what_is_clearly_a_date_is_read_as_one(col, cells, first):
    """Fails where the care for versions and scores leaves a plain date a name, or asks about 05.03.2026."""
    c = chart(f"{col},v\n" + "".join(f"{x},{i}\n" for i, x in enumerate(cells)), x=col, y="v")
    assert c["kind"] == "time" and xs(c)[0] == f"{first} 00:00:00"


def test_a_short_year_in_a_date_column_is_still_asked_about():
    """Fails where 3/2/26 under "Date" is guessed."""
    with pytest.raises(RC.ChartError, match="day/month or as month/day"):
        chart("Date,v\n3/2/26,1\n4/2/26,2\n", x="Date", y="v")


@pytest.mark.parametrize("ends, first, last", [
    (["2025-01", "2025-03"], "2025-01-05", "2025-03-31 18:00:00"),
    ("Feb 2025 to Feb 2025", "2025-02-10", "2025-02-28 23:30:00"),
    (["2025", "2025"], "2025-01-05", "2025-12-31 23:00:00"),
    ([2024, 2025], "2024-12-31", "2025-12-31 23:00:00"),
    (["2025-02-10", "2025-03-01"], "2025-02-10", "2025-02-28 23:30:00"),
])
def test_a_month_or_year_at_the_end_of_the_range_is_shown_whole(ends, first, last):
    """Fails where x_range 2025-01 to 2025-03 stops at the 1st of March, and where 2025 is no range at all."""
    rows = ("2024-12-31", "2025-01-05", "2025-02-10", "2025-02-28 23:30", "2025-03-31 18:00", "2025-12-31 23:00", "2026-01-01")
    c = chart("t,v\n" + "".join(f"{r},{i}\n" for i, r in enumerate(rows)), x="t", y="v", x_range=ends)
    assert xs(c)[0][:10] == first and xs(c)[-1] == last


def test_quarters_and_weeks_run_forward():
    """Fails where a file with the newest quarter first is drawn backwards."""
    text = "q,v\nQ2 2026,4\nQ1 2026,3\nQ4 2025,2\n"
    assert chart(text, x="q", y="v")["categories"] == ["Q4 2025", "Q1 2026", "Q2 2026"]
    assert chart(text, type="bar", x="q", y="v")["categories"] == ["Q4 2025", "Q1 2026", "Q2 2026"]
    assert chart("q,v\nQ2 2026,4\nTotal,3\n", x="q", y="v")["categories"] == ["Q2 2026", "Total"]


def test_the_year_the_bars_leave_out_stands_under_them():
    """Fails where twelve bars say Jan to Dec and no place says which year."""
    text = "m,v\n" + "".join(f"2025-{m:02d},{m}\n" for m in range(1, 13))
    assert chart(text, type="bar", x="m", y="v")["x_label"] == "2025"
    assert chart(text, type="bar", x="m", y="v", x_label="Month")["x_label"] == "Month (2025)"
    assert chart(text, type="bar", x="m", y="v", title="Sales in 2025")["x_label"] == ""
    hours = "t,v\n2026-03-01 10:00,1\n2026-03-01 11:00,2\n"
    assert chart(hours, type="bar", x="t", y="v")["x_label"] == "2026-03-01"


def test_bars_over_a_gap_are_said():
    """Fails where the 3rd stands beside the 20th and nothing says that 16 days have no row."""
    days = lambda *d: "t,v\n" + "".join(f"2026-03-{x:02d},{x}\n" for x in d)      # noqa: E731
    note = " ".join(chart(days(1, 2, 3, 20, 21), type="bar", x="t", y="v")["notes"])
    assert "between 2026-03-03 and 2026-03-20" in note and "more such" not in note
    assert chart(days(1, 2, 3, 20, 21), x="t", y="v")["notes"] == []                       # a line shows it itself
    assert chart(days(2, 3, 4, 5, 6, 9, 10), type="bar", x="t", y="v")["notes"] == []      # a weekend
    months = "t,v\n2026-02,2\n2026-03,3\n2026-04,4\n2026-05,5\n"
    assert chart(months, type="bar", x="t", y="v")["notes"] == []
    years = " ".join(chart("y,v\n2000,1\n2010,2\n2020,3\n2021,3\n2022,3\n2023,3\n", type="bar", x="y", y="v")["notes"])
    assert "1 more such gap" in years


def test_a_series_flattened_by_another_is_said():
    """Fails where cpu beside bytes is a line at zero without a word."""
    text = "t,cpu,bytes\n2026-03-01,10,5000000\n2026-03-02,90,9000000\n"
    note = " ".join(chart(text, x="t", y=["cpu", "bytes"])["notes"])
    assert "'cpu' cannot be read beside 'bytes'" in note
    assert chart("t,a,b\n2026-03-01,10,500\n2026-03-02,90,900\n", x="t", y=["a", "b"])["notes"] == []
    assert chart("t,a,b\n2026-03-01,0,500\n2026-03-02,0,900\n", x="t", y=["a", "b"])["notes"] == []


# ------------------------------------------------------------------ the drawn labels

def drawn_labels(monkeypatch, c):
    pytest.importorskip("matplotlib")
    seen = {}
    RR._style()

    def keep(fig, tight=True):
        import matplotlib.pyplot as plt
        ax = fig.axes[0]
        fig.canvas.draw()
        seen.update(turned=ax.get_xticklabels()[0].get_rotation(), names=[t.get_text() for t in ax.get_xticklabels()])
        plt.close(fig)
    monkeypatch.setattr(RR, "_uri", keep)
    RR.draw({"marks": [], "limits": [], "x_label": "", "y_label": "", "kind": "category", **c})
    return seen


@pytest.mark.parametrize("kind", ["bar", "line"])
def test_names_that_touch_are_turned(monkeypatch, kind):
    """Fails where twelve names of seven letters are printed as one word."""
    names = [f"W{y}-{m:02d}W" for y in (25,) for m in range(1, 13)]
    series = [{"name": "v", "x": list(range(12)), "y": list(range(1, 13))}]
    assert drawn_labels(monkeypatch, {"type": kind, "categories": names, "series": series})["turned"] == 30
    short = [f"{m}" for m in range(12)]
    assert drawn_labels(monkeypatch, {"type": kind, "categories": short, "series": series})["turned"] == 0


def test_signs_no_font_can_draw_leave_the_names():
    """Fails where a rocket in a label is a box, or where two names that differ only in their colour become one."""
    pytest.importorskip("matplotlib")
    assert RR._clean("🚀 rocket") == "rocket" and RR._clean("Αθήνα 5 €") == "Αθήνα 5 €"
    assert RR._fit(["🟢 api", "🔴 api"], 36) == ["large green circle api", "large red circle api"]
    assert RR._clean("🚀") == "rocket"


# ------------------------------------------------------------------ text

def test_bare_addresses_are_links():
    """Fails where the sources of a report cannot be clicked."""
    h = RM.to_html("See https://example.org/a_b_c?x=1&y=2, (https://example.org/w_(x)) and https://example.org/end.")
    for u in ("https://example.org/a_b_c?x=1&amp;y=2", "https://example.org/w_(x)", "https://example.org/end"):
        assert f'<a href="{u}">{u}</a>' in h
    h = RM.to_html("[text https://example.org/1](https://example.org/2) `https://example.org/3` "
                   '<a href="https://example.org/4">https://example.org/4</a> <https://example.org/5>\n\n```\nhttps://example.org/6\n```')
    assert h.count("<a ") == 3 and RM.to_html("the https:// prefix").count("<a") == 0
    assert 'href="https://example.org/c"' in RM.to_html("| a |\n|---|\n| https://example.org/c |\n")


def test_checkboxes_and_alerts(tmp_path):
    """Fails where a list of tasks prints [x] and an alert prints [!NOTE]."""
    out = page(tmp_path, [{"heading": "", "body": "- [ ] open\n- [x] done\n- [link] no\n\n[x] stays\n\n> [!WARNING]\n> Hot.\n"}]).html
    assert '<li class="task">\u2610 open' in out and '<li class="task">\u2611 done' in out
    assert "<li>[link] no" in out and "<p>[x] stays" in out
    assert "<strong>Warning</strong>" in out and "[!WARNING]" not in out and "Hot." in out
    assert "[!NOTE]" in RM.to_html("```\n> [!NOTE]\n```")


def test_the_title_is_not_printed_twice(tmp_path):
    """Fails where a file's own "# Title" stands again under the report's title and in the contents."""
    (tmp_path / "n.md").write_text("# Battery  study\n\nIntro.\n\n## Costs\n\nx\n")
    secs, _ = RP._sections_from_files(tmp_path, ["n.md"])
    out = page(tmp_path, secs, title="Battery Study", toc=True).html
    assert out.count("Battery") == 2 and "Intro." in out and "Battery  study" not in out     # <title> and <h1>
    out = page(tmp_path, [{"heading": "A", "body": "x"}, {"heading": "T", "body": "y"}]).html
    assert ">T</h2>" in out                                                                  # a later section is a section


def test_the_title_is_not_printed_twice_by_the_text_either(tmp_path):
    """Fails where the heading and the first line both say the title, or a lone text starts with "# Title"."""
    text = "# Quarterly review\n\nIntro.\n"
    for secs in ([{"heading": "Quarterly review", "body": text}], [{"heading": "", "body": text}],
                 [{"heading": "Overview", "body": text}], RP._normalise_sections(text, None, None),
                 RP._normalise_sections(None, text, None)):
        out = page(tmp_path, secs, title="Quarterly Review").html
        assert out.lower().count("quarterly review") == 2 and "Intro." in out                 # <title> and <h1>
    out = page(tmp_path, [{"heading": "", "body": "# Other\n\nx"}, {"heading": "B", "body": "# T\n\nx"}]).html
    assert ">Other</h3>" in out and ">T</h3>" in out                                         # these say something new
    out = page(tmp_path, [{"heading": "Learning C#", "body": "## Learning C#\n\nx"}]).html
    assert out.count("Learning C#") == 1


def test_a_code_block_given_line_by_line_stays_one_block(tmp_path):
    """Fails where a body given as a list of lines doubles every line break of its code."""
    lines = ["Run:", "```sh", "cd app", "", "# a comment", "make", "```", "Then wait.", "~~~", "a", "```", "b", "~~~", "End."]
    assert RP._joined(lines) == ("Run:\n\n```sh\ncd app\n\n# a comment\nmake\n```\n\nThen wait.\n\n~~~\na\n```\nb\n~~~\n\nEnd.")
    assert RP._joined(["```\na\n```", "x", "```one line```", "y"]) == "```\na\n```\n\nx\n\n```one line```\n\ny"


def test_a_body_given_as_a_list_is_text(tmp_path):
    """Fails where the page shows ['one', 'two']."""
    got = RP._normalise_sections([{"heading": "A", "body": ["one", "two", "| a |", "|---|", "| 1 |", "- p", "- q"]}], None, None)
    assert got[0]["body"] == "one\n\ntwo\n\n| a |\n|---|\n| 1 |\n\n- p\n- q"
    out = str(make(tmp_path, sections=[{"heading": "A", "body": [{"text": "one"}]}]))
    assert "not text but data" in out and not (tmp_path / "r.pdf").exists()
    make(tmp_path, sections=[{"heading": "A", "body": "x"}], summary=["first", "second"])
    assert "['first'" not in pymupdf.open(tmp_path / "r.pdf")[0].get_text()


def test_a_note_given_line_by_line_is_one_quote():
    """Fails where "> [!NOTE]" and its text, two lines of a list, print as two quotes."""
    joined = RP._joined(["Before.", "> [!NOTE]", "> Hot.", "After."])
    assert joined == "Before.\n\n> [!NOTE]\n> Hot.\n\nAfter." and RM.to_html(joined).count("<blockquote>") == 1


def test_a_missing_data_file_names_those_that_are_there(tmp_path):
    """Fails where the model has to guess the name again: no list, or one with hidden files and drawn charts."""
    (tmp_path / "data").mkdir()
    (tmp_path / ".cache").mkdir()
    for n in ("data/energy.csv", "sales.csv", ".cache/x.csv", "chart_a.chart.json", "notes.md"):
        (tmp_path / n).write_text("a,b\n1,2\n")
    with pytest.raises(RC.ChartError) as e:
        page(tmp_path, [{"heading": "A", "body": "", "charts": [
            {"type": "bar", "data": n, "x": "a", "y": "b"} for n in ("sale.csv", "other.csv")]}])
    text = str(e.value)
    assert text.count("The data files there are: sales.csv, data/energy.csv.") == 1
    assert "chart_a" not in text and ".cache" not in text and "other.csv is not in the workspace" in text


def test_a_report_counts_as_a_change_of_the_workspace():
    """Fails where the request goes on with a listing and pages from before the PDF was written."""
    from ghost_agent.core.request_effects import may_change_workspace
    assert may_change_workspace("report_pdf", {"title": "T"}, False) and not may_change_workspace("recall", {}, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool, listings", [("report_pdf", 2), ("recall", 1)])
async def test_the_next_turn_lists_the_workspace_again_after_a_report(tool, listings):
    """Fails where the model still sees the listing from before r.pdf was written, and says there is no such file."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from tests.helpers import make_agent
    call = {"choices": [{"message": {"content": None, "tool_calls": [{
        "id": "c1", "type": "function", "function": {"name": tool, "arguments": json.dumps({"title": "T", "query": "q"})}}]}}]}
    done = {"choices": [{"message": {"content": "Done.", "tool_calls": []}}]}
    turns = []

    async def model(payload, **kw):
        turns.append(payload)
        return call if len(turns) == 1 else done
    agent = make_agent()
    agent.context.llm_client.chat_completion = model
    agent.available_tools[tool] = AsyncMock(return_value="SUCCESS: done")
    listing = AsyncMock(return_value="no files")
    with patch("ghost_agent.tools.file_system.tool_list_files", new=listing), patch("ghost_agent.core.agent.pretty_log"):
        await agent.handle_chat({"messages": [{"role": "user", "content": "Write a python script, then a PDF report"}],
                                 "model": "m"}, background_tasks=MagicMock())
    assert agent.available_tools[tool].await_count == 1 and len(turns) >= 2
    assert listing.await_count == listings
