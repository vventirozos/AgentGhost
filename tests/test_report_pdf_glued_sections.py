"""report_pdf: the rest of the call typed after the list inside ``sections`` (live 12-24/25, six calls)."""
import asyncio
import json
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from ghost_agent.tools import report_pdf as RP

LIST = [{"heading": "Findings", "body": "Load rose at 13:00."}, {"heading": "Next", "body": "Watch the job."}]
TEXT = json.dumps(LIST)
CHARTS = [{"type": "line", "data": "d.csv", "x": "time", "y": ["load"], "title": "Load"}]


def make(root, sections, **kw):
    kw.setdefault("title", "Incident")
    return asyncio.run(RP.tool_generate_pdf(sections=sections, sandbox_dir=Path(root), **kw))


def pages(root):
    (f,) = Path(root).rglob("*.pdf")
    with pymupdf.open(f) as d:
        return f.name, "".join(p.get_text() for p in d)


@pytest.fixture
def composed(monkeypatch):
    """What reaches the page: the arguments of the composer."""
    from ghost_agent.tools import report_layout as RL
    seen = {}
    real = RL.compose

    def spy(*a, **k):
        seen["args"], seen["kwargs"] = a, k
        return real(*a, **k)
    monkeypatch.setattr(RL, "compose", spy)
    return seen


def test_the_live_shape_with_a_filename(tmp_path):
    out = make(tmp_path, TEXT + ', "filename": "incident/report.pdf"}')
    assert "SUCCESS" in out
    name, text = pages(tmp_path)
    assert name == "report.pdf"
    assert "Findings" in text and "Watch the job." in text
    assert '"heading"' not in text and "filename" not in text


@pytest.mark.parametrize("closing", ["", "}"])
def test_charts_after_the_list_reach_the_page(tmp_path, composed, closing):
    (tmp_path / "d.csv").write_text("time,load\n2026-01-01 01:00,1\n2026-01-01 01:01,9\n")
    make(tmp_path, TEXT + ', "charts": ' + json.dumps(CHARTS) + closing)
    assert CHARTS in [s.get("charts") for s in _sections(composed)]


def _sections(composed):
    for v in [*composed["args"], *composed["kwargs"].values()]:
        if isinstance(v, list) and v and isinstance(v[0], dict) and "heading" in v[0]:
            return v
    raise AssertionError("no sections reached the composer")


def test_a_wrong_chart_after_the_list_is_named_not_dropped(tmp_path):
    out = make(tmp_path, TEXT + ', "charts": [{"type": "line", "data": "none.csv", "x": "t", "y": ["v"]}]}')
    assert "SUCCESS" not in out and "none.csv" in out


def test_pictures_after_the_list(tmp_path):
    Image.new("RGB", (40, 40), "red").save(tmp_path / "p.png")
    out = make(tmp_path, TEXT + ', "images": ["p.png"]}')
    assert "SUCCESS" in out and "NO pictures" not in out


def test_the_whole_call_typed_into_sections(tmp_path):
    make(tmp_path, json.dumps({"title": "Real title", "summary": "In short.", "sections": LIST}), title="")
    _, text = pages(tmp_path)
    assert "Real title" in text and "In short." in text and "Findings" in text


@pytest.mark.parametrize("text", [
    TEXT + "}",                                              # only the brace of the call
    TEXT.replace("rose at", "rose\\nat").replace("\\n", "\n"),   # a real line break inside a body
    "  " + TEXT + "\n",
])
def test_nothing_after_the_list(tmp_path, text):
    assert "SUCCESS" in make(tmp_path, text)
    assert '"heading"' not in pages(tmp_path)[1]


@pytest.mark.parametrize("text, words", [
    (TEXT[:-1], "not valid JSON"),
    (TEXT + ' and more', "and more"),
    (TEXT + ', "colour": "red"}', "colour"),
    (TEXT + ', "filename": "a.pdf", "filename": "b.pdf"}', "after the list"),
    (TEXT + ', "charts": 5}', "charts typed with the list has the wrong type"),
    (TEXT + ', "images": true}', "wrong type"), (TEXT + ', "contents": "yes"}', "wrong type"),
    (TEXT + ', "summary": ["a"]}', "wrong type"),
    ('{"sections": ' + TEXT + ', "summary": "one", "summary": "two"}', "twice"),
    ('[{"heading": "A", "body": "one", "body": "two"}]', "twice"),
    (json.dumps({"sections": TEXT + ', "author": "A"}', "author": "B"}), "twice"),
    (json.dumps({"sections": LIST, "author": "A"}) + ', "author": "B"}', "twice"),
    ('{"sections": 5}', "no list of sections"),
    ('[{"heading": "A", "sections": [{"heading": "B", "body": "deep words"}]}], "filename": "x.pdf"}', "'sections'"),
    ('[{"heading": "A", "body": "b", "note": "two words"}]', "'note'"),
    ('[{"heading": "A", "body": "b", "status": "FAILED", "total": 42}]', "'status', 'total'"),
    ('[{"heading": "A", "title": "Other", "body": "b"}]', "'title'"),
    ('{"Findings": "Load rose.", "Next": "Watch."}', "no section has a heading"),
    ('[{"section": "Findings", "paragraph": "Load rose."}]', "'paragraph, section'"),
    ('[{"heading": "A", "charts": [{"data": "a.csv"}], "graphs": [{"data": "b.csv"}]}]', "'graphs'"),
    ('[{"heading": "A", "body": "b", "text": "c"}]', "'text'"), ('[{"heading": "A", "body": "b"}, 5]', "not a section"),
    ('{"heading": "A", "body": "b", "table": [["k"]]}', "'table'"),
    ('[{"title": "A", "content": "b "q" c"}], "filename": "x.pdf"}', "not valid JSON"),
    ("[{'heading': 'A', 'body': 'b'}]", "not valid JSON"),
])
def test_what_cannot_be_read_makes_no_pdf(tmp_path, text, words):
    out = make(tmp_path, text)
    assert "SYSTEM ERROR" in out and "No PDF was made" in out and words in out and "SUCCESS" not in out
    assert not list(tmp_path.rglob("*.pdf"))
    assert out.reason_code == "report_sections_unread" and out.world_changed is False


def test_two_values_for_one_parameter(tmp_path):
    glued = TEXT + ', "filename": "b.pdf"}'
    assert "filename is given both" in make(tmp_path, glued, filename="a.pdf")
    assert "SUCCESS" in make(tmp_path, glued, filename="b.pdf")


def test_two_chart_lists_under_other_names(tmp_path):
    out = make(tmp_path, TEXT + ', "charts": ' + json.dumps(CHARTS) + "}", graphs=[{"type": "bar"}])
    assert "charts is given both" in out


def test_contents_false_is_kept_and_counts_as_given(tmp_path, composed):
    make(tmp_path, TEXT + ', "contents": false}')
    assert False in [*composed["args"], *composed["kwargs"].values()]
    assert "contents is given both" in make(tmp_path, TEXT + ', "contents": true}', contents=False)


def test_a_number_where_words_belong(tmp_path):
    assert "SUCCESS" in make(tmp_path, TEXT + ', "subtitle": 2026, "author": null}')


@pytest.mark.parametrize("text", [
    "[The log](https://example.com) shows it.", "[1] first note", "- [ ] open item", "{braces} in prose",
    "# One\ntext\n# Two\ntext", '{"name": "bob"} is what the API returned.\n\n# Next\nmore',
    '{"text": "hi"}\n\nThe service answered.', '```json\n{"id": 1}\n```\n\nThe answer.',
    '```json\n[{"name": "web", "port": 80}]\n```', '```json\n{"id": 7, "status": "FAILED", "body": "disk full"}\n```',
    '{draft} the "sections" below are open', '"Scope": this report has three "sections" in it.',
    '```json\n{"heading": "x", "body": "y"}\n```\nThe request above.\n```bash\nls\n```',
    '```json\n{"heading": "x", "body": ...}\n```\nThe request above.\n```bash\nls\n```', '{"id": 7, "body": "hello"}\n\nis what the API returned.', '[{"id": 7}] is what the service sent',
])
def test_markdown_stays_markdown(tmp_path, text):
    assert RP._read_sections_text(text) == (text, {}, "")
    assert "SUCCESS" in make(tmp_path, text)


@pytest.mark.parametrize("call", [
    {"filename": "x.pdf", "sections": LIST}, {"summary": "In short.", "sections": LIST, "filename": "x.pdf"},
    {"filename": "x.pdf", "sections": TEXT}, {"filename": "x.pdf", "sections": "# Findings\nLoad rose at 13:00."},
    {"filename": "x.pdf", "heading": "Findings", "body": "Load rose at 13:00."},
])
def test_the_whole_call_in_any_order(tmp_path, call):
    assert "SUCCESS" in make(tmp_path, json.dumps(call))
    name, text = pages(tmp_path)
    assert name == "x.pdf" and "Findings" in text and "Load rose at 13:00." in text and '"heading"' not in text
    assert ("In short." in text) == ("summary" in call)


@pytest.mark.parametrize("text", [
    '[{"level": 1, "heading": "Findings", "body": "Load rose."}], "filename": "x.pdf"}',
    '["Findings Load rose."], "filename": "x.pdf"}',
    "```json\n" + '[{"heading": "Findings", "body": "Load rose."}], "filename": "x.pdf"}' + "\n```",
    '"sections": [{"heading": "Findings", "body": "Load rose."}], "filename": "x.pdf"}',
    '"sections": [{"heading": "Findings", "body": "Load rose."}], "filename": "x.pdf"',
    '"sections": "# Findings\\nLoad rose.", "filename": "x.pdf"',
    '"filename": "x.pdf", "sections": [{"heading": "Findings", "body": "Load rose."}]}',
    '{"filename": "x.pdf", "heading": "Findings", "body": "Load rose.", "level": 1}',
])
def test_other_beginnings(tmp_path, text):
    assert "SUCCESS" in make(tmp_path, text)
    name, page = pages(tmp_path)
    assert name == "x.pdf" and "Findings" in page and "Load rose." in page and "filename" not in page and "{" not in page


@pytest.mark.parametrize("text", [
    '[], "source_files": ["a.md"]}', '{"title": "Incident", "source_files": ["a.md"]}',
    '{"title": "Incident", "sections": [], "source_files": ["a.md"]}',
])
def test_files_and_no_sections(tmp_path, text):
    (tmp_path / "a.md").write_text("# From a file\nkept words\n")
    assert "SUCCESS" in make(tmp_path, text)
    assert "kept words" in pages(tmp_path)[1]


def test_sections_null_is_no_sections(tmp_path):
    (tmp_path / "a.md").write_text("# From a file\nkept words\n")
    assert "SUCCESS" in make(tmp_path, '{"sections": null}', source_files=["a.md"])
    assert "kept words" in pages(tmp_path)[1]


def test_a_fenced_section_without_other_keys_is_a_section(tmp_path):
    assert "SUCCESS" in make(tmp_path, '```json\n[{"title": "Findings", "content": "Load rose."}]\n```')
    assert '"content"' not in pages(tmp_path)[1]


@pytest.mark.parametrize("name", [(k, n) for k, others in RP._BESIDE_SECTIONS.items() for n in others])
def test_a_parameter_given_under_its_other_name_is_not_overridden(tmp_path, name):
    known, other = name
    kw = {other: "b.md", **({"title": ""} if known == "title" else {})}
    out = make(tmp_path, TEXT + ', "%s": "a.md"}' % known, **kw)
    assert f"{known} is given both" in out


def test_the_same_title_with_a_space_is_one_title(tmp_path):
    assert "SUCCESS" in make(tmp_path, TEXT + ', "title": "Incident "}', title="Incident ")


def test_parameters_glued_inside_the_inner_text(tmp_path):
    call = json.dumps({"summary": "In short.", "sections": TEXT + ', "filename": "x.pdf"}'})
    assert "SUCCESS" in make(tmp_path, call)
    name, text = pages(tmp_path)
    assert name == "x.pdf" and "In short." in text and "Findings" in text


def test_one_section_with_a_title_and_a_picture_is_a_section(tmp_path):
    Image.new("RGB", (40, 40), "red").save(tmp_path / "p.png")
    out = make(tmp_path, '{"title": "The picture", "images": ["p.png"]}')
    assert "SUCCESS" in out and "NO pictures" not in out
    assert "Incident" in (text := pages(tmp_path)[1]) and "The picture" in text


def test_the_same_subtitle_with_a_space_is_one_subtitle(tmp_path):
    assert "SUCCESS" in make(tmp_path, TEXT + ', "subtitle": "December "}', subtitle="December ")


def test_empty_sections_with_the_files_given_on_their_own(tmp_path):
    (tmp_path / "a.md").write_text("# From a file\nkept words\n")
    assert "SUCCESS" in make(tmp_path, '{"sections": []}', source_files=["a.md"])
    assert "kept words" in pages(tmp_path)[1]


def test_empty_sections_alone_are_asked_for(tmp_path):
    assert "'sections' is REQUIRED" in make(tmp_path, '{"sections": []}')


def test_a_fenced_call_with_a_real_code_block_in_a_body(tmp_path):
    text = '```json\n[{"heading": "Findings", "body": "Run:\n```bash\nls -l\n```\nand look."}], "filename": "x.pdf"}\n```'
    assert "SUCCESS" in make(tmp_path, text)
    name, page = pages(tmp_path)
    assert name == "x.pdf" and "ls -l" in page and "and look." in page and "heading" not in page


@pytest.mark.parametrize("extra", ['"id": "section 1"', '"style": {"bold": true}', '"text": "Load rose."', '"title": "Findings "', '"page_break": true'])
def test_marks_and_the_same_text_twice_lose_nothing(tmp_path, extra):
    assert "SUCCESS" in make(tmp_path, '[{"heading": "Findings", "body": "Load rose.", %s}]' % extra)
    assert "Load rose." in pages(tmp_path)[1]


@pytest.mark.parametrize("sections, words", [
    ([{"heading": "A", "body": "b", "note": "two words"}], "'note'"), ({"heading": "A", "body": "b", "text": "c"}, "'text'"),
])
def test_a_real_list_loses_nothing_either(tmp_path, sections, words):
    """The refusal asks for a list: sent as one, the same key must not vanish."""
    out = make(tmp_path, sections)
    assert "No PDF was made" in out and words in out and out.reason_code == "report_sections_unread"


def test_a_null_in_the_list_is_nothing(tmp_path):
    assert "SUCCESS" in make(tmp_path, [*LIST, None])


def test_one_section_with_a_mark_is_a_section(tmp_path):
    # §5AT (delta m6): the section had no body, and a report of one bare heading was "SUCCESS" — that is refused
    # now (tests/test_5at_notes.py). What this test is about is unchanged: the object is read as a SECTION.
    assert "SUCCESS" in make(tmp_path, '{"title": "Findings", "level": 1, "body": "Load rose."}')
    assert "Findings" in pages(tmp_path)[1] and "Load rose." in pages(tmp_path)[1]
    assert make(tmp_path / "bare", '{"title": "Findings", "level": 1}').reason_code == "report_empty"


def test_a_title_beside_a_heading_is_the_reports_title(tmp_path):
    text = '{"title": "%s", "heading": "Findings", "body": "Load rose.", "filename": "x.pdf"}'
    assert "SUCCESS" in make(tmp_path, text % "Incident")
    assert "title is given both" in make(tmp_path, text % "Another")


def test_a_fenced_block_of_unknown_names_is_shown_as_it_is(tmp_path):
    assert "SUCCESS" in make(tmp_path, '```json\n{"port": 5432, "host": "db1"}\n```')
    page = pages(tmp_path)[1]
    assert "5432" in page and "db1" in page


def test_the_same_heading_and_title_is_the_sections(tmp_path):
    assert "SUCCESS" in make(tmp_path, '{"title": "Findings", "heading": "Findings", "body": "Load rose."}')
