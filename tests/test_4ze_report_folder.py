"""§4ZE: a report goes into the folder it was asked for (live 12-22: "zcheck/report.pdf" landed in the main folder)."""
import pytest

from ghost_agent.tools import report_pdf as R


async def _report(monkeypatch, sandbox, filename):
    monkeypatch.setattr(R, "_render_to_pdf",
                        lambda html, out_path, *_a: (out_path.write_bytes(b"%PDF-1.7\n"), (1, False))[1])
    return await R.tool_generate_pdf(title="Backup review", sections=[{"heading": "H", "body": "text"}],
                                     filename=filename, sandbox_dir=sandbox)


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["reports/2026/q4.pdf", "./reports/2026/q4", "/workspace/reports/2026/q4.pdf",
                                   "reports\\2026\\q4.pdf", "workspace/reports/2026/q4.pdf",
                                   "//workspace/reports/2026/q4.pdf"])
async def test_the_folder_is_kept(monkeypatch, tmp_path, asked):
    out = await _report(monkeypatch, tmp_path, asked)
    assert (tmp_path / "reports/2026/q4.pdf").exists() and not (tmp_path / "q4.pdf").exists()
    assert "(/api/download/reports/2026/q4.pdf)" in out and 'filename="reports/2026/q4.pdf"' in out
    assert "cannot be used" not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["../up/q4.pdf", "a/../../q4.pdf", "/tmp/q4.pdf", ".hidden/q4.pdf", "two words/q4.pdf",
                                   "/workspace/../q4.pdf", "v1..2/q4.pdf", "taken/q4.pdf"])
async def test_a_folder_outside_or_unusable_is_said(monkeypatch, tmp_path, asked):
    box = tmp_path / "box"
    box.mkdir()
    (box / "taken").write_text("a file")
    out = await _report(monkeypatch, box, asked)
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.pdf")] == ["box/q4.pdf"]
    assert "cannot be used" in out and "(/api/download/q4.pdf)" in out


@pytest.mark.asyncio
async def test_a_plain_name_gets_no_note(monkeypatch, tmp_path):
    for asked in ("q4.pdf", "/q4.pdf", ""):
        assert "cannot be used" not in await _report(monkeypatch, tmp_path, asked)
    assert (tmp_path / "q4.pdf").exists()


@pytest.mark.asyncio
async def test_inside_a_project_the_folder_is_the_projects(monkeypatch, tmp_path):
    scope = tmp_path / "projects" / "aa11"
    out = await _report(monkeypatch, scope, "projects/aa11/out/q4.pdf")
    assert (scope / "out/q4.pdf").exists() and "(/api/download/projects/aa11/out/q4.pdf)" in out
    out = await _report(monkeypatch, scope, "projects/bb22/q4.pdf")
    assert (scope / "q4.pdf").exists() and not (tmp_path / "projects/bb22").exists() and "cannot be used" in out


@pytest.mark.asyncio
async def test_a_folder_that_is_a_link_is_not_followed(monkeypatch, tmp_path):
    box, away = tmp_path / "box", tmp_path / "away"
    box.mkdir(), away.mkdir()
    (box / "reports").symlink_to(away)
    out = await _report(monkeypatch, box, "reports/q4.pdf")
    assert not list(away.iterdir()) and (box / "q4.pdf").exists() and "cannot be used" in out


@pytest.mark.asyncio
async def test_a_report_put_into_a_project_from_outside_is_that_projects_change(monkeypatch, tmp_path):
    from ghost_agent.tools import file_system as F
    seen = []
    monkeypatch.setattr(F, "prepare_project_write_hook", lambda box, p: seen.append(("before", p.exists())))
    monkeypatch.setattr(F, "note_project_write_hook", lambda box, p: seen.append(("after", p.exists())) or " NOTED")
    out = await _report(monkeypatch, tmp_path, "projects/bb22/q4.pdf")
    assert seen == [("before", False), ("after", True)] and "NOTED" in out
    await _report(monkeypatch, tmp_path, "reports/q4.pdf")
    assert len(seen) == 2
