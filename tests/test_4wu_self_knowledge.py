"""§4WU: the agent's own manual, code and change record (core/self_knowledge.py + introspect
manual / code / changes).

Fixtures use a small fake repo under tmp_path; the store is ``tmp_path / "system"`` (the context's
memory_dir is ``system/memory``). Real-tree checks are limited to CHANGELOG.md and the docs it is
built from.
"""

from __future__ import annotations

import ast
import asyncio
import datetime as dt
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.core import self_knowledge as SK
from ghost_agent.core.strikes import error_line
from ghost_agent.tools import introspect as I
from ghost_agent.tools.introspect import tool_introspect
from ghost_agent.tools.outcome import OutcomeStatus
from ghost_agent.tools.tool_failure import result_is_failure, result_is_rejection
from ghost_agent.utils.logging import (REQUESTER_MEMBER, SURFACE_PUBLIC, reply_surface_context,
                                       requester_role_context)

ROOT = Path(__file__).resolve().parents[1]
TZ = dt.timezone(dt.timedelta(hours=2))
T0 = dt.datetime(2026, 12, 8, 10, 0, tzinfo=TZ)

FEATURE = ('<html><body><main><h1>Memory</h1><p class="subtitle">Ghost keeps several kinds of memory.</p>'
           '<h2 id="what">What it does</h2><ul><li>Profile: written into every chat.</li><li>Facts.</li></ul>'
           '<h2 id="try">Try it</h2><p>say remember</p>'
           '<h2 id="how">How it works</h2><p>Chroma and a graph.</p>'
           '<h2 id="where">Where it runs</h2><p>eva</p>'
           '<h2 id="limits">Limits and switches</h2><p>No cloud.</p>'
           '<h2 id="reference">Reference</h2><p>pages</p></main><script>x()</script></body></html>')

CHANGELOG = """# Changelog

Intro text that is not an entry.

## 2026-12-02 — Second thing
- the second change

## 2026-11-30 — First thing
- the first change
"""


def _repo(tmp_path: Path, name="repo") -> Path:
    repo = tmp_path / name
    pkg = repo / "src" / "ghost_agent"
    (pkg / "core").mkdir(parents=True)
    (pkg / "tools").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "core" / "__init__.py").write_text('"""Core."""\n')
    (pkg / "core" / "agent.py").write_text(
        '"""The turn loop.\n\nLong second paragraph."""\n' + "".join(f"line_{i} = {i}\n" for i in range(2, 401)))
    (pkg / "tools" / "__init__.py").write_text("")
    (pkg / "tools" / "memory.py").write_text(
        '"""Memory tools."""\n_MEMBER_BLOCK = ("SYSTEM BLOCK: the profile is not available")\n'
        'def recall():\n    raise ValueError("Error: nothing found")\n')
    (pkg / "core" / "memory.py").write_text('"""Another memory."""\nX = 1\n')
    (repo / "docs" / "features").mkdir(parents=True)
    (repo / "docs" / "features" / "memory.html").write_text(FEATURE)
    (repo / "CHANGELOG.md").write_text(CHANGELOG)
    return repo


def _sys(tmp_path: Path) -> Path:
    return tmp_path / "system"


def _ctx(tmp_path: Path):
    return SimpleNamespace(memory_dir=str(_sys(tmp_path) / "memory"))


def _snaps(tmp_path):
    return sorted(p.name for p in (_sys(tmp_path) / "self" / "snapshots").iterdir())


# ── the deploy record ────────────────────────────────────────────────────

def test_the_first_record_starts_the_history_and_attaches_no_note(tmp_path):
    repo = _repo(tmp_path)
    s = SK.record_deploy(_sys(tmp_path), repo, now=T0)
    assert s["first"] and not s["changed"] and s["parent"] is None and s["notes"] == []
    rows = SK.read_deploys(_sys(tmp_path))
    assert len(rows) == 1
    assert rows[0]["baseline"] == ["2026-12-02 — Second thing", "2026-11-30 — First thing"]
    assert rows[0]["notes"] == [] and rows[0]["at"] == T0.isoformat(timespec="seconds")
    cur, snap = SK.current(_sys(tmp_path))
    assert cur["version"] == s["version"] == SK.version_of(SK.hash_code(repo))
    assert set(cur["files"]) == {"__init__.py", "core/__init__.py", "core/agent.py", "core/memory.py",
                                 "tools/__init__.py", "tools/memory.py"}
    assert (snap / "src" / "ghost_agent" / "core" / "agent.py").read_text() == \
        (repo / "src" / "ghost_agent" / "core" / "agent.py").read_text()
    assert (snap / "CHANGELOG.md").read_text() == CHANGELOG
    assert "first deploy record" in SK.describe_deploy(s)


def test_a_boot_on_the_same_code_adds_no_row(tmp_path):
    repo = _repo(tmp_path)
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    s = SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=1))
    assert not s["changed"] and not s["first"]
    assert len(SK.read_deploys(_sys(tmp_path))) == 1
    assert "code unchanged since the last recorded deploy" in SK.describe_deploy(s)


def test_a_code_change_records_the_files_and_the_new_note_only(tmp_path):
    repo = _repo(tmp_path)
    first = SK.record_deploy(_sys(tmp_path), repo, now=T0)
    pkg = repo / "src" / "ghost_agent"
    (pkg / "core" / "agent.py").write_text('"""The turn loop, changed."""\n')
    (pkg / "tools" / "new_tool.py").write_text("Y = 2\n")
    (pkg / "core" / "memory.py").unlink()
    (repo / "CHANGELOG.md").write_text(CHANGELOG.replace("## 2026-12-02", "## 2026-12-08 — Third thing\n"
                                                         "- the third change\n\n## 2026-12-02"))
    s = SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(days=1))
    assert s["changed"] and s["parent"] == first["version"] and s["version"] != first["version"]
    assert s["modified"] == ["core/agent.py"]
    assert s["added"] == ["tools/new_tool.py"]
    assert s["removed"] == ["core/memory.py"]
    assert s["notes"] == ["2026-12-08 — Third thing"]            # the baseline ones are not re-attached
    row = SK.read_deploys(_sys(tmp_path))[-1]
    assert row["parent"] == first["version"] and row["notes"] == s["notes"]
    assert SK.describe_deploy(s) == (f"version {s['version']} · 3 files changed since {first['version']} · "
                                     "1 changelog note")


def test_a_note_written_without_a_code_change_arrives_with_the_next_code_change(tmp_path):
    repo = _repo(tmp_path)
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    (repo / "CHANGELOG.md").write_text("## 2026-12-09 — Docs only\n- words\n\n" + CHANGELOG)
    s = SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=1))
    assert not s["changed"] and len(SK.read_deploys(_sys(tmp_path))) == 1
    out = SK.changes_text(_sys(tmp_path), now=T0 + dt.timedelta(hours=2))
    assert "2026-12-09 — Docs only [not deployed yet]" in out
    (repo / "src" / "ghost_agent" / "core" / "memory.py").write_text("X = 2\n")
    s = SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=3))
    assert s["notes"] == ["2026-12-09 — Docs only"] and s["modified"] == ["core/memory.py"]


def test_a_lost_file_list_is_said_not_guessed(tmp_path):
    repo = _repo(tmp_path)
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    (_sys(tmp_path) / "self" / "current.json").unlink()
    (repo / "src" / "ghost_agent" / "core" / "memory.py").write_text("X = 3\n")
    s = SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=1))
    row = SK.read_deploys(_sys(tmp_path))[-1]
    assert row["files_unknown"] is True and row["modified"] == [] and s["parent"] is not None
    assert "files changed are not known" in SK.changes_text(_sys(tmp_path), now=T0 + dt.timedelta(hours=2))


def test_old_snapshots_are_pruned_to_the_current_and_the_previous(tmp_path):
    repo = _repo(tmp_path)
    pkg = repo / "src" / "ghost_agent"
    contents = []
    for i in range(3):
        (pkg / "core" / "memory.py").write_text(f"X = {i}\n")
        SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=i))
        contents.append(SK.current(_sys(tmp_path))[0]["content"])
    assert len(set(contents)) == 3
    assert _snaps(tmp_path) == sorted(contents[1:])


def test_the_tool_reads_the_snapshot_not_the_live_tree(tmp_path):
    repo = _repo(tmp_path)
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    (repo / "src" / "ghost_agent" / "tools" / "memory.py").write_text("EDITED_AFTER_BOOT = 1\n")
    assert "_MEMBER_BLOCK" in SK.read_code(_sys(tmp_path), "tools/memory.py")
    assert ": 0 matching lines in 0 files. Nothing matched." in SK.search_code(_sys(tmp_path), "EDITED_AFTER_BOOT")


def test_symlinks_are_neither_hashed_nor_copied(tmp_path):
    repo = _repo(tmp_path)
    secret = tmp_path / "outside.py"
    secret.write_text("OUTSIDE_SECRET = 1\n")
    os.symlink(secret, repo / "src" / "ghost_agent" / "tools" / "leak.py")
    os.symlink(tmp_path, repo / "src" / "ghost_agent" / "linked_dir")
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    cur, snap = SK.current(_sys(tmp_path))
    assert "tools/leak.py" not in cur["files"] and not any(k.startswith("linked_dir") for k in cur["files"])
    assert not (snap / "src" / "ghost_agent" / "tools" / "leak.py").exists()
    assert "OUTSIDE_SECRET" not in SK.search_code(_sys(tmp_path), "OUTSIDE_SECRET").split("\n", 1)[1]


def test_the_version_moves_with_a_rename_and_with_content():
    base = {"a.py": "1" * 64, "b.py": "2" * 64}
    assert SK.version_of(base) == SK.version_of(dict(reversed(list(base.items()))))
    assert SK.version_of(base) != SK.version_of({"c.py": "1" * 64, "b.py": "2" * 64})
    assert SK.version_of(base) != SK.version_of({"a.py": "3" * 64, "b.py": "2" * 64})


def test_the_switch_records_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(SK.ENV, "0")
    assert SK.record_deploy_in_background(_sys(tmp_path), _repo(tmp_path)) is None
    assert not (_sys(tmp_path) / "self").exists()
    monkeypatch.setenv(SK.ENV, "1")
    t = SK.record_deploy_in_background(_sys(tmp_path), _repo(tmp_path, "repo2"))
    t.join(30)
    assert SK.read_deploys(_sys(tmp_path))


def test_the_boot_thread_logs_one_line_and_never_raises(tmp_path, monkeypatch):
    import ghost_agent.utils.logging as L
    lines = []
    monkeypatch.setattr(L, "pretty_log", lambda title, content, icon=None, level="INFO", **k:
                        lines.append((title, content, icon, level)))
    monkeypatch.delenv(SK.ENV, raising=False)
    t = SK.record_deploy_in_background(_sys(tmp_path), _repo(tmp_path))
    t.join(30)
    assert lines == [("Self Manifest", lines[0][1], L.Icons.SELF_DEPLOY, "INFO")]
    assert "first deploy record" in lines[0][1]
    lines.clear()
    t = SK.record_deploy_in_background(_sys(tmp_path), tmp_path / "no-such-repo")
    t.join(30)
    assert len(lines) == 1 and lines[0][3] == "WARNING" and "not recorded: FileNotFoundError" in lines[0][1]


def test_main_records_the_deploy_of_the_tree_it_runs_from():
    import ghost_agent.main as M
    repo = Path(M.__file__).resolve().parents[2]
    assert (repo / SK.CODE_REL / "main.py").is_file()             # the root main() hands over
    tree = ast.parse(Path(M.__file__).read_text())
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "record_deploy_in_background"]
    assert len(calls) == 1
    # review r1: AFTER the single-writer lock (a process about to exit 75 records nothing), inside a try
    lock = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and getattr(n.func, "id", getattr(n.func, "attr", "")) == "acquire_writer_lock"]
    assert len(lock) == 1 and calls[0].lineno > lock[0].lineno
    tries = [t for t in ast.walk(tree) if isinstance(t, ast.Try)
             and any(n is calls[0] for b in t.body for n in ast.walk(b))]
    assert tries and all(h.type is not None for h in tries[0].handlers)


# ── the changelog ────────────────────────────────────────────────────────

def test_parse_changelog_reads_entries_and_skips_a_bad_heading():
    text = ("# Changelog\nintro\n## 2026-12-02 — Good\n- a\n- b\n## Not a dated heading\n- stray\n"
            "## 2026-12-01 — Older\n- c\n# Appendix\nnot part of Older\n")
    assert SK.parse_changelog(text) == [
        {"id": "2026-12-02 — Good", "date": "2026-12-02", "title": "Good", "body": "- a\n- b"},
        {"id": "2026-12-01 — Older", "date": "2026-12-01", "title": "Older", "body": "- c"}]


def test_the_real_changelog_is_well_formed_and_newest_first():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    entries = SK.parse_changelog(text)
    headings = [ln for ln in text.splitlines() if ln.startswith("## ")]
    assert len(entries) == len(headings) >= 10                     # every heading parses
    assert len(set(headings)) == len(headings)                     # no heading repeated (ids stay plain)
    dates = [e["date"] for e in entries]
    assert dates == sorted(dates, reverse=True)
    for e in entries:
        dt.date.fromisoformat(e["date"])
        assert e["body"].strip(), e["id"]


# ── reading the code ─────────────────────────────────────────────────────

@pytest.fixture
def store(tmp_path):
    SK.record_deploy(_sys(tmp_path), _repo(tmp_path), now=T0)
    return _sys(tmp_path)


@pytest.mark.parametrize("raw,rel", [
    ("core/agent.py", "core/agent.py"), ("src/ghost_agent/core/agent.py", "core/agent.py"),
    ("ghost_agent/core/agent.py", "core/agent.py"), ("ghost_agent.core.agent", "core/agent.py"),
    ("core.agent", "core/agent.py"), ("./core/agent", "core/agent.py"), ("agent.py", "core/agent.py"),
    ("`core/agent.py`", "core/agent.py"), ("/src/ghost_agent/core/agent.py", "core/agent.py"),
])
def test_a_path_is_found_however_the_model_writes_it(store, raw, rel):
    _, snap = SK.current(store)
    assert SK.resolve_path(snap, raw) == (rel, [])


def _miss(fn, *a, **k) -> str:
    """A miss is raised (the tool declares it FAILED); its message."""
    with pytest.raises(SK.Miss) as e:
        fn(*a, **k)
    return str(e.value)


def test_a_shared_name_lists_the_files_and_a_miss_the_closest(store):
    _, snap = SK.current(store)
    assert SK.resolve_path(snap, "memory.py") == (None, ["core/memory.py", "tools/memory.py"])
    out = _miss(SK.read_code, store, "memory.py")
    assert "core/memory.py" in out and "tools/memory.py" in out and "No single file" in out
    assert "tools/memory.py" in _miss(SK.read_code, store, "tools/memroy.py")


@pytest.mark.parametrize("raw", ["../../etc/passwd", "core/../../outside.py", "/etc/passwd", "a\0b", ""])
def test_nothing_outside_the_snapshot_is_read(store, tmp_path, raw):
    (tmp_path / "outside.py").write_text("OUTSIDE = 1\n")
    out = _miss(SK.read_code, store, raw)
    assert "OUTSIDE" not in out and "passwd" not in out.split("'")[0]


def test_reading_a_window_numbers_the_lines_and_says_where_more_starts(store):
    out = SK.read_code(store, "core/agent.py", line=10, count=5)
    lines = out.splitlines()
    assert lines[0].startswith("My code: src/ghost_agent/core/agent.py, lines 10–14 of 402 (version ")
    assert lines[1:6] == [f"{i:>6}  line_{i - 2} = {i - 2}" for i in range(10, 15)]   # 3 docstring lines first
    assert lines[-1] == "(more: line=15)"
    tail = SK.read_code(store, "core/agent.py", line=400, count=50)
    assert "lines 400–402 of 402" in tail and "(more:" not in tail
    assert _miss(SK.read_code, store, "core/agent.py", line=999) == (
        "No line 999 in my code's src/ghost_agent/core/agent.py: it has 402 lines.")


def test_a_read_is_capped_in_lines_and_characters(store, tmp_path):
    out = SK.read_code(store, "core/agent.py", count=10_000)
    assert f"lines 1–{SK.READ_MAX_LINES} of" in out
    snap = SK.current(store)[1]
    big = snap / "src" / "ghost_agent" / "core" / "big.py"
    big.write_text(("x" * 400 + "\n") * 200)
    out = SK.read_code(store, "core/big.py", count=300)
    assert len(out) < SK.READ_MAX_CHARS + 400 and "(more: line=" in out
    assert "x" * SK.READ_LINE_CHARS + "…" in out and "x" * (SK.READ_LINE_CHARS + 1) not in out


def test_a_search_finds_lines_case_insensitively_with_their_place(store):
    out = SK.search_code(store, "member_block")
    lines = out.splitlines()
    assert lines[0].startswith("Search of my code for 'member_block' (version ")
    assert lines[0].endswith(": 1 matching line in 1 file.")
    assert 'tools/memory.py:2: _MEMBER_BLOCK = ("SYSTEM BLOCK: the profile is not available")' in lines


def test_a_search_names_files_whose_path_matches(store):
    out = SK.search_code(store, "memory")
    assert "Files whose path matches: core/memory.py, tools/memory.py" in out


def test_a_search_past_its_limit_counts_the_rest_by_file(store):
    out = SK.search_code(store, "line_", limit=3)
    assert ": 399 matching lines in 1 file." in out.splitlines()[0]
    assert len([l for l in out.splitlines() if l.startswith("core/agent.py:")]) == 3
    assert "(396 more not shown; by file: core/agent.py (399)." in out
    assert len([l for l in SK.search_code(store, "line_", limit=10_000).splitlines()
                if l.startswith("core/agent.py:")]) == SK.SEARCH_MAX_LIMIT


def test_a_search_needs_a_query_and_says_when_nothing_matched(store):
    assert _miss(SK.search_code, store, "  ").startswith("SYSTEM ERROR: 'query' is required")
    assert "Nothing matched." in SK.search_code(store, "zzz_nowhere")


def test_quoted_code_never_reads_as_the_tools_failure_or_refusal(store):
    """The code is full of `SYSTEM BLOCK:` and `Error:` lines; the turn loop reads a result's FIRST line
    for a failure or a refusal and, for a content tool, nothing else."""
    for out in (SK.search_code(store, "SYSTEM BLOCK"), SK.search_code(store, "Error"),
                SK.read_code(store, "tools/memory.py"), SK.manual_overview(store),
                SK.changes_text(store, now=T0)):
        assert not result_is_failure(out) and not result_is_rejection(out), out[:80]
        assert error_line(out, tool="introspect") == "", out[:80]


# ── the manual ───────────────────────────────────────────────────────────

def test_the_manual_overview_lists_features_and_packages(store):
    out = SK.manual_overview(store)
    assert out.startswith("My manual (version ")
    assert "- memory: Memory — Ghost keeps several kinds of memory." in out
    assert "- core (3 modules): agent, memory" in out and "- tools (2 modules): memory" in out
    assert "the code is right" in out
    assert SK.manual_overview(store, max_chars=50).endswith("\n…") and len(SK.manual_overview(store, 50)) <= 52


def test_a_feature_section_carries_its_four_parts_in_order(store):
    out = SK.manual_section(store, "Memory")
    assert out.startswith("My manual, Memory (version ")
    idx = [out.index(h) for h in ("What it does:", "How it works:", "Where it runs:", "Limits and switches:")]
    assert idx == sorted(idx)
    assert "- Profile: written into every chat." in out and "Chroma and a graph." in out
    assert "say remember" not in out and "pages" not in out and "x()" not in out     # Try it, Reference, script


def test_a_package_section_lists_its_modules_with_their_first_line(store):
    out = SK.manual_section(store, "ghost_agent.core")
    assert "- core/agent.py: The turn loop." in out and "Long second paragraph" not in out
    assert "- core/memory.py: Another memory." in out
    assert _miss(SK.manual_section, store, "nope").startswith("My manual has no part called 'nope'. Parts: memory, ")


def test_a_long_feature_section_is_cut_with_a_mark(tmp_path):
    repo = _repo(tmp_path)
    (repo / "docs" / "features" / "memory.html").write_text(
        '<h1>Memory</h1><h2 id="what">What it does</h2><p>' + "word " * 5000 + "</p>")
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    out = SK.manual_section(_sys(tmp_path), "memory")
    assert out.endswith("(cut; search my code for the rest)")
    assert len(out) <= SK.MANUAL_SECTION_MAX_CHARS + 40


def test_the_real_feature_pages_give_every_part():
    pages = sorted((ROOT / "docs" / "features").glob("*.html"))
    assert len(pages) >= 10
    for p in pages:
        f = SK.parse_feature_page(p.stem, p.read_text(encoding="utf-8"))
        assert f["title"] and f["subtitle"], p.name
        for sid, _ in SK.FEATURE_SECTIONS:
            assert len(f["sections"].get(sid, "")) > 20, (p.name, sid)


# ── what changed ─────────────────────────────────────────────────────────

def _two_deploys(tmp_path):
    repo = _repo(tmp_path)
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    (repo / "src" / "ghost_agent" / "core" / "memory.py").write_text("X = 9\n")
    (repo / "CHANGELOG.md").write_text("## 2026-12-09 — Third thing\n- new\n\n" + CHANGELOG)
    SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(days=1))
    (repo / "src" / "ghost_agent" / "core" / "agent.py").write_text("Z = 1\n")
    SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(days=2))
    return _sys(tmp_path)


def test_changes_are_one_timeline_newest_first(tmp_path):
    store = _two_deploys(tmp_path)
    rows = SK.read_deploys(store)
    out = SK.changes_text(store, now=T0 + dt.timedelta(days=3))
    blocks = out.split("\n\n")
    assert blocks[0].startswith("What changed in me, newest first (version ")
    assert "deploys recorded since 2026-12-08 10:00" in blocks[0]
    assert blocks[1] == f"2026-12-10 10:00 deploy {rows[2]['version']}: 1 file changed — core/agent.py"
    assert blocks[2] == f"2026-12-09 10:00 deploy {rows[1]['version']}: 1 file changed — core/memory.py"
    assert blocks[3] == (f"2026-12-09 — Third thing [arrived with deploy {rows[1]['version']} on 2026-12-09 10:00]"
                         "\n- new")
    assert blocks[4].startswith(f"2026-12-08 10:00 deploy {rows[0]['version']}: the first deploy on record")
    assert blocks[5] == "2026-12-02 — Second thing [dated 2026-12-02; written before my deploy record began, so no deploy time]\n- the second change"
    assert blocks[6].startswith("2026-11-30 — First thing [dated 2026-11-30; written before my deploy record began")


def test_changes_filter_by_text_hours_and_limit(tmp_path):
    store = _two_deploys(tmp_path)
    now = T0 + dt.timedelta(days=2, hours=1)
    out = SK.changes_text(store, query="AGENT.py", now=now)
    assert "core/agent.py" in out and "Third thing" not in out and "matching 'AGENT.py'" in out
    out = SK.changes_text(store, hours=20, now=now)
    assert "core/agent.py" in out and "core/memory.py" not in out and "Second thing" not in out
    # now = 12-10 11:00; 7 d 12 h back = 12-02 23:00, before 12-02's day ends (12-03 00:00)
    out = SK.changes_text(store, hours=24 * 7 + 12, now=now)
    assert "2026-12-02 — Second thing" in out            # a dated entry counts to the end of its day
    assert "2026-12-02 — Second thing" not in SK.changes_text(store, hours=24 * 7 + 10, now=now)
    assert "2026-11-30 — First thing" not in SK.changes_text(store, hours=24 * 8 + 9, now=now)
    out = SK.changes_text(store, limit=2, now=now)
    assert out.count("\n\n") == 3 and "(4 older not shown in full; limit up to 40 gives more in full; " in out
    assert "\n- 2026-12-02 — Second thing\n- 2026-11-30 — First thing\n" in out        # §5BJ: named, not only counted
    assert SK.changes_text(store, query="zzz", now=now).endswith("\nNothing matches.")


def test_nothing_recorded_is_not_ready(tmp_path):
    for fn, args in ((SK.manual_overview, ()), (SK.search_code, ("x",)), (SK.read_code, ("a.py",)),
                     (SK.changes_text, ())):
        with pytest.raises(SK.NotReady):
            fn(_sys(tmp_path), *args)


# ── through the tool ─────────────────────────────────────────────────────

async def test_the_owner_reads_all_three_in_private(store, tmp_path):
    ctx = _ctx(tmp_path)
    out = await tool_introspect(action="manual", context=ctx)
    assert out.startswith("My manual (version ")
    out = await tool_introspect(action="manual", section="memory", context=ctx)
    assert out.startswith("My manual, Memory (")
    out = await tool_introspect(action="code", query="_MEMBER_BLOCK", context=ctx)
    assert out.startswith("Search of my code for '_MEMBER_BLOCK'")
    out = await tool_introspect(action="code", path="tools/memory.py", line=2, limit=1, context=ctx)
    assert out.startswith("My code: src/ghost_agent/tools/memory.py, lines 2–2 of 4")
    out = await tool_introspect(action="code", path="  ", query="X = 1", context=ctx)
    assert out.startswith("Search of my code for 'X = 1'")              # a blank path is no path
    out = await tool_introspect(action="changes", context=ctx)
    assert out.startswith("What changed in me, newest first")


@pytest.mark.parametrize("action,kw", [("manual", {}), ("code", {"query": "SYSTEM BLOCK"}), ("changes", {})])
async def test_a_member_and_a_public_surface_are_refused(store, tmp_path, action, kw):
    ctx = _ctx(tmp_path)
    tok = requester_role_context.set(REQUESTER_MEMBER)
    try:
        out = await tool_introspect(action=action, context=ctx, **kw)
    finally:
        requester_role_context.reset(tok)
    assert out.status is OutcomeStatus.REJECTED and out.reason_code == "owner_data_blocked"
    assert "version" not in str(out)
    tok = reply_surface_context.set(SURFACE_PUBLIC)
    try:
        out = await tool_introspect(action=action, context=ctx, **kw)
    finally:
        reply_surface_context.reset(tok)
    assert out.status is OutcomeStatus.REJECTED and out.reason_code == "owner_data_blocked"
    assert str(out) == I.SELF_KNOWLEDGE_PUBLIC_REFUSAL.format(action=action)
    assert "my own code" in str(out) and I.PRIVATE_ONLY in str(out)


async def test_no_record_tells_the_model_not_to_answer_from_memory(tmp_path):
    out = await tool_introspect(action="code", query="x", context=_ctx(tmp_path))
    assert out == I.SELF_KNOWLEDGE_NOT_READY.format(why="no record of my code yet")
    assert "do not describe my code from memory" in out
    out = await tool_introspect(action="manual", context=SimpleNamespace())
    assert out == I.SELF_KNOWLEDGE_NOT_READY.format(why="I cannot find my store")


async def test_a_reader_that_breaks_is_a_declared_failure(store, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk gone")
    monkeypatch.setattr(SK, "changes_text", boom)
    out = await tool_introspect(action="changes", context=_ctx(tmp_path))
    assert out.status is OutcomeStatus.FAILED and str(out) == "Code read failed: changes: OSError: disk gone"
    assert out.reason_code == "tool_exception" and out.world_changed is False


def test_the_three_actions_are_private_reads_with_step_verbs():
    from ghost_agent.core import progress as P
    for a in ("manual", "code", "changes"):
        assert a in I._VALID_ACTIONS and a in I.SELF_KNOWLEDGE_ACTIONS and a not in I.WRITE_ACTIONS
        assert I.ACTION_ON_PUBLIC[a] == I.SURFACE_PRIVATE
        assert not I.is_write_call({"action": a})
        assert P.summary({P.tool_key("introspect", {"action": a}): 1}) != P.summary({"introspect": 1})


def test_the_definition_and_the_prompt_route_to_them():
    from ghost_agent.core.prompts import SYSTEM_PROMPT
    from ghost_agent.tools import registry as R
    fn = next(d for d in R.TOOL_DEFINITIONS if d["function"]["name"] == "introspect")["function"]
    props = fn["parameters"]["properties"]
    assert {"manual", "code", "changes"} <= set(props["action"]["enum"])
    assert props["path"]["type"] == "string" and props["line"]["type"] == "integer"
    assert "never from memory" in fn["description"]
    rule = next(l for l in SYSTEM_PROMPT.split("\n") if l.startswith("- SELF SURFACE:"))
    for word in ("`manual`", "`code`", "`changes`", "never describe your internals from memory"):
        assert word in rule


# ── the self-analysis prompt ─────────────────────────────────────────────

class _LLM:
    def __init__(self):
        self.payloads = []

    async def chat_completion(self, payload, **kw):
        self.payloads.append(payload)
        return {"choices": [{"message": {"content": "analysis"}}]}


async def test_the_self_analysis_is_grounded_on_the_manual(store, tmp_path):
    from ghost_agent.core import project_advancer as PA
    llm = _LLM()
    ctx = SimpleNamespace(memory_dir=str(store / "memory"), llm_client=llm, args=None)
    assert await PA._generate_self_analysis(ctx, "analyse your own memory") == "analysis"
    content = llm.payloads[0]["messages"][0]["content"]
    assert content.startswith(PA.SELF_MANUAL_LEAD + "My manual (version ")
    assert "- memory: Memory — Ghost keeps several kinds of memory." in content
    assert content.index(PA._SELF_ANALYSIS_PROMPT) > content.index("My manual")
    assert content.endswith("analyse your own memory")


async def test_without_a_record_the_self_analysis_runs_as_before(tmp_path):
    from ghost_agent.core import project_advancer as PA
    llm = _LLM()
    ctx = SimpleNamespace(memory_dir=str(tmp_path / "system" / "memory"), llm_client=llm, args=None)
    assert await PA._generate_self_analysis(ctx, "analyse yourself") == "analysis"
    assert llm.payloads[0]["messages"][0]["content"] == PA._SELF_ANALYSIS_PROMPT + "analyse yourself"


# ── review r1 pins ───────────────────────────────────────────────────────

def test_r1_a_torn_last_line_does_not_swallow_the_next_row(tmp_path):
    repo = _repo(tmp_path)
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    log = _sys(tmp_path) / "self" / SK.DEPLOYS_FILE
    log.write_text(log.read_text() + '{"version": "torn', encoding="utf-8")       # a crash mid-append
    (repo / "src" / "ghost_agent" / "core" / "memory.py").write_text("X = 2\n")
    s = SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=1))
    rows = SK.read_deploys(_sys(tmp_path))
    assert s["changed"] and len(rows) == 2 and rows[-1]["version"] == s["version"]
    assert rows[-1]["modified"] == ["core/memory.py"]


def test_r1_two_processes_booting_at_once_write_one_row(tmp_path):
    import subprocess, sys
    repo = _repo(tmp_path)
    code = ("import sys; from ghost_agent.core import self_knowledge as SK; "
            "SK.record_deploy(sys.argv[1], sys.argv[2])")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    procs = [subprocess.Popen([sys.executable, "-c", code, str(_sys(tmp_path)), str(repo)], env=env)
             for _ in range(4)]
    assert [p.wait(120) for p in procs] == [0, 0, 0, 0]
    assert len(SK.read_deploys(_sys(tmp_path))) == 1
    assert len(_snaps(tmp_path)) == 1                         # no build dir left, none pruned mid-build


def test_r1_the_record_holds_the_store_lock(tmp_path, monkeypatch):
    import fcntl
    held = []
    real = SK._build_snapshot

    def spy(store, *a, **k):
        with open(store / SK.LOCK_FILE, "a") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append(False)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except BlockingIOError:
                held.append(True)
        return real(store, *a, **k)
    monkeypatch.setattr(SK, "_build_snapshot", spy)
    SK.record_deploy(_sys(tmp_path), _repo(tmp_path), now=T0)
    assert held == [True]


def test_r1_prune_spares_a_young_build_dir_and_removes_an_old_one(tmp_path):
    import time
    store = _sys(tmp_path) / "self"
    snaps = store / SK.SNAPSHOTS_DIRNAME
    for name in ("keep", "old", ".build-young-1", ".build-dead-2"):
        (snaps / name).mkdir(parents=True)
    old = time.time() - 2 * SK._BUILD_DIR_GRACE_S
    os.utime(snaps / ".build-dead-2", (old, old))
    assert SK._prune_snapshots(store, ["keep"]) == 2
    assert sorted(p.name for p in snaps.iterdir()) == [".build-young-1", "keep"]


def test_r1_a_snapshot_cut_short_is_replaced_not_a_boot_failure(tmp_path):
    repo = _repo(tmp_path)
    s = SK.record_deploy(_sys(tmp_path), repo, now=T0)
    snap = _sys(tmp_path) / "self" / SK.SNAPSHOTS_DIRNAME / s["snapshot"]
    (snap / SK.MANUAL_FILE).unlink()                              # a crash before the manual was written
    SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=1))
    assert (snap / SK.MANUAL_FILE).is_file()
    assert SK.manual_overview(_sys(tmp_path)).startswith("My manual (version ")


def test_r1_the_tree_is_read_once_per_record(tmp_path, monkeypatch):
    calls = []
    real = SK.read_code_tree
    monkeypatch.setattr(SK, "read_code_tree", lambda root: calls.append(1) or real(root))
    monkeypatch.setattr(SK, "hash_code", lambda root: pytest.fail("a second pass over the tree"))
    SK.record_deploy(_sys(tmp_path), _repo(tmp_path), now=T0)
    assert calls == [1]


def test_r1_a_lost_deploy_log_restarts_honestly_and_still_diffs(tmp_path):
    repo = _repo(tmp_path)
    first = SK.record_deploy(_sys(tmp_path), repo, now=T0)
    (_sys(tmp_path) / "self" / SK.DEPLOYS_FILE).unlink()
    (repo / "src" / "ghost_agent" / "core" / "memory.py").write_text("X = 3\n")
    s = SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=1))
    assert s["restarted"] and not s["first"] and s["parent"] == first["version"]
    row = SK.read_deploys(_sys(tmp_path))[0]
    assert row["restarted"] and row["modified"] == ["core/memory.py"]
    assert "restarted" in SK.describe_deploy(s)
    out = SK.changes_text(_sys(tmp_path), now=T0 + dt.timedelta(hours=2))
    assert "deploy record restarted here" in out and "the first deploy on record" not in out
    # unchanged code after the loss: a restart row, no false "no file changed"
    (_sys(tmp_path) / "self" / SK.DEPLOYS_FILE).unlink()
    s2 = SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=3))
    assert s2["restarted"] and s2["parent"] is None
    assert "no file changed" not in SK.changes_text(_sys(tmp_path), now=T0 + dt.timedelta(hours=4))


def test_r1_readers_serve_only_this_starts_record(store, monkeypatch):
    SK.current(store)
    monkeypatch.setattr(SK, "BOOT_ID", "another-process")
    with pytest.raises(SK.NotReady, match="this start has not recorded"):
        SK.current(store)


def test_r1_readers_are_off_with_the_switch(store, monkeypatch):
    monkeypatch.setenv(SK.ENV, "0")
    with pytest.raises(SK.NotReady, match="switched off"):
        SK.read_code(store, "core/agent.py")


async def test_r1_the_tool_with_the_switch_off_serves_no_old_copy(store, tmp_path, monkeypatch):
    monkeypatch.setenv(SK.ENV, "0")
    for action in ("manual", "code", "changes"):
        out = await tool_introspect(action=action, query="line_", context=_ctx(tmp_path))
        assert out.status is OutcomeStatus.FAILED and out.reason_code == "self_knowledge_not_ready"
        assert "line_" not in str(out) and "switched off" in str(out)


def test_r1_a_repeated_changelog_heading_gets_its_own_id():
    text = "## 2026-12-02 — Fix\n- a\n## 2026-12-01 — Fix\n- b\n## 2026-12-02 — Fix\n- c\n"
    assert [e["id"] for e in SK.parse_changelog(text)] == [         # the OLDEST keeps the plain id
        "2026-12-02 — Fix #2", "2026-12-01 — Fix", "2026-12-02 — Fix"]
    # r3: a real title that looks like a numbered duplicate never collides
    text2 = "## 2026-12-02 — Fix #2\n- real\n## 2026-12-02 — Fix\n- a\n## 2026-12-02 — Fix\n- b\n"
    ids = [e["id"] for e in SK.parse_changelog(text2)]
    assert len(set(ids)) == 3 and ids[2] == "2026-12-02 — Fix"


def test_r1_a_note_written_after_the_last_deploy_is_on_top(tmp_path):
    repo = _repo(tmp_path)
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    (repo / "src" / "ghost_agent" / "core" / "memory.py").write_text("X = 4\n")
    SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=5))
    snap = SK.current(_sys(tmp_path))[1]
    (snap / SK.CHANGELOG_NAME).write_text(CHANGELOG.replace(
        "## 2026-12-02", "## 2026-12-07 — Written later\n- pending\n\n## 2026-12-02"))
    out = SK.changes_text(_sys(tmp_path), now=T0 + dt.timedelta(hours=6))
    body = [ln for ln in out.splitlines()[1:] if ln.strip()]
    assert "Written later" in body[0] and "not deployed yet" in body[0]


def test_r1_a_query_finds_a_deploy_by_a_file_past_the_ten_named(tmp_path):
    repo = _repo(tmp_path)
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    for i in range(14):
        (repo / "src" / "ghost_agent" / "tools" / f"t{i:02d}.py").write_text(f"N = {i}\n")
    SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=1))
    out = SK.changes_text(_sys(tmp_path), query="t13.py", now=T0 + dt.timedelta(hours=2))
    assert "deploy " in out and "+4 more" in out
    (repo / "src" / "ghost_agent" / "tools" / "t13.py").unlink()
    SK.record_deploy(_sys(tmp_path), repo, now=T0 + dt.timedelta(hours=3))
    gone = SK.changes_text(_sys(tmp_path), query="t13", now=T0 + dt.timedelta(hours=4))
    assert gone.count(" deploy ") == 2


@pytest.mark.parametrize("name", ["core", "ghost_agent.core", "ghost_agent/core", "src/ghost_agent/core",
                                  "core/agent.py"])
def test_r1_a_package_is_found_by_any_spelling(store, name):
    assert SK.manual_section(store, name).startswith("My manual, package core (")


def test_r1_a_package_section_and_the_overview_are_capped(store, monkeypatch):
    monkeypatch.setattr(SK, "MANUAL_SECTION_MAX_CHARS", 40)
    assert SK.manual_section(store, "core").endswith("(cut; search my code for the rest)")
    monkeypatch.setattr(SK, "MANUAL_OVERVIEW_MAX_CHARS", 60)
    assert SK.manual_overview(store).endswith("\n…") and len(SK.manual_overview(store)) <= 62


@pytest.mark.parametrize("hours", [0, -3, "soon", float("nan")])
def test_r1_a_bad_hours_is_named_not_silently_dropped(store, hours):
    out = SK.changes_text(store, hours=hours, now=T0)
    assert "ignored (it must be a positive number)" in out.splitlines()[0]


def test_r1_the_header_names_the_hours_actually_used(store):
    out = SK.changes_text(store, hours=10 ** 9, now=T0)
    assert f"last {SK.CHANGES_MAX_HOURS:g} hours" in out.splitlines()[0]


def test_r1_a_file_that_cannot_be_read_is_counted(store):
    f = SK.current(store)[1] / "src" / "ghost_agent" / "core" / "memory.py"
    f.chmod(0)
    try:
        out = SK.search_code(store, "line_")
    finally:
        f.chmod(0o644)
    assert "1 file could not be read" in out


# the turn loop and the corpus read the DECLARED status, not the source text

_SOURCE = ('My code: src/ghost_agent/sandbox/jobs.py\n'
           '    raise RuntimeError("SYSTEM ERROR: x")\nTraceback (most recent call last)\n'
           'Error: y\n--- COMMAND RESULT --- [promoted]\nstill running in the background, they were NOT cancelled\n')


def _ok(text=_SOURCE, action="code"):
    from ghost_agent.tools.outcome import ToolOutcome
    return ToolOutcome.ok(text, world_changed=False, call_args={"action": action})


def test_r1_a_code_read_quoting_system_error_gets_no_failure_banner():
    from ghost_agent.core.agent import _result_failure_shaped
    assert _result_failure_shaped(str(_ok()), False, _ok()) is False


def test_r1_the_corpus_sniffer_reads_a_code_read_as_content():
    from ghost_agent.distill.outcome_heuristics import looks_like_tool_error, tool_failure_flags
    assert looks_like_tool_error(_ok(), "introspect") is False
    assert looks_like_tool_error(str(_ok()), "introspect") is False       # a stored row, its status lost
    assert tool_failure_flags([{"name": "introspect", "content": _ok()}]) == [False]


def test_r1_a_declared_read_quoting_job_banners_is_not_unresolved():
    from ghost_agent.distill.outcome_heuristics import is_unresolved_tool_result
    from ghost_agent.tools.outcome import ToolOutcome
    assert is_unresolved_tool_result(_ok()) is False
    assert is_unresolved_tool_result(ToolOutcome.unresolved("anything")) is True
    assert is_unresolved_tool_result("still running in the background … were NOT cancelled") is True


def test_r1_a_code_read_awaits_the_repair_verdict_other_introspect_does_not():
    from ghost_agent.core.agent import _reads_own_code, _should_await_repair_verdict
    from ghost_agent.tools.outcome import ToolOutcome
    for action in ("manual", "code", "changes"):
        row = {"name": "introspect", "content": _ok(action=action)}
        assert _reads_own_code(row)
        assert _should_await_repair_verdict(10.0, row, False) is True
    mood = {"name": "introspect", "content": ToolOutcome.ok("Mood: even", call_args={"action": "mood"})}
    assert not _reads_own_code(mood) and _should_await_repair_verdict(10.0, mood, False) is False
    assert not _reads_own_code({"name": "introspect", "content": "plain text"})


async def test_r1_every_result_is_declared(store, tmp_path):
    cases = [dict(action="manual"), dict(action="manual", section="memory"), dict(action="code", query="line_"),
             dict(action="code", path="core/agent.py"), dict(action="changes")]
    for kw in cases:
        out = await tool_introspect(context=_ctx(tmp_path), **kw)
        assert out.declared and out.status is OutcomeStatus.OK and out.world_changed is False, kw
    for kw in (dict(action="code", path="nope.py"), dict(action="code", query=" "),
               dict(action="manual", section="nope"), dict(action="code", path="core/agent.py", line=9999)):
        out = await tool_introspect(context=_ctx(tmp_path), **kw)
        assert out.status is OutcomeStatus.FAILED and out.reason_code == "self_knowledge_miss", kw


# ── review r2 pins ───────────────────────────────────────────────────────

def _deploy_with(repo, sysd, changelog, n, at):
    (repo / "CHANGELOG.md").write_text(changelog)
    (repo / "src" / "ghost_agent" / "core" / "memory.py").write_text(f"X = {n}\n")
    SK.record_deploy(sysd, repo, now=at)


def test_r2_a_repeated_heading_written_on_top_keeps_every_note_with_its_own_deploy(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    one = "## 2026-12-08 — Fixes\n- old body\n"
    two = "## 2026-12-08 — Fixes\n- NEW body\n\n" + one
    three = "## 2026-12-08 — Fixes\n- NEWEST body\n\n" + two
    _deploy_with(repo, sysd, one, 1, T0)
    _deploy_with(repo, sysd, two, 2, T0 + dt.timedelta(hours=1))
    _deploy_with(repo, sysd, three, 3, T0 + dt.timedelta(hours=2))
    v = [r["version"] for r in SK.read_deploys(sysd)]
    out = SK.changes_text(sysd, now=T0 + dt.timedelta(hours=3))
    blocks = {b.split("\n")[1]: b.split("\n")[0] for b in out.split("\n\n") if "body" in b}
    assert "before my deploy record began" in blocks["- old body"]
    assert f"arrived with deploy {v[1]}" in blocks["- NEW body"]
    assert f"arrived with deploy {v[2]}" in blocks["- NEWEST body"]


def test_r2_the_changes_answer_and_echoed_arguments_are_bounded(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    big = "".join(f"## 2026-11-{d:02d} — Entry {d}\n" + ("word " * 100_000) + "\n\n" for d in range(28, 0, -1))
    _deploy_with(repo, sysd, big, 1, T0)
    out = SK.changes_text(sysd, limit=40, now=T0)
    assert len(out) <= SK.CHANGES_MAX_CHARS + 200 and "… (cut)" in out and "older not shown" in out
    assert len(SK.changes_text(sysd, query="q" * 200_000, now=T0)) < 2000
    assert len(SK.changes_text(sysd, hours="h" * 200_000, now=T0)) < SK.CHANGES_MAX_CHARS + 400
    for fn, arg in ((SK.read_code, "z" * 200_000), (SK.manual_section, "z" * 200_000)):
        with pytest.raises(SK.Miss) as e:
            fn(sysd, arg)
        assert len(str(e.value)) < 2000


def test_r2_a_restarted_record_still_knows_which_notes_are_new(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    SK.record_deploy(sysd, repo, now=T0)
    (sysd / "self" / SK.DEPLOYS_FILE).unlink()
    _deploy_with(repo, sysd, "## 2026-12-09 — Brand new\n- fresh\n\n" + CHANGELOG, 5, T0 + dt.timedelta(days=1))
    row = SK.read_deploys(sysd)[0]
    assert row["restarted"] and row["notes"] == ["2026-12-09 — Brand new"]
    assert "2026-12-09 — Brand new" not in row["baseline"]
    assert "Brand new [arrived with deploy" in SK.changes_text(sysd, now=T0 + dt.timedelta(days=2))


def test_r5_a_row_lost_to_a_power_loss_is_written_again_at_this_starts_time(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    SK.record_deploy(sysd, repo, now=T0)
    log = sysd / "self" / SK.DEPLOYS_FILE
    keep = log.read_text()
    _deploy_with(repo, sysd, CHANGELOG, 7, T0 + dt.timedelta(hours=1))
    log.write_text(keep)                                            # power loss: the V2 row never reached disk
    SK.record_deploy(sysd, repo, now=T0 + dt.timedelta(hours=9))
    rows = SK.read_deploys(sysd)
    assert len(rows) == 2 and rows[-1]["at"] == (T0 + dt.timedelta(hours=9)).isoformat(timespec="seconds")
    assert rows[-1]["files_unknown"]


def test_r2_the_append_is_synced_before_current_json(tmp_path, monkeypatch):
    import fcntl
    seen = []
    real_fsync, real_write = os.fsync, SK._write_json_atomic

    def fsync(fd):
        seen.append("fsync:" + Path(fcntl.fcntl(fd, fcntl.F_GETPATH, b"\0" * 1024).rstrip(b"\0").decode()).name)
        return real_fsync(fd)
    monkeypatch.setattr(SK.os, "fsync", fsync)
    monkeypatch.setattr(SK, "_write_json_atomic", lambda p, o: seen.append(p.name) or real_write(p, o))
    SK.record_deploy(_sys(tmp_path), _repo(tmp_path), now=T0)
    assert seen.index("fsync:" + SK.DEPLOYS_FILE) < seen.index(SK.CURRENT_FILE)


def test_r2_a_clock_set_back_keeps_the_running_deploy_on_top(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    SK.record_deploy(sysd, repo, now=T0)
    back = T0 - dt.timedelta(days=400)
    _deploy_with(repo, sysd, "## 2026-12-09 — Later\n- after\n\n" + CHANGELOG, 2, back)
    v2 = SK.read_deploys(sysd)[-1]["version"]
    out = SK.changes_text(sysd, now=T0 + dt.timedelta(hours=1))
    body = out.split("\n\n")[1:]
    assert f"deploy {v2}" in body[0] and "Later" in body[1]
    # r3: the hours filter reads the time each line SHOWS (the clamp orders only)
    assert f"deploy {v2}" not in SK.changes_text(sysd, hours=5, now=T0 + dt.timedelta(hours=1))


def test_r2_a_query_reads_the_entry_not_its_label(store):
    out = SK.changes_text(store, query="began", now=T0)
    assert "Nothing matches." in out
    assert "First thing" in SK.changes_text(store, query="first change", now=T0)


def test_r2_a_file_where_the_snapshot_should_be_does_not_block_the_boot(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    s = SK.record_deploy(sysd, repo, now=T0)
    snap = sysd / "self" / SK.SNAPSHOTS_DIRNAME / s["snapshot"]
    import shutil
    shutil.rmtree(snap)
    snap.write_text("junk")
    SK.record_deploy(sysd, repo, now=T0 + dt.timedelta(hours=1))
    assert (snap / SK.MANUAL_FILE).is_file()


async def test_r2_the_self_analysis_on_a_public_surface_or_for_a_member_gets_no_manual(store, tmp_path):
    from ghost_agent.core import project_advancer as PA
    for var, val in ((reply_surface_context, SURFACE_PUBLIC), (requester_role_context, REQUESTER_MEMBER)):
        llm = _LLM()
        ctx = SimpleNamespace(memory_dir=str(store / "memory"), llm_client=llm, args=None)
        tok = var.set(val)
        try:
            assert await PA._generate_self_analysis(ctx, "analyse yourself") == "analysis"
        finally:
            var.reset(tok)
        assert llm.payloads[0]["messages"][0]["content"] == PA._SELF_ANALYSIS_PROMPT + "analyse yourself"


def test_r2_a_refused_or_failed_code_read_does_not_wait_for_a_verdict():
    from ghost_agent.core.agent import _reads_own_code, _should_await_repair_verdict
    from ghost_agent.tools.outcome import ToolOutcome
    for out in (ToolOutcome.rejected("SYSTEM BLOCK: private only", reason_code="owner_data_blocked",
                                     call_args={"action": "code"}),
                ToolOutcome.failed("No file of my code is called 'x'.", reason_code="self_knowledge_miss",
                                   call_args={"action": "code"})):
        row = {"name": "introspect", "content": out}
        assert not _reads_own_code(row) and _should_await_repair_verdict(10.0, row, False) is False


def test_r2_the_loops_action_reader_agrees_with_the_declared_status():
    from ghost_agent.core.agent import _action_failed
    from ghost_agent.tools.outcome import ToolOutcome
    assert _action_failed(_ok(), "introspect") is False
    assert _action_failed(ToolOutcome.failed("No file of my code is called 'x'.", world_changed=False,
                                             reason_code="self_knowledge_miss"), "introspect") is True


# ── review r3 pins ───────────────────────────────────────────────────────

def test_r4_a_crash_between_the_row_and_current_json_invents_no_rollback(tmp_path, monkeypatch):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    _deploy_with(repo, sysd, CHANGELOG, 1, T0)                                          # A
    real = SK._write_json_atomic

    def die(path, obj):
        if path.name == SK.CURRENT_FILE:
            raise OSError("killed")                                                     # after the row, before current
        return real(path, obj)
    monkeypatch.setattr(SK, "_write_json_atomic", die)
    with pytest.raises(OSError):
        _deploy_with(repo, sysd, "## 2026-12-09 — Beta\n- b\n\n" + CHANGELOG, 2, T0 + dt.timedelta(hours=1))   # B
    monkeypatch.setattr(SK, "_write_json_atomic", real)
    SK.record_deploy(sysd, repo, now=T0 + dt.timedelta(hours=2))                         # B again
    a, b = SK.read_deploys(sysd)
    assert b["parent"] == a["version"] and b["notes"] == ["2026-12-09 — Beta"]
    (repo / "src" / "ghost_agent" / "tools" / "new.py").write_text("N = 1\n")
    SK.record_deploy(sysd, repo, now=T0 + dt.timedelta(hours=3))                         # C
    rows = SK.read_deploys(sysd)
    assert len(rows) == 3 and rows[2]["parent"] == b["version"] and rows[2]["added"] == ["tools/new.py"]
    assert [r["version"] for r in rows].count(a["version"]) == 1                         # no phantom rollback


def test_r4_a_row_lost_to_a_power_loss_is_a_stated_limit_not_a_false_diff(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    _deploy_with(repo, sysd, CHANGELOG, 1, T0)                                          # A
    log = sysd / "self" / SK.DEPLOYS_FILE
    keep = log.read_text()
    _deploy_with(repo, sysd, CHANGELOG, 2, T0 + dt.timedelta(hours=1))                  # B (row lost)
    log.write_text(keep)
    _deploy_with(repo, sysd, CHANGELOG, 3, T0 + dt.timedelta(hours=2))                  # C
    c = SK.read_deploys(sysd)[-1]
    assert c["files_unknown"] and c["modified"] == []                                   # never a diff against A
    assert "the files changed are not known" in SK.changes_text(sysd, now=T0 + dt.timedelta(hours=3))


def test_r3_a_pending_note_sits_above_deploys_recorded_by_a_clock_that_ran_ahead(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    SK.record_deploy(sysd, repo, now=T0 + dt.timedelta(hours=8))                         # clock ahead
    _deploy_with(repo, sysd, CHANGELOG, 2, T0)
    snap = SK.current(sysd)[1]
    (snap / SK.CHANGELOG_NAME).write_text("## 2026-12-08 — Pending\n- p\n\n" + CHANGELOG)
    out = SK.changes_text(sysd, now=T0 + dt.timedelta(hours=1))
    assert "Pending [not deployed yet]" in out.split("\n\n")[1]
    v2 = SK.read_deploys(sysd)[-1]["version"]
    assert f"deploy {v2}" in SK.changes_text(sysd, hours=2, now=T0 + dt.timedelta(hours=1))


def test_r3_the_changes_answer_never_passes_its_cap(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    _deploy_with(repo, sysd, "## 2026-11-01 — " + "t" * 100_000 + "\n- x\n\n" + CHANGELOG, 1, T0)
    out = SK.changes_text(sysd, query="t", hours="h" * 5000, now=T0)
    assert len(out) <= SK.CHANGES_MAX_CHARS
    only = SK.changes_text(sysd, query="tttttttt", now=T0).split("\n\n")
    assert len(only) == 2 and only[1].endswith(" … (cut)")        # an item over the room says it was cut


def test_r3_the_loops_unresolved_check_reads_a_declared_status_not_the_text():
    from ghost_agent.core.agent import _loop_result_unresolved
    from ghost_agent.distill.outcome_heuristics import is_unresolved_tool_result as U
    from ghost_agent.tools.outcome import ToolOutcome
    assert _loop_result_unresolved(_ok(), str(_ok()), U) is False
    assert _loop_result_unresolved(ToolOutcome.unresolved("job"), "job", U) is True
    plain = ToolOutcome.coerce(str(_ok()))                         # undeclared: the text still counts
    assert _loop_result_unresolved(plain, str(_ok()), U) is True


async def test_r3_the_manual_in_the_self_analysis_prompt_is_capped(store, tmp_path, monkeypatch):
    from ghost_agent.core import project_advancer as PA
    monkeypatch.setattr(SK, "PROMPT_MANUAL_MAX_CHARS", 80)
    llm = _LLM()
    ctx = SimpleNamespace(memory_dir=str(store / "memory"), llm_client=llm, args=None)
    await PA._generate_self_analysis(ctx, "analyse yourself")
    content = llm.payloads[0]["messages"][0]["content"]
    manual = content[len(PA.SELF_MANUAL_LEAD):content.index(PA._SELF_ANALYSIS_PROMPT)]
    assert len(manual.strip()) <= 82 and manual.strip().endswith("…")


def test_r4_a_full_answer_with_its_trailer_stays_inside_the_cap(store):
    """Item sizes are swept so that, for some size, the shown items end right at the cap — where a
    trailer counted outside the budget would push the answer over it."""
    snap = SK.current(store)[1]
    for size in range(1700, 2001, 7):
        log = "".join(f"## 2026-11-{d:02d} — E{d}\n" + ("w" * size) + "\n\n" for d in range(28, 0, -1))
        (snap / SK.CHANGELOG_NAME).write_text(log)
        out = SK.changes_text(store, limit=40, now=T0)
        assert "older not shown" in out and len(out) <= SK.CHANGES_MAX_CHARS, size


# ── review r5 pins ───────────────────────────────────────────────────────

def test_r5_a_rollback_after_a_crash_past_the_append_is_dated_now(tmp_path, monkeypatch):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    _deploy_with(repo, sysd, CHANGELOG, 1, T0)                                          # v1 09:00
    real = SK._write_json_atomic
    monkeypatch.setattr(SK, "_write_json_atomic", lambda p, o: (_ for _ in ()).throw(OSError("killed"))
                        if p.name == SK.CURRENT_FILE else real(p, o))
    with pytest.raises(OSError):
        _deploy_with(repo, sysd, CHANGELOG, 2, T0 + dt.timedelta(hours=1))              # v2 killed after the row
    monkeypatch.setattr(SK, "_write_json_atomic", real)
    _deploy_with(repo, sysd, CHANGELOG, 1, T0 + dt.timedelta(hours=2))                  # roll back to v1
    rows = SK.read_deploys(sysd)
    assert [r["version"] for r in rows] == [rows[0]["version"], rows[1]["version"], rows[0]["version"]]
    assert rows[2]["at"] == (T0 + dt.timedelta(hours=2)).isoformat(timespec="seconds")
    out = SK.changes_text(sysd, hours=0.5, now=T0 + dt.timedelta(hours=2, minutes=5))
    assert f"deploy {rows[0]['version']}" in out


def test_r5_the_boot_line_says_files_unknown_not_zero():
    line = SK.describe_deploy({"version": "v2", "parent": "v1", "changed": True, "files_unknown": True,
                               "added": [], "removed": [], "modified": [], "notes": ["x"]})
    assert "not known" in line and "0 files" not in line


def test_r5_a_lost_log_on_the_same_version_leaves_a_new_note_pending(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    SK.record_deploy(sysd, repo, now=T0)
    (sysd / "self" / SK.DEPLOYS_FILE).unlink()
    (repo / "CHANGELOG.md").write_text("## 2026-12-09 — Words only\n- w\n\n" + CHANGELOG)
    SK.record_deploy(sysd, repo, now=T0 + dt.timedelta(hours=1))
    row = SK.read_deploys(sysd)[0]
    assert row["restarted"] and row["notes"] == [] and "2026-12-09 — Words only" not in row["baseline"]
    assert "Words only [not deployed yet]" in SK.changes_text(sysd, now=T0 + dt.timedelta(hours=2))


def test_r5_a_temp_file_left_by_a_killed_writer_is_removed(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    SK.record_deploy(sysd, repo, now=T0)
    stale = sysd / "self" / f".{SK.CURRENT_FILE}.99999.tmp"
    stale.write_text("{")
    SK.record_deploy(sysd, repo, now=T0 + dt.timedelta(hours=1))
    assert not stale.exists()


def test_r5_a_prune_killed_mid_delete_never_leaves_a_half_snapshot_under_its_name(tmp_path, monkeypatch):
    store = _sys(tmp_path) / "self"
    snaps = store / SK.SNAPSHOTS_DIRNAME
    (snaps / "old" / "src").mkdir(parents=True)
    (snaps / "old" / SK.MANUAL_FILE).write_text("{}")
    monkeypatch.setattr(SK.shutil, "rmtree", lambda *a, **k: None)                    # killed before any delete
    SK._prune_snapshots(store, ["keep"])
    names = sorted(p.name for p in snaps.iterdir())
    assert "old" not in names and any(n.startswith(".trash-old-") for n in names)
    monkeypatch.undo()
    SK._prune_snapshots(store, ["keep"])
    assert list(snaps.iterdir()) == []


# ── live 12-08: a path read aimed by a query ─────────────────────────────

def test_a_path_read_with_a_query_opens_at_the_first_match_and_lists_the_rest(store):
    out = SK.read_code(store, "core/agent.py", query="LINE_300 ")
    lines = out.splitlines()
    assert lines[0].startswith("My code: src/ghost_agent/core/agent.py, lines 297–")
    assert "'line_300' on line 302" in lines[0]
    assert lines[1].startswith("   297  ")


def test_two_different_queries_on_one_file_give_two_windows(store):
    """The live turn: `record_deploy` then `def record_deploy` both returned lines 1–150 — the loop
    breaker saw no new information and stopped the turn."""
    a = SK.read_code(store, "core/agent.py", query="line_100 ")
    b = SK.read_code(store, "core/agent.py", query="line_350 ")
    assert a.splitlines()[1] != b.splitlines()[1]


def test_a_query_with_many_matches_lists_some_and_counts_the_rest(store):
    out = SK.read_code(store, "core/agent.py", query="line_")
    assert "'line_' on lines 4, 5, 6" in out and "(+379 more)" in out


def test_a_query_missing_from_the_file_says_so_and_reads_from_the_top(store):
    out = SK.read_code(store, "core/agent.py", query="nowhere_at_all")
    assert "'nowhere_at_all' does not occur in this file" in out.splitlines()[0]
    assert "lines 1–" in out.splitlines()[0]


def test_an_explicit_line_wins_over_the_query(store):
    out = SK.read_code(store, "core/agent.py", line=10, count=5, query="line_300 ")
    assert "lines 10–14" in out and "on line 302" in out


async def test_the_tool_passes_the_query_to_a_path_read(store, tmp_path):
    out = await tool_introspect(action="code", path="core/agent.py", query="line_300 ", context=_ctx(tmp_path))
    assert out.status is OutcomeStatus.OK and "lines 297–" in str(out)


# ── live 12-08: a reply that QUOTES an abort marker from the code ───────

@pytest.mark.parametrize("reply,aborted", [
    ("anything past 3 aborts with `[ATTEMPT_ABORTED_NO_PROGRESS]`.", False),
    ("the code:\n```\nreturn '[ATTEMPT_ABORTED_TURN]'\n```\ndone", False),
    ("I could not finish. [ATTEMPT_ABORTED_NO_PROGRESS]", True),
    ("quoted `[ATTEMPT_ABORTED_TURN]` and then\n[ATTEMPT_ABORTED_UPSTREAM]", True),
    ("plain reply", False),
    ("I will put it in a ```yaml block.\n\n[ATTEMPT_ABORTED_TURN] path ```/etc``` is owner-only", True),
])
def test_an_abort_marker_counts_only_outside_code(reply, aborted):
    from ghost_agent.core.agent import reply_carries_abort_marker
    from ghost_agent.distill.outcome_heuristics import abort_marker_in, classify_chat_outcome
    from ghost_agent.distill.schema import Trajectory
    assert (abort_marker_in(reply) is not None) is aborted
    assert reply_carries_abort_marker(reply) is aborted
    t = Trajectory(user_request="where is the loop breaker?", final_response=reply)
    assert (classify_chat_outcome(t).reason.startswith("runtime abort marker")) is aborted


# ── live 12-08: a package named as a path ───────────────────────────────

@pytest.mark.parametrize("raw", ["tools", "tools/", "ghost_agent.tools", "src/ghost_agent/tools", "./tools"])
def test_a_path_naming_a_package_lists_its_files(store, raw):
    out = SK.read_code(store, raw)
    assert out.startswith("My code: src/ghost_agent/tools/ holds 2 files (version ")
    assert "- tools/memory.py: Memory tools." in out and "- tools/__init__.py" in out
    assert "core/" not in out.split("\n", 1)[1]


def test_the_root_lists_everything_and_a_missing_dir_is_still_a_miss(store):
    assert "holds 6 files" in SK.read_code(store, "src/ghost_agent")
    with pytest.raises(SK.Miss):
        SK.read_code(store, "nowhere")
    with pytest.raises(SK.Miss):
        SK.read_code(store, "../tools")


async def test_the_tool_lists_a_package_as_a_success(store, tmp_path):
    out = await tool_introspect(action="code", path="tools", context=_ctx(tmp_path))
    assert out.status is OutcomeStatus.OK and "holds 2 files" in str(out)


# ── live 12-08 round 2 ───────────────────────────────────────────────────

def test_an_own_source_path_is_recognised_for_the_hint():
    assert SK.own_code_path("src/ghost_agent/tools/introspect.py") == "tools/introspect.py"
    # a bare or relative name is the user's project far more often (review M1)
    for bare in ("tools/introspect.py", "main.py", "main", "utils/helpers.py", "api/routes.py"):
        assert SK.own_code_path(bare) is None, bare
    assert SK.own_code_path("src/ghost_agent/core/self_knowledge.py") == "core/self_knowledge.py"
    assert SK.own_code_path("ghost_agent.core.strikes") == "core/strikes.py"
    for raw in ("app.py", "core/nope.py", "../etc/passwd", "", "notes.txt",
                "src/ghost_agent/core/nope.py", "ghost_agent.core.nope", "src/ghost_agent/../../etc/passwd"):
        assert SK.own_code_path(raw) is None, raw


def test_a_sandbox_miss_on_an_own_source_file_points_to_introspect(tmp_path):
    from ghost_agent.tools.file_system import _missing_file_message as M
    out = M("src/ghost_agent/tools/introspect.py", tmp_path)
    assert "YOUR OWN source code" in out and "introspect(action='code', path='tools/introspect.py')" in out
    for other in ("app.py", "main.py", "tools/introspect.py"):
        assert "YOUR OWN" not in M(other, tmp_path), other


def test_a_package_lists_even_when_a_file_elsewhere_shares_its_name(tmp_path):
    repo = _repo(tmp_path)
    (repo / "src" / "ghost_agent" / "store").mkdir()
    (repo / "src" / "ghost_agent" / "store" / "a.py").write_text('"""Store A."""\n')
    (repo / "src" / "ghost_agent" / "tools" / "store.py").write_text('"""Store tool."""\n')
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    for raw in ("store", "src/ghost_agent/store", "ghost_agent.store", "store/"):
        out = SK.read_code(_sys(tmp_path), raw)
        assert out.startswith("My code: src/ghost_agent/store/ holds 1 file "), raw
    assert "lines 1" in SK.read_code(_sys(tmp_path), "store.py")       # a file name still reads the file


def test_a_long_listing_stays_inside_the_cap(tmp_path):
    repo = _repo(tmp_path)
    big = repo / "src" / "ghost_agent" / "big"
    big.mkdir()
    for i in range(600):
        (big / f"module_with_a_long_name_{i:04d}.py").write_text(f'"""Summary line number {i} for the listing."""\n')
    SK.record_deploy(_sys(tmp_path), repo, now=T0)
    out = SK.read_code(_sys(tmp_path), "big")
    assert len(out) <= SK.READ_MAX_CHARS and "more not shown" in out.splitlines()[-1]


def test_a_query_with_a_package_path_says_it_was_not_applied(store):
    out = SK.read_code(store, "tools", query="strike")
    assert out.startswith("('strike' was not applied") and "holds 2 files" in out


# ── §5AD: the web pages go live without a restart ────────────────────────
# (live 12-26: "I still can only see yesterday", with the new page in use and its note in CHANGELOG.md)

NOTE = "## 2026-12-08 — A new page\n- it has a face\n\n"


@pytest.fixture
def clock(monkeypatch):
    """The tests' days are not today: a page is as old as its modification time says."""
    monkeypatch.setattr(SK, "_written_at", lambda p: p.stat().st_mtime)


def _with_pages(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    web = repo / "interface" / "static" / "dash"
    web.mkdir(parents=True)
    for name in ("ui.js", "stage.js"):
        _page(web / name, "old", T0 - dt.timedelta(days=1))
    SK.record_deploy(sysd, repo, now=T0)
    return repo, sysd, web


def _page(path, text, at):
    path.write_text(text)
    os.utime(path, (at.timestamp(), at.timestamp()))


def _h(n):
    return T0 + dt.timedelta(hours=n)


def _parts(sysd, n, **kw):
    return SK.changes_text(sysd, now=_h(n), **kw).split("\n\n")


def test_an_update_of_the_web_pages_is_known_without_a_restart(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    before = {p: p.read_bytes() for p in (sysd / "self").rglob("*") if p.is_file()}
    _page(web / "ui.js", "new", _h(2))
    _page(web / "face.bin", "face", _h(3))
    (repo / "CHANGELOG.md").write_text(NOTE + CHANGELOG)
    head, line, note, *rest = _parts(sysd, 5)
    assert line == "2026-12-08 13:00 web pages updated (live at once, no restart): 2 files changed — dash/face.bin, dash/ui.js"
    assert note == "2026-12-08 — A new page [with the web pages updated 2026-12-08 13:00, live at once]\n- it has a face"
    assert "deploy" in rest[0] and len([p for p in rest if "A new page" in p]) == 0
    assert "A new page" in _parts(sysd, 5, hours=3)[2] and "Nothing" in _parts(sysd, 5, hours=1)[0]
    assert "web pages updated" in _parts(sysd, 5, query="face.bin")[1]
    assert {p: p.read_bytes() for p in (sysd / "self").rglob("*") if p.is_file()} == before, "a question writes nothing"


def test_the_next_start_keeps_the_time_the_pages_went_live(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    _page(web / "ui.js", "new", _h(2))
    (repo / "CHANGELOG.md").write_text(NOTE + CHANGELOG)
    asked = _parts(sysd, 5)
    cur = sysd / "self" / SK.CURRENT_FILE
    before = cur.read_text()
    s = SK.record_deploy(sysd, repo, now=_h(6))
    assert not s["changed"] and s["pages"] == ["dash/ui.js"]
    assert SK.describe_deploy(s).endswith("the last recorded deploy · 1 web page file changed · 1 changelog note")
    assert _parts(sysd, 7)[1:] == asked[1:], "the same answer after the restart"
    # the same pages again: no second row, also when the start before was cut short after its row
    assert SK.record_deploy(sysd, repo, now=_h(8))["pages"] == [] and len(SK.read_deploys(sysd)) == 2
    cur.write_text(before)
    assert SK.record_deploy(sysd, repo, now=_h(9))["pages"] == [] and len(SK.read_deploys(sysd)) == 2
    # and going back to the old page is a change again
    _page(web / "ui.js", "old", _h(10))
    assert SK.record_deploy(sysd, repo, now=_h(11))["pages"] == ["dash/ui.js"] and len(SK.read_deploys(sysd)) == 3


def test_code_that_waits_for_a_restart_is_never_called_live(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    (repo / "CHANGELOG.md").write_text(NOTE + CHANGELOG)
    assert "A new page [not deployed yet]" in _parts(sysd, 1)[1], "words alone"
    (repo / "src" / "ghost_agent" / "core" / "memory.py").write_text("X = 2\n")
    _page(web / "ui.js", "new", _h(2))
    out = _parts(sysd, 3)
    assert out[1].startswith("2026-12-08 — A new page [written since my last start; the web pages updated 2026-12-08 12:00 "
                             "are live, other changes may wait for a restart]") and "web pages updated" in out[2]
    s = SK.record_deploy(sysd, repo, now=_h(4))
    assert s["changed"] and s["pages"] == ["dash/ui.js"] and s["notes"] == ["2026-12-08 — A new page"]
    assert "1 file changed since" in SK.describe_deploy(s) and "1 web page file changed" in SK.describe_deploy(s)
    line, note = _parts(sysd, 5)[1:3]
    assert line.endswith("1 file changed — core/memory.py; web pages, live since 2026-12-08 12:00: 1 file changed — dash/ui.js")
    assert f"A new page [arrived with deploy {s['version']} on 2026-12-08 14:00]" in note


@pytest.mark.parametrize("stamp, shown", [(-48, "10:00"), (99, "15:00")])
def test_a_file_time_outside_this_run_is_not_believed(tmp_path, clock, stamp, shown):
    """A copy can keep an old time; a clock can run ahead."""
    _repo_, sysd, web = _with_pages(tmp_path)
    _page(web / "ui.js", "new", _h(stamp))
    assert _parts(sysd, 5)[1].startswith(f"2026-12-08 {shown} web pages updated")


def test_a_removed_page_is_a_change_and_hidden_files_and_links_are_not(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    (web / ".DS_Store").write_text("x")
    (web / "link.js").symlink_to(web / "ui.js")
    assert "web pages" not in SK.changes_text(sysd, now=_h(1))
    (web / "stage.js").unlink()
    os.utime(web, (_h(2).timestamp(),) * 2)
    assert _parts(sysd, 3)[1] == "2026-12-08 12:00 web pages updated (live at once, no restart): 1 file changed — dash/stage.js"


def test_a_record_from_before_or_a_tree_that_is_gone_answers_as_before(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    cur = sysd / "self" / SK.CURRENT_FILE
    plain = SK.changes_text(sysd, now=_h(1))
    old = json.loads(cur.read_text())
    _page(web / "ui.js", "new", _h(2))
    for gone in ({"pages"}, {"root", "pages"}):
        cur.write_text(json.dumps({k: v for k, v in old.items() if k not in gone}))
        assert SK.changes_text(sysd, now=_h(1)) == plain
    assert SK.record_deploy(sysd, repo, now=_h(3))["pages"] == [], "nothing to compare with: no guess"
    cur.write_text(json.dumps(old))
    repo.rename(tmp_path / "gone")
    assert SK.changes_text(sysd, now=_h(1)) == plain


def test_the_pages_hashed_are_the_ones_the_web_server_serves():
    from interface import server
    assert Path(server.static_dir).resolve() == (ROOT / SK.PAGES_REL).resolve()
    assert "dash/index.html" in SK.hash_pages(ROOT)


def test_a_row_that_names_no_file_is_not_an_update_of_the_pages():
    row = {"version": "v2", "parent": "v1", "at": T0.isoformat(), "modified": [], "pages": []}
    assert SK._deploy_line(row).endswith("deploy v2: no file changed")


def test_a_query_finds_a_page_past_the_ten_named(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    for i in range(14):
        _page(web / f"p{i:02d}.js", "x", _h(2))
    for n in (3, 5):                                                     # before and after the restart
        assert "14 files changed" in _parts(sysd, n, query="p13.js")[1] and "+4 more" in _parts(sysd, n)[1]
        SK.record_deploy(sysd, repo, now=_h(4))


def test_a_note_about_something_else_is_not_called_live(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    (repo / "interface" / "server.py").write_text("PORT = 1\n")
    (repo / "CHANGELOG.md").write_text("## 2026-12-08 — A launcher\n- waits\n\n" + CHANGELOG)
    SK.record_deploy(sysd, repo, now=_h(1))
    _page(web / "ui.js", "new", _h(2))
    assert "A launcher [not deployed yet]" in SK.changes_text(sysd, now=_h(3)), "it waited before the page changed"
    code = repo / "src" / "ghost_agent" / "core" / "memory.py"
    code.write_text("X = 9\n")
    assert "A launcher [not deployed yet]" in SK.changes_text(sysd, now=_h(3))
    code.write_text('"""Another memory."""\nX = 1\n')
    (repo / "CHANGELOG.md").write_text(NOTE + "## 2026-12-08 — A launcher\n- waits\n\n" + CHANGELOG)
    (repo / "interface" / "server.py").write_text("PORT = 2\n")
    assert "A new page [written since my last start; " in SK.changes_text(sysd, now=_h(3)), "the web server's code waits too"
    assert SK.record_deploy(sysd, repo, now=_h(4))["notes"] == ["2026-12-08 — A new page"]
    assert ("A new page [with the web pages updated 2026-12-08 12:00, live at once; the web server's own code changed "
            "too and works from its next restart]") in SK.changes_text(sysd, now=_h(4.5))
    _page(web / "ui.js", "newer", _h(5))
    (repo / "CHANGELOG.md").write_text("## 2026-12-08 — Newer page\n- n\n\n" + (repo / "CHANGELOG.md").read_text())
    assert SK.record_deploy(sysd, repo, now=_h(6))["notes"] == ["2026-12-08 — Newer page"]
    assert "Newer page [with the web pages updated 2026-12-08 15:00, live at once]" in SK.changes_text(sysd, now=_h(7))
    assert "A launcher [not deployed yet]" in SK.changes_text(sysd, now=_h(7))


def test_a_copy_that_keeps_an_old_file_time_is_dated_by_the_copy(tmp_path):
    repo, sysd = _repo(tmp_path), _sys(tmp_path)
    page = repo / "interface" / "static" / "ui.js"
    page.parent.mkdir(parents=True)
    page.write_text("old")
    now = dt.datetime.now().astimezone()
    SK.record_deploy(sysd, repo, now=now - dt.timedelta(hours=9))
    _page(page, "new", now - dt.timedelta(days=30))
    out = SK.changes_text(sysd, hours=2, now=now + dt.timedelta(minutes=1))
    assert "web pages updated" in out.split("\n\n")[1]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
@pytest.mark.parametrize("what", ["file", "folder"])
def test_a_page_that_cannot_be_read_costs_nothing_else(tmp_path, clock, what):
    repo, sysd, web = _with_pages(tmp_path)
    shut = web / "ui.js" if what == "file" else web
    mode = shut.stat().st_mode
    shut.chmod(0)
    (repo / "CHANGELOG.md").write_text(NOTE + CHANGELOG)
    try:
        assert "web pages" not in SK.changes_text(sysd, now=_h(1)), "not read is not deleted"
        s = SK.record_deploy(sysd, repo, now=_h(2))
        assert SK.record_deploy(sysd, repo, now=_h(2.5))["pages"] == [], "twice in a row"
        assert s["pages"] == [] and "The turn loop" in SK.read_code(sysd, "core/agent.py")
    finally:
        shut.chmod(mode)
    _page(web / "ui.js", "new", _h(1.5))                                 # written before the starts that could not look
    asked = _parts(sysd, 3)
    assert asked[1].startswith("2026-12-08 11:30 web pages updated") and "live at once" in asked[2]
    s = SK.record_deploy(sysd, repo, now=_h(4))
    assert _parts(sysd, 5)[1:3] == asked[1:3]
    assert s["pages"] == ["dash/ui.js"] and s["notes"] == ["2026-12-08 — A new page"], "the next start compares again"
    assert "notes_then" not in json.loads((sysd / "self" / SK.CURRENT_FILE).read_text())


def test_a_lost_record_does_not_make_old_history_live(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    (sysd / "self" / SK.DEPLOYS_FILE).unlink()
    _page(web / "ui.js", "new", _h(2))
    (repo / "CHANGELOG.md").write_text(NOTE + CHANGELOG)
    out = SK.changes_text(sysd, now=_h(3))
    assert out.count("live at once") == 1 and "Second thing [deploy record not started]" in out
    assert SK.record_deploy(sysd, repo, now=_h(4))["notes"] == ["2026-12-08 — A new page"]
    out = SK.changes_text(sysd, now=_h(5))
    assert "were lost); web pages, live since 2026-12-08 12:00: 1 file changed — dash/ui.js" in out
    assert "A new page [arrived with deploy" in out


def test_a_removed_folder_keeps_its_time(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    for f in web.iterdir():
        f.unlink()
    web.rmdir()
    os.utime(web.parent, (_h(2).timestamp(),) * 2)
    assert _parts(sysd, 3)[1][:16] == _parts(sysd, 9)[1][:16] == "2026-12-08 12:00"


def test_pages_put_back_after_a_lost_record_are_a_change(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    _page(web / "ui.js", "one", _h(1))
    SK.record_deploy(sysd, repo, now=_h(2))
    (sysd / "self" / SK.CURRENT_FILE).unlink()
    _page(web / "ui.js", "two", _h(3))
    SK.record_deploy(sysd, repo, now=_h(4))                              # nothing to compare with: no row
    _page(web / "ui.js", "one", _h(5))
    assert SK.record_deploy(sysd, repo, now=_h(6))["pages"] == ["dash/ui.js"]


def test_a_page_put_back_and_on_again_after_a_cut_start_is_a_change(tmp_path, clock):
    repo, sysd, web = _with_pages(tmp_path)
    cur = sysd / "self" / SK.CURRENT_FILE
    before = cur.read_text()
    _page(web / "ui.js", "new", _h(1))
    SK.record_deploy(sysd, repo, now=_h(2))
    cur.write_text(before)                                               # that start wrote its row and no more
    _page(web / "ui.js", "old", _h(3))
    SK.record_deploy(sysd, repo, now=_h(4))
    _page(web / "ui.js", "new", _h(5))
    assert SK.record_deploy(sysd, repo, now=_h(6))["pages"] == ["dash/ui.js"]


@pytest.mark.parametrize("damage", [{"pages": {"dash/ui.js": None}}, {"pages": {"dash/ui.js": "é"}}, {"pages": 5},
                                    {"notes_then": [{}, 5]}, {"notes_then": 5}, {"rows": "x"}, {"compared_at": 5}])
def test_a_damaged_record_never_stops_the_next_one(tmp_path, clock, damage):
    repo, sysd, web = _with_pages(tmp_path)
    cur = sysd / "self" / SK.CURRENT_FILE
    cur.write_text(json.dumps({**json.loads(cur.read_text()), **damage}))
    _page(web / "ui.js", "new", _h(1))
    assert "deploy" in SK.changes_text(sysd, now=_h(2))
    SK.record_deploy(sysd, repo, now=_h(3))
    assert json.loads(cur.read_text())["pages"] == SK.hash_pages(repo)


@pytest.mark.parametrize("bad", [{"notes": 5}, {"notes": [{}]}, {"baseline": True}])
def test_a_damaged_row_never_stops_a_start(tmp_path, clock, bad):
    repo, sysd, web = _with_pages(tmp_path)
    with open(sysd / "self" / SK.DEPLOYS_FILE, "a") as fh:
        fh.write(json.dumps({"version": SK.read_deploys(sysd)[0]["version"], "at": _h(1).isoformat(), **bad}) + "\n")
    assert not SK.record_deploy(sysd, repo, now=_h(2))["changed"]


# ── §5BJ: "what changed in the last 4 days" did not fit, and the advice led nowhere ──
def _many(store, n, body=1200, title="Entry"):
    log = "".join(f"## 2026-{11 - i // 28:02d}-{28 - i % 28:02d} — {title} number {n - i}\n" + "w" * body + "\n\n" for i in range(n))
    (SK.current(store)[1] / SK.CHANGELOG_NAME).write_text(log)


def test_5bj_entries_that_do_not_fit_are_named(store):
    """Fails where the answer stops at its size cap and only counts what is missing: the model raised
    the limit twice, as told, and got the same text."""
    _many(store, 30)
    out = SK.changes_text(store, limit=40, now=T0)
    assert all(f"Entry number {k}\n" in out or f"Entry number {k} [" in out for k in range(1, 31)), out[-900:]
    assert out.count("w" * 1200) >= 8 and len(out) <= SK.CHANGES_MAX_CHARS
    assert "limit up to" not in out and "hours" not in out.rsplit("(", 1)[1]


def test_5bj_the_advice_is_only_given_where_it_helps(store):
    """Fails where a higher limit is advised though the size, not the limit, ended the list."""
    _many(store, 30, body=20)
    few = SK.changes_text(store, limit=3, now=T0)
    assert "limit up to 40 gives more in full" in few and len(SK.changes_text(store, limit=40, now=T0)) > len(few)
    _many(store, 30)
    assert "limit up to" not in SK.changes_text(store, limit=39, now=T0)
    _many(store, 30)
    assert "w" * 1200 in SK.changes_text(store, query="number 7", now=T0).split("Entry number 7 [")[1]      # the named way works


def test_5bj_titles_have_a_cap_too_and_say_what_is_left_out(store):
    """Fails where hundreds of titles push the answer over its cap, or vanish without a word."""
    _many(store, 200, title="T" * 300)
    out = SK.changes_text(store, limit=40, now=T0)
    assert len(out) <= SK.CHANGES_MAX_CHARS and "older titles" in out.rsplit("(Left out entirely", 1)[1]


def test_5bj_the_real_changelog_names_every_entry_of_four_days(store):
    """Fails where the days of many deploys (12-26 to 12-30: more than twenty entries) do not fit one answer."""
    entries = [e for e in SK.parse_changelog((ROOT / "CHANGELOG.md").read_text()) if "2026-12-26" <= e["date"] <= "2026-12-30"]
    (SK.current(store)[1] / SK.CHANGELOG_NAME).write_text((ROOT / "CHANGELOG.md").read_text())
    out = SK.changes_text(store, limit=40, now=T0.replace(year=2026, month=12, day=30), hours=24 * 5)
    assert len(entries) > 15 and [e["title"] for e in entries if e["title"][:80] not in out] == []


def test_5bj_a_repeated_introspect_ends_in_an_answer_that_names_the_gap():
    """Fails where the loop breaker gives a lookup in the agent's own records the words for a code fix."""
    from ghost_agent.core import agent as A
    told = A.no_progress_final_steer("introspect", "", 3)
    assert "name plainly each part of the question they do not answer" in told and "devtools" not in told
