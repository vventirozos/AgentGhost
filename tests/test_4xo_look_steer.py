"""§4XO (operator 12-14): a page built in the MAIN turn (no project task) gets the [LOOK] advice before its final
reply — task turns get it with their close (`project_turns.with_look`); the main turn had nothing."""
from __future__ import annotations

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import project_turns as PT

DRAWS = "import * as THREE from 'three';\nconst r = new THREE.WebGLRenderer({antialias: true});\n"


@pytest.fixture
def sbx(tmp_path, monkeypatch):
    d = tmp_path / "sbx"
    d.mkdir()
    monkeypatch.setattr(A.GhostAgent, "_scoped_sandbox_for", lambda self, pid: str(d))
    return d


async def _run(monkeypatch, tmp_path, script, tools=("file_system", "browser", "vision_analysis", "run"), role="owner"):
    from tests import test_4kv_slack12_fixes as K
    return await K._drive(monkeypatch, tmp_path, script, request="build me a small 3D scene in game.js",
                          tools=tools, role=role)


def _steered(logged):
    return [c for t, c, _ in logged if t == "Look Steer"]


def _write(path="game.js"):
    return ("call", "file_system", {"operation": "write", "path": path, "content": "x"})


async def test_a_drawing_written_and_never_looked_at_is_steered_once(monkeypatch, tmp_path, sbx):
    (sbx / "game.js").write_text(DRAWS)
    final, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        _write(), ("say", "Built game.js: a spinning cube."), ("say", "Looked fine, built."), ("say", "x")])
    assert len(_steered(logged)) == 1 and "game.js" in _steered(logged)[0]
    assert [c.split(" · ")[0] for t, c, _ in logged if t == "Final Steer"] == ["look"]     # §4XP P0
    from tests.test_4kv_slack12_fixes import _user_texts
    _u = _user_texts(model.payloads[2])
    assert any("[LOOK] This turn wrote 'game.js'" in u for u in _u), [x[:120] for x in _u]
    assert len(model.payloads) == 3                     # once: the second final reply ships


async def test_a_turn_that_looked_is_not_steered(monkeypatch, tmp_path, sbx):
    (sbx / "game.js").write_text(DRAWS)
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        _write(), ("call", "vision_analysis", {"action": "verify_ui", "target": "shot.png"}),
        ("say", "Built and looked."), ("say", "x")])
    assert not _steered(logged) and len(model.payloads) == 3


async def test_a_file_that_does_not_draw_is_not_steered(monkeypatch, tmp_path, sbx):
    (sbx / "util.js").write_text("export const add = (a, b) => a + b;\n")
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [_write("util.js"), ("say", "Done."), ("say", "x")])
    assert not _steered(logged) and len(model.payloads) == 2


async def test_without_the_tools_to_look_there_is_no_steer(monkeypatch, tmp_path, sbx):
    (sbx / "game.js").write_text(DRAWS)
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [_write(), ("say", "Done."), ("say", "x")],
                                        tools=("file_system",))
    assert not _steered(logged) and len(model.payloads) == 2


async def test_a_task_turn_is_left_to_its_close_note(monkeypatch, tmp_path, sbx):
    (sbx / "game.js").write_text(DRAWS)
    monkeypatch.setattr(A, "_is_task_turn", lambda ctx: True)
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [_write(), ("say", "Done."), ("say", "x")])
    assert not _steered(logged)


def test_the_helper_reads_only_inside_its_roots_and_skips_a_failed_look(tmp_path):
    from ghost_agent.tools.outcome import ToolOutcome
    (tmp_path / "g.html").write_text("<canvas></canvas><script>c.getContext('2d')</script>")
    w = {"name": "file_system", "args": {"operation": "write", "path": "/workspace/g.html"}}
    assert PT.unlooked_drawing([w], None, tmp_path) == "g.html"
    out = {"name": "file_system", "args": {"operation": "write", "path": "../g.html"}}
    assert PT.unlooked_drawing([out], tmp_path / "sub", tmp_path) == ""
    failed = {"name": "vision_analysis", "content": ToolOutcome.failed("vision node down"), "args": {}}
    assert PT.unlooked_drawing([w, failed], None, tmp_path) == "g.html"          # a failed look saw nothing
    ok = {"name": "vision_analysis", "content": ToolOutcome.ok("UI VERIFICATION RESULT ..."), "args": {}}
    assert PT.unlooked_drawing([w, ok], None, tmp_path) == ""
    ex = {"name": "execute", "args": {"filename": "g.html", "content": "...", "command": "true"}}
    assert PT.unlooked_drawing([ex], tmp_path, tmp_path) == "g.html"


def test_r1_a_relative_write_is_read_in_the_turns_folder_only(tmp_path):
    """r1 M2: a project turn wrote game.js (no drawing); a stale drawing game.js at the sandbox root was read."""
    proj = tmp_path / "projects" / "p1"
    proj.mkdir(parents=True)
    (tmp_path / "game.js").write_text(DRAWS)
    (proj / "game.js").write_text("console.log('hello')\n")
    w = {"name": "file_system", "args": {"operation": "write", "path": "game.js"}}
    assert PT.unlooked_drawing([w], proj, tmp_path) == ""
    wa = {"name": "file_system", "args": {"operation": "write", "path": "/workspace/game.js"}}
    assert PT.unlooked_drawing([wa], proj, tmp_path) == "game.js"


def test_r1_a_failed_write_a_test_file_and_an_earlier_look_do_not_count(tmp_path):
    from ghost_agent.tools.outcome import ToolOutcome
    (tmp_path / "app.js").write_text(DRAWS)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "app.test.js").write_text(DRAWS)
    refused = {"name": "file_system", "content": ToolOutcome.failed("SYSTEM BLOCK: no"),
               "args": {"operation": "write", "path": "app.js"}}
    assert PT.unlooked_drawing([refused], tmp_path) == ""                       # m1
    t = {"name": "file_system", "args": {"operation": "write", "path": "tests/app.test.js"}}
    assert PT.unlooked_drawing([t], tmp_path) == ""                             # m5
    look = {"name": "vision_analysis", "content": ToolOutcome.ok("a photo of a cat"), "args": {}}
    w = {"name": "file_system", "args": {"operation": "write", "path": "app.js"}}
    assert PT.unlooked_drawing([look, w], tmp_path) == "app.js"                 # m2: the look came BEFORE


@pytest.mark.parametrize("cap,steered", [(7, True), (6, False)])
async def test_r1_no_steer_near_the_turn_budget(monkeypatch, tmp_path, sbx, cap, steered):
    """r1 M1: the final reply comes at turn 1; the steer needs turn < cap - 5 (look + the reserved report)."""
    (sbx / "game.js").write_text(DRAWS)
    monkeypatch.setattr(A, "main_turn_cap", lambda override, d, e: cap)
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [_write(), ("say", "Done."), ("say", "x")])
    assert bool(_steered(logged)) is steered


async def test_r1_no_steer_when_the_deadline_leaves_no_room_to_look(monkeypatch, tmp_path, sbx):
    (sbx / "game.js").write_text(DRAWS)
    from ghost_agent.utils import logging as L
    monkeypatch.setattr(L, "request_remaining_s", lambda rid: 400.0)
    monkeypatch.setattr(A, "effective_report_floor", lambda d, r=None: 120.0)
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [_write(), ("say", "Done."), ("say", "x")])
    assert not _steered(logged)


async def test_r1_no_second_nudge_after_the_promise_steer(monkeypatch, tmp_path, sbx):
    (sbx / "game.js").write_text(DRAWS)
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        _write(), ("say", "Built game.js. I'll add the lighting next."), ("say", "Built game.js with lighting."),
        ("say", "x")])
    assert any(t == "Pending-Promise Guard" for t, _, _ in logged)
    assert not _steered(logged)


async def test_r1_without_run_to_serve_the_page_there_is_no_steer(monkeypatch, tmp_path, sbx):
    """r1 m6: the steer tells the model to `run action=start` the server."""
    (sbx / "game.js").write_text(DRAWS)
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [_write(), ("say", "Done."), ("say", "x")],
                                        tools=("file_system", "browser", "vision_analysis"))
    assert not _steered(logged)


def test_the_serve_instruction_names_every_argument_run_requires():
    """Live 12-14 (req 98ba61f0): the model followed the text exactly — `run` refused it (no `lifetime`)."""
    for text in (PT.LOOK_STEER, PT.LOOK_NOTE):
        assert "run action=start name=<n> lifetime=server" in text and "where=workspace" in text
