"""§4YG (2026-12-19, req 685d10e1): a screenshot never lands on an earlier request's picture.

Two requests saved `webos_shot.png`. The second wrote over the first: the first
reply's picture was gone, and the dashboard showed the old one for the new reply.
"""
from pathlib import Path

import pytest

from ghost_agent.tools import browser_support as B
from ghost_agent.utils.logging import request_id_context


@pytest.fixture(autouse=True)
def _clean():
    B._SHOT_OWNER.clear(); B._SHOT_ALIAS.clear()
    yield
    B._SHOT_OWNER.clear(); B._SHOT_ALIAS.clear()


def _as(req):
    return request_id_context.set(req)


def _take(path: Path, req: str) -> Path:
    """What the browser tool does for one screenshot of request ``req``."""
    tok = _as(req)
    try:
        out, _note = B.fresh_shot_path(path)
        B._note_shot(out)
        out.write_bytes(b"\x89PNG\r\n\x1a\n" + req.encode())
        return out
    finally:
        request_id_context.reset(tok)


def test_a_later_request_gets_the_next_name_and_is_told(tmp_path):
    shot = tmp_path / "webos_shot.png"
    assert _take(shot, "req-a") == shot
    tok = _as("req-b")
    try:
        out, note = B.fresh_shot_path(shot)
    finally:
        request_id_context.reset(tok)
    assert out == tmp_path / "webos_shot-2.png"
    assert "webos_shot-2.png" in note and "earlier request" in note
    assert _take(shot, "req-b") == tmp_path / "webos_shot-2.png"
    assert shot.read_bytes().endswith(b"req-a")                # the first reply's picture is untouched
    assert _take(shot, "req-c") == tmp_path / "webos_shot-3.png"


def test_retaking_within_one_request_overwrites(tmp_path):
    """Fails where every existing file forces a new name: fix-and-reshoot loops would litter the sandbox."""
    shot = tmp_path / "shot.png"
    for _ in range(3):
        assert _take(shot, "req-a") == shot
    assert _take(shot, "req-b") == tmp_path / "shot-2.png"
    assert _take(shot, "req-b") == tmp_path / "shot-2.png"     # …and its own second name is its own too
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shot-2.png", "shot.png"]


def test_a_file_from_before_a_restart_counts_as_earlier(tmp_path):
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\nold")
    assert _take(shot, "req-a") == tmp_path / "shot-2.png"


def test_new_name_and_no_request_are_unchanged(tmp_path):
    shot = tmp_path / "sub" / "shot.png"
    tok = _as("req-a")
    try:
        assert B.fresh_shot_path(shot) == (shot, "")
    finally:
        request_id_context.reset(tok)
    shot.parent.mkdir()
    shot.write_bytes(b"x")
    for none in ("", "SYSTEM"):                                 # a direct call, no request: as before
        tok = _as(none)
        try:
            assert B.fresh_shot_path(shot) == (shot, "")
        finally:
            request_id_context.reset(tok)
    assert B.fresh_shot_path(None) == (None, "")                # never raises


def test_the_owner_table_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_SHOT_OWNER_MAX", 5)
    for i in range(12):
        _take(tmp_path / f"s{i}.png", "req-a")
    assert len(B._SHOT_OWNER) <= 5


# ── through the tool ─────────────────────────────────────────────────────────

import json

from tests.test_browser_formatter_and_render_fixes import _make_sandbox_stub, _payload_from_cmd


def _png(path):
    from PIL import Image
    Image.new("RGB", (100, 80), (10, 10, 40)).save(path)


@pytest.mark.asyncio
async def test_screenshot_tool_saves_beside_an_earlier_requests_picture(tmp_path):
    from ghost_agent.tools.browser import tool_browser
    _png(tmp_path / "webos_shot.png")                              # an earlier request's picture
    _png(tmp_path / "webos_shot-2.png")                            # what the (stubbed) runner writes now
    stub = _make_sandbox_stub('[BROWSER_OK] ' + json.dumps({"url": "http://x/", "path": "/workspace/webos_shot-2.png"}) + "\n")
    (tmp_path / "webos_shot-2.png").unlink()
    tok = _as("req-new")
    try:
        out = await tool_browser(operation="screenshot", url="http://x/", out_path="webos_shot.png",
                                 sandbox_dir=tmp_path, sandbox_manager=stub)
    finally:
        request_id_context.reset(tok)
    text = str(getattr(out, "text", out))
    assert "SAVED: webos_shot-2.png" in text and "DOWNLOAD: /api/download/webos_shot-2.png" in text
    assert "this one is 'webos_shot-2.png'" in text
    assert _payload_from_cmd(stub.last_command)["out_path"].endswith("/webos_shot-2.png")   # the runner was told the new path
    assert B._SHOT_OWNER.get(str(tmp_path / "webos_shot-2.png")) == "req-new"               # …and it is the one noted
    assert str(tmp_path / "webos_shot.png") not in B._SHOT_OWNER


@pytest.mark.asyncio
async def test_interact_screenshot_step_gets_the_new_name_too(tmp_path):
    from ghost_agent.tools.browser import tool_browser
    _png(tmp_path / "shot.png")
    _png(tmp_path / "shot-2.png"); B._SHOT_OWNER[str(tmp_path / "shot-2.png")] = "req-new"     # as the runner leaves it
    B._SHOT_ALIAS[("req-new", str(tmp_path / "shot.png"))] = tmp_path / "shot-2.png"
    payload = {"actions": [{"index": 0, "action": "screenshot", "ok": True, "path": "/workspace/shot-2.png"}],
               "final_url": "http://x/", "final_title": "T", "used_last_url": False, "aborted": False}
    stub = _make_sandbox_stub(f"[BROWSER_OK] {json.dumps(payload)}\n")
    tok = _as("req-new")
    try:
        out = await tool_browser(operation="interact", url="http://x/",
                                 actions=[{"action": "screenshot", "out_path": "shot.png"}],
                                 sandbox_dir=tmp_path, sandbox_manager=stub)
    finally:
        request_id_context.reset(tok)
    text = str(getattr(out, "text", out))
    assert "screenshot → shot-2.png" in text and "this one is 'shot-2.png'" in text
    assert _payload_from_cmd(stub.last_command)["actions"][0]["out_path"].endswith("/shot-2.png")


# ── review round ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_two_steps_of_one_interact_never_share_a_file(tmp_path):
    """`shot.png` (renamed to -2) then an explicit `shot-2.png` in the SAME call were one file: the first picture lost."""
    from ghost_agent.tools.browser import tool_browser
    _png(tmp_path / "shot.png")
    payload = {"actions": [], "final_url": "http://x/", "final_title": "T", "used_last_url": False, "aborted": True}
    stub = _make_sandbox_stub(f"[BROWSER_OK] {json.dumps(payload)}\n")
    tok = _as("req-new")
    try:
        out = await tool_browser(operation="interact", url="http://x/",
                                 actions=[{"action": "screenshot", "out_path": "shot.png"},
                                          {"action": "sleep", "ms": 1},
                                          {"action": "screenshot", "out_path": "shot-2.png"}],
                                 sandbox_dir=tmp_path, sandbox_manager=stub)
    finally:
        request_id_context.reset(tok)
    paths = [a.get("out_path") for a in _payload_from_cmd(stub.last_command)["actions"] if a.get("action") == "screenshot"]
    assert len(set(paths)) == 2 and all(not p.endswith("/shot.png") for p in paths), paths
    assert "this one is" not in str(getattr(out, "text", out))          # nothing was written: no "saved" note


def test_the_new_name_asked_for_later_in_the_request_is_overwritten(tmp_path):
    """The model was told `shot-2.png`; a retake under that name in a later call is its own file."""
    shot = tmp_path / "shot.png"
    _take(shot, "req-a")
    assert _take(shot, "req-b") == tmp_path / "shot-2.png"
    assert _take(tmp_path / "shot-2.png", "req-b") == tmp_path / "shot-2.png"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shot-2.png", "shot.png"]


def test_two_requests_at_once_get_different_names(tmp_path):
    """Neither file exists yet when the second request picks: a claimed name is not free."""
    shot = tmp_path / "shot.png"
    _take(shot, "req-a")
    picks = []
    for req in ("req-b", "req-c"):
        tok = _as(req)
        try:
            out, _ = B.fresh_shot_path(shot)
            B._note_shot(out)                                           # claimed; the runner has not written it yet
            picks.append(out.name)
        finally:
            request_id_context.reset(tok)
    assert picks == ["shot-2.png", "shot-3.png"]


def test_a_request_keeps_its_own_file_when_the_table_is_full(tmp_path, monkeypatch):
    """Eviction is oldest NOTE first: a path noted again is the newest."""
    monkeypatch.setattr(B, "_SHOT_OWNER_MAX", 3)
    shot = tmp_path / "screenshot.png"
    for name in ("screenshot.png", "a.png", "b.png"):
        _take(tmp_path / name, "req-z")
    assert _take(shot, "req-z") == shot                                 # noted again → newest
    _take(tmp_path / "d.png", "req-z")                                  # evicts a.png, not screenshot.png
    assert B._SHOT_OWNER.get(str(shot)) == "req-z" and str(tmp_path / "a.png") not in B._SHOT_OWNER
    assert _take(shot, "req-z") == shot
