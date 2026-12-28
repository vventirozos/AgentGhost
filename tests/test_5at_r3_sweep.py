"""§5AT round 3, sweep slice: what a bounded check found stays found; a damaged screenshot record heals; the
DONE sweep's activity record."""
import json
import os

import pytest

from ghost_agent.core import workspace_cleanup as WC
from ghost_agent.tools import turn_scratch as TS


@pytest.fixture
def box(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    root = tmp_path / "sandbox"
    root.mkdir()
    for n in ("hero.png", "other.png"):
        (root / n).write_bytes(b"png")
    (root / "a_page.html").write_text('<img src="hero.png">')
    return root


def _used(root):
    files = {str(root / "hero.png"): "screenshot", str(root / "other.png"): "screenshot"}
    return {os.path.basename(k) for k in TS.files_in_use(files, root)}


def _budget(monkeypatch, files):
    monkeypatch.setattr(WC, "MENTION_MAX_FILES", files)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_an_unreadable_neighbour_does_not_undo_a_mention_that_was_read(box):
    """World where it fails: one file nobody can read makes the page's own picture move to the trash."""
    for n in ("0_first.txt", "zz_last.txt"):            # before and after the page, whatever the listing order
        (box / n).write_text("x")
        (box / n).chmod(0)
    try:
        assert _used(box) == {"hero.png"}
    finally:
        for n in ("0_first.txt", "zz_last.txt"):
            (box / n).chmod(0o600)


def test_a_spent_budget_keeps_what_was_found_and_says_incomplete(box, monkeypatch):
    """World where it fails: the answer of a pass that ran out is thrown away with the budget."""
    order = ["a_page.html"] + [f"n{i}.txt" for i in range(5)]
    for n in order[1:]:
        (box / n).write_text("nothing")
    monkeypatch.setattr(WC, "_walk", lambda folder, topdown=True: iter([(str(folder), [], list(order))]))
    _budget(monkeypatch, 3)
    needles = {"h": "hero.png", "o": "other.png"}
    assert WC.mentioned_in_sources(box, needles, WC.new_mention_budget(), recursive=False) == ({"h"}, False)
    _budget(monkeypatch, 300)
    assert WC.mentioned_in_sources(box, needles, WC.new_mention_budget(), recursive=False) == ({"h"}, True)


def test_a_big_project_does_not_spend_the_loose_files_budget(box, monkeypatch):
    """World where it fails: a project with many sources is read first and the root page is never opened."""
    proj = box / "projects" / "abcdef012345"
    proj.mkdir(parents=True)
    for i in range(12):
        (proj / f"s{i}.txt").write_text("nothing")
    (proj / "shot.png").write_bytes(b"png")
    _budget(monkeypatch, 5)
    files = {str(proj / "shot.png"): "screenshot", str(box / "hero.png"): "screenshot"}
    used = {os.path.basename(k) for k in TS.files_in_use(files, box)}
    assert used == {"hero.png", "shot.png"}             # the project's own: no answer, so it stays


def test_a_record_with_bad_utf8_is_set_aside_and_the_next_note_is_kept(box, tmp_path):
    """World where it fails: every later note raises, so no screenshot is ever recorded again."""
    ledger = TS._shots_ledger()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_bytes(b'{"a": 1\xff\xfe}')
    assert TS.agent_screenshot_times() == {}
    assert ledger.read_bytes().endswith(b"\xff\xfe}")    # a reader changes nothing
    TS.note_agent_screenshot(box / "hero.png")
    assert len(json.loads(ledger.read_text())) == 1
    aside = list(ledger.parent.glob("agent_screenshots.json.corrupt-*"))
    assert len(aside) == 1 and aside[0].read_bytes() == b'{"a": 1\xff\xfe}'


class _Log:
    def __init__(self, fail=False):
        self.rows, self.fail = [], fail

    def record(self, phase, text, **_kw):
        if self.fail:
            raise OSError("disk full")
        self.rows.append((phase, text))


MOVED = {"moved": ["a.png"], "deleted": ["a.png", "x.pyc"], "not_moved": [], "freed_bytes": 10,
         "trash": "system/project_trash/20261228/abc"}


def test_the_finished_projects_cleanup_is_on_the_activity_record():
    """World where it fails: a finished project's screenshots leave and the activity report has no line of it."""
    log = _Log()
    WC.record_finished_cleanup(log, "abc", MOVED)
    WC.record_finished_cleanup(log, "abc", {"moved": [], "deleted": [], "not_moved": []})     # nothing: no line
    assert len(log.rows) == 1
    phase, text = log.rows[0]
    assert phase == "workspace_tidy" and "project abc finished" in text and "system/project_trash/20261228" in text


def test_the_record_never_breaks_closing_a_project():
    """World where it fails: a full disk under the activity log turns "done" into an error."""
    WC.record_finished_cleanup(_Log(fail=True), "abc", MOVED)
    WC.record_finished_cleanup(None, "abc", MOVED)


def test_a_probes_finished_project_is_not_on_the_owners_record():
    from ghost_agent.utils.logging import request_id_context
    log = _Log()
    tok = request_id_context.set("probe-12345678")
    try:
        WC.record_finished_cleanup(log, "abc", MOVED)
    finally:
        request_id_context.reset(tok)
    assert log.rows == []
