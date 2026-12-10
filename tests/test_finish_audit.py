"""12-10 reply finishing review: the audit records which finishing step removed what (recording only)."""
import json

from ghost_agent.core.finish_audit import FinishAudit


def test_a_step_that_removes_text_is_recorded_with_an_excerpt():
    a = FinishAudit("Intro.\n\nIt refused — [src: \"ERROR: not released\"].\n\nEnd.")
    a.note("label_strip", "Intro.\n\nIt refused — [src: \"ERROR: not released\"].\n\nEnd.")
    a.note("quote_markers", "Intro.\n\nIt refused —.\n\nEnd.")
    row = a.row()
    assert [s["step"] for s in row["steps"]] == ["quote_markers"]
    assert "ERROR: not released" in row["steps"][0]["excerpt"] and row["steps"][0]["removed"] > 10


def test_additions_and_whitespace_are_not_removals():
    a = FinishAudit("a b c")
    a.note("x", "a  b   c\n")
    a.note("y", "a b c and a note")
    assert a.row()["steps"] == []


def test_a_cut_to_the_end_is_named():
    a = FinishAudit("Answer here.\n# Tools\nleaked schema")
    a.note("prompt_bleed", "Answer here.")
    s = a.row()["steps"][0]
    assert s["step"] == "prompt_bleed" and "leaked schema" in s["excerpt"]


def test_the_census_row_is_written_for_an_owner_turn_only(tmp_path, monkeypatch):
    from ghost_agent.core import failure_census as fc
    a = FinishAudit("keep this. drop this part.")
    a.note("paragraph_dedupe", "keep this.")
    monkeypatch.setattr(fc, "_owner_request", lambda rid: rid == "own")
    assert fc.record_finish("own", a.row(), home=tmp_path)
    assert not fc.record_finish("member", a.row(), home=tmp_path)
    assert not fc.record_finish("own", FinishAudit("x").row(), home=tmp_path)     # nothing removed: no row
    rows = [json.loads(l) for l in (tmp_path / fc.QUOTE_REL).read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["kind"] == "finish" and rows[0]["steps"][0]["step"] == "paragraph_dedupe"


def test_review_a_long_reply_with_scattered_cuts_is_fast():
    """review r1 MAJOR: a 19k reply with many scattered removals took 17 s in the character diff"""
    import time
    before = "".join(f"line {i} THOUGHT: keep text here\n" for i in range(600))
    after = before.replace("THOUGHT: ", "")
    t0 = time.time()
    a = FinishAudit(before)
    a.note("label_strip", after)
    assert time.time() - t0 < 1.0 and a.row()["steps"][0]["removed"] > 0


def test_review_an_appended_note_does_not_hide_a_cut():
    """review r1 m3: a note appended in the same span netted out the removal"""
    a = FinishAudit("Narration first.\n\nAnswer: 42.")
    a.note("start_with_hoist", "Answer: 42.\n\n_Note: a long appended footer line here._")
    s = a.row()["steps"]
    assert s and s[0]["step"] == "start_with_hoist" and "Narration first" in s[0]["excerpt"]
