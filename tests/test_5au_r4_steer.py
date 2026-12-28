"""§5AU, slice `steer`, round 4: what counts as the same look, and a stop note that survives the clean-up of the reply."""
import pytest

from ghost_agent.core import agent as A
from tests import test_5au_steer as T
from tests.test_5au_r3_steer import CAP, EIGHT, looked
from tests.test_5au_steer import W, X, Y, _bad_args, drive, s



class Sandbox:
    """`find` in an empty workspace: the search command ends well and prints nothing."""
    def execute(self, *a, **k):
        return "", 0


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("look", [
    lambda i: ("call", "file_system", {"operation": "find", "path": ".", "pattern": f"page{i}.md"}),
    lambda i: ("call", "knowledge_base", {"action": "query", "content": f"what is page {i}?"}, "No matching passage."),
    lambda i: ("call", "run", {"action": "status", "name": f"web{i}"}, "running")],
    ids=["find", "knowledge", "run"])
async def test_looks_at_different_things_with_one_answer_are_no_loop(monkeypatch, tmp_path, look, stream):
    """World where it fails: "create each of the 25 pages that does not exist" stops after page 20, because `find` says the
    same words for every missing name."""
    steps = [c for i in range(25) for c in (look(i), W(f"page{i}.md", f"page {i}"))]
    monkeypatch.setattr(A, "TURN_CAP_WITHOUT_DEADLINE", 100)
    real = T.tool_file_system
    monkeypatch.setattr(T, "tool_file_system", lambda **kw: real(sandbox_manager=Sandbox(), **kw))
    r = await drive(monkeypatch, tmp_path, s("Create each of the 25 pages that does not exist yet.", *steps, Y("All 25 pages exist now.")), stream=stream)
    assert len(r.ran) == 50 and r.final == "All 25 pages exist now." and not looked(r) and r.outcome == "unknown"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("last", [[Y("")] * 8, [Y("I will try another page.")] * 4], ids=["empty", "promise"])
async def test_the_note_stands_under_evidence_that_holds_a_command(monkeypatch, tmp_path, last, stream):
    """World where it fails: the evidence quotes a command's output, the clean-up cuts from its banner to the end, and
    the owner is not told that the agent stopped."""
    r = await drive(monkeypatch, tmp_path, s("Find the fares.", X("ls -la data", "--- EXECUTION RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\nfares.csv"),
                                             *[_bad_args(i) for i in range(8)], *last), stream=stream)
    assert r.final.count(CAP) == 1 and r.final.endswith(EIGHT) and r.outcome == "failed", r.final


@pytest.mark.parametrize("text,code", [("Look:\n```sh\nls", True), ("Look:\n```sh\nls\n```", False), ("Plain.", False)])
def test_the_note_is_never_inside_a_code_block(text, code):
    out = A._with_stop_note(EIGHT, text)
    assert out == text + ("\n```" if code else "") + "\n\n" + EIGHT and A._with_stop_note(EIGHT, out) == out
