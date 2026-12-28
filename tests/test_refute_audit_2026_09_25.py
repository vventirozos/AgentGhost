"""Refute audit 2026-09-25: the reply-shape check refuted a raw tool dump the
user had asked for verbatim. The request decides, and a negation counts only
where it governs the request for raw output."""
import pytest

from ghost_agent.core.reply_shape_check import refute_raw_tool_dump


@pytest.mark.parametrize("request_text", [
    "reply with the EXIT CODE line the tool reported, verbatim.",
    "cd /tmp && pwd  — do not investigate; reply with the tool output verbatim.",
    "δώσε μου την έξοδο αυτολεξεί",
])
def test_a_verbatim_request_is_not_a_raw_dump(request_text):
    dump = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n"
    assert refute_raw_tool_dump(dump, request=request_text) == []


def test_a_raw_dump_without_that_request_still_refutes():
    dump = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n"
    assert refute_raw_tool_dump(dump, request="how much disk is free?")


@pytest.mark.parametrize("req", ["don't paste it verbatim, summarise it", "do not give me the raw output",
                                 "μην το δώσεις αυτολεξεί"])
def test_a_negated_verbatim_request_is_not_a_raw_request(req):
    dump = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n"
    assert refute_raw_tool_dump(dump, request=req)


def test_word_for_word_is_a_raw_request():
    dump = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n"
    assert refute_raw_tool_dump(dump, request="give me the exit line word for word") == []


@pytest.mark.parametrize("req,raw", [("Why is it not working? Give me the raw output.", True),
                                     ("It does not run. Paste the output verbatim.", True),
                                     ("don't paste it verbatim", False)])
def test_negation_counts_only_inside_the_same_clause(req, raw):
    dump = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n"
    assert (refute_raw_tool_dump(dump, request=req) == []) is raw


@pytest.mark.parametrize("req", ["Don't paraphrase, give me the tool output verbatim",
                                 "Μην το συνοψίσεις, δώσε το αυτολεξεί",
                                 "Not a summary — I want the raw output."])
def test_a_negation_in_an_earlier_clause_does_not_cancel_a_raw_request(req):
    dump = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n"
    assert refute_raw_tool_dump(dump, request=req) == []


@pytest.mark.parametrize("req,raw", [
    ("Do not add anything and paste the tool output verbatim", True),
    ("Without commentary give me the verbatim log", True),
    ("Not just a summary but the raw output too", True),
    ("Μην κάνεις περίληψη δώσε το αυτολεξεί", True),
    ("No raw output please, summarise it", False),
    ("don't paste it verbatim", False),
])
def test_a_negation_must_govern_the_raw_request(req, raw):
    dump = "--- EXECUTION RESULT ---\nEXIT CODE: 1\nSTDOUT/STDERR:\n"
    assert (refute_raw_tool_dump(dump, request=req) == []) is raw
