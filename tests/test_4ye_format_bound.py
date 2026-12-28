"""§4YE (2026-12-19): the format checks read a quote-bound reply as delivered.

Live, scorecard on Muse Glimmer 1.5 (request probe-62): "One word." answered
`Canberra [src: "The capital of Australia is Canberra, located in the
southeast"]`. A quote-bound reply is TOLD to write that marker and that the
system removes it; finalize does, after the reply checker. The checker counted
it: 12 words against a cap of one, one repair round for text nobody sees.

`quote_bound.format_view` removes, for the checks only, the markers delivery is
certain to remove. The invariant every test here serves: a reply the check
passes must still pass as delivered.

(A second rule — dropping the sentence written beside a tool call when the
rest alone meets the format — was written, failed two review rounds on the same
class of defect (it could drop the answer) and is NOT in the code.)
"""
import itertools
import time

import pytest

from ghost_agent.core import quote_bound as qb
from ghost_agent.core import turn_state_check as tsc

WORD_REQ = "What is the capital of Australia? One word."
JSON_REQ = ('Return ONLY a JSON object with keys "city" (string) and "population_millions" (number) '
            'for Tokyo. No prose, no code fence.')
JSON_ANS = '{"city": "Tokyo", "population_millions": 14}'
SRC = "The capital of Australia is Canberra, located in the southeast"
MARKED = f'Canberra [src: "{SRC}"]'
TOOLS = [{"name": "web_search", "content": SRC + ". OK 42 items. population of 14 million in the city proper"}]


@pytest.fixture
def inline():
    tok = qb.quote_bound_context.set("inline")
    yield
    qb.quote_bound_context.reset(tok)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.delenv("GHOST_FORMAT_BOUND", raising=False)
    monkeypatch.delenv("GHOST_QUOTE_MARKS", raising=False)


def _kinds(request, reply):
    return [k for k, _ in tsc.refute_turn_state(request=request, reply=reply, tools_run=TOOLS)]


def _delivered(reply):
    return qb.check_reply(reply, TOOLS, [])[0]


# ── the recorded reply ───────────────────────────────────────────────────────

def test_recorded_one_word_reply_passes(inline):
    """Fails where the checks count the marker (12 words)."""
    assert _delivered(MARKED).strip() == "Canberra"
    assert _kinds(WORD_REQ, MARKED) == []


def test_other_removed_shapes_pass(inline):
    for reply in (f'Canberra (src: "{SRC}")',                                   # normalised by delivery
                  'Canberra [src: "nothing like this stands in any source"]',   # failed quote, marks hidden
                  f'Canberra [src: "{SRC}"] [src: "OK 42 items"]'):
        assert _delivered(reply).strip() == "Canberra", reply
        assert _kinds(WORD_REQ, reply) == [], reply
    assert _kinds(JSON_REQ, JSON_ANS + ' [src: "population of 14 million in the city proper"]') == []


# ── when the markers must still count ────────────────────────────────────────

def test_not_quote_bound_marker_counts():
    """Nothing strips it, it ships. Fails for an unconditional strip."""
    tok = qb.quote_bound_context.set("")
    try:
        assert _kinds(WORD_REQ, MARKED) == ["word_cap"]
    finally:
        qb.quote_bound_context.reset(tok)


def test_streamed_reply_is_read_as_delivered():
    """§5AV V-1: this pinned the defect ("the text is already on screen"): the
    frame filter hides every marker before it reaches the screen."""
    tok = qb.quote_bound_context.set("append")
    try:
        assert qb.check_reply_append(MARKED, TOOLS, [])[0].strip() == "Canberra"
        assert _kinds(WORD_REQ, MARKED) == []
    finally:
        qb.quote_bound_context.reset(tok)


def test_marks_shown_keeps_the_old_reading(inline, monkeypatch):
    """GHOST_QUOTE_MARKS=1: a failed quote leaves " (unverified)" in the reply."""
    monkeypatch.setenv("GHOST_QUOTE_MARKS", "1")
    assert _kinds(WORD_REQ, MARKED) == ["word_cap"]
    assert _delivered('Canberra [src: "nothing like this stands in any source"]').strip() == "Canberra (unverified)"


@pytest.mark.parametrize("off", ["0", "off", "false", "no"])
def test_switch_off(inline, monkeypatch, off):
    monkeypatch.setenv("GHOST_FORMAT_BOUND", off)
    assert _kinds(WORD_REQ, MARKED) == ["word_cap"]


@pytest.mark.parametrize("reply", [
    f'Answer: [src: "{SRC}"]',
    f'Answer: (src: "{SRC}")',                    # the paren shape after a lead-in (review r2: unpinned)
    f'Canberra — [src: "{SRC}"]',
    f'The search said [src: "{SRC}"].',
    f'- [src: "{SRC}"]',                          # review r2: the stripped body lost the "\n" before "-"
    f'Answer: [src: "{SRC}',                      # unclosed, after a lead-in
])
def test_marker_delivery_may_write_into_the_reply_counts(inline, reply):
    """After a lead-in a found quote is WRITTEN INTO the reply; stripped for the
    check it was judged 'Answer:' and shipped with ten words (review r1)."""
    assert _kinds(WORD_REQ, reply) == ["word_cap"]


def test_own_words_still_count(inline):
    assert _kinds(WORD_REQ, f'The capital is Canberra [src: "{SRC}"]') == ["word_cap"]
    assert _kinds(WORD_REQ, MARKED + " and it lies in the southeast of the country") == ["word_cap"]
    assert _kinds(JSON_REQ, "Here you go: " + JSON_ANS + ' [src: "population of 14 million"]') == ["strict_json"]


def test_marker_in_code_is_content(inline):
    assert _kinds(WORD_REQ, f'```\nCanberra [src: {SRC}]\n```') == ["word_cap"]
    assert _kinds(WORD_REQ, f'```\nCanberra [src: "{SRC}"]\n```') == []          # §5AV: delivered without it


# ── the invariant, swept ─────────────────────────────────────────────────────

def test_passed_as_written_means_passes_as_delivered(inline):
    """Every combination of lead / marker shape / tail, with and without edge
    whitespace: no reply may pass the check and fail it as delivered."""
    leads = ["", "Canberra ", "Canberra: ", "Canberra — ", "Canberra - ", "It said ", "- ", "* ", "Answer:\n", "1. "]
    marks = [f'[src: "{SRC}"]', f'(src: "{SRC}")', '[src: "no such words anywhere here"]', f'[src: {SRC}]',
             f'[src: “{SRC}”]', f'[src: "{SRC}"', f'[Canberra](src: "{SRC}")']
    tails = ["", ".", " ok", "\n"]
    edges = ["", "\n", " "]
    n = passed = 0
    for lead, mark, tail, edge in itertools.product(leads, marks, tails, edges):
        reply = edge + lead + mark + tail
        n += 1
        if not _kinds(WORD_REQ, reply):
            passed += 1
            shipped = _delivered(reply.strip())               # finalize strips the reply before the quote check
            assert not _kinds(WORD_REQ, shipped), (reply, shipped)
            assert not _kinds(WORD_REQ, _delivered(reply)), (reply, _delivered(reply))
    assert n == 840 and passed >= 20                           # …and the sweep is not passing nothing


# ── cost, totality, wiring ───────────────────────────────────────────────────

def test_large_replies_are_read_as_written_and_cheap(inline):
    """The view runs on the event loop: past the caps the old reading stands."""
    many = " ".join('w [src: "some quoted words here"]' for _ in range(qb.FORMAT_VIEW_MAX_MARKERS + 1))
    assert qb.format_view(many) == many
    at_cap = " ".join('w [src: "some quoted words here"]' for _ in range(qb.FORMAT_VIEW_MAX_MARKERS))
    assert "[src:" not in qb.format_view(at_cap)
    long = MARKED + " " + "x" * qb.FORMAT_VIEW_MAX_CHARS
    assert qb.format_view(long) == long
    nasty = ("[src: " + "[" * 16000 + "\n") * 50
    t0 = time.time()
    tsc.refute_turn_state(request=WORD_REQ, reply=nasty, tools_run=TOOLS)
    assert time.time() - t0 < 1.0


def test_format_view_is_total(inline, monkeypatch):
    for bad in (None, 5, b"x", ["[src: x]"]):
        assert qb.format_view(bad) is bad
    assert qb.format_view("no marker here") == "no marker here"
    held = 'Canberra \x00[src: "x y z"]'                       # a placeholder byte already in the text
    assert qb.format_view(held) == held
    monkeypatch.setattr(qb, "_mask_markers", lambda t: (_ for _ in ()).throw(RuntimeError("boom")))
    assert qb.format_view(MARKED) == MARKED                    # a failure reads the reply as written, never ""


def test_other_readers_of_the_body_are_unchanged(inline):
    """`_reply_body` also feeds the non-format rules: a marker-free reply is
    byte-identical through it, in every mode."""
    for text in ("Canberra", "The source: says nothing.", JSON_ANS, "src is a directory"):
        assert tsc._reply_body(text) == text


# ── review round 3 ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply", [
    f'[src: "{SRC}"]', f'**[src: "{SRC}"]**', f'[src: "{SRC}"]\n[src: "OK 42 items"]'])
def test_reply_of_markers_only_keeps_its_verdict(inline, reply):
    """Stripped to nothing, the body had no verdict at all and an empty reply shipped."""
    assert _kinds(WORD_REQ, reply) == ["word_cap"]
    assert _kinds(JSON_REQ, reply) == ["strict_json"]


def test_lead_in_that_finalize_uncovers_counts(inline):
    """Link grounding removes a link's address, the tag scrub a span: what is
    left before the marker is a lead-in by the time delivery reads it."""
    req = "What is the capital of Australia? Answer in at most 5 words."
    for reply in (f'Canberra, [Wikipedia says](https://example.org/invented-page) [src: "{SRC}"]',
                  f'Canberra. The tool returned <tool_response>x</tool_response> [src: "{SRC}"]',
                  f'Canberra, **it said** [src: "{SRC}"]'):
        assert _kinds(req, reply) == ["word_cap"], reply
    assert _kinds(req, f'Canberra, per [Wikipedia](https://example.org/page) [src: "{SRC}"]') == []


def test_note_line_above_a_marker_is_seen_by_the_view(inline):
    """The view reads the reply before system notes are stripped, as delivery does."""
    reply = ('Canberra\n⚠️ `a.py` was written in parts and the last part was never sent:\n'
             f'[src: "{SRC}"]')
    shipped = _delivered(reply)
    assert SRC in shipped                                       # delivery writes the quote in
    assert _kinds(WORD_REQ, reply) == _kinds(WORD_REQ, shipped)


def test_uppercase_marker_and_switch(inline, monkeypatch):
    assert _delivered(f'Canberra [SRC: "{SRC}"]').strip() == "Canberra"
    assert _kinds(WORD_REQ, f'Canberra [SRC: "{SRC}"]') == []
    monkeypatch.setenv("GHOST_FORMAT_BOUND", "OFF")
    assert _kinds(WORD_REQ, MARKED) == ["word_cap"]


def test_paren_markers_count_toward_the_cap(inline):
    many = " ".join('w (src: "some quoted words here")' for _ in range(qb.FORMAT_VIEW_MAX_MARKERS + 1))
    assert qb.format_view(many) == many
