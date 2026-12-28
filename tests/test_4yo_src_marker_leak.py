"""§4YO: two `[src: …]` marker shapes reached the user (live probe rerun of req 20c37c30):

* `[ src: "…" ]` — a space inside the bracket: every pattern and the streamed filter wanted `[src:`;
* a quote of code whose inner quotes the model escaped, `[src: "\\"tasks\\": [(\\"a\\", \\"'[]'\\")" ]` — the
  brackets in it never balanced, the bare pattern ended at the first `]` and `'\\")" ]` was left in the reply.
"""
import random

import pytest

from ghost_agent.core import quote_bound as Q

CODE = '"tasks": [("depends_on_json", "TEXT NOT NULL DEFAULT \'[]\'")'
SPACED = 'Every value is bound. [ src: "every value is bound with a placeholder" ]\n\nNext line.'
ESCAPED = ('The rest come from a fixed migration table, not input. [src: "\\"tasks\\": [(\\"depends_on_json\\", '
           '\\"TEXT NOT NULL DEFAULT \'[]\'\\")" ]\n\nOn the sender: nothing found.')
MIXED = ('Line one holds. [ src: "f\\"UPDATE t SET {x} WHERE id = ?\\", values" ]\n\n'
         'Keys are checked first. [src: "if key not in allowed:"]\n\n' + ESCAPED)


def _views(text):
    return {"apply": Q.apply_quotes(text, [])[0], "leftover": Q.strip_leftover_markers(text),
            "stream": Q.strip_view(text, final=True)}


@pytest.mark.parametrize("text", [SPACED, ESCAPED, MIXED])
def test_no_marker_reaches_the_user(text):
    for name, out in _views(text).items():
        assert "src:" not in out, (name, out)
        assert '\\")' not in out and '" ]' not in out, (name, out)


def test_the_text_around_the_markers_is_kept():
    for name, out in _views(MIXED).items():
        for kept in ("Line one holds.", "Keys are checked first.", "not input.", "On the sender: nothing found."):
            assert kept in out, (name, kept, out)


def test_an_escaped_quote_is_checked_unescaped_on_both_paths():
    raw = Q._normalise_shapes(ESCAPED)
    assert [m.group(1) for m in Q._mask_markers(raw)[1]] == [CODE]
    assert [q for q, _, _ in Q.run_filter(ESCAPED).markers] == [CODE]
    stats = Q.apply_quotes(ESCAPED, Q.evidence_text(["MIGRATIONS = {" + CODE + ", ...}"]))[1]
    assert stats["quotes"] == 1 and stats["found"] == 1, stats


def test_both_paths_find_the_same_quotes():
    raw = Q._normalise_shapes(MIXED)
    assert [m.group(1) for m in Q._mask_markers(raw)[1]] == [q for q, _, _ in Q.run_filter(MIXED).markers]


def test_the_stream_gives_the_same_view_whatever_the_chunks():
    whole = Q.strip_view(MIXED, final=True)
    rnd = random.Random(7)
    for _ in range(20):
        f, i = Q.MarkerFilter(), 0
        while i < len(MIXED):
            n = rnd.randint(1, 9)
            f.feed(MIXED[i:i + n])
            i += n
        f.finish()
        assert f.text() == whole


@pytest.mark.parametrize("text", ["- [ ] todo item", "see [ note ] here", "[   src: three spaces is prose ]",
                                  "a list [ s, r, c ] stays", "[ srcset ] stays"])
def test_ordinary_brackets_are_left_alone(text):
    for name, out in _views(text).items():
        assert out == text, (name, out)


def test_a_spaced_marker_in_code_is_never_shown_raw():
    """§5AV: a marker that holds a quote is hidden in code too; the bare form, alone in its span, names the form."""
    text = 'run `x [ src: "keep" ]` and `[src: page]` as is'
    want = "run `x` and `[src: page]` as is"
    assert Q.strip_leftover_markers(text) == want and Q.apply_quotes(text, [])[0] == want


def test_an_odd_run_of_backslashes_escapes_and_an_even_one_does_not():
    assert Q._escaped_at('a\\"', 2) and not Q._escaped_at('a\\\\"', 3) and Q._escaped_at('a\\\\\\"', 4)


def test_the_escaped_state_ends_with_its_marker():
    # a JSON quote after an escaped one: its inner `"]` must still be read by the bracket rules
    text = ESCAPED + ' Then it closed. [src: "closed": ["036a"]"] Done.'
    for name, out in _views(text).items():
        assert "src:" not in out and '"]' not in out and "036a" not in out, (name, out)
        assert "Then it closed." in out and "Done." in out, (name, out)


# review r1 of the fix

@pytest.mark.parametrize("text, want", [
    ('It was C:\\dir\\ [src: "C:\\dir\\"] ok.', "It was C:\\dir\\ ok."),        # a quote ending in a backslash
    ('Claim [src: "a\\"] and the rest\nNext', "Claim and the rest\nNext"),
    ('Title [src: "a \\"b\\"" p. 3] and more', "Title and more"),            # a page note after an escaped quote
])
def test_review_r1_streamed_equals_non_streamed(text, want):
    for name, out in _views(text).items():
        assert out == want, (name, out)


@pytest.mark.parametrize("text", ["See [ src: /img/a.png ] in the tag.", "The attribute [ src: missing ] is required.",
                                  "LaTeX $\\left[ src: x \\right]$ here"])
def test_review_r1_a_spaced_head_without_a_quote_is_prose(text):
    for name, out in _views(text).items():
        assert out == text, (name, out)


def test_review_r1_many_markers_stay_fast():
    import time
    text = "Claim holds. [ src: \"a b c d\" ] " * 6000 + "Code row. [src: \"\\\"k\\\": [1, 2]\" ] " * 6000
    t = time.monotonic()
    _masked, marks = Q._mask_markers(Q._normalise_shapes(text))     # what §4YO touched (the per-marker claim
    assert time.monotonic() - t < 1 and len(marks) == 12000        # check after it predates it)
    assert "src:" not in Q.strip_view(text, final=True)


# review r2: the stream must end an escaped quote where the non-streamed pattern does

@pytest.mark.parametrize("text", [
    'Saved to [src: "C:\\out\\"] — see "Notes" [1].',
    'Saved to [src: "C:\\out\\"] and the "x" key ([docs]) too.',
    'Row [src: "\\"id\\": 5] and then "name" [x]',
    'p [src: "C:\\a\\"] and "c"] q',
    'x [src: "\\"k\\": 1] then (see [this]) and more',
    'A [src: "\\"a\\" b] tail text\nnext',
    'a [ src:\nb', 'a [ src:',
])
def test_review_r2_the_stream_keeps_what_the_non_streamed_path_keeps(text):
    views = _views(text)
    assert views["stream"] == views["apply"] == views["leftover"], views
    assert "src:" not in views["stream"] or text.startswith("a [ src:"), views


def test_review_r2_a_spaced_head_at_the_end_is_prose_and_records_nothing():
    for text in ("a [ src:\nb", "a [ src:"):
        f = Q.run_filter(text)
        assert f.text() == text and f.markers == [], (text, f.text(), f.markers)


def test_review_r2_a_page_note_after_an_escaped_quote_records_the_quote_alone():
    f = Q.run_filter('Title [src: "a \\"b\\"" p. 3] and more')
    assert f.text() == "Title and more" and [q for q, _, _ in f.markers] == ['a "b"']


# review r3

@pytest.mark.parametrize("text, want", [
    ("A [SRC: 'single'] c.", "A c."), ("A [SRC: bare quote] c.", "A c."), ('A [Src: "double"] c.', "A c."),
    ('A [src: "f(\\"a\\", \\"[]\\")[1] tail" p. 3] B', "A B"),
])
def test_review_r3_capital_heads_and_brackets_inside_an_escaped_quote(text, want):
    assert Q.strip_view(text, final=True) == want


@pytest.mark.parametrize("text", ['A [src: "[ \\"k\\": 1] then more words\nNext', 'A [src: "[[ \\"k\\": 1] then more'])
def test_review_r4_a_bracket_before_the_first_escaped_mark_does_not_hold_the_end(text):
    views = _views(text)
    assert views["stream"] == views["apply"] and "then more" in views["stream"], views
