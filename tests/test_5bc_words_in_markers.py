"""§5BC: a reply whose words stood only inside `[src: …]` markers ("It contains 3 files, listed as,, and.")."""
import random
import re

import pytest

from ghost_agent.core import quote_bound as QB

SOURCES = QB.evidence_text([
    "3 entries under /shop: shop/README.md (57 bytes) shop/app.ini shop/calc.py",
    "The price is 59.99 dollars today. It costs $59.99 in the shop.",
    "traffic is diverted via the old road, works until 30 June"])


def m(q):
    return f'[src: "{q}"]'


A, B, C, NO = m("shop/README.md"), m("shop/app.ini"), m("shop/calc.py"), m("shop/none.txt")
P1, P2 = m("The price is 59.99 dollars"), m("It costs $59.99")
T1, T2 = m("traffic is diverted via the old road"), m("works until 30 June")
X1, X2 = m("this was never said anywhere"), m("nor was this other thing")
HOLE = "(a detail I could not verify)"


def plain(text):
    return QB.apply_quotes(text, SOURCES)[0]


def streamed(text, step=1):
    f = QB.MarkerFilter(lambda: SOURCES)
    return "".join(f.feed(text[i:i + step]) for i in range(0, len(text), step)) + f.finish()


CASES = [
    # the things themselves
    (f'It contains 3 files {m("3 entries under /shop")}, listed as {A}, {B}, and {C}.',
     'It contains 3 files, listed as "shop/README.md", "shop/app.ini", and "shop/calc.py".'),
    (f"Files: {A}, {B}.", 'Files: "shop/README.md", "shop/app.ini".'),
    (f"The files are {A} and {NO}.", f'The files are "shop/README.md" and {HOLE}.'),
    (f"{A} and {B} are the files.", '"shop/README.md" and "shop/app.ini" are the files.'),
    (f"Two ({A} and {B}) are there.", 'Two ("shop/README.md" and "shop/app.ini") are there.'),
    (f"The files are {A} {B} and {C}.", 'The files are "shop/README.md" and "shop/calc.py".'),
    (f"It holds app.ini and {C}.", 'It holds app.ini and "shop/calc.py".'),
    (f"It is the {C}, I think.", 'It is the "shop/calc.py", I think.'),
    # several sources of one claim go, with their commas and their "and"
    (f"The price is $59.99 {P1}, {P2}.", "The price is $59.99."),
    (f"The price is $59.99 {P1} and {P2}. More.", "The price is $59.99. More."),
    (f"The price is $59.99 ({P1}, {P2}).", "The price is $59.99."),
    (f"The price is $59.99 {P1}, {P2}, and it is low.", "The price is $59.99, and it is low."),
    (f"The bridge was closed for repairs {T1} and {T2}.", "The bridge was closed for repairs."),
    (f"The museum is closed on Mondays {X1} and {X2}.", "The museum is closed on Mondays."),
    (f"It costs $59.99 at the official store {m('59.99 dollars')}, {m('$59.99')}.", "It costs $59.99 at the official store."),
    # …but an "and" of the sentence stays
    (f"The price was $79.99 {P1} and {P2} is now $59.99.", "The price was $79.99 and is now $59.99."),
    (f"The room is ready {NO} and {m('other.bin')}.", "The room is ready."),
    (f"The bridge is closed {T1} and {T2} but the tunnel is open.", "The bridge is closed but the tunnel is open."),
    (f"The bridge is closed {T1} and {T2} (until June).", "The bridge is closed (until June)."),
    (f"The bridge is closed {T1} and {T2} \u2014 sadly.", "The bridge is closed \u2014 sadly."),
    (f"Run it {T1} and {T2} `twice` a day.", "Run it and `twice` a day."),
    (f"Run it {X1} and {X2} `twice` a day.", "Run it and `twice` a day."),
    (f"It is open. {T1}, {T2} Come in.", "It is open. Come in."),
    (f"Apple rose 3% {T1}, {T2} then fell.", "Apple rose 3%, then fell."),
    (f"The folder contains {A}, {B}.", 'The folder contains "shop/README.md", "shop/app.ini".'),
    (f"Los archivos son {A}, {B} y {C}.", 'Los archivos son "shop/README.md", "shop/app.ini" y "shop/calc.py".'),
    (f"- {A}\n- {B}", '- "shop/README.md"\n- "shop/app.ini"'),
    (f"The page says {T1} {T2}.", 'The page says "traffic is diverted via the old road".'),
    (f"Set it in the config, {T1} .env wins.", "Set it in the config, .env wins."),
    (f"Its price, {P1}, is low.", "Its price, is low."),
    # as before
    (f"It is fast {C}, and cheap.", "It is fast, and cheap."),
    (f"A {C} B, x {C} [1] y", "A B, x [1] y"),
    (f"Bread and {C} butter", "Bread and butter"),
    (f"See {C}, [link](u) now", "See, [link](u) now"),
    (f"`{A}` and `x, {B}`", "`` and `x,`"),
]


@pytest.mark.parametrize("text,want", CASES)
def test_the_words_of_a_list_are_there_and_no_commas_are_left(text, want):
    """Fails where a list of names is delivered as ",, and.", or where two sources of a claim leave their comma."""
    if not text.startswith("`"):
        assert plain(text) == want
    for step in (1, 3, 7, 10_000):
        assert streamed(text, step) == want
    assert QB.strip_view(text, final=True, sources=lambda: SOURCES) == want     # the record of a streamed reply


def test_a_name_that_no_tool_gave_is_not_shown():
    """Fails where the text of a marker is written into the reply though it stands in no tool result."""
    for t in (plain(f"Files: {A}, {NO}."), streamed(f"Files: {A}, {NO}.")):
        assert "none.txt" not in t and HOLE in t and '"shop/README.md"' in t
    assert "app.in" not in plain(f'The files are {m("shop/app.in")} and {A}.').replace("app.ini", "")


def test_a_shown_name_is_not_counted_as_unverified():
    f = QB.MarkerFilter(lambda: SOURCES)
    f.feed(f"The files are {A} and {B}.")
    f.finish()
    assert f.failed_claims(SOURCES) == []
    assert QB.apply_quotes(f"The files are {A} and {B}.", SOURCES)[1]["missing"] == []


def test_random_replies_lose_no_word_and_do_not_depend_on_the_chunks():
    """Fails where a held separator is dropped or written twice, or the end of a chunk decides."""
    rnd = random.Random(5)
    words = ["The", "price", "is", "$59.99", "listed as", "it says", "fast", "(note)", "[1]", "[l](u)", "- x", "\n", "the",
             "and", "or", ":", "\u2014", "Then"]
    seps = [", ", " ", ", and ", " and ", " or ", ",", " , "]
    bare = lambda z: re.sub(r'[\s,()"]|a detail I could not verify|and|or', "", z)      # noqa: E731
    for _ in range(2500):
        text = ""
        for _k in range(rnd.randint(1, 8)):
            if rnd.random() < .45:
                text += rnd.choice([" ", " (", ""]) + "".join(
                    (rnd.choice(seps) if i else "") + rnd.choice([A, B, C, NO, P1]) for i in range(rnd.randint(1, 4)))
            else:
                text += rnd.choice([" ", ""]) + rnd.choice(words) + rnd.choice(["", "", ".", ","])
        want = bare(re.sub(r'\[src: "[^"]*"\]', "", text))
        got = streamed(text)
        assert got == streamed(text, rnd.randint(2, 40)), text
        for out in (got, plain(text)):
            out = bare(out)
            for x in (A, B, C, P1):
                out = out.replace(bare(x[7:-2]), "")
            assert out == want, text


def test_the_checks_read_what_is_delivered():
    """Fails where the word cap and the exact-form checks read "The files are (a detail I could not verify) and …" while
    the owner gets the names."""
    tok = QB.quote_bound_context.set("append")
    try:
        text = f"The files are {A} and {B}."
        assert QB.format_view(text) == streamed(text)
    finally:
        QB.quote_bound_context.reset(tok)


@pytest.mark.parametrize("text", [A + " " * 100_000, A + "," + " " * 100_000, (A + ", ") * 3000, (A + " and ") * 3000,
                                  "(" + (A + ", ") * 3000 + ")", m("aa") * 300])
def test_no_reply_takes_long(text):
    """Fails where what follows a marker is read again for every character (100,000 spaces: 6 s)."""
    import time
    t = time.process_time()
    f = QB.MarkerFilter(lambda: ["a" * 400_000])
    f.feed(text)
    f.finish()
    QB.apply_quotes(text, ["a" * 400_000])
    assert time.process_time() - t < 2.5
