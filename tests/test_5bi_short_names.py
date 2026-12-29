"""§5BI: paragraphs that differ only in a short name are two statements."""
import pytest

from ghost_agent.core.reply_smoothing import delivery_view

TOOLS = [{"name": "file_system", "content": "x"}] * 3


@pytest.mark.parametrize("lines", [
    ["a.txt", "c.txt"], ["a.txt", "b.txt", "c.txt"], ["src/a.py is fixed.", "src/b.py is fixed."],
    ["Option A is cheaper.", "Option B is cheaper."], ["**A** is cheaper than the rest.", "**B** is cheaper than the rest."],
    ["Class a is open.", "Class b is open."], [".env is written and safe.", ".bashrc is written and safe."],
    ["Team I won the match.", "Team J won the match."], ["eu is healthy and in sync.", "us is healthy and in sync."],
    ["src/a.py is fixed.", "lib/a.py is fixed."],
    ["src/a.py is fixed and all the tests pass now.", "lib/a.py is fixed and all the tests pass now."],
    ["Plan A and plan B are cheaper than the rest.", "Plan A is cheaper than the rest."],
    ["The page of the bakery has no error in main.py now.", "The page of the bakery has error now."], ["Built data.tar.gz for the host.", "Built data.tar.bz2 for the host."],
    ["The meeting is at 5 a.m. on Friday.", "The meeting is at 5 p.m. on Friday."],
    ["The page has no error in main.py now.", "The page has an error now."],
    ["Fixed a.py and b.py in the menu.", "Fixed a.py in the menu, and c.py too."],
    ["The build uses `Run.py` on the host.", "The build uses `run.py` on the host."], ["Pump C runs at half speed.", "Pump D runs at half speed."],
])
@pytest.mark.parametrize("before", ["", "Reading both files in box/ to print their contents.\n\n"])
def test_paragraphs_that_differ_in_a_short_name_all_arrive(lines, before):
    """Fails where words of one or two letters are not compared: the answer "a.txt", "c.txt" reached the owner
    as "c.txt" (seen with the real model)."""
    out = delivery_view(before + "\n\n".join(lines), TOOLS)
    assert [x for x in lines if x not in out] == []


def test_a_summary_said_twice_is_still_said_once():
    """Fails where the new facts keep every paragraph: the same summary, written again after a check, came twice."""
    one = "The server runs on port 9000 and answers in config.yaml order, as Elena asked for the bakery."
    out = delivery_view(one + "\n\nChecked it once more.\n\n" + one, TOOLS)
    assert out.count("port 9000") == 1


@pytest.mark.parametrize("first, later", [
    ("I fixed the parser in src/main.py and all the tests pass now.", "I fixed the parser in main.py and all the tests pass now."),
    ("The file box/notes.txt was written and holds three points.", "The file /workspace/box/notes.txt was written and holds three points."),
    ("The file notes.txt was written and holds the points.", "The file Notes.txt was written and holds the points."),
    ("The file notes.txt was written and holds the points.", "The file `notes.txt` was written and holds the points."),
    ("The bakery site is live at example.org, and the menu works.", "The bakery site is live at https://www.example.org/, and the menu works."),
    ("The backup finished, e.g. the nightly dump is on the standby host.", "The backup finished and the nightly dump is on the standby host."),
    ("The meeting with Markos is moved to Friday noon, U.S. time.", "The meeting with Markos is moved to Friday noon, US time."),
    ("The page is ready.It shows the opening hours of the bakery.", "The page is ready. It shows the opening hours of the bakery."),
    ("The parser I fixed is in place and all tests pass now.", "The parser is fixed, in place, and all tests pass now."),
    ("The file `a b` is written and the host is up.", "The file a b is written and the host is up."),
])
def test_another_spelling_of_a_name_is_the_same_statement(first, later):
    """Fails where a folder, a capital, backticks or a full stop inside an abbreviation makes a repeated paragraph a
    new one: the owner reads it twice."""
    out = delivery_view(first + "\n\nNow let me check it once more.\n\n" + later, TOOLS)
    assert later in out and first not in out


def test_of_two_equal_paragraphs_the_one_that_names_the_file_stays():
    """Fails where a repetition without the file name comes beside the first paragraph, or in its place."""
    first = "I fixed the parser in main.py and all tests pass now."
    out = delivery_view(first + "\n\nI fixed the parser and all tests pass now.", TOOLS)
    assert out.strip() == first
