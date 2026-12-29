"""§5BI: paragraphs that differ only in a short name are two statements."""
import pytest

from ghost_agent.core.reply_smoothing import delivery_view

TOOLS = [{"name": "file_system", "content": "x"}] * 3


@pytest.mark.parametrize("lines", [
    ["a.txt", "c.txt"], ["a.txt", "b.txt", "c.txt"], ["src/a.py is fixed.", "src/b.py is fixed."],
    ["Option A is cheaper.", "Option B is cheaper."], ["Pump C runs at half speed.", "Pump D runs at half speed."],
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
