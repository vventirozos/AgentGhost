"""§5AU, after the four slices were merged: an overflow on a turn whose tools are closed, and a request cut twice."""
import re

import pytest

from ghost_agent.tools.outcome import ToolOutcome as TO
from tests.test_5au_context import both, loop, u  # noqa: F401 — `loop` is the fixture


@both
@pytest.mark.parametrize("closed", [False, True])
async def test_an_overflow_does_not_ask_for_tools_that_are_closed(loop, profile, closed):  # noqa: F811
    """World where it fails: the report turn overflows and the model is told to read its results again, in smaller pieces,
    with no tool to do it; two calls later the owner gets the raw evidence instead of a report."""
    r = loop(profile, 65536)
    # eight failed steps reach the failure cap: the next generation is the report, with the tools closed
    r.tool("browser", lambda **k: TO.failed(f"STATUS: ERROR (HTTP 500)\nURL: {k['url']}\n{k['url'][-1]} is down", world_changed=False)
           if closed else f"STATUS: OK\nURL: {k['url']}\npage {k['url'][-1]}")
    r.script = [[("browser", {"operation": "navigate", "url": f"https://example.org/{i}"})] for i in range(8)] + ["overflow", "The report."]
    assert (await r.ask([u("Summarise the pages.")])).startswith("The report.")
    alert = next(str(m["content"]) for m in r.sent[-1] if "NOT read in full" in str(m["content"]))
    assert ("The tools are closed: answer from what is here" in alert) is closed
    assert ("Read what you need of them again" in alert) is not closed


@both
def test_a_request_cut_again_counts_all_that_was_left_out(loop, profile):  # noqa: F811
    """World where it fails: the room shrinks within one request, the second cut starts from the first one's text, and the
    model is told that 50,000 characters are missing when 420,000 are."""
    agent = loop(profile, 65536).agent
    text = "".join(f"line {i} of the plan for Kos\n" for i in range(16000))
    rows = [{"role": "user", "content": text, "_request": True}]
    for budget in (40000, 15000):
        rows = agent._cut_request_to_fit(rows, budget)
    said = rows[0]["content"]
    left = int(re.search(r"\[\.\.\. ([\d,]+) characters", said)[1].replace(",", ""))
    line = re.search(r"\n\[\.\.\. .*? \.\.\.\]\n", said, re.S)[0]
    assert left == len(text) - (len(said) - len(line)) and len(re.findall("left out here", said)) == 1
