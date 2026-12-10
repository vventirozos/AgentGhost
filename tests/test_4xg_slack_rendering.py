"""§4XG Slack layer review (12-10): Markdown italics and tables render in Slack."""
import os
import sys
from pathlib import Path

_BOT = Path(__file__).resolve().parents[1] / "interface/externals/slack_bot"


def _fmt():
    """The bot's real `format_for_slack` (imported: no Slack connection is made at import)."""
    os.environ.setdefault("SLACK_BOT_TOKEN", "xoxb-test-only")
    if str(_BOT) not in sys.path:
        sys.path.insert(0, str(_BOT))
    import main as bot
    return bot.format_for_slack


def test_italic_becomes_slack_italic_and_bold_stays_bold():
    f = _fmt()
    assert f("the *Erebus* and **Terror**") == "the _Erebus_ and *Terror*"
    assert f("2 * 3 * 4 and a*b*c and `*x*`") == "2 * 3 * 4 and a*b*c and `*x*`"
    assert f("* bullet\n* two") == "* bullet\n* two"


def test_a_markdown_table_becomes_an_aligned_code_block():
    f = _fmt()
    out = f("Results:\n| Name | **Score** |\n|---|---|\n| a | `1` |\n| bob | 22 |\n\nDone.")
    assert out == "Results:\n```\nName  Score\n----  -----\na     1\nbob   22\n```\n\nDone."


def test_a_table_inside_a_code_fence_is_left_alone():
    f = _fmt()
    t = "```\n| a | b |\n|---|---|\n| 1 | 2 |\n```"
    assert f(t) == t


def test_review_fence_opened_mid_line_entities_urls_and_escaped_pipes():
    f = _fmt()
    t = "x ```py\n| A | B |\n|---|---|\n| 1 | 2 |\n```"
    assert f(t) == t
    assert f("| A & B | C |\n|---|---|\n| x | y |") == "```\nA &amp; B  C\n-----  -\nx      y\n```"
    assert f("see https://a.com/*x*/ now") == "see https://a.com/*x*/ now"
    assert f("| a | b\\|c |\n|---|---|\n| *i* | 2 |") == "```\na  b\\|c\n-  ---\ni  2\n```".replace("b\\|c", "b|c").replace("---", "---")
